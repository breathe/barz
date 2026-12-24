import CoreVideo
import Foundation

private func fail(_ message: String) -> Int32 {
    fputs("selftest FAIL: \(message)\n", stderr)
    return 1
}

/// Tests the real Swift `FrameMailbox` drop/overwrite semantics under producer overrun.
private func verifySwiftMailbox() -> Bool {
    let mb = FrameMailbox<Int>()
    assert(mb.take() == nil)
    if mb.put(1) != false { return false }
    if mb.put(2) != true { return false }
    if mb.put(3) != true { return false }
    if mb.droppedCount != 2 || mb.pushedCount != 3 { return false }
    if mb.take() != 3 { return false }
    if mb.take() != nil { return false }
    return true
}

/// Camera-free, person-free end-to-end self-test driving the real production `MirrorController`
/// and `MirrorRenderer`.
///
/// Exercises:
/// 1. Real Swift `FrameMailbox` overwrite/drop behavior.
/// 2. 4-frame GPU feature ring via `MirrorController.enqueueFrame` + `submitSelect`: clicks 1 and
///    2 frames behind succeed (returning the newest overlay); a click 4 frames behind is refused
///    with `BARZ_MIRROR_SELECT_STALE_FRAME`.
/// 3. Real `MirrorController` overload burst with alternating grids (`1280×720` / `24×43` and
///    `640×480` / `28×37`): stalls worker, bursts 40 frames through `enqueueFrame`, asserts the
///    worker queue stays bounded (`<= 2` pending tasks), verifies a click submitted during the
///    burst executes promptly on the newest frame, verifies alternating-grid async Metal draws
///    complete with zero errors, and verifies prompt `stopSync()` under an overload burst.
/// 4. Optional `--check-resizes`: compares Accelerate `vImage` shrink against exact CPU
///    `dinov3::preprocess` at 720p and 1080p.
/// 5. Sustained paced file-fed loop (`--duration`) through `MirrorController.enqueueFrame` +
///    offscreen Metal `MirrorRenderer`, draining all async GPU draws, failing on any command-buffer
///    error, and reporting completed renders, paced model ms/img, file-fed overlay age
///    (file push -> draw start), and memory at start/mid/end.
func runSelfTest(args: LaunchArgs) -> Int32 {
    guard verifySwiftMailbox() else {
        return fail("FrameMailbox drop/overwrite invariant failed")
    }

    let resolved = resolveWeightsDir(explicitArg: args.weightsDir)
    guard let weightsDir = resolved.found else {
        return fail("DINOv3 weights not found (searched: \(resolved.searched.joined(separator: ", ")))")
    }
    guard !args.imagePaths.isEmpty else {
        return fail("no --images provided (pass comma-separated PNG/JPEG paths)")
    }

    let overrideSize: (Int, Int)? = if let sw = args.scaleWidth, let sh = args.scaleHeight {
        (sw, sh)
    } else {
        nil
    }
    var loadedFrames: [(url: URL, pb: CVPixelBuffer, w: Int, h: Int)] = []
    for path in args.imagePaths {
        let url = URL(fileURLWithPath: path)
        guard let (pb, w, h) = loadImageAsPixelBuffer(url: url, overrideSize: overrideSize) else {
            return fail("failed to load image \(path)")
        }
        loadedFrames.append((url, pb, w, h))
    }

    // Dedicated 16:9 (1280x720 -> 24x43) and 4:3 (640x480 -> 28x37) fixtures for the
    // alternating-grid stress loop so it stays independent of the caller's `--scale` / input size.
    guard let alt169 = loadImageAsPixelBuffer(url: loadedFrames[0].url, overrideSize: (1280, 720)),
          let alt43 = loadImageAsPixelBuffer(url: loadedFrames[0].url, overrideSize: (640, 480))
    else {
        return fail("failed to load 1280x720 / 640x480 alternating-grid fixtures")
    }

    let controller = MirrorController(explicitWeightsArg: weightsDir)
    guard let renderer = controller.renderer else {
        return fail("failed to initialize Metal MirrorRenderer")
    }
    if let openErr = controller.openWeightsForSelfTest(dir: weightsDir) {
        return fail("openWeightsForSelfTest failed: \(openErr)")
    }
    let afterOpenMemMiB = Double(barz_mirror_memory_bytes()) / (1024.0 * 1024.0)

    var nextFid: UInt64 = 1

    func enqueueAndWait(_ item: (url: URL, pb: CVPixelBuffer, w: Int, h: Int)) -> OverlaySnapshot? {
        let fid = nextFid
        nextFid &+= 1
        controller.enqueueFrame(CapturedFrame(
            frameId: fid,
            captureNs: monotonicNowNs(),
            pixelBuffer: item.pb,
            srcWidth: item.w,
            srcHeight: item.h,
            mirrored: false
        ))
        controller.flushWorkerSync()
        return controller.latestOverlaySlot.get()
    }

    func selectSync(expectedFrameId: UInt64, u: Float, v: Float) -> (Int32, OverlaySnapshot?) {
        let sem = DispatchSemaphore(value: 0)
        var resCode: Int32 = Int32(BARZ_MIRROR_SELECT_ERROR)
        var resSnap: OverlaySnapshot?
        controller.submitSelect(expectedFrameId: expectedFrameId, u: u, v: v) { code, snap in
            resCode = code
            resSnap = snap
            sem.signal()
        }
        sem.wait()
        return (resCode, resSnap)
    }

    // --- Phase 1: 4-frame feature ring verification ---
    var ovs: [OverlaySnapshot] = []
    for i in 0..<5 {
        guard let ov = enqueueAndWait(loadedFrames[i % loadedFrames.count]) else {
            return fail("initial warm-up step \(i) failed")
        }
        ovs.append(ov)
    }
    guard ovs.allSatisfy({ $0.basisReady }) else {
        return fail("colour basis did not lock on textured test images")
    }

    // Latest is ovs[4] (frame 5); ring holds frames 2, 3, 4, 5.
    let (staleCode, _) = selectSync(expectedFrameId: ovs[0].frameId, u: 0.5, v: 0.5)
    guard staleCode == BARZ_MIRROR_SELECT_STALE_FRAME else {
        return fail("click 4 frames behind returned \(staleCode), want STALE_FRAME")
    }
    let (b2Code, b2Snap) = selectSync(expectedFrameId: ovs[2].frameId, u: 0.4, v: 0.4)
    guard b2Code == BARZ_MIRROR_SELECT_APPLIED, let b2 = b2Snap, b2.frameId == ovs[4].frameId, b2.hasQuery else {
        return fail("click 2 frames behind failed (code=\(b2Code), fid=\(b2Snap?.frameId ?? 0) want \(ovs[4].frameId))")
    }
    let (b1Code, b1Snap) = selectSync(expectedFrameId: ovs[3].frameId, u: args.clickU, v: args.clickV)
    guard b1Code == BARZ_MIRROR_SELECT_APPLIED, let b1 = b1Snap, b1.frameId == ovs[4].frameId, b1.hasQuery else {
        return fail("click 1 frame behind failed (code=\(b1Code), fid=\(b1Snap?.frameId ?? 0) want \(ovs[4].frameId))")
    }
    let (liveCode, liveSnap) = selectSync(expectedFrameId: ovs[4].frameId, u: args.clickU, v: args.clickV)
    guard liveCode == BARZ_MIRROR_SELECT_APPLIED,
          let snapOv = liveSnap,
          snapOv.hasQuery,
          snapOv.similarity.count == snapOv.heightPatches * snapOv.widthPatches
    else {
        return fail("live click on newest frame failed (code=\(liveCode))")
    }

    // Render and save composite snapshot (0.70 dimming + fading ring at alpha = 1.0).
    if let snapPath = args.snapshotPath {
        let snapFrame = loadedFrames[0]
        let (submitted, cgOpt) = renderer.renderOffscreen(
            cameraBuffer: snapFrame.pb,
            overlay: snapOv,
            viewMode: .overlay,
            blend: 0.55,
            outputWidth: max(640, snapFrame.w),
            outputHeight: max(480, snapFrame.h),
            readbackImage: true,
            ringAlpha: 1.0
        )
        renderer.waitForInFlightDraws()
        let st = renderer.renderStatus()
        guard submitted, st.errors == 0, let cg = cgOpt else {
            return fail("offscreen Metal snapshot render failed (submitted=\(submitted), err=\(st.lastError ?? "nil"))")
        }
        let outUrl = URL(fileURLWithPath: snapPath)
        guard writePNG(cg, to: outUrl) else {
            return fail("failed to write snapshot PNG to \(snapPath)")
        }
        print("snapshot: \(snapPath) (\(cg.width)x\(cg.height), grid \(snapOv.heightPatches)x\(snapOv.widthPatches), clicked=(\(snapOv.selectedPy),\(snapOv.selectedPx)), peak=(\(snapOv.peakPy),\(snapOv.peakPx)))")
    }

    // --- Phase 2: Real MirrorController coalesced-scheduling overload burst + alternating grids ---
    controller.resetStatsForSelfTest()
    let preBurstFrameId = ovs[4].frameId
    let workerStalled = DispatchSemaphore(value: 0)
    let releaseStall = DispatchSemaphore(value: 0)
    controller.enqueueWorkerTask {
        workerStalled.signal()
        releaseStall.wait()
    }
    workerStalled.wait()

    let burstCount = 40
    var maxPendingDuringBurst = 0
    var lastBurstFid: UInt64 = 0
    for k in 0..<burstCount {
        let fid = nextFid
        nextFid &+= 1
        lastBurstFid = fid
        let useAlt = (k % 2 == 1)
        let pb = useAlt ? alt43.0 : loadedFrames[k % loadedFrames.count].pb
        let w = useAlt ? alt43.1 : loadedFrames[k % loadedFrames.count].w
        let h = useAlt ? alt43.2 : loadedFrames[k % loadedFrames.count].h
        controller.enqueueFrame(CapturedFrame(
            frameId: fid,
            captureNs: monotonicNowNs(),
            pixelBuffer: pb,
            srcWidth: w,
            srcHeight: h,
            mirrored: false
        ))
        let q = controller.pendingWorkerTasks
        if q > maxPendingDuringBurst { maxPendingDuringBurst = q }
    }
    // Queue must hold at most 1 coalesced drain task during a 40-frame burst.
    guard maxPendingDuringBurst <= 1 else {
        releaseStall.signal()
        return fail("controller worker queue grew unbounded during overload burst: maxPending=\(maxPendingDuringBurst) (want <= 1)")
    }

    // Enqueue a click on the pre-burst ring frame while the burst is pending; must remain bounded
    // and execute promptly once the worker resumes.
    let clickDone = DispatchSemaphore(value: 0)
    var burstClickCode: Int32 = Int32(BARZ_MIRROR_SELECT_ERROR)
    var burstClickEndNs: UInt64 = 0
    controller.submitSelect(expectedFrameId: preBurstFrameId, u: 0.5, v: 0.5) { code, _ in
        burstClickCode = code
        burstClickEndNs = monotonicNowNs()
        clickDone.signal()
    }
    let pendingWithClick = controller.pendingWorkerTasks
    guard pendingWithClick <= 2 else {
        releaseStall.signal()
        return fail("controller worker queue with click exceeded bound: \(pendingWithClick) (want <= 2)")
    }

    let resumeNs = monotonicNowNs()
    releaseStall.signal()
    clickDone.wait()
    controller.flushWorkerSync()

    let clickLatencyMs = Double(burstClickEndNs - resumeNs) / 1_000_000.0
    let burstTel = controller.workerTelemetry()
    let burstDropped = controller.mailbox.droppedCount
    let burstLatest = controller.latestOverlaySlot.get()
    guard burstDropped == UInt64(burstCount - 1),
          burstTel.processed == 1,
          burstLatest?.frameId == lastBurstFid,
          burstClickCode == BARZ_MIRROR_SELECT_APPLIED,
          clickLatencyMs < 500.0
    else {
        return fail(
            "overload burst invariant failed: dropped=\(burstDropped) (want \(burstCount - 1)), processed=\(burstTel.processed) (want 1), latestFid=\(burstLatest?.frameId ?? 0) (want \(lastBurstFid)), clickCode=\(burstClickCode), clickMs=\(clickLatencyMs)"
        )
    }

    // Alternating-grid async render stress (24x43 <-> 28x37) verifying immutable per-revision
    // textures, CVMetalTexture completion retention, and that BOTH grid sizes actually complete
    // GPU renders with zero command-buffer errors.
    var altSubmitted: UInt64 = 0
    for k in 0..<40 {
        let useAlt = (k % 2 == 1)
        let pb = useAlt ? alt43.0 : alt169.0
        let w = useAlt ? alt43.1 : alt169.1
        let h = useAlt ? alt43.2 : alt169.2
        let fid = nextFid
        nextFid &+= 1
        controller.enqueueFrame(CapturedFrame(
            frameId: fid,
            captureNs: monotonicNowNs(),
            pixelBuffer: pb,
            srcWidth: w,
            srcHeight: h,
            mirrored: false
        ))
        // Sync every 4th frame on each polarity so both 24x43 and 28x37 overlays are guaranteed
        // to publish and be drawn alongside async bursts.
        if k % 4 == 0 || k % 4 == 1 {
            controller.flushWorkerSync()
        }
        if let ov = controller.latestOverlaySlot.get() {
            let (ok, _) = renderer.renderOffscreen(
                cameraBuffer: pb,
                overlay: ov,
                viewMode: .overlay,
                blend: 0.55,
                outputWidth: 640,
                outputHeight: 360,
                readbackImage: false
            )
            if !ok {
                return fail("alternating-grid renderOffscreen failed at step \(k)")
            }
            altSubmitted &+= 1
        }
        usleep(5_000)
    }
    controller.flushWorkerSync()
    renderer.waitForInFlightDraws()
    let altStatus = renderer.renderStatus()
    let grid169 = altStatus.completedByGrid["24x43"] ?? 0
    let grid43 = altStatus.completedByGrid["28x37"] ?? 0
    guard altStatus.errors == 0 && altStatus.completed == altStatus.submitted && altSubmitted > 0 else {
        return fail("alternating-grid async draws failed: submitted=\(altStatus.submitted) completed=\(altStatus.completed) errors=\(altStatus.errors) last=\(altStatus.lastError ?? "nil")")
    }
    guard grid169 > 0 && grid43 > 0 else {
        return fail("alternating-grid check did not complete renders for both grids: byGrid=\(altStatus.completedByGrid)")
    }
    print(String(
        format: "overload_burst: 40 frames -> dropped %llu, processed %llu (maxQueue=%d, withClick=%d), click_after_resume %.2f ms (APPLIED), alt_grid_renders %llu/%llu completed (24x43=%llu, 28x37=%llu, 0 errors)",
        burstDropped,
        burstTel.processed,
        maxPendingDuringBurst,
        pendingWithClick,
        clickLatencyMs,
        altStatus.completed,
        altStatus.submitted,
        grid169,
        grid43
    ))

    // Optional vImage vs CPU resize check (`--check-resizes`).
    if args.checkResizes {
        let shrinker = FrameShrinker()
        let firstUrl = loadedFrames[0].url
        for (cw, ch) in [(1280, 720), (1920, 1080)] {
            if let (pb, w, h) = loadImageAsPixelBuffer(url: firstUrl, overrideSize: (cw, ch)) {
                var tw = 0
                var th = 0
                barz_mirror_target_size(w, h, &tw, &th)
                if let fullRgb = shrinker.shrinkBGRAtoRGB(pb, targetWidth: w, targetHeight: h) {
                    _ = shrinker.shrinkBGRAtoRGB(pb, targetWidth: tw, targetHeight: th)
                    var vTimes: [Double] = []
                    var shrunkRgb: [UInt8]?
                    for _ in 0..<5 {
                        let t0 = monotonicNowNs()
                        shrunkRgb = shrinker.shrinkBGRAtoRGB(pb, targetWidth: tw, targetHeight: th)
                        vTimes.append(Double(monotonicNowNs() - t0) / 1_000_000.0)
                    }
                    vTimes.sort()
                    if let shrunkRgb = shrunkRgb {
                        guard let cmp = controller.compareResizedForSelfTest(
                            fullRgb: fullRgb, srcWidth: w, srcHeight: h,
                            shrunkRgb: shrunkRgb, targetWidth: tw, targetHeight: th
                        ) else {
                            return fail("compareResizedForSelfTest failed for \(w)x\(h)")
                        }
                        print(String(
                            format: "vimage_vs_cpu_resize: %dx%d -> %dx%d (%dx%d patches), vImage %.2f ms vs CPU preprocess %.2f ms, mean_cos %.6f, min_cos %.6f",
                            w, h, tw, th, th / 16, tw / 16, vTimes[vTimes.count / 2], cmp.cpuPreMs, cmp.meanCos, cmp.minCos
                        ))
                    }
                }
            }
        }
    }

    // Verify EMA toggle on/off and reset basis on real controller.
    controller.smoothingEnabled = true
    _ = enqueueAndWait(loadedFrames[0])
    controller.smoothingEnabled = false
    controller.resetColours()
    if !args.enableClick {
        controller.clearSelection()
    }
    controller.flushWorkerSync()

    // --- Phase 3: Sustained paced file-fed loop through real MirrorController ---
    controller.resetStatsForSelfTest()
    let startWall = monotonicNowNs()
    let loopStartMemMiB = Double(barz_mirror_memory_bytes()) / (1024.0 * 1024.0)
    let durationNs = UInt64(max(0.5, args.durationSec) * 1_000_000_000.0)
    let midNs = startWall + durationNs / 2
    var midMemMiB: Double?
    let periodNs = UInt64(max(1_000_000.0, 1_000_000_000.0 / max(1.0, args.targetHz)))
    var idx = 0
    var tick: UInt64 = 0
    var clickSentInLoop = false

    while true {
        let now = monotonicNowNs()
        if now - startWall >= durationNs { break }
        if midMemMiB == nil && now >= midNs {
            midMemMiB = Double(barz_mirror_memory_bytes()) / (1024.0 * 1024.0)
        }
        let item = loadedFrames[idx % loadedFrames.count]
        idx += 1
        let fid = nextFid
        nextFid &+= 1
        controller.enqueueFrame(CapturedFrame(
            frameId: fid,
            captureNs: now,
            pixelBuffer: item.pb,
            srcWidth: item.w,
            srcHeight: item.h,
            mirrored: false
        ))

        if let ov = controller.latestOverlaySlot.get() {
            if args.enableClick && !clickSentInLoop && ov.basisReady {
                clickSentInLoop = true
                controller.submitSelect(expectedFrameId: ov.frameId, u: args.clickU, v: args.clickV)
            }
            let (ok, _) = renderer.renderOffscreen(
                cameraBuffer: item.pb,
                overlay: ov,
                viewMode: .overlay,
                blend: 0.55,
                outputWidth: 640,
                outputHeight: 360,
                readbackImage: false
            )
            if !ok {
                return fail("renderOffscreen failed during sustained loop at tick \(tick)")
            }
        }
        tick &+= 1
        let nextDeadline = startWall &+ tick &* periodNs
        let after = monotonicNowNs()
        if nextDeadline > after {
            usleep(UInt32((nextDeadline - after) / 1_000))
        }
    }

    controller.flushWorkerSync()
    renderer.waitForInFlightDraws()
    let endMemMiB = Double(barz_mirror_memory_bytes()) / (1024.0 * 1024.0)
    let elapsedSec = Double(monotonicNowNs() - startWall) / 1_000_000_000.0

    let tel = controller.workerTelemetry()
    let loopPushed = controller.mailbox.pushedCount
    let loopDropped = controller.mailbox.droppedCount
    let modelP = controller.modelMsStats.percentiles()
    let shrinkP = controller.vimageShrinkMsStats.percentiles()
    let fullP = controller.fullFrameWorkerMsStats.percentiles()
    let dispP = renderer.displayFrameMsStats.percentiles()
    let ageP = renderer.overlayAgeMsStats.percentiles()
    let dispHz = dispP.median > 0.01 ? (1000.0 / dispP.median) : 0.0
    let renderSt = renderer.renderStatus()

    guard tel.processed > 0, renderSt.completed > 0, renderSt.errors == 0, renderSt.completed == renderSt.submitted else {
        return fail("sustained run check failed: processed=\(tel.processed), submitted=\(renderSt.submitted), completed=\(renderSt.completed), errors=\(renderSt.errors), lastErr=\(renderSt.lastError ?? "nil")")
    }

    // Verify prompt stop during an active overload burst.
    let stopStall = DispatchSemaphore(value: 0)
    let stopRelease = DispatchSemaphore(value: 0)
    controller.enqueueWorkerTask {
        stopStall.signal()
        stopRelease.wait()
    }
    stopStall.wait()
    for k in 0..<25 {
        let fid = nextFid
        nextFid &+= 1
        let item = loadedFrames[k % loadedFrames.count]
        controller.enqueueFrame(CapturedFrame(
            frameId: fid,
            captureNs: monotonicNowNs(),
            pixelBuffer: item.pb,
            srcWidth: item.w,
            srcHeight: item.h,
            mirrored: false
        ))
    }
    let tStop0 = monotonicNowNs()
    stopRelease.signal()
    controller.stopSync()
    let stopMs = Double(monotonicNowNs() - tStop0) / 1_000_000.0
    guard stopMs < 500.0 else {
        return fail("stopSync during overload burst was slow: \(stopMs) ms")
    }

    print(String(format: "mode: file-fed self-test via MirrorController (not camera capture latency), duration %.1f s, images %d", elapsedSec, loadedFrames.count))
    print(String(format: "display: %.1f Hz (%llu/%llu completed Metal Catmull-Rom renders, 0 errors)", dispHz, renderSt.completed, renderSt.submitted))
    print(String(format: "model_paced: p50 %.2f ms/img, p95 %.2f ms/img (%llu processed, grid %dx%d)", modelP.median, modelP.p95, tel.processed, tel.grid.0, tel.grid.1))
    print(String(format: "vimage_shrink: p50 %.2f ms/img, p95 %.2f ms/img", shrinkP.median, shrinkP.p95))
    print(String(format: "full_frame_worker: p50 %.2f ms/img, p95 %.2f ms/img (vImage + model + readback)", fullP.median, fullP.p95))
    print(String(format: "mailbox: pushed %llu, dropped %llu", loopPushed, loopDropped))
    print(String(format: "overlay_age_file_fed: p50 %.2f ms, p95 %.2f ms (file push to draw start)", ageP.median, ageP.p95))
    print(String(format: "memory_mib: after_open %.1f, loop_start %.1f, mid %.1f, end %.1f", afterOpenMemMiB, loopStartMemMiB, midMemMiB ?? endMemMiB, endMemMiB))
    print(String(format: "stop_under_overload_ms: %.2f", stopMs))
    print("selftest: ok")
    return 0
}
