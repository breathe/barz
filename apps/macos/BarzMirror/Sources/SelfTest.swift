import CoreGraphics
import CoreVideo
import Foundation

private func fail(_ message: String) -> Int32 {
    fputs("selftest FAIL: \(message)\n", stderr)
    return 1
}

/// Clones a `kCVPixelFormatType_32BGRA` `CVPixelBuffer` with optional deterministic per-pixel
/// sensor noise (`noiseAmp`, +/- amplitude), uniform brightness shift (`brightnessDelta`), or
/// circular horizontal shift (`shiftX` pixels) for camera-free Trails self-tests.
private func transformPixelBuffer(
    _ src: CVPixelBuffer,
    noiseSeed: UInt64 = 0,
    noiseAmp: Int = 0,
    brightnessDelta: Int = 0,
    shiftX: Int = 0
) -> CVPixelBuffer? {
    let width = CVPixelBufferGetWidth(src)
    let height = CVPixelBufferGetHeight(src)
    var dstOpt: CVPixelBuffer?
    let attrs: [CFString: Any] = [
        kCVPixelBufferCGImageCompatibilityKey: true,
        kCVPixelBufferCGBitmapContextCompatibilityKey: true,
        kCVPixelBufferMetalCompatibilityKey: true,
        kCVPixelBufferIOSurfacePropertiesKey: [:] as [String: Any],
    ]
    guard CVPixelBufferCreate(
        kCFAllocatorDefault, width, height, kCVPixelFormatType_32BGRA, attrs as CFDictionary, &dstOpt
    ) == kCVReturnSuccess, let dst = dstOpt else {
        return nil
    }
    CVPixelBufferLockBaseAddress(src, .readOnly)
    CVPixelBufferLockBaseAddress(dst, [])
    defer {
        CVPixelBufferUnlockBaseAddress(dst, [])
        CVPixelBufferUnlockBaseAddress(src, .readOnly)
    }
    guard let sBase = CVPixelBufferGetBaseAddress(src),
          let dBase = CVPixelBufferGetBaseAddress(dst)
    else { return nil }
    let sStride = CVPixelBufferGetBytesPerRow(src)
    let dStride = CVPixelBufferGetBytesPerRow(dst)
    var rng = noiseSeed == 0 ? 0x9E37_79B9_7F4A_7C15 : noiseSeed
    let sx = ((shiftX % width) + width) % width
    for y in 0..<height {
        let sRow = sBase.advanced(by: y * sStride).assumingMemoryBound(to: UInt8.self)
        let dRow = dBase.advanced(by: y * dStride).assumingMemoryBound(to: UInt8.self)
        for x in 0..<width {
            let srcX = (x - sx + width) % width
            let si = srcX * 4
            let di = x * 4
            for c in 0..<3 {
                var val = Int(sRow[si + c]) + brightnessDelta
                if noiseAmp > 0 {
                    rng ^= rng >> 12
                    rng ^= rng << 25
                    rng ^= rng >> 27
                    let r = Int((rng &* 0x2545_F491_4F6C_DD1D) >> 48) % (2 * noiseAmp + 1) - noiseAmp
                    val += r
                }
                dRow[di + c] = UInt8(max(0, min(255, val)))
            }
            dRow[di + 3] = 255
        }
    }
    return dst
}

/// Creates a solid black `kCVPixelFormatType_32BGRA` `CVPixelBuffer` for measuring rendered
/// trail glow over a fixed dark background (`blend = 0.0`).
private func makeSolidBlackPixelBuffer(width: Int, height: Int) -> CVPixelBuffer? {
    var dstOpt: CVPixelBuffer?
    let attrs: [CFString: Any] = [
        kCVPixelBufferCGImageCompatibilityKey: true,
        kCVPixelBufferCGBitmapContextCompatibilityKey: true,
        kCVPixelBufferMetalCompatibilityKey: true,
        kCVPixelBufferIOSurfacePropertiesKey: [:] as [String: Any],
    ]
    guard CVPixelBufferCreate(
        kCFAllocatorDefault, width, height, kCVPixelFormatType_32BGRA, attrs as CFDictionary, &dstOpt
    ) == kCVReturnSuccess, let dst = dstOpt else {
        return nil
    }
    CVPixelBufferLockBaseAddress(dst, [])
    defer { CVPixelBufferUnlockBaseAddress(dst, []) }
    guard let base = CVPixelBufferGetBaseAddress(dst) else { return nil }
    let stride = CVPixelBufferGetBytesPerRow(dst)
    for y in 0..<height {
        let row = base.advanced(by: y * stride).assumingMemoryBound(to: UInt8.self)
        for x in 0..<width {
            row[x * 4] = 0
            row[x * 4 + 1] = 0
            row[x * 4 + 2] = 0
            row[x * 4 + 3] = 255
        }
    }
    return dst
}

/// Composites a feathered elliptical cut-out from `obj` (centered at `(objCx, objCy)` with radii
/// `(rx, ry)`) onto a still background `bg` at destination center `(dstCx, dstCy)`.
private func makeMovingCutoutBuffer(
    bg: CVPixelBuffer,
    obj: CVPixelBuffer,
    objCx: Int,
    objCy: Int,
    rx: Int,
    ry: Int,
    dstCx: Int,
    dstCy: Int
) -> CVPixelBuffer? {
    let width = CVPixelBufferGetWidth(bg)
    let height = CVPixelBufferGetHeight(bg)
    let ow = CVPixelBufferGetWidth(obj)
    let oh = CVPixelBufferGetHeight(obj)
    var dstOpt: CVPixelBuffer?
    let attrs: [CFString: Any] = [
        kCVPixelBufferCGImageCompatibilityKey: true,
        kCVPixelBufferCGBitmapContextCompatibilityKey: true,
        kCVPixelBufferMetalCompatibilityKey: true,
        kCVPixelBufferIOSurfacePropertiesKey: [:] as [String: Any],
    ]
    guard CVPixelBufferCreate(
        kCFAllocatorDefault, width, height, kCVPixelFormatType_32BGRA, attrs as CFDictionary, &dstOpt
    ) == kCVReturnSuccess, let dst = dstOpt else {
        return nil
    }
    CVPixelBufferLockBaseAddress(bg, .readOnly)
    CVPixelBufferLockBaseAddress(obj, .readOnly)
    CVPixelBufferLockBaseAddress(dst, [])
    defer {
        CVPixelBufferUnlockBaseAddress(dst, [])
        CVPixelBufferUnlockBaseAddress(obj, .readOnly)
        CVPixelBufferUnlockBaseAddress(bg, .readOnly)
    }
    guard let bgBase = CVPixelBufferGetBaseAddress(bg),
          let objBase = CVPixelBufferGetBaseAddress(obj),
          let dstBase = CVPixelBufferGetBaseAddress(dst)
    else { return nil }
    let bgStride = CVPixelBufferGetBytesPerRow(bg)
    let objStride = CVPixelBufferGetBytesPerRow(obj)
    let dstStride = CVPixelBufferGetBytesPerRow(dst)

    let invRx = 1.0 / Double(max(1, rx))
    let invRy = 1.0 / Double(max(1, ry))
    for y in 0..<height {
        let bgRow = bgBase.advanced(by: y * bgStride).assumingMemoryBound(to: UInt8.self)
        let dstRow = dstBase.advanced(by: y * dstStride).assumingMemoryBound(to: UInt8.self)
        let dy = Double(y - dstCy) * invRy
        let srcY = objCy + (y - dstCy)
        let validY = (srcY >= 0 && srcY < oh && abs(dy) <= 1.0)
        let objRow = validY ? objBase.advanced(by: srcY * objStride).assumingMemoryBound(to: UInt8.self) : nil
        for x in 0..<width {
            let bi = x * 4
            var b = Double(bgRow[bi])
            var g = Double(bgRow[bi + 1])
            var r = Double(bgRow[bi + 2])
            if let oRow = objRow {
                let dx = Double(x - dstCx) * invRx
                let r2 = dx * dx + dy * dy
                let srcX = objCx + (x - dstCx)
                if r2 < 1.0 && srcX >= 0 && srcX < ow {
                    let dist = sqrt(r2)
                    // Crisp core with a 12% feathered edge.
                    let alpha = dist <= 0.88 ? 1.0 : max(0.0, (1.0 - dist) / 0.12)
                    let oi = srcX * 4
                    b = b * (1.0 - alpha) + Double(oRow[oi]) * alpha
                    g = g * (1.0 - alpha) + Double(oRow[oi + 1]) * alpha
                    r = r * (1.0 - alpha) + Double(oRow[oi + 2]) * alpha
                }
            }
            dstRow[bi] = UInt8(max(0, min(255, Int(b.rounded()))))
            dstRow[bi + 1] = UInt8(max(0, min(255, Int(g.rounded()))))
            dstRow[bi + 2] = UInt8(max(0, min(255, Int(r.rounded()))))
            dstRow[bi + 3] = 255
        }
    }
    return dst
}

/// Computes `(meanRGB, maxRGB)` in `[0, 1]` from a rendered `CGImage` (optionally over a normalized
/// ROI `u0..u1`, `v0..v1`). Used to verify actual rendered pixel glow and fade over a dark frame.
private func measureRenderedRGB(
    _ image: CGImage,
    uRange: ClosedRange<Double> = 0.0...1.0,
    vRange: ClosedRange<Double> = 0.0...1.0
) -> (mean: Double, max: Double) {
    let w = image.width
    let h = image.height
    var bytes = [UInt8](repeating: 0, count: w * h * 4)
    let cs = CGColorSpaceCreateDeviceRGB()
    let info = CGBitmapInfo.byteOrder32Big.rawValue | CGImageAlphaInfo.premultipliedLast.rawValue
    guard let ctx = CGContext(
        data: &bytes, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4,
        space: cs, bitmapInfo: info
    ) else {
        return (0, 0)
    }
    ctx.draw(image, in: CGRect(x: 0, y: 0, width: w, height: h))
    let x0 = max(0, min(w - 1, Int((uRange.lowerBound * Double(w)).rounded(.down))))
    let x1 = max(x0 + 1, min(w, Int((uRange.upperBound * Double(w)).rounded(.up))))
    let y0 = max(0, min(h - 1, Int((vRange.lowerBound * Double(h)).rounded(.down))))
    let y1 = max(y0 + 1, min(h, Int((vRange.upperBound * Double(h)).rounded(.up))))
    var sum: Double = 0
    var mx: Double = 0
    var count: Int = 0
    for y in y0..<y1 {
        for x in x0..<x1 {
            let i = (y * w + x) * 4
            let r = Double(bytes[i]) / 255.0
            let g = Double(bytes[i + 1]) / 255.0
            let b = Double(bytes[i + 2]) / 255.0
            let lum = (r + g + b) / 3.0
            sum += lum
            let chMax = max(r, max(g, b))
            if chMax > mx { mx = chMax }
            count += 1
        }
    }
    return (count > 0 ? sum / Double(count) : 0, mx)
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
    controller.clearSelection()
    controller.flushWorkerSync()

    // --- Phase 2b: Mirror v2 Trails verification (sensor noise, exposure, rendered-pixel fade
    // over fixed dark background, frozen >500 ms display gap, old-overlay draw during reset,
    // 12-frame moving cut-out object selected/unselected, and 60 Hz GPU command-buffer timing) ---
    let baseFrame = loadedFrames[0]
    guard let noisyA = transformPixelBuffer(baseFrame.pb, noiseSeed: 101, noiseAmp: 6),
          let noisyB = transformPixelBuffer(baseFrame.pb, noiseSeed: 202, noiseAmp: 6),
          let brightPb = transformPixelBuffer(baseFrame.pb, brightnessDelta: 10),
          let shift1Pb = transformPixelBuffer(baseFrame.pb, shiftX: 64),
          let shift2Pb = transformPixelBuffer(baseFrame.pb, shiftX: 128),
          let blackPb = makeSolidBlackPixelBuffer(width: baseFrame.w, height: baseFrame.h)
    else {
        return fail("failed to synthesize test buffers for Trails self-test")
    }

    func enqueueWithTime(_ pb: CVPixelBuffer, w: Int, h: Int, captureNs: UInt64) -> OverlaySnapshot? {
        let fid = nextFid
        nextFid &+= 1
        controller.enqueueFrame(CapturedFrame(
            frameId: fid,
            captureNs: captureNs,
            pixelBuffer: pb,
            srcWidth: w,
            srcHeight: h,
            mirrored: false
        ))
        controller.flushWorkerSync()
        return controller.latestOverlaySlot.get()
    }

    controller.setTrailsForSelfTest(true)
    renderer.resetTrailsForSelfTest()
    let baseT: UInt64 = 10_000_000_000
    // 1. Sensor noise on a still image (±6/255) across 4 frames (covering the ~100 ms ring
    //    lookback): must produce zero visible trail (no shimmer).
    guard let ovNoise0 = enqueueWithTime(noisyA, w: baseFrame.w, h: baseFrame.h, captureNs: baseT),
          let ovNoise1 = enqueueWithTime(noisyB, w: baseFrame.w, h: baseFrame.h, captureNs: baseT + 33_333_333),
          let ovNoise2 = enqueueWithTime(noisyA, w: baseFrame.w, h: baseFrame.h, captureNs: baseT + 66_666_666),
          let ovNoise3 = enqueueWithTime(noisyB, w: baseFrame.w, h: baseFrame.h, captureNs: baseT + 100_000_000)
    else {
        return fail("Trails sensor-noise frames failed")
    }
    let noiseMaxByte = max(ovNoise1.featureChange.max() ?? 0, ovNoise3.featureChange.max() ?? 0)
    _ = renderer.renderOffscreen(
        cameraBuffer: noisyA, overlay: ovNoise0, viewMode: .overlay, blend: 0.55,
        outputWidth: 640, outputHeight: 360, readbackImage: false, ringAlpha: 0.0, nowNsOverride: baseT
    )
    _ = renderer.renderOffscreen(
        cameraBuffer: noisyB, overlay: ovNoise1, viewMode: .overlay, blend: 0.55,
        outputWidth: 640, outputHeight: 360, readbackImage: false, ringAlpha: 0.0, nowNsOverride: baseT + 33_333_333
    )
    _ = renderer.renderOffscreen(
        cameraBuffer: noisyA, overlay: ovNoise2, viewMode: .overlay, blend: 0.55,
        outputWidth: 640, outputHeight: 360, readbackImage: false, ringAlpha: 0.0, nowNsOverride: baseT + 66_666_666
    )
    _ = renderer.renderOffscreen(
        cameraBuffer: noisyB, overlay: ovNoise3, viewMode: .overlay, blend: 0.55,
        outputWidth: 640, outputHeight: 360, readbackImage: false, ringAlpha: 0.0, nowNsOverride: baseT + 100_000_000
    )
    let noiseTrail = renderer.readTrailAlphaStatsForSelfTest()
    guard ovNoise3.hasFeatureChange, noiseMaxByte == 0, noiseTrail.max < 0.001 else {
        return fail("sensor noise (±6/255) produced visible trail: maxByte=\(noiseMaxByte), trailMax=\(noiseTrail.max)")
    }

    // 2. Mild exposure shift (+10) vs real spatial shift (+64 px).
    guard let ovBase = enqueueWithTime(baseFrame.pb, w: baseFrame.w, h: baseFrame.h, captureNs: baseT + 133_333_333),
          let ovExp = enqueueWithTime(brightPb, w: baseFrame.w, h: baseFrame.h, captureNs: baseT + 166_666_666),
          let ovShift1 = enqueueWithTime(shift1Pb, w: baseFrame.w, h: baseFrame.h, captureNs: baseT + 200_000_000),
          let ovShift2 = enqueueWithTime(shift2Pb, w: baseFrame.w, h: baseFrame.h, captureNs: baseT + 233_333_333)
    else {
        return fail("Trails exposure/shift frames failed")
    }
    _ = ovBase
    let expChangeMean = Double(ovExp.featureChange.reduce(0) { $0 + Int($1) }) / Double(max(1, ovExp.featureChange.count))
    let shiftChangeMean = Double(ovShift1.featureChange.reduce(0) { $0 + Int($1) }) / Double(max(1, ovShift1.featureChange.count))
    guard ovShift1.hasFeatureChange, shiftChangeMean > 10.0, shiftChangeMean > expChangeMean * 2.0 else {
        return fail("spatial shift did not exceed exposure shift cleanly: shiftMean=\(shiftChangeMean) expMean=\(expChangeMean)")
    }

    // 3. Rendered-pixel visual fade over a fixed black background (blend = 0.0):
    //    Match `baseFrame`'s aspect ratio so there are no grey letterbox/pillarbox bars for any
    //    input image aspect ratio (16:9, 4:3, 3:2, etc.).
    //    - Confirm trails-off over black is strictly 0.
    //    - Confirm trails-on right after injection adds strong visible light.
    //    - Confirm rendered pixel brightness drops to ~0.50x after one half-life (0.35 s) on a
    //      frozen overlay (verifying single-strength premultiplied compositing, not 0.25x squared).
    //    - Confirm equal wall-time (0.50 s) rendered-pixel parity at 30 Hz vs 60 Hz (~0.371).
    let darkW = 320
    let darkH = max(120, Int((Double(darkW) * Double(baseFrame.h) / Double(max(1, baseFrame.w))).rounded()))
    controller.setTrailsForSelfTest(false)
    let (_, darkOffCg) = renderer.renderOffscreen(
        cameraBuffer: blackPb, overlay: ovShift1, viewMode: .overlay, blend: 0.0,
        outputWidth: darkW, outputHeight: darkH, readbackImage: true, ringAlpha: 0.0,
        nowNsOverride: 25_000_000_000
    )
    let darkOff = darkOffCg.map { measureRenderedRGB($0) } ?? (mean: 1.0, max: 1.0)
    guard darkOff.max < 1e-3 else {
        return fail("trails-off over black background was not black: max=\(darkOff.max)")
    }

    controller.setTrailsForSelfTest(true)
    func measureRenderedFrozenFade(durationNs: UInt64, steps: Int, startNs: UInt64) -> (initMean: Double, initMax: Double, endMean: Double) {
        renderer.resetTrailsForSelfTest()
        let (_, cg0) = renderer.renderOffscreen(
            cameraBuffer: blackPb, overlay: ovShift1, viewMode: .overlay, blend: 0.0,
            outputWidth: darkW, outputHeight: darkH, readbackImage: true, ringAlpha: 0.0,
            nowNsOverride: startNs
        )
        let m0 = cg0.map { measureRenderedRGB($0) } ?? (mean: 0.0, max: 0.0)
        let stepNs = durationNs / UInt64(steps)
        var t = startNs
        var lastCg: CGImage? = cg0
        for s in 0..<steps {
            t &+= stepNs
            let (_, cg) = renderer.renderOffscreen(
                cameraBuffer: blackPb, overlay: ovShift1, viewMode: .overlay, blend: 0.0,
                outputWidth: darkW, outputHeight: darkH, readbackImage: (s == steps - 1), ringAlpha: 0.0,
                nowNsOverride: t
            )
            if s == steps - 1 { lastCg = cg }
        }
        let mEnd = lastCg.map { measureRenderedRGB($0) } ?? (mean: 0.0, max: 0.0)
        return (m0.mean, m0.max, mEnd.mean)
    }
    let halfLifeFade = measureRenderedFrozenFade(durationNs: 350_000_000, steps: 21, startNs: 30_000_000_000)
    let halfLifeRatio = halfLifeFade.initMean > 0 ? halfLifeFade.endMean / halfLifeFade.initMean : 0
    guard halfLifeFade.initMax > 0.30, halfLifeFade.initMean > 0.02, abs(halfLifeRatio - 0.50) < 0.05 else {
        return fail("rendered-pixel 0.35 s half-life failed: initMean=\(halfLifeFade.initMean) initMax=\(halfLifeFade.initMax) ratio=\(halfLifeRatio) (want ~0.50)")
    }

    let expectedRatio50 = exp2(-0.50 / MirrorRenderer.trailHalfLifeSec)
    let pix30 = measureRenderedFrozenFade(durationNs: 500_000_000, steps: 15, startNs: 40_000_000_000)
    let pix60 = measureRenderedFrozenFade(durationNs: 500_000_000, steps: 30, startNs: 50_000_000_000)
    let ratio30 = pix30.initMean > 0 ? pix30.endMean / pix30.initMean : 0
    let ratio60 = pix60.initMean > 0 ? pix60.endMean / pix60.initMean : 0
    let relDiff = abs(ratio30 - ratio60) / expectedRatio50
    guard abs(ratio30 - expectedRatio50) < 0.04,
          abs(ratio60 - expectedRatio50) < 0.04,
          relDiff < 0.03
    else {
        return fail("30/60 Hz rendered-pixel frozen decay failed: ratio30=\(ratio30) ratio60=\(ratio60) want=\(expectedRatio50)")
    }

    // 4. Frozen overlay across a >500 ms display pause MUST clear history and STAY DARK (never re-inject).
    let (_, gapCg0) = renderer.renderOffscreen(
        cameraBuffer: blackPb, overlay: ovShift1, viewMode: .overlay, blend: 0.0,
        outputWidth: darkW, outputHeight: darkH, readbackImage: true, ringAlpha: 0.0,
        nowNsOverride: 51_500_000_000 // +1.0 s display gap on the exact same frozen overlay!
    )
    let gapPix0 = gapCg0.map { measureRenderedRGB($0) } ?? (mean: 1.0, max: 1.0)
    let gapAlpha0 = renderer.readTrailAlphaStatsForSelfTest()
    let (_, gapCg1) = renderer.renderOffscreen(
        cameraBuffer: blackPb, overlay: ovShift1, viewMode: .overlay, blend: 0.0,
        outputWidth: darkW, outputHeight: darkH, readbackImage: true, ringAlpha: 0.0,
        nowNsOverride: 51_533_333_333
    )
    let gapPix1 = gapCg1.map { measureRenderedRGB($0) } ?? (mean: 1.0, max: 1.0)
    guard gapAlpha0.max < 1e-4, gapPix0.max < 1e-3, gapPix1.max < 1e-3 else {
        return fail("frozen overlay re-injected after >500 ms display pause: alphaMax=\(gapAlpha0.max) pix0=\(gapPix0.max) pix1=\(gapPix1.max)")
    }

    // 5. Old overlay drawn during a reset (clearSelection) leaves ZERO ghost:
    //    Inject a bright selected trail on `ovRaceOld`, clear selection to get `ovRaceNew`
    //    (bumped `effectGeneration`), deliberately render `ovRaceOld` one more time before
    //    `ovRaceNew` arrives, then render `ovRaceNew` over black -> must be strictly 0.
    renderer.resetTrailsForSelfTest()
    let raceT: UInt64 = 60_000_000_000
    guard let ovRaceBase = enqueueWithTime(baseFrame.pb, w: baseFrame.w, h: baseFrame.h, captureNs: raceT) else {
        return fail("race-reset base frame failed")
    }
    let (raceClickCode, raceSelOpt) = selectSync(expectedFrameId: ovRaceBase.frameId, u: args.clickU, v: args.clickV)
    guard raceClickCode == BARZ_MIRROR_SELECT_APPLIED, let ovRaceOld = raceSelOpt else {
        return fail("race-reset select failed: \(raceClickCode)")
    }
    _ = renderer.renderOffscreen(
        cameraBuffer: blackPb, overlay: ovRaceOld, viewMode: .overlay, blend: 0.0,
        outputWidth: darkW, outputHeight: darkH, readbackImage: false, ringAlpha: 0.0, nowNsOverride: raceT
    )
    let preClearAlpha = renderer.readTrailAlphaStatsForSelfTest().max
    guard preClearAlpha > 0.25 else {
        return fail("race-reset failed to seed initial trail: max=\(preClearAlpha)")
    }
    // Worker clears selection and bumps effectGeneration, while renderer draws stale `ovRaceOld` first.
    controller.clearSelection()
    controller.flushWorkerSync()
    guard let ovRaceNew = controller.latestOverlaySlot.get(),
          ovRaceNew.effectGeneration > ovRaceOld.effectGeneration
    else {
        return fail("clearSelection did not bump effectGeneration")
    }
    _ = renderer.renderOffscreen(
        cameraBuffer: blackPb, overlay: ovRaceOld, viewMode: .overlay, blend: 0.0,
        outputWidth: darkW, outputHeight: darkH, readbackImage: false, ringAlpha: 0.0,
        nowNsOverride: raceT + 16_666_667
    )
    let (_, afterRaceClearCg) = renderer.renderOffscreen(
        cameraBuffer: blackPb, overlay: ovRaceNew, viewMode: .overlay, blend: 0.0,
        outputWidth: darkW, outputHeight: darkH, readbackImage: true, ringAlpha: 0.0,
        nowNsOverride: raceT + 33_333_333
    )
    let afterRaceAlpha = renderer.readTrailAlphaStatsForSelfTest()
    let afterRacePix = afterRaceClearCg.map { measureRenderedRGB($0) } ?? (mean: 1.0, max: 1.0)
    guard afterRaceAlpha.max < 1e-4, afterRacePix.max < 1e-3 else {
        return fail("old overlay drawn during clearSelection left ghost: alphaMax=\(afterRaceAlpha.max) pixMax=\(afterRacePix.max)")
    }

    // 6. Fair moving cut-out test over a still background (12 frames, small 14 px/frame steps at
    //    30 Hz): once with the cut-out selected, once with nothing selected, saving trails-OFF
    //    and trails-ON comparisons side by side.
    let bgItem = loadedFrames.count > 1 ? loadedFrames[1] : loadedFrames[0]
    let cutW = baseFrame.w
    let cutH = baseFrame.h
    // Fit background to `baseFrame` dimensions if needed.
    let stillBgPb: CVPixelBuffer
    if bgItem.w == cutW && bgItem.h == cutH {
        stillBgPb = bgItem.pb
    } else if let resizedBg = loadImageAsPixelBuffer(url: bgItem.url, overrideSize: (cutW, cutH)) {
        stillBgPb = resizedBg.0
    } else {
        stillBgPb = baseFrame.pb
    }
    let objCx = Int(Double(cutW) * Double(args.clickU))
    let objCy = Int(Double(cutH) * Double(args.clickV))
    let rx = max(48, cutW / 9)
    let ry = max(48, cutH / 5)
    let nCutFrames = 12
    let stepPx = max(10, cutW / 72) // ~18 px/frame on 1280px (~0.6 patches/frame)
    let startCx = max(rx + 16, Int(Double(cutW) * 0.28))
    var cutoutPbs: [CVPixelBuffer] = []
    for k in 0..<nCutFrames {
        let cx = min(cutW - rx - 16, startCx + k * stepPx)
        guard let pb = makeMovingCutoutBuffer(
            bg: stillBgPb, obj: baseFrame.pb, objCx: objCx, objCy: objCy,
            rx: rx, ry: ry, dstCx: cx, dstCy: cutH / 2
        ) else {
            return fail("failed to synthesize moving cut-out frame \(k)")
        }
        cutoutPbs.append(pb)
    }
    let outW = max(640, cutW)
    let outH = max(480, cutH)
    let cutDirUrl: URL? = args.cutoutDir.map { URL(fileURLWithPath: $0) }
    if let dirUrl = cutDirUrl {
        try? FileManager.default.createDirectory(at: dirUrl, withIntermediateDirectories: true)
    }

    // 6a. Selected moving cut-out: click the cup on frame 0, step through frames 1..11.
    controller.clearSelection()
    controller.resetColours()
    controller.flushWorkerSync()
    let selCutT: UInt64 = 70_000_000_000
    guard let ovCut0 = enqueueWithTime(cutoutPbs[0], w: cutW, h: cutH, captureNs: selCutT) else {
        return fail("moving cut-out frame 0 failed")
    }
    let startU = Float(startCx) / Float(cutW)
    let (cutClickCode, cutSel0Opt) = selectSync(expectedFrameId: ovCut0.frameId, u: startU, v: 0.50)
    guard cutClickCode == BARZ_MIRROR_SELECT_APPLIED, let cutSel0 = cutSel0Opt else {
        return fail("moving cut-out click failed: \(cutClickCode)")
    }
    var selOvs: [OverlaySnapshot] = [cutSel0]
    for k in 1..<nCutFrames {
        guard let ov = enqueueWithTime(
            cutoutPbs[k], w: cutW, h: cutH, captureNs: selCutT + UInt64(k) * 33_333_333
        ) else {
            return fail("selected cut-out step \(k) failed")
        }
        selOvs.append(ov)
    }
    // Render final frame with Trails OFF.
    controller.setTrailsForSelfTest(false)
    let (_, selOffCg) = renderer.renderOffscreen(
        cameraBuffer: cutoutPbs[nCutFrames - 1], overlay: selOvs[nCutFrames - 1],
        viewMode: .overlay, blend: 0.55, outputWidth: outW, outputHeight: outH,
        readbackImage: true, ringAlpha: 0.0, nowNsOverride: selCutT + UInt64(nCutFrames - 1) * 33_333_333
    )
    // Render full 12-frame sequence with Trails ON.
    controller.setTrailsForSelfTest(true)
    renderer.resetTrailsForSelfTest()
    var selOnCg: CGImage?
    for k in 0..<nCutFrames {
        let (_, cg) = renderer.renderOffscreen(
            cameraBuffer: cutoutPbs[k], overlay: selOvs[k],
            viewMode: .overlay, blend: 0.55, outputWidth: outW, outputHeight: outH,
            readbackImage: (k == nCutFrames - 1), ringAlpha: 0.0,
            nowNsOverride: selCutT + UInt64(k) * 33_333_333
        )
        if k == nCutFrames - 1 { selOnCg = cg }
    }
    let selCutTrail = renderer.readTrailAlphaStatsForSelfTest()
    guard selCutTrail.max > 0.25 else {
        return fail("selected moving cut-out trail too weak: max=\(selCutTrail.max)")
    }
    if let dirUrl = cutDirUrl, let offCg = selOffCg, let onCg = selOnCg {
        _ = writePNG(offCg, to: dirUrl.appendingPathComponent("cutout-selected-off.png"))
        _ = writePNG(onCg, to: dirUrl.appendingPathComponent("cutout-selected-on.png"))
    }
    if let tp = args.trailsSnapshotPath, let onCg = selOnCg {
        guard writePNG(onCg, to: URL(fileURLWithPath: tp)) else {
            return fail("failed to write trails snapshot PNG to \(tp)")
        }
        print("trails_snapshot: \(tp) (\(onCg.width)x\(onCg.height), trail_mean=\(String(format: "%.3f", selCutTrail.mean)), trail_max=\(String(format: "%.3f", selCutTrail.max)))")
    }

    // 6b. Unselected moving cut-out (12 frames at 30 Hz, nothing selected).
    controller.clearSelection()
    controller.flushWorkerSync()
    let unselCutT: UInt64 = 80_000_000_000
    var unselOvs: [OverlaySnapshot] = []
    var unselChangeMeans: [Double] = []
    var unselChangeMaxes: [UInt8] = []
    for k in 0..<nCutFrames {
        guard let ov = enqueueWithTime(
            cutoutPbs[k], w: cutW, h: cutH, captureNs: unselCutT + UInt64(k) * 33_333_333
        ) else {
            return fail("unselected cut-out step \(k) failed")
        }
        unselOvs.append(ov)
        if ov.hasFeatureChange && !ov.featureChange.isEmpty {
            let m = Double(ov.featureChange.reduce(0) { $0 + Int($1) }) / Double(ov.featureChange.count)
            unselChangeMeans.append(m)
            unselChangeMaxes.append(ov.featureChange.max() ?? 0)
        }
    }
    controller.setTrailsForSelfTest(false)
    let (_, unselOffCg) = renderer.renderOffscreen(
        cameraBuffer: cutoutPbs[nCutFrames - 1], overlay: unselOvs[nCutFrames - 1],
        viewMode: .overlay, blend: 0.55, outputWidth: outW, outputHeight: outH,
        readbackImage: true, ringAlpha: 0.0, nowNsOverride: unselCutT + UInt64(nCutFrames - 1) * 33_333_333
    )
    controller.setTrailsForSelfTest(true)
    renderer.resetTrailsForSelfTest()
    var unselOnCg: CGImage?
    for k in 0..<nCutFrames {
        let (_, cg) = renderer.renderOffscreen(
            cameraBuffer: cutoutPbs[k], overlay: unselOvs[k],
            viewMode: .overlay, blend: 0.55, outputWidth: outW, outputHeight: outH,
            readbackImage: (k == nCutFrames - 1), ringAlpha: 0.0,
            nowNsOverride: unselCutT + UInt64(k) * 33_333_333
        )
        if k == nCutFrames - 1 { unselOnCg = cg }
    }
    let unselCutTrail = renderer.readTrailAlphaStatsForSelfTest()
    if let dirUrl = cutDirUrl, let offCg = unselOffCg, let onCg = unselOnCg {
        _ = writePNG(offCg, to: dirUrl.appendingPathComponent("cutout-unselected-off.png"))
        _ = writePNG(onCg, to: dirUrl.appendingPathComponent("cutout-unselected-on.png"))
    }
    let unselMeanAvg = unselChangeMeans.isEmpty ? 0.0 : unselChangeMeans.reduce(0, +) / Double(unselChangeMeans.count)
    let unselMaxPeak = unselChangeMaxes.max() ?? 0
    print(String(
        format: "cutout_12f (step %dpx @30Hz): selected trail_mean=%.3f max=%.3f | unselected change_mean=%.2f max_byte=%u trail_mean=%.3f max=%.3f",
        stepPx, selCutTrail.mean, selCutTrail.max, unselMeanAvg, unselMaxPeak, unselCutTrail.mean, unselCutTrail.max
    ))

    // 7. Measured GPU command-buffer timestamps at 60 Hz with model running: Trails OFF vs Trails ON.
    func measure60HzGpu(trails: Bool) -> (gpuP50: Double, gpuP95: Double, modelP50: Double, draws: UInt64) {
        controller.setTrailsForSelfTest(trails)
        controller.resetStatsForSelfTest()
        let tStart = monotonicNowNs()
        let durNs: UInt64 = 2_000_000_000
        let tickNs: UInt64 = 16_666_667
        var k: UInt64 = 0
        let seq = [baseFrame.pb, shift1Pb, shift2Pb]
        while true {
            let now = monotonicNowNs()
            if now - tStart >= durNs { break }
            let pb = seq[Int(k / 2) % seq.count]
            // Push model frames at ~30 Hz (every 2nd display tick) while drawing at 60 Hz.
            if k % 2 == 0 {
                let fid = nextFid
                nextFid &+= 1
                controller.enqueueFrame(CapturedFrame(
                    frameId: fid, captureNs: now, pixelBuffer: pb,
                    srcWidth: baseFrame.w, srcHeight: baseFrame.h, mirrored: false
                ))
            }
            if let ov = controller.latestOverlaySlot.get() {
                _ = renderer.renderOffscreen(
                    cameraBuffer: pb, overlay: ov, viewMode: .overlay, blend: 0.55,
                    outputWidth: 1280, outputHeight: 720, readbackImage: false
                )
            }
            k &+= 1
            let nextD = tStart &+ k &* tickNs
            let after = monotonicNowNs()
            if nextD > after { usleep(UInt32((nextD - after) / 1_000)) }
        }
        controller.flushWorkerSync()
        renderer.waitForInFlightDraws()
        let gp = renderer.gpuDrawMsStats.percentiles()
        let mp = controller.modelMsStats.percentiles()
        return (gp.median, gp.p95, mp.median, renderer.renderStatus().completed)
    }
    let gpuOff = measure60HzGpu(trails: false)
    let gpuOn = measure60HzGpu(trails: true)
    print(String(
        format: "trails_check: noise_max_byte=%u (trail_max=%.4f), exp_mean=%.2f vs shift_mean=%.2f, rendered_half_life_0.35s=%.3f (initMax=%.3f, want 0.500), rendered_0.5s 30Hz=%.3f vs 60Hz=%.3f (want %.3f), frozen_gap_dark=true, race_reset_dark=true",
        noiseMaxByte, noiseTrail.max, expChangeMean, shiftChangeMean, halfLifeRatio, halfLifeFade.initMax, ratio30, ratio60, expectedRatio50
    ))
    print(String(
        format: "gpu_cmdbuf_60hz (1280x720, model running): trails_off p50=%.3f p95=%.3f ms (model p50=%.2f ms, n=%llu) | trails_on p50=%.3f p95=%.3f ms (model p50=%.2f ms, n=%llu)",
        gpuOff.gpuP50, gpuOff.gpuP95, gpuOff.modelP50, gpuOff.draws,
        gpuOn.gpuP50, gpuOn.gpuP95, gpuOn.modelP50, gpuOn.draws
    ))

    // Turn Trails back OFF for the default-state sustained loop check (app opens looking like v1).
    controller.setTrailsForSelfTest(false)
    controller.resetColours()
    if !args.enableClick {
        controller.clearSelection()
    }
    _ = ovShift2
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
