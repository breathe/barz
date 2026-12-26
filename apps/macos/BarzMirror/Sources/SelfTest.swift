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

/// Creates a solid-colour `kCVPixelFormatType_32BGRA` `CVPixelBuffer` for exact frame-pinning
/// and dark-background tests.
private func makeSolidColorPixelBuffer(width: Int, height: Int, r: UInt8, g: UInt8, b: UInt8) -> CVPixelBuffer? {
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
            row[x * 4] = b
            row[x * 4 + 1] = g
            row[x * 4 + 2] = r
            row[x * 4 + 3] = 255
        }
    }
    return dst
}

/// Creates a solid black `kCVPixelFormatType_32BGRA` `CVPixelBuffer` for measuring rendered
/// trail glow over a fixed dark background (`blend = 0.0`).
private func makeSolidBlackPixelBuffer(width: Int, height: Int) -> CVPixelBuffer? {
    makeSolidColorPixelBuffer(width: width, height: height, r: 0, g: 0, b: 0)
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

/// Computes `(meanRGB, maxRGB, whiteBurnoutFrac)` in `[0, 1]` from a rendered `CGImage`
/// (optionally over a normalized ROI `u0..u1`, `v0..v1`). `whiteBurnoutFrac` counts pixels with
/// all three channels >= 0.98 (burnt-out white saturation).
private func measureRenderedRGB(
    _ image: CGImage,
    uRange: ClosedRange<Double> = 0.0...1.0,
    vRange: ClosedRange<Double> = 0.0...1.0
) -> (mean: Double, max: Double, burnoutFrac: Double) {
    let w = image.width
    let h = image.height
    var bytes = [UInt8](repeating: 0, count: w * h * 4)
    let cs = CGColorSpaceCreateDeviceRGB()
    let info = CGBitmapInfo.byteOrder32Big.rawValue | CGImageAlphaInfo.premultipliedLast.rawValue
    guard let ctx = CGContext(
        data: &bytes, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4,
        space: cs, bitmapInfo: info
    ) else {
        return (0, 0, 0)
    }
    ctx.draw(image, in: CGRect(x: 0, y: 0, width: w, height: h))
    let x0 = max(0, min(w - 1, Int((uRange.lowerBound * Double(w)).rounded(.down))))
    let x1 = max(x0 + 1, min(w, Int((uRange.upperBound * Double(w)).rounded(.up))))
    let y0 = max(0, min(h - 1, Int((vRange.lowerBound * Double(h)).rounded(.down))))
    let y1 = max(y0 + 1, min(h, Int((vRange.upperBound * Double(h)).rounded(.up))))
    var sum: Double = 0
    var mx: Double = 0
    var burnt: Int = 0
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
            if r >= 0.98 && g >= 0.98 && b >= 0.98 { burnt += 1 }
            count += 1
        }
    }
    let denom = Double(max(1, count))
    return (sum / denom, mx, Double(burnt) / denom)
}

/// Computes per-channel mean `(r, g, b)` in `[0, 1]` from a rendered `CGImage`.
private func measureImageChannelMeans(_ image: CGImage) -> (r: Double, g: Double, b: Double) {
    let w = image.width
    let h = image.height
    var bytes = [UInt8](repeating: 0, count: w * h * 4)
    let cs = CGColorSpaceCreateDeviceRGB()
    let info = CGBitmapInfo.byteOrder32Big.rawValue | CGImageAlphaInfo.premultipliedLast.rawValue
    guard let ctx = CGContext(
        data: &bytes, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4,
        space: cs, bitmapInfo: info
    ) else {
        return (0, 0, 0)
    }
    ctx.draw(image, in: CGRect(x: 0, y: 0, width: w, height: h))
    var sr: Double = 0
    var sg: Double = 0
    var sb: Double = 0
    let n = w * h
    for i in 0..<n {
        sr += Double(bytes[i * 4]) / 255.0
        sg += Double(bytes[i * 4 + 1]) / 255.0
        sb += Double(bytes[i * 4 + 2]) / 255.0
    }
    let denom = Double(max(1, n))
    return (sr / denom, sg / denom, sb / denom)
}

/// Computes mean absolute per-channel pixel difference in `[0, 1]` between two equal-sized `CGImage`s.
private func measureImageMeanAbsDiff(_ a: CGImage, _ b: CGImage) -> Double {
    guard a.width == b.width, a.height == b.height else { return 1.0 }
    let w = a.width
    let h = a.height
    let cs = CGColorSpaceCreateDeviceRGB()
    let info = CGBitmapInfo.byteOrder32Big.rawValue | CGImageAlphaInfo.premultipliedLast.rawValue
    var ba = [UInt8](repeating: 0, count: w * h * 4)
    var bb = [UInt8](repeating: 0, count: w * h * 4)
    guard let ca = CGContext(data: &ba, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4, space: cs, bitmapInfo: info),
          let cb = CGContext(data: &bb, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4, space: cs, bitmapInfo: info)
    else { return 1.0 }
    ca.draw(a, in: CGRect(x: 0, y: 0, width: w, height: h))
    cb.draw(b, in: CGRect(x: 0, y: 0, width: w, height: h))
    var diff: Double = 0
    let n = w * h
    for i in 0..<n {
        diff += abs(Double(ba[i * 4]) - Double(bb[i * 4]))
        diff += abs(Double(ba[i * 4 + 1]) - Double(bb[i * 4 + 1]))
        diff += abs(Double(ba[i * 4 + 2]) - Double(bb[i * 4 + 2]))
    }
    return diff / (Double(max(1, n)) * 3.0 * 255.0)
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
/// Exact whole-word substring matcher matching Rust `program::contains_term` (case-insensitive,
/// whitespace-normalized, ASCII alphanumeric word boundaries).
private func containsClickTerm(_ text: String, _ term: String) -> Bool {
    let hay = text.lowercased().split(whereSeparator: { $0.isWhitespace }).joined(separator: " ")
    let needle = term.lowercased().split(whereSeparator: { $0.isWhitespace }).joined(separator: " ")
    guard !needle.isEmpty, !hay.isEmpty else { return false }
    let hayBytes = Array(hay.utf8)
    let needleBytes = Array(needle.utf8)
    guard needleBytes.count <= hayBytes.count else { return false }
    func isAlnum(_ b: UInt8) -> Bool {
        (b >= 48 && b <= 57) || (b >= 65 && b <= 90) || (b >= 97 && b <= 122)
    }
    let lastStart = hayBytes.count - needleBytes.count
    var i = 0
    while i <= lastStart {
        var matched = true
        for j in 0..<needleBytes.count {
            if hayBytes[i + j] != needleBytes[j] {
                matched = false
                break
            }
        }
        if matched {
            let leftOk = (i == 0) || !isAlnum(hayBytes[i - 1])
            let rightIdx = i + needleBytes.count
            let rightOk = (rightIdx == hayBytes.count) || !isAlnum(hayBytes[rightIdx])
            if leftOk && rightOk {
                return true
            }
        }
        i += 1
    }
    return false
}

/// Runs a frozen click-QA manifest through the REAL BarzMirror pipeline:
/// `loadImageAsPixelBuffer` -> `MirrorController.enqueueFrame` (Accelerate `vImage` shrink) ->
/// `MirrorEngine` 4-frame ring -> `barz_mirror_select` -> `barz_mirror_get_pinned_still` ->
/// `barz_mirror_describe_click_eval` for whichever of `--gemma4-12b-weights` and `--qwen4-weights`
/// are supplied.
private func runClickEval(args: LaunchArgs) -> Int32 {
    guard let manifestPath = args.clickEvalManifestPath,
          let framesDir = args.clickEvalFramesDir
    else {
        return fail("click_eval requires both --click-eval-manifest and --click-eval-frames")
    }
    let resolved = resolveWeightsDir(explicitArg: args.weightsDir)
    guard let weightsDir = resolved.found else {
        return fail("DINOv3 weights not found for click_eval")
    }
    var modelsToRun: [(label: String, model: MirrorDescribeModel, dir: String)] = []
    if let d12b = args.gemma412BWeightsDir {
        modelsToRun.append(("gemma4_12b_mlx_8bit", .gemma412BMlx8Bit, d12b))
    }
    if let dqwen = args.qwen4WeightsDir {
        modelsToRun.append(("qwen4_mlx_4bit", .qwen4Mlx4Bit, dqwen))
    }
    guard !modelsToRun.isEmpty else {
        return fail("click_eval requires --gemma4-12b-weights and/or --qwen4-weights")
    }

    guard let data = try? Data(contentsOf: URL(fileURLWithPath: manifestPath)),
          let root = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
          let prompt = root["prompt"] as? String,
          let clicksRaw = root["clicks"] as? [[String: Any]]
    else {
        return fail("click_eval failed to parse manifest \(manifestPath)")
    }
    let useSystemPrompt = (root["use_system_prompt"] as? Bool) ?? false
    let maxTokens = (root["max_answer_tokens"] as? Int) ?? 48
    let framesMeta = (root["frames"] as? [String: [String: Any]]) ?? [:]
    let pairedRaw = (root["paired_stills"] as? [[String: Any]]) ?? []
    let pairs: [(pairId: String, clickA: String, clickB: String)] = pairedRaw.compactMap { p in
        guard let pid = p["pair_id"] as? String,
              let a = p["click_a"] as? String,
              let b = p["click_b"] as? String
        else { return nil }
        return (pid, a, b)
    }

    struct EvalClick {
        let id: String
        let image: String
        let u: Float
        let v: Float
        let expected: String
        let accepted: [String]
        let wrong: [String]
        let noPriorModelRun: Bool
    }
    var clicks: [EvalClick] = []
    for c in clicksRaw {
        guard let id = c["id"] as? String,
              let img = c["image"] as? String,
              let uv = c["click_uv"] as? [Double], uv.count == 2,
              let accepted = c["accepted_names"] as? [String],
              let wrong = c["wrong_names"] as? [String]
        else {
            return fail("click_eval invalid click entry in \(manifestPath)")
        }
        let expected = (c["expected_answer"] as? String) ?? ""
        let priorRuns = (framesMeta[img]?["prior_model_runs_on_other_tasks"] as? [String]) ?? []
        clicks.append(EvalClick(
            id: id,
            image: img,
            u: Float(uv[0]),
            v: Float(uv[1]),
            expected: expected,
            accepted: accepted,
            wrong: wrong,
            noPriorModelRun: priorRuns.isEmpty
        ))
    }

    // Preload each unique still once and pin every click through the real MirrorController
    // (`vImage` FrameShrinker -> MirrorEngine feature ring -> select -> get_pinned_still) so
    // both models receive bit-identical real-app pinned stills!
    let controller = MirrorController(
        explicitWeightsArg: weightsDir,
        explicitChatWeightsArg: args.chatWeightsDir,
        explicitLiftFeatArg: args.liftfeatModelPath,
        explicitQwen4WeightsArg: args.qwen4WeightsDir,
        explicitGemma412BWeightsArg: args.gemma412BWeightsDir
    )
    if let openErr = controller.openWeightsForSelfTest(dir: weightsDir) {
        return fail("click_eval openWeightsForSelfTest failed: \(openErr)")
    }
    defer { controller.stopSync() }

    var loadedPB: [String: (pb: CVPixelBuffer, w: Int, h: Int)] = [:]
    var pinnedStills: [String: PinnedClickStillSnapshot] = [:]
    var nextFid: UInt64 = 1
    for click in clicks {
        let item: (pb: CVPixelBuffer, w: Int, h: Int)
        if let cached = loadedPB[click.image] {
            item = cached
        } else {
            let url = URL(fileURLWithPath: framesDir).appendingPathComponent(click.image)
            guard let loaded = loadImageAsPixelBuffer(url: url, overrideSize: nil) else {
                return fail("click_eval failed to load frame \(url.path)")
            }
            loadedPB[click.image] = loaded
            item = loaded
        }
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
        let selSem = DispatchSemaphore(value: 0)
        var selCode: Int32 = Int32(BARZ_MIRROR_SELECT_ERROR)
        controller.submitSelect(expectedFrameId: fid, u: click.u, v: click.v) { code, _ in
            selCode = code
            selSem.signal()
        }
        selSem.wait()
        guard selCode == BARZ_MIRROR_SELECT_APPLIED,
              let still = controller.getPinnedStillSync(),
              still.frameId == fid
        else {
            return fail("click_eval failed to pin still for \(click.id) (code=\(selCode))")
        }
        pinnedStills[click.id] = still
    }

    var jsonlLines: [String] = []
    var strictByModel: [String: [String: Bool]] = [:]

    var liveH: Int = 0
    var maxH: Int = 0
    barz_mirror_describe_live_handle_stats(&liveH, &maxH, true)

    for entry in modelsToRun {
        let memBefore = Double(barz_mirror_memory_bytes()) / 1_048_576.0
        let tOpen0 = monotonicNowNs()
        if let err = controller.openDescribeModelSync(model: entry.model, dir: entry.dir) {
            return fail("click_eval open \(entry.label) failed: \(err)")
        }
        let loadMs = Double(monotonicNowNs() - tOpen0) / 1_000_000.0
        let memAfterLoad = Double(barz_mirror_memory_bytes()) / 1_048_576.0
        var mlxActLoad: Int = 0
        var mlxCacheLoad: Int = 0
        barz_mirror_mlx_memory_bytes(&mlxActLoad, &mlxCacheLoad)

        var strictHits = 0
        var wrongObjMisses = 0
        var vagueMisses = 0
        var strict17 = 0
        var wrong17 = 0
        var vague17 = 0
        var total17 = 0
        var strictMap: [String: Bool] = [:]
        var visTimes: [Double] = []
        var preTimes: [Double] = []
        var decTimes: [Double] = []
        var totTimes: [Double] = []
        var peakMemMiB = memAfterLoad
        var peakMlxActMiB = Double(mlxActLoad) / 1_048_576.0
        var missLogs: [String] = []

        for click in clicks {
            guard let still = pinnedStills[click.id] else {
                return fail("click_eval missing pinned still for \(click.id)")
            }
            let out = controller.describePinnedStillSync(
                still: still,
                question: prompt,
                useSystemPrompt: useSystemPrompt,
                maxAnswerTokens: UInt32(maxTokens)
            )
            guard out.code == BARZ_MIRROR_DESCRIBE_OK else {
                controller.closeDescribeModelSync()
                return fail("click_eval \(entry.label) failed on \(click.id): code=\(out.code) err=\(out.error)")
            }
            let ans = out.answer.trimmingCharacters(in: .whitespacesAndNewlines)
            let matchedAcc = click.accepted.filter { containsClickTerm(ans, $0) }
            let matchedWrg = click.wrong.filter { containsClickTerm(ans, $0) }
            let isStrict = !matchedAcc.isEmpty && matchedWrg.isEmpty
            let isWrongObj = matchedAcc.isEmpty && !matchedWrg.isEmpty
            let isVague = !isStrict && !isWrongObj
            strictMap[click.id] = isStrict
            if isStrict { strictHits += 1 }
            if isWrongObj { wrongObjMisses += 1 }
            if isVague { vagueMisses += 1 }
            if click.noPriorModelRun {
                total17 += 1
                if isStrict { strict17 += 1 }
                if isWrongObj { wrong17 += 1 }
                if isVague { vague17 += 1 }
            }
            visTimes.append(out.result.vision_ms)
            preTimes.append(out.result.prefill_ms)
            decTimes.append(out.result.decode_ms)
            totTimes.append(out.result.total_ms)

            let curMem = Double(barz_mirror_memory_bytes()) / 1_048_576.0
            if curMem > peakMemMiB { peakMemMiB = curMem }
            var curAct: Int = 0
            var curCache: Int = 0
            barz_mirror_mlx_memory_bytes(&curAct, &curCache)
            let curActMiB = Double(curAct) / 1_048_576.0
            if curActMiB > peakMlxActMiB { peakMlxActMiB = curActMiB }

            if !isStrict {
                let kind = isWrongObj ? "WRONG_OBJ" : "VAGUE"
                missLogs.append("  MISS[\(kind)] \(click.id) (\(still.width)x\(still.height)) exp=\"\(click.expected)\" got=\"\(ans)\" acc=\(matchedAcc) wrg=\(matchedWrg)")
            }

            let row: [String: Any] = [
                "model": entry.label,
                "id": click.id,
                "image": click.image,
                "click_uv": [Double(click.u), Double(click.v)],
                "pinned_width": still.width,
                "pinned_height": still.height,
                "no_prior_model_run": click.noPriorModelRun,
                "expected_answer": click.expected,
                "answer": ans,
                "strict_hit": isStrict,
                "wrong_object_miss": isWrongObj,
                "vague_miss": isVague,
                "matched_accepted": matchedAcc,
                "matched_wrong": matchedWrg,
                "vision_ms": out.result.vision_ms,
                "prefill_ms": out.result.prefill_ms,
                "decode_ms": out.result.decode_ms,
                "total_ms": out.result.total_ms,
                "image_tokens": Int(out.result.image_tokens),
                "answer_tokens": Int(out.result.answer_tokens),
                "truncated": out.result.truncated,
            ]
            if let jb = try? JSONSerialization.data(withJSONObject: row, options: [.sortedKeys]),
               let js = String(data: jb, encoding: .utf8)
            {
                jsonlLines.append(js)
            }
        }

        strictByModel[entry.label] = strictMap
        let pairHits = pairs.filter { (strictMap[$0.clickA] ?? false) && (strictMap[$0.clickB] ?? false) }.count
        controller.closeDescribeModelSync()
        let memAfterClose = Double(barz_mirror_memory_bytes()) / 1_048_576.0

        func pct(_ arr: [Double], _ q: Double) -> Double {
            guard !arr.isEmpty else { return 0 }
            let s = arr.sorted()
            let idx = min(s.count - 1, max(0, Int((Double(s.count - 1) * q).rounded())))
            return s[idx]
        }

        let subsetStr = framesMeta.isEmpty
            ? "n/a"
            : "\(strict17)/\(total17) (wrong_obj=\(wrong17), vague=\(vague17))"
        print(String(
            format: "click_eval[%@]: strict=%d/%d wrong_obj=%d/%d vague=%d/%d pairs=%d/%d no_prior_subset=%@ | load=%.2fs vis=%.0f/%.0f pre=%.0f/%.0f dec=%.0f/%.0f tot=%.0f/%.0fms | mem=%.0f->%.0f(peak %.0f)->%.0fMiB mlxActLoad=%.0f(peak %.0f)MiB",
            entry.label,
            strictHits, clicks.count,
            wrongObjMisses, clicks.count,
            vagueMisses, clicks.count,
            pairHits, pairs.count,
            subsetStr,
            loadMs / 1000.0,
            pct(visTimes, 0.50), pct(visTimes, 0.95),
            pct(preTimes, 0.50), pct(preTimes, 0.95),
            pct(decTimes, 0.50), pct(decTimes, 0.95),
            pct(totTimes, 0.50), pct(totTimes, 0.95),
            memBefore, memAfterLoad, peakMemMiB, memAfterClose,
            Double(mlxActLoad) / 1_048_576.0, peakMlxActMiB
        ))
        for p in pairs {
            let aOk = strictMap[p.clickA] ?? false
            let bOk = strictMap[p.clickB] ?? false
            print("  PAIR \(p.pairId): \(p.clickA)=\(aOk ? "HIT" : "MISS") \(p.clickB)=\(bOk ? "HIT" : "MISS") -> \((aOk && bOk) ? "BOTH" : "FAIL")")
        }
        for line in missLogs {
            print(line)
        }
    }

    barz_mirror_describe_live_handle_stats(&liveH, &maxH, false)
    guard liveH == 0 && maxH <= 1 else {
        return fail("click_eval live handle invariant violated: live=\(liveH) max=\(maxH)")
    }

    if let m12 = strictByModel["gemma4_12b_mlx_8bit"], let mq = strictByModel["qwen4_mlx_4bit"] {
        var bothHit = 0, bothMiss = 0, only12B = 0, onlyQwen = 0
        var wins12B: [String] = []
        var winsQwen: [String] = []
        var bothHit17 = 0, only12B17 = 0, onlyQwen17 = 0, bothMiss17 = 0
        for click in clicks {
            let a = m12[click.id] ?? false
            let b = mq[click.id] ?? false
            switch (a, b) {
            case (true, true):
                bothHit += 1
                if click.noPriorModelRun { bothHit17 += 1 }
            case (true, false):
                only12B += 1
                wins12B.append(click.id)
                if click.noPriorModelRun { only12B17 += 1 }
            case (false, true):
                onlyQwen += 1
                winsQwen.append(click.id)
                if click.noPriorModelRun { onlyQwen17 += 1 }
            case (false, false):
                bothMiss += 1
                if click.noPriorModelRun { bothMiss17 += 1 }
            }
        }
        print("click_eval_paired_24: both_hit=\(bothHit) 12b_only=\(only12B) qwen4_only=\(onlyQwen) both_miss=\(bothMiss) | 12b_wins=\(wins12B) qwen4_wins=\(winsQwen)")
        if !framesMeta.isEmpty {
            print("click_eval_paired_17: both_hit=\(bothHit17) 12b_only=\(only12B17) qwen4_only=\(onlyQwen17) both_miss=\(bothMiss17)")
        }
    }

    if let outPath = args.clickEvalOutPath {
        let outText = jsonlLines.joined(separator: "\n") + (jsonlLines.isEmpty ? "" : "\n")
        do {
            try outText.write(toFile: outPath, atomically: true, encoding: .utf8)
            print("click_eval_out: wrote \(jsonlLines.count) rows to \(outPath)")
        } catch {
            return fail("click_eval failed to write \(outPath): \(error)")
        }
    }
    print("click_eval: ok (max_simultaneous_handles=\(maxH))")
    return 0
}

func runSelfTest(args: LaunchArgs) -> Int32 {
    if args.clickEvalManifestPath != nil {
        return runClickEval(args: args)
    }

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

    let controller = MirrorController(
        explicitWeightsArg: weightsDir,
        explicitChatWeightsArg: args.chatWeightsDir,
        explicitLiftFeatArg: args.liftfeatModelPath,
        explicitQwen4WeightsArg: args.qwen4WeightsDir,
        explicitGemma412BWeightsArg: args.gemma412BWeightsDir
    )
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

    func verifyAndResetRenderStats(_ phase: String) -> String? {
        controller.flushWorkerSync()
        renderer.waitForInFlightDraws()
        let st = renderer.renderStatus()
        if st.errors != 0 || st.completed != st.submitted || renderer.lifetimeRenderErrors != 0 {
            return "\(phase) render check failed: submitted=\(st.submitted) completed=\(st.completed) errors=\(st.errors) lifetimeErrors=\(renderer.lifetimeRenderErrors) last=\(st.lastError ?? "nil")"
        }
        controller.resetStatsForSelfTest()
        return nil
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
    controller.setSmoothing(true)
    _ = enqueueAndWait(loadedFrames[0])
    controller.setSmoothing(false)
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
    guard renderer.renderOffscreen(
        cameraBuffer: noisyA, overlay: ovNoise0, viewMode: .overlay, blend: 0.55,
        outputWidth: 640, outputHeight: 360, readbackImage: false, ringAlpha: 0.0, nowNsOverride: baseT
    ).submitted,
          renderer.renderOffscreen(
        cameraBuffer: noisyB, overlay: ovNoise1, viewMode: .overlay, blend: 0.55,
        outputWidth: 640, outputHeight: 360, readbackImage: false, ringAlpha: 0.0, nowNsOverride: baseT + 33_333_333
    ).submitted,
          renderer.renderOffscreen(
        cameraBuffer: noisyA, overlay: ovNoise2, viewMode: .overlay, blend: 0.55,
        outputWidth: 640, outputHeight: 360, readbackImage: false, ringAlpha: 0.0, nowNsOverride: baseT + 66_666_666
    ).submitted,
          renderer.renderOffscreen(
        cameraBuffer: noisyB, overlay: ovNoise3, viewMode: .overlay, blend: 0.55,
        outputWidth: 640, outputHeight: 360, readbackImage: false, ringAlpha: 0.0, nowNsOverride: baseT + 100_000_000
    ).submitted
    else {
        return fail("Trails sensor-noise renderOffscreen submission failed")
    }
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
    let (darkOffOk, darkOffCg) = renderer.renderOffscreen(
        cameraBuffer: blackPb, overlay: ovShift1, viewMode: .overlay, blend: 0.0,
        outputWidth: darkW, outputHeight: darkH, readbackImage: true, ringAlpha: 0.0,
        nowNsOverride: 25_000_000_000
    )
    guard darkOffOk else { return fail("trails-off dark-background draw failed to submit") }
    let darkOff = darkOffCg.map { measureRenderedRGB($0) } ?? (mean: 1.0, max: 1.0, burnoutFrac: 1.0)
    guard darkOff.max < 1e-3 else {
        return fail("trails-off over black background was not black: max=\(darkOff.max)")
    }

    controller.setTrailsForSelfTest(true)
    func measureRenderedFrozenFade(durationNs: UInt64, steps: Int, startNs: UInt64) -> (ok: Bool, initMean: Double, initMax: Double, endMean: Double) {
        renderer.resetTrailsForSelfTest()
        let (ok0, cg0) = renderer.renderOffscreen(
            cameraBuffer: blackPb, overlay: ovShift1, viewMode: .overlay, blend: 0.0,
            outputWidth: darkW, outputHeight: darkH, readbackImage: true, ringAlpha: 0.0,
            nowNsOverride: startNs
        )
        guard ok0 else { return (false, 0, 0, 0) }
        let m0 = cg0.map { measureRenderedRGB($0) } ?? (mean: 0.0, max: 0.0, burnoutFrac: 0.0)
        let stepNs = durationNs / UInt64(steps)
        var t = startNs
        var lastCg: CGImage? = cg0
        for s in 0..<steps {
            t &+= stepNs
            let (okS, cg) = renderer.renderOffscreen(
                cameraBuffer: blackPb, overlay: ovShift1, viewMode: .overlay, blend: 0.0,
                outputWidth: darkW, outputHeight: darkH, readbackImage: (s == steps - 1), ringAlpha: 0.0,
                nowNsOverride: t
            )
            guard okS else { return (false, 0, 0, 0) }
            if s == steps - 1 { lastCg = cg }
        }
        let mEnd = lastCg.map { measureRenderedRGB($0) } ?? (mean: 0.0, max: 0.0, burnoutFrac: 0.0)
        return (true, m0.mean, m0.max, mEnd.mean)
    }
    let halfLifeFade = measureRenderedFrozenFade(durationNs: 350_000_000, steps: 21, startNs: 30_000_000_000)
    guard halfLifeFade.ok else { return fail("rendered-pixel half-life draw failed to submit") }
    let halfLifeRatio = halfLifeFade.initMean > 0 ? halfLifeFade.endMean / halfLifeFade.initMean : 0
    guard halfLifeFade.initMax > 0.30, halfLifeFade.initMean > 0.02, abs(halfLifeRatio - 0.50) < 0.05 else {
        return fail("rendered-pixel 0.35 s half-life failed: initMean=\(halfLifeFade.initMean) initMax=\(halfLifeFade.initMax) ratio=\(halfLifeRatio) (want ~0.50)")
    }

    let expectedRatio50 = exp2(-0.50 / MirrorRenderer.trailHalfLifeSec)
    let pix30 = measureRenderedFrozenFade(durationNs: 500_000_000, steps: 15, startNs: 40_000_000_000)
    let pix60 = measureRenderedFrozenFade(durationNs: 500_000_000, steps: 30, startNs: 50_000_000_000)
    guard pix30.ok && pix60.ok else { return fail("30/60 Hz frozen-decay draw failed to submit") }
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
    let (gapOk0, gapCg0) = renderer.renderOffscreen(
        cameraBuffer: blackPb, overlay: ovShift1, viewMode: .overlay, blend: 0.0,
        outputWidth: darkW, outputHeight: darkH, readbackImage: true, ringAlpha: 0.0,
        nowNsOverride: 51_500_000_000 // +1.0 s display gap on the exact same frozen overlay!
    )
    let gapPix0 = gapCg0.map { measureRenderedRGB($0) } ?? (mean: 1.0, max: 1.0, burnoutFrac: 1.0)
    let gapAlpha0 = renderer.readTrailAlphaStatsForSelfTest()
    let (gapOk1, gapCg1) = renderer.renderOffscreen(
        cameraBuffer: blackPb, overlay: ovShift1, viewMode: .overlay, blend: 0.0,
        outputWidth: darkW, outputHeight: darkH, readbackImage: true, ringAlpha: 0.0,
        nowNsOverride: 51_533_333_333
    )
    let gapPix1 = gapCg1.map { measureRenderedRGB($0) } ?? (mean: 1.0, max: 1.0, burnoutFrac: 1.0)
    guard gapOk0, gapOk1, gapAlpha0.max < 1e-4, gapPix0.max < 1e-3, gapPix1.max < 1e-3 else {
        return fail("frozen overlay re-injected after >500 ms display pause: ok=(\(gapOk0),\(gapOk1)) alphaMax=\(gapAlpha0.max) pix0=\(gapPix0.max) pix1=\(gapPix1.max)")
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
    guard renderer.renderOffscreen(
        cameraBuffer: blackPb, overlay: ovRaceOld, viewMode: .overlay, blend: 0.0,
        outputWidth: darkW, outputHeight: darkH, readbackImage: false, ringAlpha: 0.0, nowNsOverride: raceT
    ).submitted else {
        return fail("race-reset seed draw failed to submit")
    }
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
    guard renderer.renderOffscreen(
        cameraBuffer: blackPb, overlay: ovRaceOld, viewMode: .overlay, blend: 0.0,
        outputWidth: darkW, outputHeight: darkH, readbackImage: false, ringAlpha: 0.0,
        nowNsOverride: raceT + 16_666_667
    ).submitted else {
        return fail("race-reset stale draw failed to submit")
    }
    let (raceClearOk, afterRaceClearCg) = renderer.renderOffscreen(
        cameraBuffer: blackPb, overlay: ovRaceNew, viewMode: .overlay, blend: 0.0,
        outputWidth: darkW, outputHeight: darkH, readbackImage: true, ringAlpha: 0.0,
        nowNsOverride: raceT + 33_333_333
    )
    let afterRaceAlpha = renderer.readTrailAlphaStatsForSelfTest()
    let afterRacePix = afterRaceClearCg.map { measureRenderedRGB($0) } ?? (mean: 1.0, max: 1.0, burnoutFrac: 1.0)
    guard raceClearOk, afterRaceAlpha.max < 1e-4, afterRacePix.max < 1e-3 else {
        return fail("old overlay drawn during clearSelection left ghost: ok=\(raceClearOk) alphaMax=\(afterRaceAlpha.max) pixMax=\(afterRacePix.max)")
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
    let (selOffOk, selOffCg) = renderer.renderOffscreen(
        cameraBuffer: cutoutPbs[nCutFrames - 1], overlay: selOvs[nCutFrames - 1],
        viewMode: .overlay, blend: 0.55, outputWidth: outW, outputHeight: outH,
        readbackImage: true, ringAlpha: 0.0, nowNsOverride: selCutT + UInt64(nCutFrames - 1) * 33_333_333
    )
    guard selOffOk else { return fail("selected cut-out trails-off draw failed to submit") }
    // Render full 12-frame sequence with Trails ON.
    controller.setTrailsForSelfTest(true)
    renderer.resetTrailsForSelfTest()
    var selOnCg: CGImage?
    for k in 0..<nCutFrames {
        let (okK, cg) = renderer.renderOffscreen(
            cameraBuffer: cutoutPbs[k], overlay: selOvs[k],
            viewMode: .overlay, blend: 0.55, outputWidth: outW, outputHeight: outH,
            readbackImage: (k == nCutFrames - 1), ringAlpha: 0.0,
            nowNsOverride: selCutT + UInt64(k) * 33_333_333
        )
        guard okK else { return fail("selected cut-out trails-on draw \(k) failed to submit") }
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
    let (unselOffOk, unselOffCg) = renderer.renderOffscreen(
        cameraBuffer: cutoutPbs[nCutFrames - 1], overlay: unselOvs[nCutFrames - 1],
        viewMode: .overlay, blend: 0.55, outputWidth: outW, outputHeight: outH,
        readbackImage: true, ringAlpha: 0.0, nowNsOverride: unselCutT + UInt64(nCutFrames - 1) * 33_333_333
    )
    guard unselOffOk else { return fail("unselected cut-out trails-off draw failed to submit") }
    controller.setTrailsForSelfTest(true)
    renderer.resetTrailsForSelfTest()
    var unselOnCg: CGImage?
    for k in 0..<nCutFrames {
        let (okK, cg) = renderer.renderOffscreen(
            cameraBuffer: cutoutPbs[k], overlay: unselOvs[k],
            viewMode: .overlay, blend: 0.55, outputWidth: outW, outputHeight: outH,
            readbackImage: (k == nCutFrames - 1), ringAlpha: 0.0,
            nowNsOverride: unselCutT + UInt64(k) * 33_333_333
        )
        guard okK else { return fail("unselected cut-out trails-on draw \(k) failed to submit") }
        if k == nCutFrames - 1 { unselOnCg = cg }
    }
    let unselCutTrail = renderer.readTrailAlphaStatsForSelfTest()
    if let err = verifyAndResetRenderStats("trails_phase") {
        return fail(err)
    }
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

    // --- Phase 2c: Mirror v2 Commit 2 — Click-only region-attracted Particles verification ---
    // Deterministic seeded tests on the production `particleUpdateKernel`:
    //   1. Broad flat-topped region (`[0.20, 0.80]^2`, 4×3 = 12 cells) at t = 2 s AND t = 10 s:
    //      verifies particles stay spread across the region instead of collapsing into one blob.
    //   2. Two-peak field -> particles populate BOTH peaks (note: broad-region uniformity above
    //      is the anti-collapse check; two-peak checks multi-region coverage).
    //   3. Absent/flat region (`peakSim = 0.50 < 0.58`) -> particles disperse & dim cleanly.
    //   4. Reset -> positions scatter uniformly and alpha zeroes cleanly.
    //   5. 30 Hz vs 60 Hz equal-wall-time stability -> both populate cleanly, zero NaN/OOB.
    //   6. Real-image clicked snapshot (plus white-burnout pixel check), unselected silence
    //      (particles ONLY after a click), real cross-image absent test, and 4-way 60 Hz Metal
    //      command-buffer GPU timings (off, trails, particles, both), checking draw submissions
    //      and zero command-buffer errors before every stats reset.
    let synthW = 43
    let synthH = 24
    let peakA: (Float, Float) = (0.25, 0.50)
    let peakB: (Float, Float) = (0.75, 0.50)
    let sigma: Float = 0.09
    var broadFlatBytes = [UInt8](repeating: 0, count: synthW * synthH)
    var twoPeakBytes = [UInt8](repeating: 0, count: synthW * synthH)
    var weakBumpBytes = [UInt8](repeating: 0, count: synthW * synthH)
    for y in 0..<synthH {
        let v = (Float(y) + 0.5) / Float(synthH)
        for x in 0..<synthW {
            let u = (Float(x) + 0.5) / Float(synthW)
            // Broad flat-topped plateau inside [0.20, 0.80]^2 with soft 0.08 edge ramp.
            let duOut = max(0.0, max(0.20 - u, u - 0.80))
            let dvOut = max(0.0, max(0.20 - v, v - 0.80))
            let distOut = sqrt(duOut * duOut + dvOut * dvOut)
            let flatVal = max(0.0, min(1.0, 1.0 - distOut / 0.08)) * 0.90
            broadFlatBytes[y * synthW + x] = UInt8(max(0, min(255, Int((flatVal * 255.0).rounded()))))

            let dA = (u - peakA.0) * (u - peakA.0) + (v - peakA.1) * (v - peakA.1)
            let dB = (u - peakB.0) * (u - peakB.0) + (v - peakB.1) * (v - peakB.1)
            let g = max(exp(-dA / (2.0 * sigma * sigma)), exp(-dB / (2.0 * sigma * sigma)))
            twoPeakBytes[y * synthW + x] = UInt8(max(0, min(255, Int((g * 255.0).rounded()))))
            let weak = exp(-dA / (2.0 * 0.12 * 0.12)) * 0.22
            weakBumpBytes[y * synthW + x] = UInt8(max(0, min(255, Int((weak * 255.0).rounded()))))
        }
    }

    // 1. Broad flat-topped region uniformity at 2 s (120 ticks) and 10 s (600 ticks total).
    guard renderer.stepSyntheticParticlesForSelfTest(
        simValues: broadFlatBytes, width: synthW, height: synthH,
        peakSim: 0.90, ticks: 120, dtSec: 1.0 / 60.0, resetFirst: true
    ) else {
        return fail("broad flat-topped particle 2 s compute failed")
    }
    let flat2s = renderer.readParticleRegionGridForSelfTest(
        uMin: 0.22, uMax: 0.78, vMin: 0.22, vMax: 0.78, cols: 4, rows: 3
    )
    guard flat2s.nanCount == 0, flat2s.oobCount == 0,
          flat2s.totalInRegion >= 600,
          flat2s.occupiedCells >= 10,
          flat2s.maxToFairRatio <= 2.5
    else {
        return fail("broad flat-topped 2 s uniformity failed: total=\(flat2s.totalInRegion) occ=\(flat2s.occupiedCells)/12 maxToFair=\(flat2s.maxToFairRatio) nan=\(flat2s.nanCount) oob=\(flat2s.oobCount)")
    }
    guard renderer.stepSyntheticParticlesForSelfTest(
        simValues: broadFlatBytes, width: synthW, height: synthH,
        peakSim: 0.90, ticks: 480, dtSec: 1.0 / 60.0, resetFirst: false
    ) else {
        return fail("broad flat-topped particle 10 s compute failed")
    }
    let flat10s = renderer.readParticleRegionGridForSelfTest(
        uMin: 0.22, uMax: 0.78, vMin: 0.22, vMax: 0.78, cols: 4, rows: 3
    )
    guard flat10s.nanCount == 0, flat10s.oobCount == 0,
          flat10s.totalInRegion >= 800,
          flat10s.occupiedCells >= 10,
          flat10s.maxToFairRatio <= 2.5
    else {
        return fail("broad flat-topped 10 s uniformity failed: total=\(flat10s.totalInRegion) occ=\(flat10s.occupiedCells)/12 maxToFair=\(flat10s.maxToFairRatio) nan=\(flat10s.nanCount) oob=\(flat10s.oobCount)")
    }

    // 2. Two-peak multi-region coverage (90 ticks at 60 Hz = 1.5 s).
    guard renderer.stepSyntheticParticlesForSelfTest(
        simValues: twoPeakBytes, width: synthW, height: synthH,
        peakSim: 0.92, ticks: 90, dtSec: 1.0 / 60.0, resetFirst: true
    ) else {
        return fail("synthetic two-peak particle compute failed")
    }
    let twoPeak60 = renderer.readParticleStatsForSelfTest(peaks: [peakA, peakB], radius: 0.16)
    guard twoPeak60.nanCount == 0, twoPeak60.oobCount == 0,
          twoPeak60.meanAlpha > 0.12,
          twoPeak60.peakFractions[0] >= 0.15,
          twoPeak60.peakFractions[1] >= 0.15
    else {
        return fail("two-peak particle test failed: meanA=\(twoPeak60.meanAlpha) fracs=\(twoPeak60.peakFractions) nan=\(twoPeak60.nanCount) oob=\(twoPeak60.oobCount)")
    }

    // 3. Absent/flat region (`peakSim = 0.50 < 0.58`): starting from the active two-peak state,
    //    particles MUST dim out and disperse instead of clinging to the weak bump.
    guard renderer.stepSyntheticParticlesForSelfTest(
        simValues: weakBumpBytes, width: synthW, height: synthH,
        peakSim: 0.50, ticks: 75, dtSec: 1.0 / 60.0, resetFirst: false
    ) else {
        return fail("synthetic absent-region particle compute failed")
    }
    let absentStats = renderer.readParticleStatsForSelfTest(peaks: [peakA, peakB], radius: 0.16)
    guard absentStats.nanCount == 0, absentStats.oobCount == 0,
          absentStats.meanAlpha < 0.02, absentStats.maxAlpha < 0.05
    else {
        return fail("absent-region particle test did not dim/disperse: meanA=\(absentStats.meanAlpha) maxA=\(absentStats.maxAlpha) fracs=\(absentStats.peakFractions)")
    }

    // 4. Deterministic reset scatters uniformly (~pi*0.16^2 = 8% per circle) and zeroes alpha.
    guard renderer.stepSyntheticParticlesForSelfTest(
        simValues: twoPeakBytes, width: synthW, height: synthH,
        peakSim: 0.92, ticks: 0, dtSec: 0, resetFirst: true
    ) else {
        return fail("synthetic particle reset failed")
    }
    let resetStats = renderer.readParticleStatsForSelfTest(peaks: [peakA, peakB], radius: 0.16)
    guard resetStats.nanCount == 0, resetStats.oobCount == 0,
          resetStats.maxAlpha < 1e-5,
          resetStats.peakFractions[0] < 0.14, resetStats.peakFractions[1] < 0.14
    else {
        return fail("particle reset did not scatter/zero cleanly: maxA=\(resetStats.maxAlpha) fracs=\(resetStats.peakFractions)")
    }

    // 5. Equal wall-time (1.0 s) stability at 30 Hz (30 steps) vs 60 Hz (60 steps).
    guard renderer.stepSyntheticParticlesForSelfTest(
        simValues: twoPeakBytes, width: synthW, height: synthH,
        peakSim: 0.92, ticks: 30, dtSec: 1.0 / 30.0, resetFirst: true
    ) else {
        return fail("30 Hz particle stability compute failed")
    }
    let twoPeak30 = renderer.readParticleStatsForSelfTest(peaks: [peakA, peakB], radius: 0.16)
    guard twoPeak30.nanCount == 0, twoPeak30.oobCount == 0,
          twoPeak30.peakFractions[0] >= 0.14, twoPeak30.peakFractions[1] >= 0.14
    else {
        return fail("30 Hz particle stability failed: meanA=\(twoPeak30.meanAlpha) fracs=\(twoPeak30.peakFractions)")
    }

    // 6. Real-image check: unselected particles produce ZERO rendered pixels over black;
    //    clicking spreads semantic-coloured particles across the clicked object without burning
    //    out to white, and saves `--particles-snapshot`.
    controller.clearSelection()
    controller.flushWorkerSync()
    controller.setTrailsForSelfTest(false)
    controller.setParticlesForSelfTest(true)
    renderer.resetParticlesForSelfTest()
    if let ovUnsel = controller.latestOverlaySlot.get() {
        let (unselPartOk, unselPartCg) = renderer.renderOffscreen(
            cameraBuffer: blackPb, overlay: ovUnsel, viewMode: .overlay, blend: 0.0,
            outputWidth: darkW, outputHeight: darkH, readbackImage: true, ringAlpha: 0.0,
            nowNsOverride: 90_000_000_000
        )
        guard unselPartOk else { return fail("unselected particles dark-background draw failed to submit") }
        let unselPartPix = unselPartCg.map { measureRenderedRGB($0) } ?? (mean: 1.0, max: 1.0, burnoutFrac: 1.0)
        guard unselPartPix.max < 1e-3 else {
            return fail("unselected particles drew pixels when no click was active: max=\(unselPartPix.max)")
        }
    }

    // Select the coffee cup on `baseFrame` and advance 120 display ticks at 60 Hz (2.0 s, long
    // enough for uniform rejection-sampled respawns to cover the full region cleanly).
    let partT: UInt64 = 95_000_000_000
    guard let ovPartBase = enqueueWithTime(baseFrame.pb, w: baseFrame.w, h: baseFrame.h, captureNs: partT) else {
        return fail("particles base frame failed")
    }
    let (partClickCode, partSelOpt) = selectSync(expectedFrameId: ovPartBase.frameId, u: args.clickU, v: args.clickV)
    guard partClickCode == BARZ_MIRROR_SELECT_APPLIED, let ovPartSel = partSelOpt, ovPartSel.peakSim >= 0.85 else {
        return fail("particles click select failed: code=\(partClickCode), peakSim=\(partSelOpt?.peakSim ?? 0)")
    }
    // Render the exact same clicked frame with Particles OFF as a burnout baseline so any
    // pre-existing white pixels in the source image are separated from particle saturation.
    controller.setParticlesForSelfTest(false)
    let (okPartOff, partOffCgOpt) = renderer.renderOffscreen(
        cameraBuffer: baseFrame.pb, overlay: ovPartSel, viewMode: .overlay, blend: 0.55,
        outputWidth: outW, outputHeight: outH, readbackImage: true,
        ringAlpha: 0.0, nowNsOverride: partT
    )
    guard okPartOff, let partOffCg = partOffCgOpt else {
        return fail("particles-off baseline CGImage readback failed (submitted=\(okPartOff))")
    }
    let offBurnoutFrac = measureRenderedRGB(partOffCg).burnoutFrac

    controller.setParticlesForSelfTest(true)
    renderer.resetParticlesForSelfTest()
    var partSnapCg: CGImage?
    for tickIdx in 0..<120 {
        let t = partT + UInt64(tickIdx) * 16_666_667
        let isLast = (tickIdx == 119)
        let (okP, cg) = renderer.renderOffscreen(
            cameraBuffer: baseFrame.pb, overlay: ovPartSel, viewMode: .overlay, blend: 0.55,
            outputWidth: outW, outputHeight: outH,
            readbackImage: isLast,
            ringAlpha: 0.0, nowNsOverride: t
        )
        guard okP else { return fail("real-image particles draw \(tickIdx) failed to submit") }
        if isLast { partSnapCg = cg }
    }
    let realPartStats = renderer.readParticleStatsForSelfTest()
    guard realPartStats.nanCount == 0, realPartStats.oobCount == 0,
          realPartStats.meanAlpha > 0.08, realPartStats.maxAlpha > 0.60
    else {
        return fail("real-image particles failed to activate: meanA=\(realPartStats.meanAlpha) maxA=\(realPartStats.maxAlpha)")
    }
    guard let cg = partSnapCg else {
        return fail("particles snapshot CGImage readback returned nil")
    }
    let burnoutFrac = measureRenderedRGB(cg).burnoutFrac
    let addedBurnout = max(0.0, burnoutFrac - offBurnoutFrac)
    guard addedBurnout < 0.005 else {
        return fail("particles added too many burnt-out white pixels: on=\(burnoutFrac) off=\(offBurnoutFrac) added=\(addedBurnout) (want < 0.005)")
    }
    if let pp = args.particlesSnapshotPath {
        guard writePNG(cg, to: URL(fileURLWithPath: pp)) else {
            return fail("failed to write particles snapshot PNG to \(pp)")
        }
        print("particles_snapshot: \(pp) (\(cg.width)x\(cg.height), peak_sim=\(String(format: "%.3f", ovPartSel.peakSim)), meanA=\(String(format: "%.3f", realPartStats.meanAlpha)), maxA=\(String(format: "%.3f", realPartStats.maxAlpha)), burnout=\(String(format: "%.4f", burnoutFrac)), added_burnout=\(String(format: "%.4f", addedBurnout)))")
    }
    if let dirUrl = cutDirUrl {
        _ = writePNG(cg, to: dirUrl.appendingPathComponent("particles-selected-on.png"))
    }

    // Real-image absent-object check (if a second distinct image such as text.png was supplied):
    // keep the coffee query active and feed the last image, checking `peakSim` and dimming if
    // below the soft gate.
    var absentRealNote = "n/a"
    if loadedFrames.count >= 2 {
        let other = loadedFrames[loadedFrames.count - 1]
        let absentStartNs = partT + 2_100_000_000
        if let ovOther = enqueueWithTime(other.pb, w: other.w, h: other.h, captureNs: absentStartNs) {
            for tickIdx in 0..<60 {
                let t = absentStartNs + UInt64(tickIdx) * 16_666_667
                let (okA, _) = renderer.renderOffscreen(
                    cameraBuffer: other.pb, overlay: ovOther, viewMode: .overlay, blend: 0.55,
                    outputWidth: 640, outputHeight: 360, readbackImage: false, ringAlpha: 0.0,
                    nowNsOverride: t
                )
                guard okA else { return fail("real absent-object draw \(tickIdx) failed to submit") }
            }
            let otherStats = renderer.readParticleStatsForSelfTest()
            absentRealNote = String(format: "peakSim=%.3f meanA=%.3f", ovOther.peakSim, otherStats.meanAlpha)
            if ovOther.peakSim < MirrorRenderer.particlePeakSimFloor - 0.04 {
                guard otherStats.meanAlpha < 0.03 else {
                    return fail("real absent-object frame (\(absentRealNote)) did not dim particles")
                }
            }
        }
    }
    if let err = verifyAndResetRenderStats("particles_phase") {
        return fail(err)
    }

    print(String(
        format: "particles_check: flat_region 2s=(%d/12 max/fair=%.2f) 10s=(%d/12 max/fair=%.2f) two_peak_60hz=(%.2f,%.2f meanA=%.2f) two_peak_30hz=(%.2f,%.2f) burnout=%.4f absent_synth_meanA=%.4f reset_maxA=%.5f unsel_dark=true real_absent=(%@)",
        flat2s.occupiedCells, flat2s.maxToFairRatio,
        flat10s.occupiedCells, flat10s.maxToFairRatio,
        twoPeak60.peakFractions[0], twoPeak60.peakFractions[1], twoPeak60.meanAlpha,
        twoPeak30.peakFractions[0], twoPeak30.peakFractions[1],
        burnoutFrac, absentStats.meanAlpha, resetStats.maxAlpha, absentRealNote
    ))

    // 7. Measured GPU command-buffer timestamps at 60 Hz with model running (active click so
    //    Particles execute their real compute + instanced draw path):
    //    effects_off | trails_on | particles_on | both_on.
    guard let ovTimingBase = enqueueWithTime(baseFrame.pb, w: baseFrame.w, h: baseFrame.h, captureNs: monotonicNowNs()) else {
        return fail("timing base frame failed")
    }
    let _ = selectSync(expectedFrameId: ovTimingBase.frameId, u: args.clickU, v: args.clickV)

    func measure60HzGpu(label: String, trails: Bool, particles: Bool) -> (err: String?, gpuP50: Double, gpuP95: Double, modelP50: Double, draws: UInt64) {
        if let err = verifyAndResetRenderStats("pre_\(label)") {
            return (err, 0, 0, 0, 0)
        }
        controller.setTrailsForSelfTest(trails)
        controller.setParticlesForSelfTest(particles)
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
                let (okG, _) = renderer.renderOffscreen(
                    cameraBuffer: pb, overlay: ov, viewMode: .overlay, blend: 0.55,
                    outputWidth: 1280, outputHeight: 720, readbackImage: false
                )
                if !okG {
                    return ("\(label) renderOffscreen failed to submit at tick \(k)", 0, 0, 0, 0)
                }
            }
            k &+= 1
            let nextD = tStart &+ k &* tickNs
            let after = monotonicNowNs()
            if nextD > after { usleep(UInt32((nextD - after) / 1_000)) }
        }
        controller.flushWorkerSync()
        renderer.waitForInFlightDraws()
        let st = renderer.renderStatus()
        if st.errors != 0 || st.completed != st.submitted {
            return ("\(label) GPU timing renders failed: submitted=\(st.submitted) completed=\(st.completed) errors=\(st.errors) last=\(st.lastError ?? "nil")", 0, 0, 0, 0)
        }
        let gp = renderer.gpuDrawMsStats.percentiles()
        let mp = controller.modelMsStats.percentiles()
        return (nil, gp.median, gp.p95, mp.median, st.completed)
    }
    let gpuOff = measure60HzGpu(label: "off", trails: false, particles: false)
    if let err = gpuOff.err { return fail(err) }
    let gpuTrails = measure60HzGpu(label: "trails", trails: true, particles: false)
    if let err = gpuTrails.err { return fail(err) }
    let gpuParticles = measure60HzGpu(label: "particles", trails: false, particles: true)
    if let err = gpuParticles.err { return fail(err) }
    let gpuBoth = measure60HzGpu(label: "both", trails: true, particles: true)
    if let err = gpuBoth.err { return fail(err) }
    print(String(
        format: "trails_check: noise_max_byte=%u (trail_max=%.4f), exp_mean=%.2f vs shift_mean=%.2f, rendered_half_life_0.35s=%.3f (initMax=%.3f, want 0.500), rendered_0.5s 30Hz=%.3f vs 60Hz=%.3f (want %.3f), frozen_gap_dark=true, race_reset_dark=true",
        noiseMaxByte, noiseTrail.max, expChangeMean, shiftChangeMean, halfLifeRatio, halfLifeFade.initMax, ratio30, ratio60, expectedRatio50
    ))
    print(String(
        format: "gpu_cmdbuf_60hz (1280x720, model running, clicked): off p50=%.3f p95=%.3f | trails p50=%.3f p95=%.3f | particles p50=%.3f p95=%.3f | both p50=%.3f p95=%.3f ms (model p50=%.2f ms, n=%llu)",
        gpuOff.gpuP50, gpuOff.gpuP95,
        gpuTrails.gpuP50, gpuTrails.gpuP95,
        gpuParticles.gpuP50, gpuParticles.gpuP95,
        gpuBoth.gpuP50, gpuBoth.gpuP95,
        gpuBoth.modelP50, gpuBoth.draws
    ))

    // --- Phase 2d: Commit A — Rust VisualProgram single source of truth, Tint/Decay, Undo, Reset, Reduce Motion ---
    let (resetInitProg, resetInitOvOpt, resetInitErr) = controller.resetProgramSync()
    guard resetInitErr == nil, let initProg = resetInitProg else {
        return fail("program_phase initial reset failed: \(resetInitErr ?? "nil")")
    }
    let progT: UInt64 = 120_000_000_000
    guard let ovProgBase = enqueueWithTime(baseFrame.pb, w: baseFrame.w, h: baseFrame.h, captureNs: progT) else {
        return fail("program_phase base frame failed")
    }
    _ = resetInitOvOpt
    let (okBaseDef, baseDefCgOpt) = renderer.renderOffscreen(
        cameraBuffer: baseFrame.pb, overlay: ovProgBase,
        outputWidth: darkW, outputHeight: darkH, readbackImage: true,
        ringAlpha: 0.0, nowNsOverride: progT
    )
    guard okBaseDef, let baseDefCg = baseDefCgOpt else {
        return fail("program_phase default baseline render failed")
    }

    // 1. Click baseFrame -> updates Rust VisualProgram target_kind + control_revision.
    let (pClickCode, pClickOvOpt) = selectSync(expectedFrameId: ovProgBase.frameId, u: args.clickU, v: args.clickV)
    guard pClickCode == BARZ_MIRROR_SELECT_APPLIED, let ovProgClick = pClickOvOpt else {
        return fail("program_phase click failed: code=\(pClickCode)")
    }
    let clickedProg = renderer.program
    guard clickedProg.targetKind == .currentClick,
          clickedProg.canUndo,
          clickedProg.controlRevision > initProg.controlRevision
    else {
        return fail("program_phase click did not update VisualProgram: \(clickedProg)")
    }
    let (okClickDef, clickedDefCgOpt) = renderer.renderOffscreen(
        cameraBuffer: baseFrame.pb, overlay: ovProgClick,
        outputWidth: darkW, outputHeight: darkH, readbackImage: true,
        ringAlpha: 0.0, nowNsOverride: progT + 16_666_667
    )
    guard okClickDef, let clickedDefCg = clickedDefCgOpt else {
        return fail("program_phase clicked baseline render failed")
    }

    // 2. Verify Metal trail tint overrides directly in the rendered wake over black (inject
    //    `ovProgClick`, then advance to `ovProgShifted` so the trail glows unattenuated in the
    //    wake behind the moved object, subtracting the trails-off baseline to isolate pure trail RGB).
    let (goldOnlyProg, goldOnlyOvOpt, goldOnlyErr) = controller.applyProgramPatchSync(recordUndo: false) {
        $0.has_blend = true; $0.blend = 0.0
        $0.has_trails_tint = true; $0.trails_tint = UInt32(BARZ_MIRROR_TINT_GOLD)
        $0.has_trails_half_life_s = true; $0.trails_half_life_s = 1.2
    }
    guard goldOnlyErr == nil, let gp = goldOnlyProg, gp.trailsEnabled, gp.trailsTint == .gold else {
        return fail("program_phase gold trail patch failed: \(goldOnlyErr ?? "nil")")
    }
    guard let ovProgShifted = enqueueWithTime(shift2Pb, w: baseFrame.w, h: baseFrame.h, captureNs: progT + 40_000_000) else {
        return fail("program_phase shifted frame failed")
    }
    let ovForTint = goldOnlyOvOpt ?? ovProgClick
    // Baseline: trails OFF on `ovProgShifted` over black.
    controller.setTrailsForSelfTest(false)
    let (okTintOff, tintOffCgOpt) = renderer.renderOffscreen(
        cameraBuffer: blackPb, overlay: ovProgShifted,
        outputWidth: darkW, outputHeight: darkH, readbackImage: true,
        ringAlpha: 0.0, nowNsOverride: progT + 50_000_000
    )
    guard okTintOff, let tintOffCg = tintOffCgOpt else {
        return fail("program_phase trails-off tint baseline failed")
    }
    let tintOffCh = measureImageChannelMeans(tintOffCg)

    // Gold trail wake: inject `ovForTint`, then render `ovProgShifted`.
    let (_, _, goldReErr) = controller.applyProgramPatchSync(recordUndo: false) {
        $0.has_trails_enabled = true; $0.trails_enabled = true
        $0.has_trails_tint = true; $0.trails_tint = UInt32(BARZ_MIRROR_TINT_GOLD)
    }
    guard goldReErr == nil else { return fail("program_phase gold re-enable failed: \(goldReErr ?? "nil")") }
    renderer.resetTrailsForSelfTest()
    let (okGoldInj, _) = renderer.renderOffscreen(
        cameraBuffer: blackPb, overlay: ovForTint,
        outputWidth: darkW, outputHeight: darkH, readbackImage: false,
        ringAlpha: 0.0, nowNsOverride: progT + 60_000_000
    )
    let (okGoldWake, goldDarkCgOpt) = renderer.renderOffscreen(
        cameraBuffer: blackPb, overlay: ovProgShifted,
        outputWidth: darkW, outputHeight: darkH, readbackImage: true,
        ringAlpha: 0.0, nowNsOverride: progT + 76_666_667
    )
    guard okGoldInj, okGoldWake, let goldDarkCg = goldDarkCgOpt else {
        return fail("program_phase gold trail wake render failed")
    }
    let goldCh = measureImageChannelMeans(goldDarkCg)
    let goldDr = max(0.0, goldCh.r - tintOffCh.r)
    let goldDb = max(0.0, goldCh.b - tintOffCh.b)
    guard goldDr > 0.005, goldDr > goldDb * 1.8 else {
        return fail("gold trail wake did not render warm gold over baseline: dR=\(goldDr) dB=\(goldDb)")
    }

    // Cyan trail wake: same frames with `trails_tint = .cyan`.
    let (cyanOnlyProg, _, cyanOnlyErr) = controller.applyProgramPatchSync(recordUndo: false) {
        $0.has_trails_tint = true; $0.trails_tint = UInt32(BARZ_MIRROR_TINT_CYAN)
    }
    guard cyanOnlyErr == nil, let cp = cyanOnlyProg, cp.trailsTint == .cyan else {
        return fail("program_phase cyan trail patch failed: \(cyanOnlyErr ?? "nil")")
    }
    renderer.resetTrailsForSelfTest()
    let (okCyanInj, _) = renderer.renderOffscreen(
        cameraBuffer: blackPb, overlay: ovForTint,
        outputWidth: darkW, outputHeight: darkH, readbackImage: false,
        ringAlpha: 0.0, nowNsOverride: progT + 100_000_000
    )
    let (okCyanWake, cyanDarkCgOpt) = renderer.renderOffscreen(
        cameraBuffer: blackPb, overlay: ovProgShifted,
        outputWidth: darkW, outputHeight: darkH, readbackImage: true,
        ringAlpha: 0.0, nowNsOverride: progT + 116_666_667
    )
    guard okCyanInj, okCyanWake, let cyanDarkCg = cyanDarkCgOpt else {
        return fail("program_phase cyan trail wake render failed")
    }
    let cyanCh = measureImageChannelMeans(cyanDarkCg)
    let cyanDr = max(0.0, cyanCh.r - tintOffCh.r)
    let cyanDb = max(0.0, cyanCh.b - tintOffCh.b)
    guard cyanDb > 0.005, cyanDb > cyanDr * 1.8 else {
        return fail("cyan trail wake did not render cool cyan over baseline: dR=\(cyanDr) dB=\(cyanDb)")
    }

    // Re-step `baseFrame` so `latestOverlaySlot` is aligned with `baseFrame` before Undo/Reset cycle.
    guard let ovProgBaseAgain = enqueueWithTime(baseFrame.pb, w: baseFrame.w, h: baseFrame.h, captureNs: progT + 140_000_000) else {
        return fail("program_phase re-step baseFrame failed")
    }
    _ = ovProgBaseAgain

    // Restore back to clicked default (without touching undo stack) before testing Undo/Reset cycle.
    let (_, _, restoreErr) = controller.applyProgramPatchSync(recordUndo: false) {
        $0.has_blend = true; $0.blend = 0.55
        $0.has_trails_enabled = true; $0.trails_enabled = false
        $0.has_trails_tint = true; $0.trails_tint = UInt32(BARZ_MIRROR_TINT_SEMANTIC)
        $0.has_trails_half_life_s = true; $0.trails_half_life_s = 0.35
    }
    guard restoreErr == nil else {
        return fail("program_phase restore before undo test failed: \(restoreErr ?? "nil")")
    }
    let revBeforeHandEdit = renderer.program.controlRevision

    // 3. Hand edit via Rust VisualProgram (recorded for Undo): blend=0.0, gold trails (1.2s), cyan particles, dim=0.45.
    let (editedProgOpt, editedOvOpt, editErr) = controller.applyProgramPatchSync(recordUndo: true) {
        $0.has_blend = true; $0.blend = 0.0
        $0.has_dim_background = true; $0.dim_background = 0.45
        $0.has_trails_tint = true; $0.trails_tint = UInt32(BARZ_MIRROR_TINT_GOLD)
        $0.has_trails_half_life_s = true; $0.trails_half_life_s = 1.2
        $0.has_particles_tint = true; $0.particles_tint = UInt32(BARZ_MIRROR_TINT_CYAN)
    }
    guard editErr == nil, let editedProg = editedProgOpt,
          editedProg.controlRevision > revBeforeHandEdit,
          editedProg.blend == 0.0,
          abs(editedProg.dimBackground - 0.45) < 1e-4,
          editedProg.trailsEnabled, editedProg.trailsTint == .gold,
          abs(editedProg.trailsHalfLifeS - 1.2) < 1e-4,
          editedProg.particlesEnabled, editedProg.particlesTint == .cyan,
          editedProg.canUndo,
          renderer.program == editedProg
    else {
        return fail("program_phase hand edit state mismatch: err=\(editErr ?? "nil") prog=\(String(describing: editedProgOpt))")
    }
    let statusLive = editedProg.statusSummary(reduceMotion: false)
    guard statusLive.contains("Overlay 0%"), statusLive.contains("gold"), statusLive.contains("cyan") else {
        return fail("program_phase statusSummary unexpected: \(statusLive)")
    }

    // Render edited program over baseFrame (advancing 45 ticks so particles visibly populate).
    let ovEdited = editedOvOpt ?? controller.latestOverlaySlot.get() ?? ovProgClick
    renderer.resetTrailsForSelfTest()
    renderer.resetParticlesForSelfTest()
    var editedCgOpt: CGImage?
    for tickIdx in 0..<45 {
        let t = progT + 200_000_000 + UInt64(tickIdx) * 16_666_667
        let (okE, cg) = renderer.renderOffscreen(
            cameraBuffer: baseFrame.pb, overlay: ovEdited,
            outputWidth: darkW, outputHeight: darkH,
            readbackImage: (tickIdx == 44), ringAlpha: 0.0, nowNsOverride: t
        )
        guard okE else { return fail("program_phase edited render failed at tick \(tickIdx)") }
        if tickIdx == 44 { editedCgOpt = cg }
    }
    guard let editedCg = editedCgOpt else {
        return fail("program_phase edited CGImage readback returned nil")
    }
    let editVsClickDiff = measureImageMeanAbsDiff(editedCg, clickedDefCg)
    guard editVsClickDiff > 0.03 else {
        return fail("program_phase hand edit did not visibly change rendered picture: diff=\(editVsClickDiff)")
    }
    if let dirUrl = cutDirUrl {
        // Render full 1280x720 (`outW x outH`) snapshot of the edited program for visual review.
        let (okFullSnap, fullSnapCgOpt) = renderer.renderOffscreen(
            cameraBuffer: baseFrame.pb, overlay: ovEdited,
            outputWidth: outW, outputHeight: outH,
            readbackImage: true, ringAlpha: 0.0, nowNsOverride: progT + 200_000_000 + 45 * 16_666_667
        )
        guard okFullSnap, let fullSnapCg = fullSnapCgOpt else {
            return fail("program_phase 1280x720 snapshot render failed")
        }
        guard writePNG(fullSnapCg, to: dirUrl.appendingPathComponent("program-gold-trails-cyan-particles.png")) else {
            return fail("program_phase failed to write 1280x720 snapshot PNG")
        }
    }

    // 4. Reduce Motion honesty: status line states paused AND GPU matches effects-off exactly.
    let statusRM = editedProg.statusSummary(reduceMotion: true)
    guard statusRM.contains("Reduce Motion"), statusRM.contains("paused") else {
        return fail("Reduce Motion statusSummary is not honest: \(statusRM)")
    }
    controller.setReduceMotionForSelfTest(true)
    let (okRm, rmDarkCgOpt) = renderer.renderOffscreen(
        cameraBuffer: blackPb, overlay: ovEdited,
        outputWidth: darkW, outputHeight: darkH, readbackImage: true,
        ringAlpha: 0.0, nowNsOverride: progT + 1_200_000_000
    )
    guard okRm, let rmDarkCg = rmDarkCgOpt else {
        return fail("program_phase Reduce Motion dark render failed")
    }
    // Render the exact same frame with Reduce Motion off and effects explicitly off (non-undo).
    controller.setReduceMotionForSelfTest(false)
    let (_, _, tmpOffErr) = controller.applyProgramPatchSync(recordUndo: false) {
        $0.has_trails_enabled = true; $0.trails_enabled = false
        $0.has_particles_enabled = true; $0.particles_enabled = false
    }
    guard tmpOffErr == nil else { return fail("program_phase effects-off baseline failed: \(tmpOffErr ?? "nil")") }
    let (okRmBase, rmBaseCgOpt) = renderer.renderOffscreen(
        cameraBuffer: blackPb, overlay: ovEdited,
        outputWidth: darkW, outputHeight: darkH, readbackImage: true,
        ringAlpha: 0.0, nowNsOverride: progT + 1_220_000_000
    )
    guard okRmBase, let rmBaseCg = rmBaseCgOpt else {
        return fail("program_phase Reduce Motion baseline render failed")
    }
    let rmDiff = measureImageMeanAbsDiff(rmDarkCg, rmBaseCg)
    guard rmDiff < 1e-4 else {
        return fail("Reduce Motion did not pause effects on GPU: diff_vs_off=\(rmDiff)")
    }
    // Restore edited flags (non-undo) so Reset + Undo verify the exact edited state.
    let (reEditedOpt, _, reEditErr) = controller.applyProgramPatchSync(recordUndo: false) {
        $0.has_trails_enabled = true; $0.trails_enabled = true
        $0.has_particles_enabled = true; $0.particles_enabled = true
    }
    guard reEditErr == nil, let editedProgForReset = reEditedOpt else {
        return fail("program_phase re-enable after RM check failed: \(reEditErr ?? "nil")")
    }

    // 5. Reset via Rust VisualProgram -> defaults restored in controls AND in rendered picture.
    let (resetProgOpt, resetOvOpt, resetErr) = controller.resetProgramSync()
    guard resetErr == nil, let resetProg = resetProgOpt,
          resetProg.controlRevision > editedProgForReset.controlRevision,
          resetProg.viewMode == .overlay,
          abs(resetProg.blend - 0.55) < 1e-4,
          !resetProg.trailsEnabled, !resetProg.particlesEnabled,
          resetProg.targetKind == .none,
          resetProg.canUndo,
          renderer.program == resetProg,
          let ovAfterReset = resetOvOpt, !ovAfterReset.hasQuery
    else {
        return fail("program_phase reset state mismatch: err=\(resetErr ?? "nil") prog=\(String(describing: resetProgOpt))")
    }
    let (okResetDraw, resetCgOpt) = renderer.renderOffscreen(
        cameraBuffer: baseFrame.pb, overlay: ovAfterReset,
        outputWidth: darkW, outputHeight: darkH, readbackImage: true,
        ringAlpha: 0.0, nowNsOverride: progT + 1_300_000_000
    )
    guard okResetDraw, let resetCg = resetCgOpt else {
        return fail("program_phase post-reset render failed")
    }
    let resetVsBaseDiff = measureImageMeanAbsDiff(resetCg, baseDefCg)
    guard resetVsBaseDiff < 0.003 else {
        return fail("program_phase post-reset picture did not return to default: diff=\(resetVsBaseDiff)")
    }

    // 6. Undo after Reset -> restores edited gold/cyan program AND exact prior query in controls AND picture.
    let (didUndo1, undo1ProgOpt, undo1OvOpt, undo1Err) = controller.undoProgramSync()
    guard undo1Err == nil, didUndo1, let undo1Prog = undo1ProgOpt,
          undo1Prog.controlRevision > resetProg.controlRevision,
          undo1Prog.blend == 0.0,
          undo1Prog.trailsEnabled, undo1Prog.trailsTint == .gold,
          abs(undo1Prog.trailsHalfLifeS - 1.2) < 1e-4,
          undo1Prog.particlesEnabled, undo1Prog.particlesTint == .cyan,
          undo1Prog.targetKind == .currentClick,
          renderer.program == undo1Prog,
          let ovAfterUndo1 = undo1OvOpt, ovAfterUndo1.hasQuery
    else {
        return fail("program_phase undo-after-reset mismatch: err=\(undo1Err ?? "nil") did=\(didUndo1) prog=\(String(describing: undo1ProgOpt))")
    }
    renderer.resetTrailsForSelfTest()
    renderer.resetParticlesForSelfTest()
    var undo1CgOpt: CGImage?
    for tickIdx in 0..<45 {
        let t = progT + 1_500_000_000 + UInt64(tickIdx) * 16_666_667
        let (okU1, cg) = renderer.renderOffscreen(
            cameraBuffer: baseFrame.pb, overlay: ovAfterUndo1,
            outputWidth: darkW, outputHeight: darkH,
            readbackImage: (tickIdx == 44), ringAlpha: 0.0, nowNsOverride: t
        )
        guard okU1 else { return fail("program_phase post-undo1 render failed at tick \(tickIdx)") }
        if tickIdx == 44 { undo1CgOpt = cg }
    }
    guard let undo1Cg = undo1CgOpt else {
        return fail("program_phase post-undo1 CGImage readback returned nil")
    }
    let undo1VsResetDiff = measureImageMeanAbsDiff(undo1Cg, resetCg)
    guard undo1VsResetDiff > 0.03 else {
        return fail("program_phase undo-after-reset did not visibly restore edited picture: diff=\(undo1VsResetDiff)")
    }

    // 7. Second Undo -> reverts hand edit back to clicked default in controls AND rendered picture.
    let (didUndo2, undo2ProgOpt, undo2OvOpt, undo2Err) = controller.undoProgramSync()
    guard undo2Err == nil, didUndo2, let undo2Prog = undo2ProgOpt,
          undo2Prog.controlRevision > undo1Prog.controlRevision,
          abs(undo2Prog.blend - 0.55) < 1e-4,
          !undo2Prog.trailsEnabled, !undo2Prog.particlesEnabled,
          undo2Prog.targetKind == .currentClick,
          renderer.program == undo2Prog
    else {
        return fail("program_phase second undo mismatch: err=\(undo2Err ?? "nil") did=\(didUndo2) prog=\(String(describing: undo2ProgOpt))")
    }
    let ovAfterUndo2 = undo2OvOpt ?? controller.latestOverlaySlot.get() ?? ovProgClick
    let (okU2, undo2CgOpt) = renderer.renderOffscreen(
        cameraBuffer: baseFrame.pb, overlay: ovAfterUndo2,
        outputWidth: darkW, outputHeight: darkH, readbackImage: true,
        ringAlpha: 0.0, nowNsOverride: progT + 2_500_000_000
    )
    guard okU2, let undo2Cg = undo2CgOpt else {
        return fail("program_phase post-undo2 render failed")
    }
    let undo2VsClickDiff = measureImageMeanAbsDiff(undo2Cg, clickedDefCg)
    guard undo2VsClickDiff < 0.003 else {
        return fail("program_phase second undo picture did not match clicked default: diff=\(undo2VsClickDiff)")
    }
    if let err = verifyAndResetRenderStats("program_phase") {
        return fail(err)
    }
    print(String(
        format: "program_check: gold_wake=(dR=%.3f,dB=%.3f) cyan_wake=(dR=%.3f,dB=%.3f) edit_diff=%.3f reset_diff=%.4f undo_restore_diff=%.3f undo2_click_diff=%.4f reduce_motion_diff=%.5f",
        goldDr, goldDb, cyanDr, cyanDb, editVsClickDiff, resetVsBaseDiff, undo1VsResetDiff, undo2VsClickDiff, rmDiff
    ))

    // --- Phase 2e: Commit B — Chat coordination, superseding, cancellation, undo isolation ---
    do {
        let (chatResetProg, _, chatResetErr) = controller.resetProgramSync()
        guard chatResetErr == nil, let baseProg = chatResetProg else {
            return fail("chat_phase initial reset failed: \(chatResetErr ?? "nil")")
        }

        // 1. Late A after B submitted at the same revision -> A superseded, B applies and bumps rev.
        guard let snapA = controller.beginChatRequestSync(),
              let snapB = controller.beginChatRequestSync(),
              snapA.submit_revision == baseProg.controlRevision,
              snapB.submit_revision == baseProg.controlRevision,
              snapB.request_id > snapA.request_id
        else {
            return fail("chat_phase beginChatRequestSync failed for A/B at same revision")
        }
        var actGold = BarzMirrorChatAction()
        actGold.kind = UInt32(BARZ_MIRROR_CHAT_ACTION_SET_PROGRAM)
        actGold.patch.has_trails_tint = true
        actGold.patch.trails_tint = UInt32(BARZ_MIRROR_TINT_GOLD)
        let resA = controller.commitChatActionSync(
            requestId: snapA.request_id, submitRevision: snapA.submit_revision, action: actGold
        )
        guard !resA.ok, resA.status == BARZ_MIRROR_CHAT_COMMIT_SUPERSEDED else {
            return fail("chat_phase late A was not rejected as SUPERSEDED: ok=\(resA.ok) status=\(resA.status)")
        }

        var actCyan = BarzMirrorChatAction()
        actCyan.kind = UInt32(BARZ_MIRROR_CHAT_ACTION_SET_PROGRAM)
        actCyan.patch.has_trails_tint = true
        actCyan.patch.trails_tint = UInt32(BARZ_MIRROR_TINT_CYAN)
        let resB = controller.commitChatActionSync(
            requestId: snapB.request_id, submitRevision: snapB.submit_revision, action: actCyan
        )
        guard resB.ok, resB.status == BARZ_MIRROR_CHAT_COMMIT_APPLIED,
              let progB = resB.program,
              progB.controlRevision > snapB.submit_revision,
              progB.trailsEnabled, progB.trailsTint == .cyan,
              renderer.program == progB
        else {
            return fail("chat_phase B commit failed: ok=\(resB.ok) status=\(resB.status) prog=\(String(describing: resB.program))")
        }

        // 2. Stale revision after hand edit -> STALE_REVISION, hand edit preserved.
        guard let snapC = controller.beginChatRequestSync() else {
            return fail("chat_phase begin C failed")
        }
        let (handProgOpt, _, handErr) = controller.applyProgramPatchSync(recordUndo: true) {
            $0.has_blend = true
            $0.blend = 0.25
        }
        guard handErr == nil, let handProg = handProgOpt, handProg.controlRevision > snapC.submit_revision else {
            return fail("chat_phase hand edit failed: \(handErr ?? "nil")")
        }
        var actBlend90 = BarzMirrorChatAction()
        actBlend90.kind = UInt32(BARZ_MIRROR_CHAT_ACTION_SET_PROGRAM)
        actBlend90.patch.has_blend = true
        actBlend90.patch.blend = 0.90
        let resC = controller.commitChatActionSync(
            requestId: snapC.request_id, submitRevision: snapC.submit_revision, action: actBlend90
        )
        guard !resC.ok, resC.status == BARZ_MIRROR_CHAT_COMMIT_STALE_REVISION,
              abs(renderer.program.blend - 0.25) < 1e-4
        else {
            return fail("chat_phase stale C was not rejected: ok=\(resC.ok) status=\(resC.status) blend=\(renderer.program.blend)")
        }

        // 3. Cancel before commit (e.g. during loading) -> cancel token trips and commit is SUPERSEDED.
        guard let snapD = controller.beginChatRequestSync() else {
            return fail("chat_phase begin D failed")
        }
        controller.cancelChatRequestSync(snapD.request_id)
        guard controller.isChatCancelledSync(snapD.request_id) else {
            return fail("chat_phase cancel token did not mark D cancelled")
        }
        var actReset = BarzMirrorChatAction()
        actReset.kind = UInt32(BARZ_MIRROR_CHAT_ACTION_RESET)
        let resD = controller.commitChatActionSync(
            requestId: snapD.request_id, submitRevision: snapD.submit_revision, action: actReset
        )
        guard !resD.ok, resD.status == BARZ_MIRROR_CHAT_COMMIT_SUPERSEDED else {
            return fail("chat_phase cancelled D was not rejected as SUPERSEDED: status=\(resD.status)")
        }

        // 4. Hand <-> Chat Undo coalescing isolation (both directions within 1 s).
        _ = controller.resetProgramSync() // blend = 0.55
        let (_, _, eH1) = controller.applyProgramPatchSync(recordUndo: true) {
            $0.has_blend = true
            $0.blend = 0.40
        }
        guard eH1 == nil, let snapChat1 = controller.beginChatRequestSync() else {
            return fail("chat_phase hand->chat setup failed")
        }
        var actBlend20 = BarzMirrorChatAction()
        actBlend20.kind = UInt32(BARZ_MIRROR_CHAT_ACTION_SET_PROGRAM)
        actBlend20.patch.has_blend = true
        actBlend20.patch.blend = 0.20
        let resChat1 = controller.commitChatActionSync(
            requestId: snapChat1.request_id, submitRevision: snapChat1.submit_revision, action: actBlend20
        )
        guard resChat1.ok, abs((resChat1.program?.blend ?? 0) - 0.20) < 1e-4 else {
            return fail("chat_phase hand->chat commit failed")
        }
        let (u1Ok, u1Prog, _, u1Err) = controller.undoProgramSync()
        let (u2Ok, u2Prog, _, u2Err) = controller.undoProgramSync()
        guard u1Err == nil, u1Ok, abs((u1Prog?.blend ?? 0) - 0.40) < 1e-4,
              u2Err == nil, u2Ok, abs((u2Prog?.blend ?? 0) - 0.55) < 1e-4
        else {
            return fail("chat_phase hand->chat undo coalesced unexpectedly: u1=\(String(describing: u1Prog?.blend)) u2=\(String(describing: u2Prog?.blend))")
        }

        // Reverse direction: Chat -> Hand within 1 s.
        guard let snapChat2 = controller.beginChatRequestSync() else {
            return fail("chat_phase chat->hand setup failed")
        }
        var actBlend25 = BarzMirrorChatAction()
        actBlend25.kind = UInt32(BARZ_MIRROR_CHAT_ACTION_SET_PROGRAM)
        actBlend25.patch.has_blend = true
        actBlend25.patch.blend = 0.25
        let resChat2 = controller.commitChatActionSync(
            requestId: snapChat2.request_id, submitRevision: snapChat2.submit_revision, action: actBlend25
        )
        guard resChat2.ok else { return fail("chat_phase chat->hand chat commit failed") }
        let (_, _, eH2) = controller.applyProgramPatchSync(recordUndo: true) {
            $0.has_blend = true
            $0.blend = 0.80
        }
        guard eH2 == nil else { return fail("chat_phase chat->hand hand edit failed") }
        let (u3Ok, u3Prog, _, u3Err) = controller.undoProgramSync()
        let (u4Ok, u4Prog, _, u4Err) = controller.undoProgramSync()
        guard u3Err == nil, u3Ok, abs((u3Prog?.blend ?? 0) - 0.25) < 1e-4,
              u4Err == nil, u4Ok, abs((u4Prog?.blend ?? 0) - 0.55) < 1e-4
        else {
            return fail("chat_phase chat->hand undo coalesced unexpectedly: u3=\(String(describing: u3Prog?.blend)) u4=\(String(describing: u4Prog?.blend))")
        }

        // 5. Controlled queue-order tests through the real `sendChatMessage` / `cancelChatRequest`
        //    / `newChat` path (Astra #1 & #2, Lander #1, #2, #6, #7, #8).
        func pumpMain(timeoutSec: Double = 2.0, until done: () -> Bool) -> Bool {
            let deadline = Date().addingTimeInterval(timeoutSec)
            while !done() && Date() < deadline {
                RunLoop.main.run(mode: .default, before: Date().addingTimeInterval(0.005))
            }
            return done()
        }

        // 5a. Cancel pressed AFTER decode finished while `inferenceWorker` is held so the commit
        //     block is already queued ahead of Cancel's engine-side call: atomic watermark on
        //     `inferenceWorker` must block the commit, discard the pending turn, and show "Cancelled".
        _ = controller.resetProgramSync()
        controller.newChat()
        controller.resetChatTestCountersForSelfTest()
        let decodeEntered = DispatchSemaphore(value: 0)
        let allowDecodeReturn = DispatchSemaphore(value: 0)
        controller.chatTurnRunnerOverrideForSelfTest = { snap, _ in
            decodeEntered.signal()
            allowDecodeReturn.wait()
            var res = BarzMirrorChatTurnResult()
            res.request_id = snap.request_id
            res.action.kind = UInt32(BARZ_MIRROR_CHAT_ACTION_SET_PROGRAM)
            res.action.patch.has_trails_tint = true
            res.action.patch.trails_tint = UInt32(BARZ_MIRROR_TINT_GOLD)
            res.tool_calls = 1
            res.total_ms = 12.0
            return (Int32(BARZ_MIRROR_CHAT_TURN_OK), res, "Gold trails enabled.", "trails_enabled=true", "")
        }
        controller.sendChatMessage("make trails gold")
        guard controller.chatActivity.isBusy, controller.chatMessages.count == 1 else {
            return fail("chat_phase 5a sendChatMessage did not mark busy synchronously")
        }
        // Strict one-request-at-a-time: a second Send while busy is ignored.
        controller.sendChatMessage("ignored while busy")
        guard controller.chatMessages.count == 1 else {
            return fail("chat_phase 5a second sendChatMessage while busy was not ignored")
        }
        decodeEntered.wait()
        // Hold inferenceWorker so the queued commit sits ahead of Cancel's engine call.
        let workerHeld = DispatchSemaphore(value: 0)
        let releaseWorker = DispatchSemaphore(value: 0)
        controller.enqueueWorkerTask {
            workerHeld.signal()
            releaseWorker.wait()
        }
        workerHeld.wait()
        // Finish mock decode -> commit block is now queued onto the held inferenceWorker.
        allowDecodeReturn.signal()
        controller.flushChatWorkerSync()
        // Press Cancel while inferenceWorker is still held (engine cancel queues behind commit).
        controller.cancelChatRequest()
        guard controller.chatActivity.isCancelling else {
            return fail("chat_phase 5a cancelChatRequest did not enter .cancelling state")
        }
        releaseWorker.signal()
        controller.flushWorkerSync()
        controller.flushChatWorkerSync()
        guard pumpMain(until: { !controller.chatActivity.isBusy }) else {
            return fail("chat_phase 5a UI never returned to .idle after late cancel")
        }
        guard !renderer.program.trailsEnabled,
              controller.chatDiscardCountForSelfTest >= 1,
              controller.chatAcceptCountForSelfTest == 0,
              controller.chatMessages.last?.role == .status,
              controller.chatMessages.last?.text == "Cancelled"
        else {
            return fail("chat_phase 5a late cancel lost to queued commit: trails=\(renderer.program.trailsEnabled) discards=\(controller.chatDiscardCountForSelfTest) accepts=\(controller.chatAcceptCountForSelfTest) last=\(String(describing: controller.chatMessages.last))")
        }

        // 5b. Send followed immediately by New Chat while `begin_request` is still queued on a
        //     held inferenceWorker: New Chat must cancel the queued send so it never mutates the
        //     mirror and never writes into the new transcript.
        _ = controller.resetProgramSync()
        controller.newChat()
        controller.resetChatTestCountersForSelfTest()
        var mockRunnerCalled = false
        controller.chatTurnRunnerOverrideForSelfTest = { snap, _ in
            mockRunnerCalled = true
            var res = BarzMirrorChatTurnResult()
            res.request_id = snap.request_id
            res.action.kind = UInt32(BARZ_MIRROR_CHAT_ACTION_SET_PROGRAM)
            res.action.patch.has_trails_tint = true
            res.action.patch.trails_tint = UInt32(BARZ_MIRROR_TINT_CYAN)
            return (Int32(BARZ_MIRROR_CHAT_TURN_OK), res, "Cyan trails.", "", "")
        }
        let hold2 = DispatchSemaphore(value: 0)
        let release2 = DispatchSemaphore(value: 0)
        controller.enqueueWorkerTask {
            hold2.signal()
            release2.wait()
        }
        hold2.wait()
        controller.sendChatMessage("cyan trails before new chat")
        controller.newChat()
        release2.signal()
        controller.flushWorkerSync()
        controller.flushChatWorkerSync()
        _ = pumpMain(timeoutSec: 0.05, until: { false })
        guard !mockRunnerCalled,
              !renderer.program.trailsEnabled,
              controller.chatMessages.isEmpty,
              controller.chatActivity == .idle
        else {
            return fail("chat_phase 5b immediate New Chat let queued Send run or leak: called=\(mockRunnerCalled) trails=\(renderer.program.trailsEnabled) msgs=\(controller.chatMessages.count)")
        }

        // 5c. Closing (`stopSync`) resets `chatModelLoaded` and `chatActivity`, and reopening the
        //     DINOv3 engine after cancelled requests allocates fresh higher request IDs so chat
        //     commits cleanly instead of failing as cancelled.
        controller.chatModelLoaded = true
        controller.stopSync()
        guard !controller.chatModelLoaded, controller.chatActivity == .idle else {
            return fail("chat_phase 5c stopSync did not reset chatModelLoaded/chatActivity")
        }
        if let reopenErr = controller.openWeightsForSelfTest(dir: weightsDir) {
            return fail("chat_phase 5c reopen engine failed: \(reopenErr)")
        }
        controller.chatTurnRunnerOverrideForSelfTest = { snap, _ in
            var res = BarzMirrorChatTurnResult()
            res.request_id = snap.request_id
            res.action.kind = UInt32(BARZ_MIRROR_CHAT_ACTION_SET_PROGRAM)
            res.action.patch.has_trails_tint = true
            res.action.patch.trails_tint = UInt32(BARZ_MIRROR_TINT_GOLD)
            res.tool_calls = 1
            res.total_ms = 8.0
            return (Int32(BARZ_MIRROR_CHAT_TURN_OK), res, "Gold trails after reopen.", "trails_enabled=true", "")
        }
        controller.sendChatMessage("gold trails after reopen")
        controller.flushWorkerSync()
        controller.flushChatWorkerSync()
        controller.flushWorkerSync()
        controller.flushChatWorkerSync()
        guard pumpMain(until: { !controller.chatActivity.isBusy }) else {
            return fail("chat_phase 5c reopened chat never became idle")
        }
        guard renderer.program.trailsEnabled, renderer.program.trailsTint == .gold,
              controller.chatMessages.last?.role == .assistant,
              controller.chatMessages.last?.appliedRevision != nil
        else {
            return fail("chat_phase 5c reopened engine failed to chat: trails=\(renderer.program.trailsEnabled) tint=\(renderer.program.trailsTint) last=\(String(describing: controller.chatMessages.last))")
        }
        controller.chatTurnRunnerOverrideForSelfTest = nil
        controller.newChat()

        // 5d. Releasing the last strong reference to `MirrorController` from inside its own
        //     `inferenceWorker`, `detailWorker`, AND `chatWorker` must complete `deinit`
        //     without self-wait deadlock (bounded 2 s wait each).
        for workerName in ["inferenceWorker", "detailWorker", "chatWorker"] {
            let deinitDone = DispatchSemaphore(value: 0)
            let dropScheduled = DispatchSemaphore(value: 0)
            do {
                var transient: MirrorController? = MirrorController(explicitWeightsArg: nil)
                transient?.onDeinitForSelfTest = {
                    deinitDone.signal()
                }
                let captured = transient!
                let dropBlock: () -> Void = {
                    // Hold the last strong reference until the outer scope releases it, then drop
                    // `captured` right here on the worker thread itself.
                    dropScheduled.wait()
                    _ = captured
                }
                if workerName == "inferenceWorker" {
                    captured.enqueueWorkerTask(dropBlock)
                } else if workerName == "detailWorker" {
                    captured.enqueueDetailWorkerTask(dropBlock)
                } else {
                    captured.enqueueChatWorkerTask(dropBlock)
                }
                transient = nil
            }
            dropScheduled.signal()
            let waited = deinitDone.wait(timeout: .now() + .seconds(2))
            guard waited == .success else {
                return fail("chat_phase 5d MirrorController deinit deadlocked when last reference dropped on \(workerName)")
            }
        }

        // 5e. `stop()` during an in-flight `chatWorker` load publishes `chatModelLoaded = false`
        //     in FIFO worker order AFTER the late load's `true` so `chatModelLoaded` settles false.
        let fakeLoadEntered = DispatchSemaphore(value: 0)
        let allowFakeLoadDone = DispatchSemaphore(value: 0)
        controller.enqueueChatWorkerTask { [weak controller] in
            fakeLoadEntered.signal()
            allowFakeLoadDone.wait()
            DispatchQueue.main.async {
                controller?.chatModelLoaded = true
            }
        }
        fakeLoadEntered.wait()
        controller.stop()
        allowFakeLoadDone.signal()
        controller.flushChatWorkerSync()
        controller.flushWorkerSync()
        _ = pumpMain(timeoutSec: 0.1, until: { false })
        guard !controller.chatModelLoaded else {
            return fail("chat_phase 5e stop() during chatWorker load left chatModelLoaded == true")
        }
        if let reopenErr2 = controller.openWeightsForSelfTest(dir: weightsDir) {
            return fail("chat_phase 5e reopen after stop() failed: \(reopenErr2)")
        }

        // 6. Optional live Gemma 4 E2B MLX 4-bit turn when `--chat-weights <dir>` is supplied.
        var liveChatNote = "skipped (no --chat-weights)"
        if let chatDir = args.chatWeightsDir {
            if let openErr = controller.openChatModelSync(dir: chatDir) {
                return fail("chat_phase live E2B open failed: \(openErr)")
            }
            defer { controller.closeChatModelSync() }
            _ = controller.resetProgramSync()
            guard let snapLive1 = controller.beginChatRequestSync() else {
                return fail("chat_phase live begin 1 failed")
            }
            let turn1 = controller.runChatTurnSync(snapshot: snapLive1, userText: "make the trails gold")
            guard turn1.code == BARZ_MIRROR_CHAT_TURN_OK,
                  turn1.result.action.kind == BARZ_MIRROR_CHAT_ACTION_SET_PROGRAM
            else {
                return fail("chat_phase live turn 1 failed: code=\(turn1.code) kind=\(turn1.result.action.kind) err=\(turn1.error) reply=\(turn1.reply)")
            }
            let c1 = controller.commitChatActionSync(
                requestId: snapLive1.request_id, submitRevision: snapLive1.submit_revision, action: turn1.result.action
            )
            guard c1.ok, let p1 = c1.program, p1.trailsEnabled, p1.trailsTint == .gold,
                  p1.controlRevision > snapLive1.submit_revision
            else {
                return fail("chat_phase live commit 1 failed: status=\(c1.status) prog=\(String(describing: c1.program))")
            }
            guard controller.acceptChatTurnSync(snapLive1.request_id),
                  controller.chatRetainedTurnsSync() == 1
            else {
                return fail("chat_phase live accept 1 did not retain turn")
            }

            // Pre-cancelled turn must return CANCELLED and leave retained turns untouched.
            guard let snapLiveCancel = controller.beginChatRequestSync() else {
                return fail("chat_phase live cancel begin failed")
            }
            controller.cancelChatRequestSync(snapLiveCancel.request_id)
            let turnCancel = controller.runChatTurnSync(snapshot: snapLiveCancel, userText: "reset everything")
            guard turnCancel.code == BARZ_MIRROR_CHAT_TURN_CANCELLED,
                  controller.chatRetainedTurnsSync() == 1
            else {
                return fail("chat_phase live cancel failed: code=\(turnCancel.code) retained=\(controller.chatRetainedTurnsSync())")
            }

            // Live undo turn restores trails=false.
            guard let snapLive2 = controller.beginChatRequestSync() else {
                return fail("chat_phase live begin 2 failed")
            }
            let turn2 = controller.runChatTurnSync(snapshot: snapLive2, userText: "undo")
            guard turn2.code == BARZ_MIRROR_CHAT_TURN_OK else {
                return fail("chat_phase live turn 2 (undo) failed: code=\(turn2.code) err=\(turn2.error)")
            }
            let c2 = controller.commitChatActionSync(
                requestId: snapLive2.request_id, submitRevision: snapLive2.submit_revision, action: turn2.result.action
            )
            guard c2.ok, let p2 = c2.program, !p2.trailsEnabled else {
                return fail("chat_phase live undo commit failed: status=\(c2.status) prog=\(String(describing: c2.program))")
            }
            _ = controller.acceptChatTurnSync(snapLive2.request_id)
            controller.clearChatHistorySync()
            guard controller.chatRetainedTurnsSync() == 0 else {
                return fail("chat_phase clearChatHistorySync did not clear retained turns")
            }
            liveChatNote = String(
                format: "ok (turn1=%.0fms pre=%.0fms dec=%.0fms, turn2=%.0fms, cancel_retained=1, cleared=0)",
                turn1.result.total_ms, turn1.result.prefill_ms, turn1.result.decode_ms, turn2.result.total_ms
            )
        }
        print("chat_check: superseded=ok stale_rev=ok cancel_prestart=ok hand_chat_undo_isolation=ok late_cancel_commit=ok new_chat_queued=ok reopen_chat=ok live_e2b=\(liveChatNote)")
    }

    // --- Phase 2d: LiftFeat Detail particle pull (synthetic GPU shader + live LiftFeat worker) ---
    do {
        // Helper: synthetic vertical detail ridge gradient on a `w × h` grid pulling toward `ridgeU`.
        func makeRidgeGrad(w: Int, h: Int, ridgeU: Float, sigmaU: Float = 0.08) -> [Float] {
            var out = [Float](repeating: 0.0, count: w * h * 2)
            for y in 0..<h {
                let edgeY = min(y, h - 1 - y)
                for x in 0..<w {
                    let edgeX = min(x, w - 1 - x)
                    if min(edgeX, edgeY) <= 2 { continue }
                    let u = (Float(x) + 0.5) / Float(w)
                    let d = ridgeU - u
                    let wgt = exp(-0.5 * (d / sigmaU) * (d / sigmaU))
                    let mag = min(1.0, abs(d) / (sigmaU * 0.5)) * wgt
                    out[(y * w + x) * 2] = d >= 0 ? mag : -mag
                    out[(y * w + x) * 2 + 1] = 0.0
                }
            }
            return out
        }

        // Helper: synthetic BGRA image with a high-contrast textured stripe at `stripeU` (for real
        // LiftFeat landscape & portrait orientation verification).
        func makeTexturedStripeBuffer(width: Int, height: Int, stripeU: Float) -> CVPixelBuffer? {
            var pbOpt: CVPixelBuffer?
            let attrs: [CFString: Any] = [
                kCVPixelBufferCGImageCompatibilityKey: true,
                kCVPixelBufferCGBitmapContextCompatibilityKey: true,
                kCVPixelBufferMetalCompatibilityKey: true,
                kCVPixelBufferIOSurfacePropertiesKey: [:] as [String: Any],
            ]
            guard CVPixelBufferCreate(
                kCFAllocatorDefault, width, height, kCVPixelFormatType_32BGRA, attrs as CFDictionary, &pbOpt
            ) == kCVReturnSuccess, let pb = pbOpt else { return nil }
            CVPixelBufferLockBaseAddress(pb, [])
            defer { CVPixelBufferUnlockBaseAddress(pb, []) }
            guard let base = CVPixelBufferGetBaseAddress(pb) else { return nil }
            let strideBytes = CVPixelBufferGetBytesPerRow(pb)
            let sx = Int(Float(width) * stripeU)
            let halfW = max(12, width / 20)
            for y in 0..<height {
                let row = base.advanced(by: y * strideBytes).assumingMemoryBound(to: UInt8.self)
                for x in 0..<width {
                    let inStripe = abs(x - sx) <= halfW && y >= height / 6 && y <= (5 * height) / 6
                    // Sharp checkerboard inside the stripe gives LiftFeat dense keypoints there;
                    // smooth flat mid-grey elsewhere gives near-zero heatmap.
                    let val: UInt8 = inStripe ? (((x / 6 + y / 6) % 2 == 0) ? 245 : 15) : 120
                    row[x * 4] = val
                    row[x * 4 + 1] = val
                    row[x * 4 + 2] = val
                    row[x * 4 + 3] = 255
                }
            }
            return pb
        }

        // D1. Flat-topped region [0.15, 0.85]^2 + sharp ridge at u = 0.65:
        //     detailPull == 0 must match no-detail identically; detailPull == 0.8 must gather
        //     measurably more particles on the ridge while preserving broad spread (no collapse).
        let (sw, sh) = (32, 24)
        var flatSim = [UInt8](repeating: 0, count: sw * sh)
        for y in 0..<sh {
            let v = (Float(y) + 0.5) / Float(sh)
            for x in 0..<sw {
                let u = (Float(x) + 0.5) / Float(sw)
                if u >= 0.15 && u <= 0.85 && v >= 0.15 && v <= 0.85 {
                    flatSim[y * sw + x] = 230
                }
            }
        }
        let ridge65 = makeRidgeGrad(w: 80, h: 60, ridgeU: 0.65)
        guard renderer.stepSyntheticParticlesForSelfTest(
            simValues: flatSim, width: sw, height: sh, peakSim: 0.88,
            ticks: 90, dtSec: 1.0 / 60.0, resetFirst: true, hasQuery: true,
            seedSalt: 0xD100_0001, detailGradXY: nil, detailPull: 0.0
        ) else { return fail("detail_phase D1 zero-detail step failed") }
        let baseRidge = renderer.readParticleBoxStatsForSelfTest(uMin: 0.57, uMax: 0.73, vMin: 0.15, vMax: 0.85)

        guard renderer.stepSyntheticParticlesForSelfTest(
            simValues: flatSim, width: sw, height: sh, peakSim: 0.88,
            ticks: 90, dtSec: 1.0 / 60.0, resetFirst: true, hasQuery: true,
            seedSalt: 0xD100_0001, detailGradXY: ridge65, detailWidth: 80, detailHeight: 60, detailPull: 0.0
        ) else { return fail("detail_phase D1 detailPull=0 parity step failed") }
        let zeroPullRidge = renderer.readParticleBoxStatsForSelfTest(uMin: 0.57, uMax: 0.73, vMin: 0.15, vMax: 0.85)
        guard zeroPullRidge.count == baseRidge.count,
              abs(zeroPullRidge.meanU - baseRidge.meanU) < 1e-6,
              abs(zeroPullRidge.meanV - baseRidge.meanV) < 1e-6
        else {
            return fail("detail_phase D1 detailPull=0 diverged from region-only particles: \(zeroPullRidge) vs \(baseRidge)")
        }

        guard renderer.stepSyntheticParticlesForSelfTest(
            simValues: flatSim, width: sw, height: sh, peakSim: 0.88,
            ticks: 90, dtSec: 1.0 / 60.0, resetFirst: true, hasQuery: true,
            seedSalt: 0xD100_0001, detailGradXY: ridge65, detailWidth: 80, detailHeight: 60, detailPull: 0.8
        ) else { return fail("detail_phase D1 detailPull=0.8 step failed") }
        let pulledRidge = renderer.readParticleBoxStatsForSelfTest(uMin: 0.57, uMax: 0.73, vMin: 0.15, vMax: 0.85)
        let pulledGrid = renderer.readParticleRegionGridForSelfTest(
            uMin: 0.18, uMax: 0.82, vMin: 0.18, vMax: 0.82, cols: 4, rows: 4
        )
        guard pulledRidge.nanCount == 0, pulledRidge.oobCount == 0,
              pulledRidge.count > Int(Double(baseRidge.count) * 1.25),
              pulledGrid.occupiedCells >= 14,
              pulledGrid.maxToFairRatio < 3.2
        else {
            return fail("detail_phase D1 ridge pull/spread failed: ridgeCount=\(pulledRidge.count) (base=\(baseRidge.count)) occ=\(pulledGrid.occupiedCells)/16 ratio=\(String(format: "%.2f", pulledGrid.maxToFairRatio))")
        }

        // D2. Moving ridge tracking with 30 Hz and 15 Hz detail-field updates on a 60 Hz display
        //     clock (`dt = 1/60 s`): settle on a ridge at u=0.30, sweep smoothly to u=0.70 over
        //     2.0 s (0.20 UV/s) + 0.5 s settle, and verify the particle enrichment leaves
        //     [0.22, 0.38] and follows the moving ridge to [0.62, 0.78] at both update cadences.
        for (rateLabel, sweepUpdates, ticksPerUpdate) in [
            ("30Hz", 60, 2),
            ("15Hz", 30, 4),
        ] {
            let startGrad = makeRidgeGrad(w: 80, h: 60, ridgeU: 0.30)
            guard renderer.stepSyntheticParticlesForSelfTest(
                simValues: flatSim, width: sw, height: sh, peakSim: 0.88,
                ticks: 60, dtSec: 1.0 / 60.0, resetFirst: true, hasQuery: true,
                seedSalt: 0xD200_0002, detailGradXY: startGrad, detailWidth: 80, detailHeight: 60, detailPull: 0.85
            ) else { return fail("detail_phase D2 \(rateLabel) init failed") }
            let startLeft = renderer.readParticleBoxStatsForSelfTest(uMin: 0.22, uMax: 0.38, vMin: 0.15, vMax: 0.85)
            let startRight = renderer.readParticleBoxStatsForSelfTest(uMin: 0.62, uMax: 0.78, vMin: 0.15, vMax: 0.85)
            guard startLeft.count > Int(Double(startRight.count) * 1.25) else {
                return fail("detail_phase D2 \(rateLabel) initial ridge at 0.30 not enriched: left=\(startLeft.count) right=\(startRight.count)")
            }
            for k in 1...sweepUpdates {
                let uNow: Float = 0.30 + 0.40 * (Float(k) / Float(sweepUpdates))
                let gNow = makeRidgeGrad(w: 80, h: 60, ridgeU: uNow)
                guard renderer.stepSyntheticParticlesForSelfTest(
                    simValues: flatSim, width: sw, height: sh, peakSim: 0.88,
                    ticks: ticksPerUpdate, dtSec: 1.0 / 60.0, resetFirst: false, hasQuery: true,
                    seedSalt: 0xD200_0002, detailGradXY: gNow, detailWidth: 80, detailHeight: 60, detailPull: 0.85
                ) else { return fail("detail_phase D2 \(rateLabel) step \(k) failed") }
            }
            let endGrad = makeRidgeGrad(w: 80, h: 60, ridgeU: 0.70)
            guard renderer.stepSyntheticParticlesForSelfTest(
                simValues: flatSim, width: sw, height: sh, peakSim: 0.88,
                ticks: 30, dtSec: 1.0 / 60.0, resetFirst: false, hasQuery: true,
                seedSalt: 0xD200_0002, detailGradXY: endGrad, detailWidth: 80, detailHeight: 60, detailPull: 0.85
            ) else { return fail("detail_phase D2 \(rateLabel) settle failed") }
            let endLeft = renderer.readParticleBoxStatsForSelfTest(uMin: 0.22, uMax: 0.38, vMin: 0.15, vMax: 0.85)
            let endRight = renderer.readParticleBoxStatsForSelfTest(uMin: 0.62, uMax: 0.78, vMin: 0.15, vMax: 0.85)
            guard endLeft.nanCount == 0, endLeft.oobCount == 0,
                  endRight.count > Int(Double(endLeft.count) * 1.25),
                  endRight.count > Int(Double(startRight.count) * 1.25),
                  endLeft.count < Int(Double(startLeft.count) * 0.85)
            else {
                return fail("detail_phase D2 \(rateLabel) moving ridge did not follow: start=(\(startLeft.count),\(startRight.count)) end=(\(endLeft.count),\(endRight.count))")
            }
        }

        // D3. Live LiftFeat end-to-end checks when LiftFeat model is resolved (`--liftfeat` or env).
        var liveDetailNote = "skipped (no --liftfeat)"
        if controller.liftfeatModelPath != nil {
            _ = controller.resetProgramSync()
            controller.resetDetailStatsForSelfTest()
            controller.flushWorkerSync()
            controller.flushDetailWorkerSync()

            // D3a. Lazy-off & active-only gating: even with `particleDetailPull = 0.7`, NO click
            //      active means LiftFeat must NOT load or process any frame.
            let telInit = controller.detailTelemetry()
            guard !telInit.loaded, telInit.processed == 0 else {
                return fail("detail_phase D3a LiftFeat loaded eagerly before activation: \(telInit)")
            }
            let memBeforeLF = Double(barz_mirror_memory_bytes()) / (1024.0 * 1024.0)
            _ = controller.setParticleDetailPullSyncForSelfTest(0.7)
            for k in 0..<5 {
                let item = loadedFrames[k % loadedFrames.count]
                let fid = nextFid
                nextFid &+= 1
                controller.enqueueFrame(CapturedFrame(
                    frameId: fid, captureNs: monotonicNowNs(),
                    pixelBuffer: item.pb, srcWidth: item.w, srcHeight: item.h, mirrored: false
                ))
            }
            controller.flushWorkerSync()
            controller.flushDetailWorkerSync()
            let telUnclicked = controller.detailTelemetry()
            guard !telUnclicked.loaded, telUnclicked.processed == 0 else {
                return fail("detail_phase D3a LiftFeat ran without an active click: \(telUnclicked)")
            }

            // D3b. Click activates LiftFeat lazily; verify landscape 80×60 field and real memory delta.
            guard let ovPreClick = controller.latestOverlaySlot.get() else {
                return fail("detail_phase D3b missing overlay before click")
            }
            let clickSemD = DispatchSemaphore(value: 0)
            var clickCodeD: Int32 = Int32(BARZ_MIRROR_SELECT_ERROR)
            controller.submitSelect(expectedFrameId: ovPreClick.frameId, u: args.clickU, v: args.clickV) { code, _ in
                clickCodeD = code
                clickSemD.signal()
            }
            clickSemD.wait()
            guard clickCodeD == BARZ_MIRROR_SELECT_APPLIED else {
                return fail("detail_phase D3b click failed: \(clickCodeD)")
            }
            let tBaseDetail = monotonicNowNs()
            for k in 0..<6 {
                let item = loadedFrames[k % loadedFrames.count]
                let fid = nextFid
                nextFid &+= 1
                controller.enqueueFrame(CapturedFrame(
                    frameId: fid, captureNs: tBaseDetail &+ UInt64(k) &* 33_333_333,
                    pixelBuffer: item.pb, srcWidth: item.w, srcHeight: item.h, mirrored: false
                ))
                controller.flushDetailWorkerSync()
            }
            controller.flushWorkerSync()
            let telActive = controller.detailTelemetry()
            let memAfterLF = Double(barz_mirror_memory_bytes()) / (1024.0 * 1024.0)
            guard telActive.loaded, telActive.processed >= 4,
                  let landDetail = controller.latestDetailSlot.get(),
                  landDetail.fieldW == 80, landDetail.fieldH == 60
            else {
                return fail("detail_phase D3b LiftFeat landscape activation failed: tel=\(telActive) detail=\(String(describing: controller.latestDetailSlot.get().map { "\($0.fieldW)x\($0.fieldH)" }))")
            }

            // D3c. Portrait 9:16 + mirrored UV direction & border-taper check through real LiftFeat!
            //      High-contrast stripe at u = 0.72 in a 720×1280 portrait image must produce an
            //      un-transposed 60×80 field pulling rightward from u∈[0.54,0.65] and leftward from
            //      u∈[0.79,0.90], with strictly zero pull on the outer 3 border cells.
            guard let portraitPB = makeTexturedStripeBuffer(width: 720, height: 1280, stripeU: 0.72) else {
                return fail("detail_phase D3c failed to allocate portrait fixture")
            }
            let portFid = nextFid
            nextFid &+= 1
            controller.enqueueFrame(CapturedFrame(
                frameId: portFid, captureNs: monotonicNowNs(),
                pixelBuffer: portraitPB, srcWidth: 720, srcHeight: 1280, mirrored: true
            ))
            controller.flushWorkerSync()
            controller.flushDetailWorkerSync()
            guard let portDetail = controller.latestDetailSlot.get(),
                  portDetail.fieldW == 60, portDetail.fieldH == 80
            else {
                return fail("detail_phase D3c portrait detail field not un-transposed 60x80")
            }
            var leftSum: Double = 0; var leftN = 0
            var rightSum: Double = 0; var rightN = 0
            for y in 0..<portDetail.fieldH {
                let v = (Float(y) + 0.5) / Float(portDetail.fieldH)
                for x in 0..<portDetail.fieldW {
                    let i = (y * portDetail.fieldW + x) * 2
                    let gx = portDetail.gradXY[i]
                    let gy = portDetail.gradXY[i + 1]
                    if min(min(x, portDetail.fieldW - 1 - x), min(y, portDetail.fieldH - 1 - y)) <= 2 {
                        guard gx == 0.0 && gy == 0.0 else {
                            return fail("detail_phase D3c portrait border cell (\(x),\(y)) non-zero: (\(gx),\(gy))")
                        }
                    }
                    if v >= 0.25 && v <= 0.75 {
                        let u = (Float(x) + 0.5) / Float(portDetail.fieldW)
                        if u >= 0.63 && u <= 0.70 { leftSum += Double(gx); leftN += 1 }
                        if u >= 0.74 && u <= 0.81 { rightSum += Double(gx); rightN += 1 }
                    }
                }
            }
            let leftMean = leftSum / Double(max(1, leftN))
            let rightMean = rightSum / Double(max(1, rightN))
            guard leftMean > 0.05 && rightMean < -0.05 else {
                let row40 = (30..<55).map { x in
                    String(format: "%d:%+.2f", x, portDetail.gradXY[(40 * portDetail.fieldW + x) * 2])
                }.joined(separator: " ")
                return fail("detail_phase D3c portrait stripe pull direction wrong: leftMean=\(String(format: "%.4f", leftMean)) rightMean=\(String(format: "%.4f", rightMean)) row40=[\(row40)]")
            }
            // Verify mirrored view click mapping aligns with portrait stripe UV (0.72 -> displayed rel.x = 0.28).
            var mappedU: Float = 0; var mappedV: Float = 0
            guard barz_mirror_view_to_uv(720, 1280, 720, 1280, true, Int32(BARZ_MIRROR_FIT), 720.0 * 0.28, 1280.0 * 0.5, &mappedU, &mappedV),
                  abs(mappedU - 0.72) < 0.01
            else {
                return fail("detail_phase D3c mirrored portrait UV mapping mismatch: u=\(mappedU)")
            }

            // D3d. In-flight map rejection across disable → re-enable: pause `detailWorker`
            //      AFTER taking the old-epoch job (right before `barz_mirror_detail_step`), toggle
            //      off then on, let the old-epoch step complete, and assert it is discarded.
            let holdEntered = DispatchSemaphore(value: 0)
            let holdRelease = DispatchSemaphore(value: 0)
            let epochBeforeHold = controller.detailTelemetry().epoch
            let discardedBeforeHold = controller.detailTelemetry().discarded
            controller.onBeforeDetailStepForSelfTest = {
                holdEntered.signal()
                holdRelease.wait()
            }
            let inflightFid = nextFid
            nextFid &+= 1
            controller.enqueueFrame(CapturedFrame(
                frameId: inflightFid, captureNs: monotonicNowNs(),
                pixelBuffer: loadedFrames[0].pb, srcWidth: loadedFrames[0].w, srcHeight: loadedFrames[0].h, mirrored: false
            ))
            holdEntered.wait()
            controller.onBeforeDetailStepForSelfTest = nil
            // Disable then re-enable while the old-epoch map is actively in flight on `detailWorker`.
            _ = controller.setParticleDetailPullSyncForSelfTest(0.0)
            _ = controller.setParticleDetailPullSyncForSelfTest(0.7)
            holdRelease.signal()
            controller.flushDetailWorkerSync()
            let telAfterBounce = controller.detailTelemetry()
            let epochAfterBounce = telAfterBounce.epoch
            if let leaked = controller.latestDetailSlot.get(), leaked.epoch == epochBeforeHold {
                return fail("detail_phase D3d stale pre-disable detail map leaked into latestDetailSlot (epoch \(leaked.epoch) vs \(epochAfterBounce))")
            }
            guard telAfterBounce.discarded > discardedBeforeHold else {
                return fail("detail_phase D3d expected in-flight stale map discard > \(discardedBeforeHold), got \(telAfterBounce.discarded)")
            }

            // D3e. Setting slider back to 0.0 stops all LiftFeat work immediately.
            _ = controller.setParticleDetailPullSyncForSelfTest(0.0)
            controller.flushWorkerSync()
            controller.flushDetailWorkerSync()
            let processedAtZero = controller.detailTelemetry().processed
            for k in 0..<8 {
                let item = loadedFrames[k % loadedFrames.count]
                let fid = nextFid
                nextFid &+= 1
                controller.enqueueFrame(CapturedFrame(
                    frameId: fid, captureNs: monotonicNowNs(),
                    pixelBuffer: item.pb, srcWidth: item.w, srcHeight: item.h, mirrored: false
                ))
            }
            controller.flushWorkerSync()
            controller.flushDetailWorkerSync()
            guard controller.detailTelemetry().processed == processedAtZero,
                  controller.latestDetailSlot.get() == nil
            else {
                return fail("detail_phase D3e slider=0 did not stop LiftFeat work: before=\(processedAtZero) after=\(controller.detailTelemetry().processed)")
            }

            // D3f. Paced 30 Hz app-level concurrency: DINOv3 + LiftFeat Detail + Metal rendering
            //      (3.0 s = 90 ticks) — measures displayed frame age, late updates, and DINO/LF
            //      timestamp skew. Also saves `--detail-snapshot` if requested.
            _ = controller.setParticleDetailPullSyncForSelfTest(0.75)
            // Re-establish landscape frame and click on loadedFrames[0] after portrait fixture.
            let rFid = nextFid; nextFid &+= 1
            controller.enqueueFrame(CapturedFrame(
                frameId: rFid, captureNs: monotonicNowNs(),
                pixelBuffer: loadedFrames[0].pb, srcWidth: loadedFrames[0].w, srcHeight: loadedFrames[0].h, mirrored: false
            ))
            controller.flushWorkerSync()
            controller.flushDetailWorkerSync()
            if let ovR = controller.latestOverlaySlot.get() {
                let sSem = DispatchSemaphore(value: 0)
                controller.submitSelect(expectedFrameId: ovR.frameId, u: args.clickU, v: args.clickV) { _, _ in sSem.signal() }
                sSem.wait()
            }
            controller.resetStatsForSelfTest()
            controller.resetDetailStatsForSelfTest()
            renderer.resetParticlesForSelfTest()

            let pStart = monotonicNowNs()
            let pPeriod: UInt64 = 33_333_333
            for tickD in 0..<90 {
                let nowD = monotonicNowNs()
                let item = loadedFrames[tickD % loadedFrames.count]
                let fid = nextFid; nextFid &+= 1
                controller.enqueueFrame(CapturedFrame(
                    frameId: fid, captureNs: nowD,
                    pixelBuffer: item.pb, srcWidth: item.w, srcHeight: item.h, mirrored: false
                ))
                if let ov = controller.latestOverlaySlot.get() {
                    let (ok, _) = renderer.renderOffscreen(
                        cameraBuffer: item.pb, overlay: ov,
                        viewMode: .overlay, blend: 0.55,
                        outputWidth: 640, outputHeight: 360,
                        readbackImage: false
                    )
                    if !ok { return fail("detail_phase D3f renderOffscreen failed at tick \(tickD)") }
                }
                let nextD = pStart &+ UInt64(tickD + 1) &* pPeriod
                let afterD = monotonicNowNs()
                if nextD > afterD { usleep(UInt32((nextD - afterD) / 1_000)) }
            }
            controller.flushWorkerSync()
            controller.flushDetailWorkerSync()
            renderer.waitForInFlightDraws()
            let d3fAge = renderer.overlayAgeMsStats.percentiles()
            let d3fSkew = renderer.detailSkewMsStats.percentiles()
            let d3fLfMs = controller.detailModelMsStats.percentiles()
            let d3fDr = renderer.detailRenderStats()
            let d3fTel = controller.detailTelemetry()
            guard d3fDr.boundDraws > 0, d3fTel.processed > 0 else {
                return fail("detail_phase D3f detail field was never bound during paced 30 Hz run: bound=\(d3fDr.boundDraws) proc=\(d3fTel.processed)")
            }
            if let err = verifyAndResetRenderStats("detail_phase_30hz") { return fail(err) }

            // Optional visual comparison snapshot on `loadedFrames[0]` (same frame as
            // `--particles-snapshot`, with `particleDetailPull = 0.75`).
            if let snapPath = args.detailSnapshotPath {
                renderer.resetParticlesForSelfTest()
                let item0 = loadedFrames[0]
                let sfid = nextFid; nextFid &+= 1
                controller.enqueueFrame(CapturedFrame(
                    frameId: sfid, captureNs: monotonicNowNs(),
                    pixelBuffer: item0.pb, srcWidth: item0.w, srcHeight: item0.h, mirrored: false
                ))
                controller.flushWorkerSync()
                controller.flushDetailWorkerSync()
                var detailSnapCg: CGImage?
                if let ov0 = controller.latestOverlaySlot.get() {
                    for sTick in 0..<45 {
                        let (ok, cg) = renderer.renderOffscreen(
                            cameraBuffer: item0.pb, overlay: ov0,
                            viewMode: .overlay, blend: 0.55,
                            outputWidth: 640, outputHeight: 480,
                            readbackImage: sTick == 44
                        )
                        if !ok { return fail("detail_phase D3f snapshot render failed") }
                        if sTick == 44 { detailSnapCg = cg }
                        usleep(16_667)
                    }
                }
                guard let cg = detailSnapCg, writePNG(cg, to: URL(fileURLWithPath: snapPath)) else {
                    return fail("detail_phase D3f failed to write --detail-snapshot to \(snapPath)")
                }
                if let err = verifyAndResetRenderStats("detail_phase_snapshot") { return fail(err) }
            }

            // D3g. All three together (Lander #3): DINOv3 + LiftFeat Detail + live E2B chat reply
            //      running concurrently while paced 30 Hz offscreen rendering continues.
            var allThreeNote = "skipped (no --chat-weights)"
            if let chatDir = args.chatWeightsDir {
                if let openErr = controller.openChatModelSync(dir: chatDir) {
                    return fail("detail_phase D3g live E2B open failed: \(openErr)")
                }
                defer { controller.closeChatModelSync() }
                // Push one fresh frame after model open so tick 0 measures concurrent overlay age
                // rather than the preceding one-time E2B load duration.
                let wFid = nextFid; nextFid &+= 1
                controller.enqueueFrame(CapturedFrame(
                    frameId: wFid, captureNs: monotonicNowNs(),
                    pixelBuffer: loadedFrames[0].pb, srcWidth: loadedFrames[0].w, srcHeight: loadedFrames[0].h, mirrored: false
                ))
                controller.flushWorkerSync()
                controller.flushDetailWorkerSync()
                controller.resetStatsForSelfTest()
                controller.resetDetailStatsForSelfTest()
                let chatGroup = DispatchGroup()
                var chatTurnMs = 0.0
                var chatOk = false
                chatGroup.enter()
                DispatchQueue.global(qos: .userInitiated).async {
                    defer { chatGroup.leave() }
                    if let snap3 = controller.beginChatRequestSync() {
                        let t3 = controller.runChatTurnSync(snapshot: snap3, userText: "make the particles cyan")
                        chatTurnMs = t3.result.total_ms
                        if t3.code == BARZ_MIRROR_CHAT_TURN_OK {
                            let c3 = controller.commitChatActionSync(
                                requestId: snap3.request_id, submitRevision: snap3.submit_revision, action: t3.result.action
                            )
                            if c3.ok {
                                _ = controller.acceptChatTurnSync(snap3.request_id)
                                chatOk = true
                            }
                        }
                    }
                }
                let t3Start = monotonicNowNs()
                var t3Tick: UInt64 = 0
                var chatFinishedInLoop = false
                while t3Tick < 150 {
                    if chatGroup.wait(timeout: .now()) == .success {
                        chatFinishedInLoop = true
                        break
                    }
                    let now3 = monotonicNowNs()
                    let item = loadedFrames[Int(t3Tick) % loadedFrames.count]
                    let fid = nextFid; nextFid &+= 1
                    controller.enqueueFrame(CapturedFrame(
                        frameId: fid, captureNs: now3,
                        pixelBuffer: item.pb, srcWidth: item.w, srcHeight: item.h, mirrored: false
                    ))
                    if let ov = controller.latestOverlaySlot.get() {
                        let (ok, _) = renderer.renderOffscreen(
                            cameraBuffer: item.pb, overlay: ov,
                            viewMode: .overlay, blend: 0.55,
                            outputWidth: 640, outputHeight: 360,
                            readbackImage: false
                        )
                        if !ok { return fail("detail_phase D3g renderOffscreen failed at tick \(t3Tick)") }
                    }
                    t3Tick &+= 1
                    let next3 = t3Start &+ t3Tick &* pPeriod
                    let after3 = monotonicNowNs()
                    if next3 > after3 { usleep(UInt32((next3 - after3) / 1_000)) }
                }
                if !chatFinishedInLoop {
                    guard chatGroup.wait(timeout: .now() + .seconds(15)) == .success else {
                        return fail("detail_phase D3g concurrent E2B chat turn timed out after 15 s")
                    }
                }
                controller.flushWorkerSync()
                controller.flushDetailWorkerSync()
                renderer.waitForInFlightDraws()
                guard chatOk else {
                    return fail("detail_phase D3g concurrent E2B chat turn failed")
                }
                let t3Bound = renderer.detailRenderStats().boundDraws
                guard t3Bound > 0 else {
                    return fail("detail_phase D3g had 0 bound detail draws during concurrent E2B turn")
                }
                let t3Age = renderer.overlayAgeMsStats.percentiles()
                let t3Disp = renderer.displayFrameMsStats.percentiles()
                let t3Skew = renderer.detailSkewMsStats.percentiles()
                let t3Drop = controller.mailbox.droppedCount
                let t3LfDrop = controller.detailTelemetry().dropped
                if let err = verifyAndResetRenderStats("detail_phase_all_three") { return fail(err) }
                allThreeNote = String(
                    format: "ok (e2b=%.0fms ticks=%llu bound=%llu age=%.1f/%.1fms disp=%.1f/%.1fms skew=%.1f/%.1fms dinoDrop=%llu lfDrop=%llu)",
                    chatTurnMs, t3Tick, t3Bound, t3Age.median, t3Age.p95, t3Disp.median, t3Disp.p95, t3Skew.median, t3Skew.p95, t3Drop, t3LfDrop
                )
            }

            // D3h. Failure handling, no silent retry storm, explicit Retry recovery, and stop()
            //      clearing the failure latch:
            //      (i) injected step failure invalidates field, surfaces error, halts repeated
            //          work, and recovers cleanly on retryDetailModel();
            //      (ii) existing invalid model file fails once, stops retrying, reports error in
            //           statusSummary, and clears its latch on stopSync() / retry.
            let pumpDetailMain: (Double, () -> Bool) -> Bool = { timeoutSec, pred in
                let deadline = Date().addingTimeInterval(timeoutSec)
                while !pred() && Date() < deadline {
                    RunLoop.main.run(mode: .default, before: Date().addingTimeInterval(0.005))
                }
                return pred()
            }
            let realLFPath = controller.liftfeatModelPath
            controller.failNextDetailStepForSelfTest = true
            let failFid = nextFid; nextFid &+= 1
            controller.enqueueFrame(CapturedFrame(
                frameId: failFid, captureNs: monotonicNowNs(),
                pixelBuffer: loadedFrames[0].pb, srcWidth: loadedFrames[0].w, srcHeight: loadedFrames[0].h, mirrored: false
            ))
            controller.flushDetailWorkerSync()
            _ = pumpDetailMain(0.2) { controller.detailError != nil }
            let telAfterStepFail = controller.detailTelemetry()
            guard controller.detailError != nil,
                  telAfterStepFail.failed,
                  telAfterStepFail.stepFailures >= 1,
                  controller.latestDetailSlot.get() == nil
            else {
                return fail("detail_phase D3h step failure did not halt/surface error: err=\(String(describing: controller.detailError)) tel=\(telAfterStepFail)")
            }
            let procAfterStepFail = telAfterStepFail.processed
            let failCountAfterStepFail = telAfterStepFail.stepFailures
            for k in 0..<4 {
                let fid = nextFid; nextFid &+= 1
                controller.enqueueFrame(CapturedFrame(
                    frameId: fid, captureNs: monotonicNowNs(),
                    pixelBuffer: loadedFrames[k % loadedFrames.count].pb,
                    srcWidth: loadedFrames[k % loadedFrames.count].w,
                    srcHeight: loadedFrames[k % loadedFrames.count].h, mirrored: false
                ))
            }
            controller.flushDetailWorkerSync()
            let telStillHalted = controller.detailTelemetry()
            guard telStillHalted.processed == procAfterStepFail,
                  telStillHalted.stepFailures == failCountAfterStepFail
            else {
                return fail("detail_phase D3h repeated failing steps were not stopped: \(telStillHalted)")
            }
            controller.retryDetailModel()
            controller.flushWorkerSync()
            controller.flushDetailWorkerSync()
            _ = pumpDetailMain(0.2) { controller.detailError == nil }
            for k in 0..<2 {
                let fid = nextFid; nextFid &+= 1
                controller.enqueueFrame(CapturedFrame(
                    frameId: fid, captureNs: monotonicNowNs(),
                    pixelBuffer: loadedFrames[k % loadedFrames.count].pb,
                    srcWidth: loadedFrames[k % loadedFrames.count].w,
                    srcHeight: loadedFrames[k % loadedFrames.count].h, mirrored: false
                ))
                controller.flushDetailWorkerSync()
            }
            let telAfterRetry = controller.detailTelemetry()
            guard controller.detailError == nil,
                  !telAfterRetry.failed,
                  telAfterRetry.processed > procAfterStepFail,
                  controller.latestDetailSlot.get() != nil
            else {
                return fail("detail_phase D3h retryDetailModel did not recover: err=\(String(describing: controller.detailError)) tel=\(telAfterRetry)")
            }

            // (ii) Existing invalid LiftFeat model file: opens once, fails cleanly, stops retrying,
            //      honest status summary, and recovers when real path is restored + retried.
            let badUrl = URL(fileURLWithPath: NSTemporaryDirectory())
                .appendingPathComponent("barz-invalid-liftfeat-\(UUID().uuidString).tflite")
            try? Data("not a valid tflite flatbuffer".utf8).write(to: badUrl)
            defer { try? FileManager.default.removeItem(at: badUrl) }
            controller.resetDetailStatsForSelfTest()
            controller.setLiftFeatModelPathForSelfTest(badUrl.path)
            for k in 0..<4 {
                let fid = nextFid; nextFid &+= 1
                controller.enqueueFrame(CapturedFrame(
                    frameId: fid, captureNs: monotonicNowNs(),
                    pixelBuffer: loadedFrames[k % loadedFrames.count].pb,
                    srcWidth: loadedFrames[k % loadedFrames.count].w,
                    srcHeight: loadedFrames[k % loadedFrames.count].h, mirrored: false
                ))
                controller.flushDetailWorkerSync()
            }
            _ = pumpDetailMain(0.2) { controller.detailError != nil }
            let telBadFile = controller.detailTelemetry()
            let errStatus = renderer.program.statusSummary(
                reduceMotion: false, detailAvailable: true, detailError: controller.detailError
            )
            let unavailStatus = renderer.program.statusSummary(
                reduceMotion: false, detailAvailable: false, detailError: nil
            )
            guard controller.detailError != nil,
                  telBadFile.failed,
                  !telBadFile.loaded,
                  telBadFile.openAttempts == 1,
                  controller.latestDetailSlot.get() == nil,
                  errStatus.contains("detail failed"),
                  unavailStatus.contains("detail unavailable")
            else {
                return fail("detail_phase D3h invalid model file check failed: err=\(String(describing: controller.detailError)) tel=\(telBadFile) status=\(errStatus)")
            }
            // Verify stopSync() clears the failure latch and error state cleanly.
            controller.stopSync()
            _ = pumpDetailMain(0.2) { controller.detailError == nil }
            guard !controller.detailTelemetry().failed, controller.detailError == nil else {
                return fail("detail_phase D3h stopSync() did not clear failure latch: err=\(String(describing: controller.detailError)) tel=\(controller.detailTelemetry())")
            }
            if let reopenErr3 = controller.openWeightsForSelfTest(dir: weightsDir) {
                return fail("detail_phase D3h reopen after stopSync() failed: \(reopenErr3)")
            }
            controller.setLiftFeatModelPathForSelfTest(realLFPath)
            let fidPre = nextFid; nextFid &+= 1
            controller.enqueueFrame(CapturedFrame(
                frameId: fidPre, captureNs: monotonicNowNs(),
                pixelBuffer: loadedFrames[0].pb, srcWidth: loadedFrames[0].w, srcHeight: loadedFrames[0].h, mirrored: false
            ))
            controller.flushWorkerSync()
            if let ovRec = controller.latestOverlaySlot.get() {
                let recSem = DispatchSemaphore(value: 0)
                controller.submitSelect(expectedFrameId: ovRec.frameId, u: args.clickU, v: args.clickV) { _, _ in recSem.signal() }
                recSem.wait()
            }
            _ = controller.setParticleDetailPullSyncForSelfTest(0.7)
            let fidRecover = nextFid; nextFid &+= 1
            controller.enqueueFrame(CapturedFrame(
                frameId: fidRecover, captureNs: monotonicNowNs(),
                pixelBuffer: loadedFrames[0].pb, srcWidth: loadedFrames[0].w, srcHeight: loadedFrames[0].h, mirrored: false
            ))
            controller.flushDetailWorkerSync()
            guard controller.detailTelemetry().loaded, controller.latestDetailSlot.get() != nil else {
                return fail("detail_phase D3h restore after invalid model failed")
            }

            liveDetailNote = String(
                format: "ok (mem=%.1f->%.1fMiB delta=%+.1fMiB, portrait60x80=ok, bounce_discard=%llu, stop_at_0=ok, fail_retry=ok, 30hz_age=%.1f/%.1fms lf=%.1f/%.1fms skew=%.1f/%.1fms bound=%llu stale=%llu, all_three=%@)",
                memBeforeLF, memAfterLF, memAfterLF - memBeforeLF, telAfterBounce.discarded,
                d3fAge.median, d3fAge.p95, d3fLfMs.median, d3fLfMs.p95,
                d3fSkew.median, d3fSkew.p95, d3fDr.boundDraws, d3fDr.rejectedStale, allThreeNote
            )
            _ = controller.setParticleDetailPullSyncForSelfTest(0.0)
        }
        print("detail_check: zero_parity=ok ridge_pull=\(pulledRidge.count)(base=\(baseRidge.count)) spread=\(pulledGrid.occupiedCells)/16(\(String(format: "%.2f", pulledGrid.maxToFairRatio))x) moving_30_15=ok live=\(liveDetailNote)")
    }

    // --- Phase C: Click-grounded "What's this?" describer (direct button, exact ring still
    //     pinning, lifecycle/cancel invariants, and optional live Qwen4 4-bit 60 Hz presentation
    //     gap measurements) ---
    do {
        let pumpMain: (Double, () -> Bool) -> Bool = { timeoutSec, pred in
            let deadline = Date().addingTimeInterval(timeoutSec)
            while !pred() && Date() < deadline {
                RunLoop.main.run(mode: .default, before: Date().addingTimeInterval(0.005))
            }
            return pred()
        }

        // C1a. Exact frame identity across overlay N, camera N+1, latest N+2 + stale refusal
        //      preserving prior selection and pinned still.
        guard let pbRed = makeSolidColorPixelBuffer(width: 640, height: 360, r: 215, g: 35, b: 25),
              let pbGreen = makeSolidColorPixelBuffer(width: 640, height: 360, r: 30, g: 215, b: 40),
              let pbBlue = makeSolidColorPixelBuffer(width: 640, height: 360, r: 35, g: 45, b: 220)
        else {
            return fail("describe_phase C1a failed to create solid test frames")
        }
        let fidN = nextFid; nextFid &+= 1
        controller.enqueueFrame(CapturedFrame(
            frameId: fidN, captureNs: monotonicNowNs(), pixelBuffer: pbRed, srcWidth: 640, srcHeight: 360, mirrored: true
        ))
        controller.flushWorkerSync()
        let fidN1 = nextFid; nextFid &+= 1
        controller.enqueueFrame(CapturedFrame(
            frameId: fidN1, captureNs: monotonicNowNs(), pixelBuffer: pbGreen, srcWidth: 640, srcHeight: 360, mirrored: true
        ))
        controller.flushWorkerSync()
        let fidN2 = nextFid; nextFid &+= 1
        controller.enqueueFrame(CapturedFrame(
            frameId: fidN2, captureNs: monotonicNowNs(), pixelBuffer: pbBlue, srcWidth: 640, srcHeight: 360, mirrored: true
        ))
        controller.flushWorkerSync()

        // Click on overlay N (red) while displayed/latest is N+2 (blue): returned overlay is N+2,
        // but pinned still MUST be frame N's red RGB!
        var selCodeN: Int32 = -1
        var selOvN: OverlaySnapshot?
        let selSemN = DispatchSemaphore(value: 0)
        controller.submitSelect(expectedFrameId: fidN, u: 0.22, v: 0.34) { code, ov in
            selCodeN = code
            selOvN = ov
            selSemN.signal()
        }
        selSemN.wait()
        guard selCodeN == BARZ_MIRROR_SELECT_APPLIED, let ovN = selOvN, ovN.frameId == fidN2 else {
            return fail("describe_phase C1a expected Applied with latest overlay \(fidN2), got code=\(selCodeN) ov=\(String(describing: selOvN?.frameId))")
        }
        guard let stillN = controller.getPinnedStillSync(),
              stillN.frameId == fidN,
              stillN.rgb.count >= 3,
              Int(stillN.rgb[0]) > 180 && Int(stillN.rgb[1]) < 60 && Int(stillN.rgb[2]) < 60
        else {
            return fail("describe_phase C1a pinned still did not capture frame N's red pixels")
        }
        _ = pumpMain(0.2) { controller.hasPinnedClickStill && controller.activeClickId == stillN.clickId }

        // Stale click refusal on evicted frame must preserve frame N's pinned still & clickId.
        var staleCode: Int32 = -1
        let staleSem = DispatchSemaphore(value: 0)
        controller.submitSelect(expectedFrameId: 1, u: 0.5, v: 0.5) { code, _ in
            staleCode = code
            staleSem.signal()
        }
        staleSem.wait()
        guard staleCode == BARZ_MIRROR_SELECT_STALE_FRAME,
              let stillAfterStale = controller.getPinnedStillSync(),
              stillAfterStale.clickId == stillN.clickId,
              stillAfterStale.frameId == fidN
        else {
            return fail("describe_phase C1a stale refusal did not preserve prior pinned still")
        }

        // C1b. Off by default and never auto-loads when Off.
        guard controller.describeModel == .off, !controller.describeModelLoaded else {
            return fail("describe_phase C1b describer must start Off and unloaded")
        }
        let msgCountBeforeOff = controller.chatMessages.count
        controller.describeCurrentClick()
        guard !controller.describeModelLoaded,
              controller.chatMessages.count == msgCountBeforeOff + 1,
              controller.chatMessages.last?.text.contains("Off") == true
        else {
            return fail("describe_phase C1b describe while Off behaved unexpectedly")
        }

        // C1c. Cancel during first load keeps loaded weights warm AND an ordinary control chat
        //      message during load runs without cancelling the in-flight description.
        controller.newChat()
        controller.setDescribeModel(.qwen4Mlx4Bit)
        let loadEntered = DispatchSemaphore(value: 0)
        let loadRelease = DispatchSemaphore(value: 0)
        controller.onDescribeLoadForSelfTest = {
            loadEntered.signal()
            loadRelease.wait()
        }
        var mockRunnerCalls = 0
        controller.describeRunnerOverrideForSelfTest = { _, model, still, q in
            mockRunnerCalls += 1
            var res = BarzMirrorDescribeResult()
            res.model_kind = model.rawValue
            res.vision_ms = 12.0
            res.prefill_ms = 20.0
            res.decode_ms = 15.0
            res.total_ms = 47.0
            let qTag = q.isEmpty ? "default" : q
            return (Int32(BARZ_MIRROR_DESCRIBE_OK), res, "Red patch on frame \(still.frameId) (\(qTag))", "")
        }
        controller.chatTurnRunnerOverrideForSelfTest = { snap, _ in
            var res = BarzMirrorChatTurnResult()
            res.request_id = snap.request_id
            res.action.kind = UInt32(BARZ_MIRROR_CHAT_ACTION_SET_PROGRAM)
            res.action.patch.has_trails_tint = true
            res.action.patch.trails_tint = UInt32(BARZ_MIRROR_TINT_GOLD)
            res.total_ms = 5.0
            return (Int32(BARZ_MIRROR_CHAT_TURN_OK), res, "Turned on gold trails.", "trails_enabled=true", "")
        }
        defer {
            controller.onDescribeLoadForSelfTest = nil
            controller.describeRunnerOverrideForSelfTest = nil
            controller.chatTurnRunnerOverrideForSelfTest = nil
        }

        controller.describeCurrentClick()
        guard loadEntered.wait(timeout: .now() + .seconds(2)) == .success else {
            return fail("describe_phase C1c mock load did not start")
        }
        // Send an ordinary control command while Qwen4 is loading: must commit AND leave
        // describeActivity busy (NOT cancelled!).
        controller.sendChatMessage("gold trails")
        guard pumpMain(1.0, { !controller.chatActivity.isBusy && controller.program.trailsTint == .gold }) else {
            return fail("describe_phase C1c control edit during describe load failed")
        }
        guard controller.describeActivity.isBusy else {
            return fail("describe_phase C1c ordinary control edit must not cancel in-flight describe")
        }

        // Now cancel the describe request during load: loaded weights must remain loaded, while
        // the cancelled request produces no answer and posts "Description cancelled".
        controller.cancelDescribeRequest()
        loadRelease.signal()
        controller.flushDescribeWorkerSync()
        guard pumpMain(1.0, { !controller.describeActivity.isBusy && controller.describeModelLoaded }) else {
            return fail("describe_phase C1c cancel during load did not keep loaded state")
        }
        guard mockRunnerCalls == 0,
              controller.chatMessages.contains(where: { $0.text == "Description cancelled" })
        else {
            return fail("describe_phase C1c cancelled load unexpectedly ran inference (\(mockRunnerCalls))")
        }

        // C1d. Warm answer prints verbatim with Qwen4 4-bit model badge; click-changing Undo
        //      clears pinned still and asks for a fresh click; Unload clears loaded state.
        controller.onDescribeLoadForSelfTest = nil
        controller.describeCurrentClick()
        guard pumpMain(1.0, { !controller.describeActivity.isBusy && mockRunnerCalls == 1 }) else {
            return fail("describe_phase C1d warm describe did not complete")
        }
        guard let lastAns = controller.chatMessages.last,
              lastAns.modelBadge == "Qwen4 4-bit",
              lastAns.text.contains("Red patch on frame \(fidN)")
        else {
            return fail("describe_phase C1d missing verbatim attributed answer: \(String(describing: controller.chatMessages.last))")
        }

        // Second click on N+1, then Undo back to N: pinned still clears so we never mark a newer frame.
        let selSemN1 = DispatchSemaphore(value: 0)
        controller.submitSelect(expectedFrameId: fidN1, u: 0.5, v: 0.5) { _, _ in selSemN1.signal() }
        selSemN1.wait()
        let undoRes = controller.undoProgramSync()
        guard undoRes.didUndo, controller.getPinnedStillSync() == nil else {
            return fail("describe_phase C1d click-changing Undo did not clear pinned still")
        }
        _ = pumpMain(0.2) { !controller.hasPinnedClickStill }
        controller.describeCurrentClick()
        guard pumpMain(1.0, {
            !controller.describeActivity.isBusy
                && controller.chatMessages.contains(where: { $0.text.contains("No pinned frame") })
        }) else {
            return fail("describe_phase C1d describe after click-changing Undo did not ask for a fresh click")
        }

        controller.unloadDescribeModel()
        controller.flushDescribeWorkerSync()
        guard pumpMain(0.5, { !controller.describeModelLoaded && controller.describeLoadedModel == .off }) else {
            return fail("describe_phase C1d unloadDescribeModel did not clear loaded state")
        }
        controller.setDescribeModel(.off)
        controller.describeRunnerOverrideForSelfTest = nil
        controller.chatTurnRunnerOverrideForSelfTest = nil

        // C1e. Releasing the last strong reference to MirrorController from inside `describeWorker`
        //      must complete cleanly without self-wait deadlock.
        let descDeinitDone = DispatchSemaphore(value: 0)
        do {
            var tempCtrl: MirrorController? = MirrorController(explicitWeightsArg: weightsDir)
            tempCtrl?.onDeinitForSelfTest = { descDeinitDone.signal() }
            if let c = tempCtrl {
                c.enqueueDescribeWorkerTask {
                    _ = c
                }
            }
            tempCtrl = nil
        }
        guard descDeinitDone.wait(timeout: .now() + .seconds(2)) == .success else {
            return fail("describe_phase C1e MirrorController.deinit from describeWorker deadlocked")
        }

        // C1f. E2B -> describe_click routing: forwards user's verbatim question bound to
        //      snap.active_click_id, prints Qwen4's verbatim attributed answer; rejects stale
        //      click change during E2B routing without invoking describer; New Chat cancels
        //      in-flight describe cleanly.
        let selSemF = DispatchSemaphore(value: 0)
        controller.submitSelect(expectedFrameId: fidN2, u: 0.40, v: 0.60) { _, _ in selSemF.signal() }
        selSemF.wait()
        guard let stillF = controller.getPinnedStillSync(), stillF.frameId == fidN2 else {
            return fail("describe_phase C1f failed to pin fidN2")
        }
        _ = pumpMain(0.2) { controller.hasPinnedClickStill && controller.activeClickId == stillF.clickId }
        controller.newChat()
        controller.setDescribeModel(.qwen4Mlx4Bit)
        var capturedVerbatimQ = ""
        var capturedClickId: UInt64 = 0
        var routedCalls = 0
        controller.describeRunnerOverrideForSelfTest = { _, model, still, q in
            routedCalls += 1
            capturedVerbatimQ = q
            capturedClickId = still.clickId
            var res = BarzMirrorDescribeResult()
            res.model_kind = model.rawValue
            res.total_ms = 31.0
            return (Int32(BARZ_MIRROR_DESCRIBE_OK), res, "Blue surface at (\(still.frameId))", "")
        }
        controller.chatTurnRunnerOverrideForSelfTest = { snap, _ in
            var res = BarzMirrorChatTurnResult()
            res.request_id = snap.request_id
            res.action.kind = UInt32(BARZ_MIRROR_CHAT_ACTION_DESCRIBE_CLICK)
            res.tool_calls = 1
            res.total_ms = 8.0
            return (Int32(BARZ_MIRROR_CHAT_TURN_OK), res, "", "", "")
        }
        controller.sendChatMessage("What exact shade of blue is this?")
        guard pumpMain(1.0, {
            !controller.chatActivity.isBusy && !controller.describeActivity.isBusy && routedCalls == 1
        }) else {
            return fail("describe_phase C1f E2B->describe_click handoff did not complete")
        }
        guard capturedVerbatimQ == "What exact shade of blue is this?",
              capturedClickId == stillF.clickId,
              controller.chatMessages.last?.modelBadge == "Qwen4 4-bit",
              controller.chatMessages.last?.text == "Blue surface at (\(fidN2))"
        else {
            return fail("describe_phase C1f verbatim/clickId check failed: q=\(capturedVerbatimQ) clickId=\(capturedClickId) last=\(String(describing: controller.chatMessages.last))")
        }

        // Click changed while E2B was deciding to call describe_click -> rejected as stale
        // revision, describer NOT invoked.
        let chatMidGate = DispatchSemaphore(value: 0)
        let chatMidRelease = DispatchSemaphore(value: 0)
        controller.chatTurnRunnerOverrideForSelfTest = { snap, _ in
            chatMidGate.signal()
            chatMidRelease.wait()
            var res = BarzMirrorChatTurnResult()
            res.request_id = snap.request_id
            res.action.kind = UInt32(BARZ_MIRROR_CHAT_ACTION_DESCRIBE_CLICK)
            res.tool_calls = 1
            return (Int32(BARZ_MIRROR_CHAT_TURN_OK), res, "", "", "")
        }
        controller.sendChatMessage("what is this now?")
        guard chatMidGate.wait(timeout: .now() + .seconds(2)) == .success else {
            return fail("describe_phase C1f stale-route E2B mock did not start")
        }
        let selSemStale = DispatchSemaphore(value: 0)
        controller.submitSelect(expectedFrameId: fidN1, u: 0.30, v: 0.30) { _, _ in selSemStale.signal() }
        selSemStale.wait()
        chatMidRelease.signal()
        controller.flushWorkerSync()
        controller.flushDescribeWorkerSync()
        guard pumpMain(1.0, { !controller.chatActivity.isBusy && !controller.describeActivity.isBusy }) else {
            return fail("describe_phase C1f stale-route did not settle")
        }
        guard routedCalls == 1 else {
            return fail("describe_phase C1f stale E2B route must not invoke describer (routedCalls=\(routedCalls))")
        }
        controller.unloadDescribeModel()
        controller.flushDescribeWorkerSync()
        controller.setDescribeModel(.off)
        controller.describeRunnerOverrideForSelfTest = nil
        controller.chatTurnRunnerOverrideForSelfTest = nil

        // C1g. Astra #1: Cancel pressed AFTER describeWorker finished its last check and queued
        //      main-thread success, BEFORE main runs it. Must restore `.idle` (never stick in
        //      `.cancelling`) and post "Description cancelled" without printing the answer.
        let selSemG = DispatchSemaphore(value: 0)
        controller.submitSelect(expectedFrameId: fidN2, u: 0.45, v: 0.55) { _, _ in selSemG.signal() }
        selSemG.wait()
        guard let stillG = controller.getPinnedStillSync(), stillG.frameId == fidN2 else {
            return fail("describe_phase C1g failed to pin fidN2")
        }
        _ = pumpMain(0.2) { controller.hasPinnedClickStill && controller.activeClickId == stillG.clickId }
        controller.newChat()
        controller.setDescribeModel(.qwen4Mlx4Bit)
        var gCalls = 0
        controller.describeRunnerOverrideForSelfTest = { _, model, still, _ in
            gCalls += 1
            var res = BarzMirrorDescribeResult()
            res.model_kind = model.rawValue
            res.total_ms = 12.0
            return (Int32(BARZ_MIRROR_DESCRIBE_OK), res, "Should be discarded \(still.frameId)", "")
        }
        controller.describeCurrentClick()
        // Flush BOTH workers while main thread stays blocked right here (before pumping RunLoop),
        // so `finishDescribeOnMain` with `.answer(...)` is already queued on main!
        controller.flushWorkerSync()
        controller.flushDescribeWorkerSync()
        guard gCalls == 1 else {
            return fail("describe_phase C1g worker did not run before late cancel")
        }
        controller.cancelDescribeRequest()
        guard controller.describeActivity.isCancelling else {
            return fail("describe_phase C1g expected .cancelling before main pump")
        }
        guard pumpMain(1.0, { !controller.describeActivity.isBusy }) else {
            return fail("describe_phase C1g Cancel stuck in .cancelling after queued worker success!")
        }
        guard controller.chatMessages.contains(where: { $0.text == "Description cancelled" }),
              !controller.chatMessages.contains(where: { $0.text.contains("Should be discarded") })
        else {
            return fail("describe_phase C1g unexpected messages after late cancel: \(controller.chatMessages.map(\.text))")
        }

        // C1h. Astra #2: (i) Held E2B routing -> Unload -> release E2B must NOT silently reopen
        //      or run describer; (ii) Direct "What's this?" button pressed while E2B is still
        //      routing beats the older E2B handoff.
        var hOpenCount = 0
        var hRunCount = 0
        var hLastQuestion = ""
        controller.onDescribeLoadForSelfTest = { hOpenCount += 1 }
        controller.describeRunnerOverrideForSelfTest = { _, model, _, q in
            hRunCount += 1
            hLastQuestion = q
            var res = BarzMirrorDescribeResult()
            res.model_kind = model.rawValue
            res.total_ms = 10.0
            return (Int32(BARZ_MIRROR_DESCRIBE_OK), res, "Answer for \(q.isEmpty ? "default" : q)", "")
        }
        // (i) Warm model is currently loaded from C1g; hold E2B, press Unload, release E2B.
        let hGate = DispatchSemaphore(value: 0)
        let hRelease = DispatchSemaphore(value: 0)
        controller.chatTurnRunnerOverrideForSelfTest = { snap, _ in
            hGate.signal()
            hRelease.wait()
            var res = BarzMirrorChatTurnResult()
            res.request_id = snap.request_id
            res.action.kind = UInt32(BARZ_MIRROR_CHAT_ACTION_DESCRIBE_CLICK)
            res.tool_calls = 1
            return (Int32(BARZ_MIRROR_CHAT_TURN_OK), res, "", "", "")
        }
        controller.sendChatMessage("what is this after unload?")
        guard hGate.wait(timeout: .now() + .seconds(2)) == .success else {
            return fail("describe_phase C1h(i) held E2B did not start")
        }
        controller.unloadDescribeModel()
        controller.flushDescribeWorkerSync()
        _ = pumpMain(0.2) { !controller.describeModelLoaded }
        hRelease.signal()
        controller.flushWorkerSync()
        controller.flushDescribeWorkerSync()
        guard pumpMain(1.0, { !controller.chatActivity.isBusy && !controller.describeActivity.isBusy }) else {
            return fail("describe_phase C1h(i) did not settle after E2B release")
        }
        guard hOpenCount == 0, hRunCount == 0, !controller.describeModelLoaded,
              controller.chatMessages.contains(where: { $0.text.contains("unloaded or changed while routing") })
        else {
            return fail("describe_phase C1h(i) Unload during E2B routing reopened model: opens=\(hOpenCount) runs=\(hRunCount) loaded=\(controller.describeModelLoaded)")
        }

        // (ii) Direct button pressed while an older E2B question is routing wins over E2B.
        let h2Gate = DispatchSemaphore(value: 0)
        let h2Release = DispatchSemaphore(value: 0)
        controller.chatTurnRunnerOverrideForSelfTest = { snap, _ in
            h2Gate.signal()
            h2Release.wait()
            var res = BarzMirrorChatTurnResult()
            res.request_id = snap.request_id
            res.action.kind = UInt32(BARZ_MIRROR_CHAT_ACTION_DESCRIBE_CLICK)
            res.tool_calls = 1
            return (Int32(BARZ_MIRROR_CHAT_TURN_OK), res, "", "", "")
        }
        controller.sendChatMessage("stale e2b question")
        guard h2Gate.wait(timeout: .now() + .seconds(2)) == .success else {
            return fail("describe_phase C1h(ii) held E2B did not start")
        }
        controller.describeCurrentClick(question: "direct button wins")
        guard pumpMain(1.0, { !controller.describeActivity.isBusy && hRunCount == 1 }) else {
            return fail("describe_phase C1h(ii) direct button did not complete")
        }
        h2Release.signal()
        controller.flushWorkerSync()
        controller.flushDescribeWorkerSync()
        guard pumpMain(1.0, { !controller.chatActivity.isBusy && !controller.describeActivity.isBusy }) else {
            return fail("describe_phase C1h(ii) older E2B did not settle")
        }
        guard hRunCount == 1 && hLastQuestion == "direct button wins",
              controller.chatMessages.contains(where: { $0.text == "Stopped: replaced by newer question" })
        else {
            return fail("describe_phase C1h(ii) older E2B overwrote direct button or missed replaced status: runs=\(hRunCount) lastQ=\(hLastQuestion) msgs=\(controller.chatMessages.map(\.text))")
        }

        // C1i. Lander #1 & #2: (i) Clicking elsewhere while busy posts an explicit status line
        //      instead of silently dropping the question; (ii) Request B queued while A is still
        //      loading transitions B's activity from `.loadingModel` -> `.describing` once B runs.
        controller.unloadDescribeModel()
        controller.flushDescribeWorkerSync()
        _ = pumpMain(0.2) { !controller.describeModelLoaded }
        controller.newChat()
        let loadAGate = DispatchSemaphore(value: 0)
        let loadARelease = DispatchSemaphore(value: 0)
        controller.onDescribeLoadForSelfTest = {
            loadAGate.signal()
            loadARelease.wait()
        }
        let runBGate = DispatchSemaphore(value: 0)
        let runBRelease = DispatchSemaphore(value: 0)
        var iRunCount = 0
        controller.describeRunnerOverrideForSelfTest = { _, model, _, q in
            iRunCount += 1
            runBGate.signal()
            runBRelease.wait()
            var res = BarzMirrorDescribeResult()
            res.model_kind = model.rawValue
            res.total_ms = 11.0
            return (Int32(BARZ_MIRROR_DESCRIBE_OK), res, "Completed \(q)", "")
        }
        // Queue A (starts loading), then queue B while A is STILL loading (so B starts in
        // `.loadingModel` and posts "Stopped: replaced by newer question").
        controller.describeCurrentClick(question: "first question A")
        guard loadAGate.wait(timeout: .now() + .seconds(2)) == .success else {
            return fail("describe_phase C1i load A did not start")
        }
        controller.describeCurrentClick(question: "second question B")
        guard controller.chatMessages.contains(where: { $0.text == "Stopped: replaced by newer question" }) else {
            return fail("describe_phase C1i missing replaced status line")
        }
        if case .loadingModel = controller.describeActivity {
            // Expected before A finishes loading.
        } else {
            return fail("describe_phase C1i expected B to start in .loadingModel, got \(controller.describeActivity)")
        }
        // Release A's load -> B enters runner -> pump main -> B MUST transition to `.describing`!
        loadARelease.signal()
        guard runBGate.wait(timeout: .now() + .seconds(2)) == .success else {
            return fail("describe_phase C1i B did not reach runner after A loaded")
        }
        guard pumpMain(0.5, {
            if case .describing = controller.describeActivity { return true }
            return false
        }) else {
            return fail("describe_phase C1i queued B stuck on Loading instead of .describing: \(controller.describeActivity)")
        }
        // While B is actively describing, click elsewhere (`fidN1`): must post explicit
        // "Stopped: click changed" status line and settle to `.idle`!
        let clickAwaySem = DispatchSemaphore(value: 0)
        controller.submitSelect(expectedFrameId: fidN1, u: 0.25, v: 0.25) { _, _ in clickAwaySem.signal() }
        clickAwaySem.wait()
        guard pumpMain(0.5, {
            !controller.describeActivity.isBusy
                && controller.chatMessages.contains(where: { $0.text == "Stopped: click changed" })
        }) else {
            return fail("describe_phase C1i clicking elsewhere while busy did not post status line: \(controller.chatMessages.map(\.text))")
        }
        runBRelease.signal()
        controller.flushDescribeWorkerSync()
        _ = pumpMain(0.2) { true }
        guard !controller.chatMessages.contains(where: { $0.text.contains("Completed second question B") }) else {
            return fail("describe_phase C1i clicked-away B unexpectedly printed answer")
        }

        // C1j. Commit D lifecycle (Astra #2): held A load -> B -> A mid-load switch, waiting
        //      message, close-before-open (never two identities live at once), and stale load
        //      callback never relabelling current state.
        controller.unloadDescribeModel()
        controller.flushDescribeWorkerSync()
        _ = pumpMain(0.2) { !controller.describeModelLoaded }
        controller.newChat()
        let jLock = NSLock()
        var jLiveIdentities = 0
        var jMaxIdentities = 0
        var jLoadedLog: [(MirrorDescribeModel, String)] = []
        var jClosedLog: [(MirrorDescribeModel, String)] = []
        let jLoadAGate = DispatchSemaphore(value: 0)
        let jLoadARelease = DispatchSemaphore(value: 0)
        var jBlockNextLoad = true
        controller.onDescribeLoadForSelfTest = {
            let shouldBlock: Bool = {
                jLock.lock()
                defer { jLock.unlock() }
                let b = jBlockNextLoad
                jBlockNextLoad = false
                return b
            }()
            if shouldBlock {
                jLoadAGate.signal()
                jLoadARelease.wait()
            }
        }
        controller.onDescribeLoadIdentityForSelfTest = { model, dir in
            jLock.lock()
            jLiveIdentities += 1
            if jLiveIdentities > jMaxIdentities { jMaxIdentities = jLiveIdentities }
            jLoadedLog.append((model, dir))
            jLock.unlock()
        }
        controller.onDescribeCloseIdentityForSelfTest = { model, dir in
            jLock.lock()
            jLiveIdentities = max(0, jLiveIdentities - 1)
            jClosedLog.append((model, dir))
            jLock.unlock()
        }
        controller.describeRunnerOverrideForSelfTest = { _, model, _, q in
            var res = BarzMirrorDescribeResult()
            res.model_kind = model.rawValue
            res.total_ms = 9.0
            return (Int32(BARZ_MIRROR_DESCRIBE_OK), res, "Mock \(model.displayName): \(q)", "")
        }
        controller.setDescribeModel(.qwen4Mlx4Bit)
        controller.setDescribeWeightsPath("/tmp/mock-qwen4", for: .qwen4Mlx4Bit)
        controller.setDescribeWeightsPath("/tmp/mock-12b-a", for: .gemma412BMlx8Bit)
        controller.describeCurrentClick(question: "load A first")
        guard jLoadAGate.wait(timeout: .now() + .seconds(2)) == .success else {
            return fail("describe_phase C1j load A did not enter worker")
        }
        // Switch A -> B while A is STILL loading -> must show closing old model!
        controller.setDescribeModel(.gemma412BMlx8Bit)
        guard controller.describeClosingOldModel == .qwen4Mlx4Bit else {
            jLoadARelease.signal()
            return fail("describe_phase C1j expected describeClosingOldModel == .qwen4Mlx4Bit, got \(String(describing: controller.describeClosingOldModel))")
        }
        // Queue a request on B while A is still loading -> activity MUST be `.waitingToClose`.
        controller.describeCurrentClick(question: "request on B while A closes")
        if case .waitingToClose(_, let m, let prev) = controller.describeActivity,
           m == .gemma412BMlx8Bit && prev == .qwen4Mlx4Bit
        {
            // Expected waiting state.
        } else {
            jLoadARelease.signal()
            return fail("describe_phase C1j expected .waitingToClose(12B, prev: Qwen4), got \(controller.describeActivity)")
        }
        // Switch BACK B -> A BEFORE A finishes loading (`held A -> B -> A`).
        controller.setDescribeModel(.qwen4Mlx4Bit)
        jLoadARelease.signal()
        controller.flushWorkerSync()
        controller.flushDescribeWorkerSync()
        guard pumpMain(1.0, { !controller.describeActivity.isBusy && controller.describeClosingOldModel == nil }) else {
            return fail("describe_phase C1j held A->B->A did not clear waiting state")
        }
        // Stale A load MUST have closed immediately without leaving `describeModelLoaded == true`.
        guard !controller.describeModelLoaded, controller.describeLoadedModel == .off, jLiveIdentities == 0, jMaxIdentities == 1 else {
            return fail("describe_phase C1j stale A load left model loaded or overlapped: loaded=\(controller.describeModelLoaded) model=\(controller.describeLoadedModel) live=\(jLiveIdentities) max=\(jMaxIdentities)")
        }
        // Now a fresh request on A loads cleanly and answers, then switching to B closes A BEFORE
        // opening B (`jMaxIdentities == 1`) and labels the answer with `"Gemma 4 12B 8-bit"`.
        controller.describeCurrentClick(question: "fresh on A")
        guard pumpMain(1.0, {
            !controller.describeActivity.isBusy && controller.describeModelLoaded && controller.describeLoadedModel == .qwen4Mlx4Bit
        }) else {
            return fail("describe_phase C1j fresh A request failed")
        }
        controller.setDescribeModel(.gemma412BMlx8Bit)
        controller.flushDescribeWorkerSync()
        _ = pumpMain(0.5) { !controller.describeModelLoaded }
        controller.describeCurrentClick(question: "fresh on B")
        guard pumpMain(1.0, {
            !controller.describeActivity.isBusy
                && controller.describeModelLoaded
                && controller.describeLoadedModel == .gemma412BMlx8Bit
                && controller.chatMessages.contains(where: { $0.modelBadge == "Gemma 4 12B 8-bit" })
        }) else {
            return fail("describe_phase C1j fresh B request failed or wrong badge: msgs=\(controller.chatMessages.map(\.modelBadge))")
        }
        guard jMaxIdentities == 1, jLiveIdentities == 1 else {
            return fail("describe_phase C1j live identities overlapped: live=\(jLiveIdentities) max=\(jMaxIdentities)")
        }

        // C1k. Commit D lifecycle (Astra #2): same-kind folder change while loading
        //      (`(Gemma412B, dirA) -> (Gemma412B, dirB)`).
        controller.unloadDescribeModel()
        controller.flushDescribeWorkerSync()
        _ = pumpMain(0.2) { !controller.describeModelLoaded }
        let kGate = DispatchSemaphore(value: 0)
        let kRelease = DispatchSemaphore(value: 0)
        var kBlockFirst = true
        controller.onDescribeLoadForSelfTest = {
            let b: Bool = {
                jLock.lock()
                defer { jLock.unlock() }
                let cur = kBlockFirst
                kBlockFirst = false
                return cur
            }()
            if b {
                kGate.signal()
                kRelease.wait()
            }
        }
        jLoadedLog.removeAll()
        jClosedLog.removeAll()
        controller.setDescribeWeightsPath("/tmp/mock-12b-dirA", for: .gemma412BMlx8Bit)
        controller.describeCurrentClick(question: "load dirA")
        guard kGate.wait(timeout: .now() + .seconds(2)) == .success else {
            return fail("describe_phase C1k dirA load did not start")
        }
        controller.setDescribeWeightsPath("/tmp/mock-12b-dirB", for: .gemma412BMlx8Bit)
        guard controller.describeClosingOldModel == .gemma412BMlx8Bit else {
            kRelease.signal()
            return fail("describe_phase C1k folder change while loading did not set describeClosingOldModel")
        }
        kRelease.signal()
        controller.flushWorkerSync()
        controller.flushDescribeWorkerSync()
        guard pumpMain(1.0, { !controller.describeActivity.isBusy && controller.describeClosingOldModel == nil }) else {
            return fail("describe_phase C1k folder change did not settle")
        }
        guard !controller.describeModelLoaded, jLiveIdentities == 0 else {
            return fail("describe_phase C1k dirA stayed loaded after folder change: loaded=\(controller.describeModelLoaded) live=\(jLiveIdentities)")
        }
        controller.describeCurrentClick(question: "load dirB")
        guard pumpMain(1.0, { !controller.describeActivity.isBusy && controller.describeModelLoaded }) else {
            return fail("describe_phase C1k dirB did not load after folder change")
        }
        guard jLoadedLog.last?.1 == "/tmp/mock-12b-dirB", jMaxIdentities == 1 else {
            return fail("describe_phase C1k expected last loaded dirB with max=1, got log=\(jLoadedLog) max=\(jMaxIdentities)")
        }

        // C1l. Pre-allocation weights folder validation (`validateDescribeWeightsDir`): verifies
        //      model_type and stored quantization before any MLX allocation.
        do {
            let fm = FileManager.default
            let tmpRoot = fm.temporaryDirectory.appendingPathComponent("barz_desc_val_\(UUID().uuidString)")
            defer { try? fm.removeItem(at: tmpRoot) }
            let g12bTemplate = "{%- if add_generation_prompt -%}{{- '<|turn>model\\n' -}}{%- if not enable_thinking -%}{{- '<|channel>thought\\n<channel|>' -}}{%- endif -%}{%- endif -%}"
            func makeStubDir(_ name: String, configJson: String, files: [String]) throws -> String {
                let d = tmpRoot.appendingPathComponent(name)
                try fm.createDirectory(at: d, withIntermediateDirectories: true)
                try configJson.write(to: d.appendingPathComponent("config.json"), atomically: true, encoding: .utf8)
                for f in files {
                    let body = (f == "chat_template.jinja") ? g12bTemplate : "{}"
                    try body.write(to: d.appendingPathComponent(f), atomically: true, encoding: .utf8)
                }
                return d.path
            }
            let dir12b8 = try makeStubDir(
                "12b_8bit",
                configJson: #"{"model_type":"gemma4_unified","quantization":{"bits":8,"group_size":64}}"#,
                files: ["model.safetensors", "tokenizer.json", "chat_template.jinja"]
            )
            let dir12bBf16 = try makeStubDir(
                "12b_bf16",
                configJson: #"{"model_type":"gemma4_unified"}"#,
                files: ["model.safetensors", "tokenizer.json", "chat_template.jinja"]
            )
            let dir12b4 = try makeStubDir(
                "12b_4bit",
                configJson: #"{"model_type":"gemma4_unified","quantization":{"bits":4,"group_size":64}}"#,
                files: ["model.safetensors", "tokenizer.json", "chat_template.jinja"]
            )
            let dirE2b = try makeStubDir(
                "e2b_4bit",
                configJson: #"{"model_type":"gemma4","quantization":{"bits":4,"group_size":64}}"#,
                files: ["model.safetensors", "tokenizer.json", "chat_template.jinja"]
            )
            let dirQwen = try makeStubDir(
                "qwen4",
                configJson: #"{"model_type":"qwen4_moe"}"#,
                files: ["model.safetensors.index.json", "tokenizer.json"]
            )
            guard validateDescribeWeightsDir(model: .gemma412BMlx8Bit, path: dir12b8) == nil,
                  validateDescribeWeightsDir(model: .qwen4Mlx4Bit, path: dirQwen) == nil,
                  validateDescribeWeightsDir(model: .gemma412BMlx8Bit, path: dir12bBf16) != nil,
                  validateDescribeWeightsDir(model: .gemma412BMlx8Bit, path: dir12b4) != nil,
                  validateDescribeWeightsDir(model: .gemma412BMlx8Bit, path: dirE2b) != nil,
                  validateDescribeWeightsDir(model: .gemma412BMlx8Bit, path: dirQwen) != nil,
                  validateDescribeWeightsDir(model: .qwen4Mlx4Bit, path: dir12b8) != nil,
                  validateDescribeWeightsDir(model: .qwen4Mlx4Bit, path: dirE2b) != nil
            else {
                return fail("describe_phase C1l validateDescribeWeightsDir mismatch")
            }
        } catch {
            return fail("describe_phase C1l temp fixture creation failed: \(error)")
        }

        // C1m. Astra #1: Warm A -> B -> A while `describeWorker` is held and with NO further
        //      Send must clear `describeModelLoaded`, `describeLoadedModel`, `describeClosingOldModel`,
        //      and drop the live handle (even though the second switch bumped the epoch again).
        controller.unloadDescribeModel()
        controller.flushDescribeWorkerSync()
        _ = pumpMain(0.2) { !controller.describeModelLoaded }
        controller.onDescribeLoadForSelfTest = nil
        controller.describeLoadErrorOverrideForSelfTest = nil
        controller.setDescribeModel(.qwen4Mlx4Bit)
        controller.setDescribeWeightsPath("/tmp/mock-qwen4-warm", for: .qwen4Mlx4Bit)
        controller.describeCurrentClick(question: "warm up A")
        guard pumpMain(1.0, {
            !controller.describeActivity.isBusy
                && controller.describeModelLoaded
                && controller.describeLoadedModel == .qwen4Mlx4Bit
                && jLiveIdentities == 1
        }) else {
            return fail("describe_phase C1m warm A setup failed")
        }
        let mHoldEntered = DispatchSemaphore(value: 0)
        let mHoldRelease = DispatchSemaphore(value: 0)
        controller.enqueueDescribeWorkerTask {
            mHoldEntered.signal()
            mHoldRelease.wait()
        }
        guard mHoldEntered.wait(timeout: .now() + .seconds(2)) == .success else {
            return fail("describe_phase C1m worker hold did not start")
        }
        controller.setDescribeModel(.gemma412BMlx8Bit)
        controller.setDescribeModel(.qwen4Mlx4Bit)
        // Immediately cleared on main at invalidation (even before worker drains):
        guard !controller.describeModelLoaded && controller.describeLoadedModel == .off else {
            mHoldRelease.signal()
            return fail("describe_phase C1m warm A->B->A left loaded flag set before worker drain")
        }
        mHoldRelease.signal()
        controller.flushDescribeWorkerSync()
        guard pumpMain(1.0, { !controller.describeModelLoaded && controller.describeLoadedModel == .off && controller.describeClosingOldModel == nil }) else {
            return fail("describe_phase C1m warm A->B->A did not keep loaded state cleared after worker drain")
        }
        guard jLiveIdentities == 0 else {
            return fail("describe_phase C1m warm A->B->A leaked live handle: live=\(jLiveIdentities)")
        }

        // C1n. Lander #1 + Astra follow-up: Reach a worker-side same-epoch identity mismatch
        //      WITHOUT a preceding unload, then fail opening the new identity through the shared
        //      production transition. Verify `describeModelLoaded == false`, `describeLoadedModel
        //      == .off`, `describeError != nil`, old handle dropped (`jLiveIdentities == 0`), and
        //      the next request back to the old identity starts in `.loadingModel` (NOT `.describing`).
        controller.setDescribeModel(.gemma412BMlx8Bit)
        controller.setDescribeWeightsPath("/tmp/mock-12b-good", for: .gemma412BMlx8Bit)
        controller.describeCurrentClick(question: "load good dir")
        guard pumpMain(1.0, {
            !controller.describeActivity.isBusy
                && controller.describeModelLoaded
                && controller.describeLoadedModel == .gemma412BMlx8Bit
                && jLiveIdentities == 1
        }) else {
            return fail("describe_phase C1n good dir load failed")
        }
        controller.describeLoadErrorOverrideForSelfTest = { _, dir in
            dir == "/tmp/mock-12b-broken" ? "simulated open failure on broken dir" : nil
        }
        // Swap folder WITHOUT unloading or bumping epoch so `describeWorker` itself hits the
        // same-epoch identity mismatch close + shared failed-open transition!
        controller.setDescribeWeightsPathWithoutUnloadForSelfTest("/tmp/mock-12b-broken", for: .gemma412BMlx8Bit)
        guard controller.describeModelLoaded && jLiveIdentities == 1 else {
            return fail("describe_phase C1n precondition expected warm identity still live before mismatch")
        }
        controller.describeCurrentClick(question: "try broken dir same epoch")
        guard pumpMain(1.0, {
            !controller.describeActivity.isBusy && controller.describeError != nil
        }) else {
            return fail("describe_phase C1n failed open did not surface error")
        }
        guard !controller.describeModelLoaded && controller.describeLoadedModel == .off && jLiveIdentities == 0 else {
            return fail("describe_phase C1n failed open left stale loaded state: loaded=\(controller.describeModelLoaded) model=\(controller.describeLoadedModel) live=\(jLiveIdentities)")
        }
        // Switch back to `/tmp/mock-12b-good` WITHOUT unload and verify it enters `.loadingModel`
        // (NOT `.describing`), proving `lockedDescribeLoadedIdentity` was cleared by the shared worker path!
        let nGate = DispatchSemaphore(value: 0)
        let nRelease = DispatchSemaphore(value: 0)
        controller.describeLoadErrorOverrideForSelfTest = nil
        controller.onDescribeLoadForSelfTest = {
            nGate.signal()
            nRelease.wait()
        }
        controller.setDescribeWeightsPathWithoutUnloadForSelfTest("/tmp/mock-12b-good", for: .gemma412BMlx8Bit)
        controller.describeCurrentClick(question: "reload good dir")
        if case .loadingModel(_, let m) = controller.describeActivity, m == .gemma412BMlx8Bit {
            // Expected: must reload cleanly after prior failure.
        } else {
            nRelease.signal()
            return fail("describe_phase C1n reload after failed open did not start in .loadingModel: \(controller.describeActivity)")
        }
        guard nGate.wait(timeout: .now() + .seconds(2)) == .success else {
            return fail("describe_phase C1n reload did not enter worker load")
        }
        nRelease.signal()
        guard pumpMain(1.0, { !controller.describeActivity.isBusy && controller.describeModelLoaded }) else {
            return fail("describe_phase C1n reload did not complete")
        }
        controller.onDescribeLoadForSelfTest = nil

        // C1o. Astra #2: Changing the active model's folder while NOTHING is loaded yet still
        //      invalidates a pending E2B `describe_click` handoff so it cannot open the model.
        controller.unloadDescribeModel()
        controller.flushDescribeWorkerSync()
        _ = pumpMain(0.2) { !controller.describeModelLoaded }
        controller.newChat()
        var oRunCount = 0
        controller.describeRunnerOverrideForSelfTest = { _, model, _, q in
            oRunCount += 1
            var res = BarzMirrorDescribeResult()
            res.model_kind = model.rawValue
            res.total_ms = 8.0
            return (Int32(BARZ_MIRROR_DESCRIBE_OK), res, "Should not run: \(q)", "")
        }
        let oGate = DispatchSemaphore(value: 0)
        let oRelease = DispatchSemaphore(value: 0)
        controller.chatTurnRunnerOverrideForSelfTest = { snap, _ in
            oGate.signal()
            oRelease.wait()
            var res = BarzMirrorChatTurnResult()
            res.request_id = snap.request_id
            res.action.kind = UInt32(BARZ_MIRROR_CHAT_ACTION_DESCRIBE_CLICK)
            res.tool_calls = 1
            return (Int32(BARZ_MIRROR_CHAT_TURN_OK), res, "", "", "")
        }
        controller.setDescribeModel(.gemma412BMlx8Bit)
        controller.setDescribeWeightsPath("/tmp/mock-12b-idle-a", for: .gemma412BMlx8Bit)
        guard !controller.describeModelLoaded && !controller.describeActivity.isBusy else {
            return fail("describe_phase C1o precondition expected idle unloaded describer")
        }
        controller.sendChatMessage("what is this before idle folder change?")
        guard oGate.wait(timeout: .now() + .seconds(2)) == .success else {
            return fail("describe_phase C1o held E2B did not start")
        }
        controller.setDescribeWeightsPath("/tmp/mock-12b-idle-b", for: .gemma412BMlx8Bit)
        oRelease.signal()
        controller.flushWorkerSync()
        controller.flushDescribeWorkerSync()
        guard pumpMain(1.0, { !controller.chatActivity.isBusy && !controller.describeActivity.isBusy }) else {
            return fail("describe_phase C1o did not settle after E2B release")
        }
        guard oRunCount == 0 && !controller.describeModelLoaded,
              controller.chatMessages.contains(where: { $0.text.contains("unloaded or changed while routing") })
        else {
            return fail("describe_phase C1o idle folder change did not invalidate pending E2B handoff: runs=\(oRunCount) loaded=\(controller.describeModelLoaded) msgs=\(controller.chatMessages.map(\.text))")
        }

        controller.unloadDescribeModel()
        controller.flushDescribeWorkerSync()
        controller.setDescribeModel(.off)
        controller.onDescribeLoadForSelfTest = nil
        controller.onDescribeLoadIdentityForSelfTest = nil
        controller.onDescribeCloseIdentityForSelfTest = nil
        controller.describeLoadErrorOverrideForSelfTest = nil
        controller.describeRunnerOverrideForSelfTest = nil
        controller.chatTurnRunnerOverrideForSelfTest = nil
        // Restore explicit CLI weights paths after C1j/C1k/C1m/C1n/C1o mock paths.
        controller.setDescribeWeightsPath(args.qwen4WeightsDir, for: .qwen4Mlx4Bit)
        controller.setDescribeWeightsPath(args.gemma412BWeightsDir, for: .gemma412BMlx8Bit)

        // C2. Live side-by-side describer measurements (Qwen4 4-bit and/or Gemma 4 12B 8-bit):
        //     load, first answer, warm answer, overlay lag, offscreen GPU presentation gaps
        //     (`MTLCommandBuffer.gpuEndTime`), unload + post-clear_cache() DINOv3 step, plus live
        //     Qwen4 <-> Gemma 4 12B switching (proving `max_simultaneous_handles == 1` and non-
        //     overlapping MLX active memory) and E2B `describe_click` handoff to 12B!
        var liveDescribeParts: [String] = []
        if args.qwen4WeightsDir != nil || args.gemma412BWeightsDir != nil {
            // Helper: run a paced 60 Hz offscreen Metal draw loop (with 30 Hz DINOv3 pushes every
            // 2nd tick) on the calling thread while `work` runs concurrently on a background thread.
            // Measures CPU draw-start gap (`displayFrameMsStats`) AND actual Metal GPU completion
            // gap (`presentedGapStats`, via `MTLCommandBuffer.gpuEndTime`) separately!
            func measureWith60HzDisplay(
                label: String,
                maxTicks: UInt64 = 1800,
                work: @escaping () -> Void
            ) -> (
                wallMs: Double,
                ticks: UInt64,
                drawP50: Double,
                drawP95: Double,
                presP50: Double,
                presP95: Double,
                presMax: Double,
                ageP95: Double
            )? {
                controller.resetStatsForSelfTest()
                let doneGroup = DispatchGroup()
                doneGroup.enter()
                let tWork0 = monotonicNowNs()
                var workWallMs = 0.0
                DispatchQueue.global(qos: .userInitiated).async {
                    defer {
                        workWallMs = Double(monotonicNowNs() - tWork0) / 1_000_000.0
                        doneGroup.leave()
                    }
                    work()
                }
                let period60Ns: UInt64 = 16_666_667
                let tLoop0 = monotonicNowNs()
                var ticks: UInt64 = 0
                var finishedInLoop = false
                while ticks < maxTicks {
                    if doneGroup.wait(timeout: .now()) == .success {
                        finishedInLoop = true
                        break
                    }
                    let now = monotonicNowNs()
                    let item = loadedFrames[Int(ticks / 2) % loadedFrames.count]
                    if ticks % 2 == 0 {
                        let fid = nextFid; nextFid &+= 1
                        controller.enqueueFrame(CapturedFrame(
                            frameId: fid, captureNs: now,
                            pixelBuffer: item.pb, srcWidth: item.w, srcHeight: item.h, mirrored: false
                        ))
                    }
                    if let ov = controller.latestOverlaySlot.get() {
                        let (ok, _) = renderer.renderOffscreen(
                            cameraBuffer: item.pb, overlay: ov,
                            viewMode: .overlay, blend: 0.55,
                            outputWidth: 640, outputHeight: 360,
                            readbackImage: false
                        )
                        if !ok { return nil }
                    }
                    ticks &+= 1
                    let nextDl = tLoop0 &+ ticks &* period60Ns
                    let after = monotonicNowNs()
                    if nextDl > after { usleep(UInt32((nextDl - after) / 1_000)) }
                }
                if !finishedInLoop {
                    guard doneGroup.wait(timeout: .now() + .seconds(60)) == .success else { return nil }
                }
                renderer.waitForInFlightDraws()
                let drawP = renderer.displayFrameMsStats.percentiles()
                let presP = renderer.presentedGapStats()
                let ageP = renderer.overlayAgeMsStats.percentiles()
                if verifyAndResetRenderStats("describe_\(label)") != nil { return nil }
                return (workWallMs, ticks, drawP.median, drawP.p95, presP.median, presP.p95, presP.max, ageP.p95)
            }

            // Prepare a real clicked frame pinned in MirrorEngine's ring.
            let realFid = nextFid; nextFid &+= 1
            controller.enqueueFrame(CapturedFrame(
                frameId: realFid, captureNs: monotonicNowNs(),
                pixelBuffer: loadedFrames[0].pb, srcWidth: loadedFrames[0].w, srcHeight: loadedFrames[0].h, mirrored: false
            ))
            controller.flushWorkerSync()
            let realSelSem = DispatchSemaphore(value: 0)
            controller.submitSelect(expectedFrameId: realFid, u: args.clickU, v: args.clickV) { _, _ in
                realSelSem.signal()
            }
            realSelSem.wait()
            guard let realStill = controller.getPinnedStillSync() else {
                return fail("describe_phase C2 failed to pin real clicked still")
            }
            guard pumpMain(1.0, { controller.activeClickId == realStill.clickId }) else {
                return fail("describe_phase C2 main activeClickId did not sync to pinned still \(realStill.clickId) (got \(controller.activeClickId))")
            }

            func runLiveDescribeBench(tag: String, model: MirrorDescribeModel, dir: String) -> String? {
                let memBeforeLoad = Double(barz_mirror_memory_bytes()) / 1_048_576.0
                var openErrStr: String?
                guard let loadMeas = measureWith60HzDisplay(label: "\(tag)_load", work: {
                    openErrStr = controller.openDescribeModelSync(model: model, dir: dir)
                }) else {
                    return nil
                }
                if let err = openErrStr {
                    fputs("describe_phase C2 \(tag) open failed: \(err)\n", stderr)
                    return nil
                }
                defer { controller.closeDescribeModelSync() }
                let memAfterLoad = Double(barz_mirror_memory_bytes()) / 1_048_576.0
                var mlxActLoad: Int = 0
                var mlxCacheLoad: Int = 0
                barz_mirror_mlx_memory_bytes(&mlxActLoad, &mlxCacheLoad)

                var firstOut: (code: Int32, result: BarzMirrorDescribeResult, answer: String, error: String)?
                guard let firstMeas = measureWith60HzDisplay(label: "\(tag)_first", work: {
                    firstOut = controller.describePinnedStillSync(still: realStill, maxAnswerTokens: 48)
                }) else { return nil }
                guard let cOut = firstOut, cOut.code == BARZ_MIRROR_DESCRIBE_OK, !cOut.answer.isEmpty else {
                    fputs("describe_phase C2 \(tag) first answer failed: \(String(describing: firstOut))\n", stderr)
                    return nil
                }

                var warmOut: (code: Int32, result: BarzMirrorDescribeResult, answer: String, error: String)?
                guard let warmMeas = measureWith60HzDisplay(label: "\(tag)_warm", work: {
                    warmOut = controller.describePinnedStillSync(still: realStill, maxAnswerTokens: 48)
                }) else { return nil }
                guard let wOut = warmOut, wOut.code == BARZ_MIRROR_DESCRIBE_OK, !wOut.answer.isEmpty else {
                    fputs("describe_phase C2 \(tag) warm answer failed: \(String(describing: warmOut))\n", stderr)
                    return nil
                }

                var chunkNote = "not_needed"
                if model == .qwen4Mlx4Bit && warmMeas.presMax > 50.0 {
                    controller.setDescribePrefillChunkSync(64)
                    var chOut: (code: Int32, result: BarzMirrorDescribeResult, answer: String, error: String)?
                    if let chMeas = measureWith60HzDisplay(label: "\(tag)_chunk64", work: {
                        chOut = controller.describePinnedStillSync(still: realStill, maxAnswerTokens: 48)
                    }), let co = chOut, co.code == BARZ_MIRROR_DESCRIBE_OK {
                        chunkNote = String(
                            format: "chunk64(vis=%.0f pre=%.0f dec=%.0f presP95=%.1f presMax=%.1fms)",
                            co.result.vision_ms, co.result.prefill_ms, co.result.decode_ms, chMeas.presP95, chMeas.presMax
                        )
                    }
                    controller.setDescribePrefillChunkSync(0)
                }

                let memBeforeUnload = Double(barz_mirror_memory_bytes()) / 1_048_576.0
                let tUnload0 = monotonicNowNs()
                controller.closeDescribeModelSync()
                let unloadMs = Double(monotonicNowNs() - tUnload0) / 1_000_000.0
                let memRightAfterUnload = Double(barz_mirror_memory_bytes()) / 1_048_576.0
                var mlxActAfterUnload: Int = 0
                var mlxCacheAfterUnload: Int = 0
                barz_mirror_mlx_memory_bytes(&mlxActAfterUnload, &mlxCacheAfterUnload)
                usleep(100_000)
                let memAfterPauseUnload = Double(barz_mirror_memory_bytes()) / 1_048_576.0

                controller.resetStatsForSelfTest()
                let postFid0 = nextFid; nextFid &+= 1
                controller.enqueueFrame(CapturedFrame(
                    frameId: postFid0, captureNs: monotonicNowNs(),
                    pixelBuffer: loadedFrames[0].pb, srcWidth: loadedFrames[0].w, srcHeight: loadedFrames[0].h, mirrored: false
                ))
                controller.flushWorkerSync()
                let firstPostUnloadStepMs = controller.modelMsStats.percentiles().median
                for k in 0..<10 {
                    let pfid = nextFid; nextFid &+= 1
                    let item = loadedFrames[k % loadedFrames.count]
                    controller.enqueueFrame(CapturedFrame(
                        frameId: pfid, captureNs: monotonicNowNs(),
                        pixelBuffer: item.pb, srcWidth: item.w, srcHeight: item.h, mirrored: false
                    ))
                    controller.flushWorkerSync()
                    if let ov = controller.latestOverlaySlot.get() {
                        let (ok, _) = renderer.renderOffscreen(
                            cameraBuffer: item.pb, overlay: ov,
                            viewMode: .overlay, blend: 0.55,
                            outputWidth: 640, outputHeight: 360,
                            readbackImage: false
                        )
                        if !ok { return nil }
                    }
                    usleep(16_667)
                }
                renderer.waitForInFlightDraws()
                let postPres = renderer.presentedGapStats()
                let memAfterPostDino = Double(barz_mirror_memory_bytes()) / 1_048_576.0
                if verifyAndResetRenderStats("describe_\(tag)_post_unload") != nil { return nil }

                return String(
                    format: "%@[load=%.2fs mem=%.0f->%.0fMiB(mlxAct=%.0f cache=%.0f) drawP95=%.1f presP95=%.1f presMax=%.1fms ageP95=%.1fms | first(vis=%.0f pre=%.0f dec=%.0f tot=%.0f drawP95=%.1f presP95=%.1f presMax=%.1fms ageP95=%.1fms) | warm(vis=%.0f pre=%.0f dec=%.0f tot=%.0f drawP95=%.1f presP95=%.1f presMax=%.1fms ageP95=%.1fms) | %@ | unload=%.1fms mem=%.0f->%.0f->%.0f->%.0fMiB(mlxAct=%.0f cache=%.0f) postDino1=%.1fms postPresMax=%.1fms | ans=%@]",
                    tag,
                    loadMeas.wallMs / 1000.0, memBeforeLoad, memAfterLoad,
                    Double(mlxActLoad) / 1_048_576.0, Double(mlxCacheLoad) / 1_048_576.0,
                    loadMeas.drawP95, loadMeas.presP95, loadMeas.presMax, loadMeas.ageP95,
                    cOut.result.vision_ms, cOut.result.prefill_ms, cOut.result.decode_ms, cOut.result.total_ms,
                    firstMeas.drawP95, firstMeas.presP95, firstMeas.presMax, firstMeas.ageP95,
                    wOut.result.vision_ms, wOut.result.prefill_ms, wOut.result.decode_ms, wOut.result.total_ms,
                    warmMeas.drawP95, warmMeas.presP95, warmMeas.presMax, warmMeas.ageP95,
                    chunkNote,
                    unloadMs, memBeforeUnload, memRightAfterUnload, memAfterPauseUnload, memAfterPostDino,
                    Double(mlxActAfterUnload) / 1_048_576.0, Double(mlxCacheAfterUnload) / 1_048_576.0,
                    firstPostUnloadStepMs, postPres.max,
                    wOut.answer
                )
            }

            if let d12b = args.gemma412BWeightsDir {
                guard let summary = runLiveDescribeBench(tag: "gemma4_12b", model: .gemma412BMlx8Bit, dir: d12b) else {
                    return fail("describe_phase C2 gemma4_12b live benchmark failed")
                }
                liveDescribeParts.append(summary)
            }
            if let qwenDir = args.qwen4WeightsDir {
                guard let summary = runLiveDescribeBench(tag: "qwen4", model: .qwen4Mlx4Bit, dir: qwenDir) else {
                    return fail("describe_phase C2 qwen4 live benchmark failed")
                }
                liveDescribeParts.append(summary)
            }

            // C2-Switch: live Qwen4 -> Gemma 4 12B switch through real MirrorController UI methods,
            // asserting `max_simultaneous_handles == 1` and MLX active memory drops from Qwen4
            // (~19+ GiB) to 12B (~12 GiB) so both models are NEVER resident simultaneously!
            if args.qwen4WeightsDir != nil && args.gemma412BWeightsDir != nil {
                var liveH: Int = 0
                var maxH: Int = 0
                barz_mirror_describe_live_handle_stats(&liveH, &maxH, true)
                controller.newChat()
                controller.setDescribeModel(.qwen4Mlx4Bit)
                controller.describeCurrentClick(question: "What is this?")
                guard pumpMain(30.0, {
                    !controller.describeActivity.isBusy
                        && controller.describeModelLoaded
                        && controller.describeLoadedModel == .qwen4Mlx4Bit
                        && controller.chatMessages.contains(where: { $0.modelBadge == "Qwen4 4-bit" })
                }) else {
                    return fail("describe_phase C2-Switch Qwen4 load/answer failed: act=\(controller.describeActivity) err=\(controller.describeError ?? "nil") msgs=\(controller.chatMessages.map(\.text))")
                }
                var mlxActQwen: Int = 0
                var mlxCacheQwen: Int = 0
                barz_mirror_mlx_memory_bytes(&mlxActQwen, &mlxCacheQwen)

                controller.setDescribeModel(.gemma412BMlx8Bit)
                controller.describeCurrentClick(question: "What is this?")
                guard pumpMain(30.0, {
                    !controller.describeActivity.isBusy
                        && controller.describeModelLoaded
                        && controller.describeLoadedModel == .gemma412BMlx8Bit
                        && controller.chatMessages.contains(where: { $0.modelBadge == "Gemma 4 12B 8-bit" })
                }) else {
                    return fail("describe_phase C2-Switch 12B load/answer failed: act=\(controller.describeActivity) err=\(controller.describeError ?? "nil")")
                }
                var mlxAct12B: Int = 0
                var mlxCache12B: Int = 0
                barz_mirror_mlx_memory_bytes(&mlxAct12B, &mlxCache12B)
                barz_mirror_describe_live_handle_stats(&liveH, &maxH, false)
                guard liveH == 1 && maxH == 1 && mlxAct12B < mlxActQwen else {
                    controller.unloadDescribeModel()
                    controller.flushDescribeWorkerSync()
                    return fail("describe_phase C2-Switch overlap detected: live=\(liveH) max=\(maxH) mlxQwen=\(mlxActQwen) mlx12B=\(mlxAct12B)")
                }

                // If E2B chat weights are also present, verify live E2B `describe_click` handoff
                // to the currently selected Gemma 4 12B 8-bit model!
                var e2b12bNote = "skipped"
                if args.chatWeightsDir != nil {
                    let beforeCount = controller.chatMessages.filter { $0.modelBadge == "Gemma 4 12B 8-bit" }.count
                    controller.sendChatMessage("what is that thing I clicked on?")
                    guard pumpMain(30.0, {
                        !controller.chatActivity.isBusy && !controller.describeActivity.isBusy
                    }) else {
                        return fail("describe_phase C2-Switch E2B->12B handoff timed out")
                    }
                    let afterCount = controller.chatMessages.filter { $0.modelBadge == "Gemma 4 12B 8-bit" }.count
                    guard afterCount == beforeCount + 1 else {
                        return fail("describe_phase C2-Switch E2B->12B handoff did not produce 12B answer: msgs=\(controller.chatMessages.map { "\($0.role):\($0.modelBadge ?? ""):\($0.text)" })")
                    }
                    e2b12bNote = "ok"
                }

                controller.unloadDescribeModel()
                controller.flushDescribeWorkerSync()
                controller.setDescribeModel(.off)
                _ = pumpMain(1.0) { !controller.describeModelLoaded }
                barz_mirror_describe_live_handle_stats(&liveH, &maxH, false)
                guard liveH == 0 && maxH == 1 else {
                    return fail("describe_phase C2-Switch unload left handle live: live=\(liveH) max=\(maxH)")
                }
                liveDescribeParts.append(String(
                    format: "switch_qwen_to_12b[maxHandles=%d mlxAct=%.0f->%.0fMiB e2b_to_12b=%@]",
                    maxH, Double(mlxActQwen) / 1_048_576.0, Double(mlxAct12B) / 1_048_576.0, e2b12bNote
                ))
            }
        }
        let liveDescribeNote = liveDescribeParts.isEmpty ? "skipped (no --qwen4-weights or --gemma4-12b-weights)" : liveDescribeParts.joined(separator: " ; ")
        print("describe_check: pin_N_vs_N2=ok stale_preserve=ok off_default=ok cancel_load_keeps_weights=ok control_no_cancel=ok warm_badge=ok undo_clears_still=ok deinit_worker=ok e2b_route=ok late_cancel_idle=ok unload_blocks_e2b_reopen=ok queued_loading_to_describing=ok click_away_status=ok held_A_B_A=ok folder_change_while_loading=ok validate_dir=ok warm_A_B_A=ok failed_load_clear=ok idle_folder_invalidates_e2b=ok live=\(liveDescribeNote)")
    }

    // --- Phase M: LiftFeat Step 2 — In-Region Motion Carry (zero parity, composable missed-tick
    //     carry + reset-while-published, 30/60 Hz parity, narrow translating patch + Detail
    //     resampling with 1-frame-behind overlay, independent 0->on Motion reset, and live
    //     single-pass Detail+Motion + counter-moving background rejection when --liftfeat given) ---
    do {
        let mw = 32
        let mh = 24
        func makePatchSim(centerU: Float, centerV: Float, halfW: Float, halfH: Float) -> [UInt8] {
            var s = [UInt8](repeating: 0, count: mw * mh)
            for y in 0..<mh {
                let v = (Float(y) + 0.5) / Float(mh)
                for x in 0..<mw {
                    let u = (Float(x) + 0.5) / Float(mw)
                    if abs(u - centerU) <= halfW && abs(v - centerV) <= halfH {
                        s[y * mw + x] = 240
                    }
                }
            }
            return s
        }

        // M1a. motion_carry == 0.0 bit-identical parity (even when a nonzero delta is passed).
        let simM0 = makePatchSim(centerU: 0.45, centerV: 0.50, halfW: 0.16, halfH: 0.16)
        guard renderer.stepSyntheticParticlesForSelfTest(
            simValues: simM0, width: mw, height: mh, peakSim: 0.90,
            ticks: 24, dtSec: 1.0 / 30.0, resetFirst: true,
            seedSalt: 0x5A17_9001, motionCarryDelta: .zero, motionCarryWeight: 0.0
        ) else { return fail("motion_phase M1a baseline synthetic step failed") }
        let m1aBase = renderer.readParticleBoxStatsForSelfTest(uMin: 0.0, uMax: 1.0, vMin: 0.0, vMax: 1.0)
        guard renderer.stepSyntheticParticlesForSelfTest(
            simValues: simM0, width: mw, height: mh, peakSim: 0.90,
            ticks: 24, dtSec: 1.0 / 30.0, resetFirst: true,
            seedSalt: 0x5A17_9001, motionCarryDelta: SIMD2<Float>(0.10, -0.05), motionCarryWeight: 0.0
        ) else { return fail("motion_phase M1a zero-weight synthetic step failed") }
        let m1aZero = renderer.readParticleBoxStatsForSelfTest(uMin: 0.0, uMax: 1.0, vMin: 0.0, vMax: 1.0)
        guard m1aBase.count == m1aZero.count
            && abs(m1aBase.meanU - m1aZero.meanU) < 1e-9
            && abs(m1aBase.meanV - m1aZero.meanV) < 1e-9
            && m1aZero.nanCount == 0 && m1aZero.oobCount == 0
        else {
            return fail("motion_phase M1a zero-weight parity mismatch: base=\(m1aBase) zero=\(m1aZero)")
        }

        // M1b. Composable missed-tick carry (10 -> 11 -> 12 with no draw at 11), repeated draws
        //      at 12 (60 Hz), reset while 12 is still published (pre-reset delta NEVER replayed),
        //      and stale displacement rejection through the real MirrorRenderer.renderOffscreen path.
        _ = controller.resetProgramSync()
        controller.setParticlesForSelfTest(true)
        _ = controller.setParticleMotionCarrySyncForSelfTest(1.0)
        let mGen: UInt64 = 777
        let mEpoch: UInt64 = 42
        let mBaseNs: UInt64 = 10_000_000_000
        let synthOv = OverlaySnapshot(
            revision: 99_001,
            frameId: 99_001,
            captureNs: mBaseNs,
            effectGeneration: mGen,
            srcWidth: 640,
            srcHeight: 360,
            heightPatches: mh,
            widthPatches: mw,
            mirrored: false,
            basisReady: true,
            hasQuery: true,
            hasFeatureChange: false,
            selectedPy: mh / 2,
            selectedPx: mw / 2,
            selectedU: 0.5,
            selectedV: 0.5,
            peakPy: mh / 2,
            peakPx: mw / 2,
            peakSim: 0.90,
            modelMs: 4.0,
            rgb: [UInt8](repeating: 140, count: mw * mh * 3),
            similarity: simM0,
            featureChange: []
        )
        func makeOvAt(_ capNs: UInt64, rev: UInt64) -> OverlaySnapshot {
            OverlaySnapshot(
                revision: rev, frameId: rev, captureNs: capNs, effectGeneration: mGen,
                srcWidth: 640, srcHeight: 360, heightPatches: mh, widthPatches: mw,
                mirrored: false, basisReady: true, hasQuery: true, hasFeatureChange: false,
                selectedPy: mh / 2, selectedPx: mw / 2, selectedU: 0.5, selectedV: 0.5,
                peakPy: mh / 2, peakPx: mw / 2, peakSim: 0.90, modelMs: 4.0,
                rgb: synthOv.rgb, similarity: simM0, featureChange: []
            )
        }
        func publishMotion(
            seq: UInt64,
            cumDu: Double,
            cumDv: Double,
            capNs: UInt64,
            epoch: UInt64 = mEpoch,
            trackId: UInt64 = 1
        ) {
            controller.latestMotionSlot.set(MotionCarrySnapshot(
                revision: seq, motionEpoch: epoch, effectGeneration: mGen, trackId: trackId, frameId: seq,
                prevCaptureNs: capNs > 33_333_333 ? (capNs - 33_333_333) : 0,
                captureNs: capNs, motionSeq: seq,
                stepDu: Float(cumDu), stepDv: Float(cumDv),
                cumDu: cumDu, cumDv: cumDv,
                inliers: 24, regionMatches: 28, emitted: true, motionMs: 0.7
            ))
        }
        controller.latestMotionSlot.set(nil)
        renderer.setActiveMotionEpoch(mEpoch)
        renderer.resetParticlesForSelfTest()
        renderer.resetRenderStats()

        // Tick 0: initial reset draw establishes baseline (0, 0).
        _ = renderer.renderOffscreen(
            cameraBuffer: loadedFrames[0].pb, overlay: makeOvAt(mBaseNs, rev: 99_001),
            outputWidth: 320, outputHeight: 180, readbackImage: false, nowNsOverride: mBaseNs
        )
        // Seq 10 (+0.03), draw once -> applied=1, sumU=0.03.
        publishMotion(seq: 10, cumDu: 0.03, cumDv: 0.0, capNs: mBaseNs + 33_000_000)
        _ = renderer.renderOffscreen(
            cameraBuffer: loadedFrames[0].pb, overlay: makeOvAt(mBaseNs + 33_000_000, rev: 99_002),
            outputWidth: 320, outputHeight: 180, readbackImage: false, nowNsOverride: mBaseNs + 33_000_000
        )
        // Seq 11 (+0.06) missed (no draw), overwritten by Seq 12 (+0.09), then draw -> composed +0.06!
        publishMotion(seq: 11, cumDu: 0.06, cumDv: 0.0, capNs: mBaseNs + 66_000_000)
        publishMotion(seq: 12, cumDu: 0.09, cumDv: 0.0, capNs: mBaseNs + 99_000_000)
        _ = renderer.renderOffscreen(
            cameraBuffer: loadedFrames[0].pb, overlay: makeOvAt(mBaseNs + 99_000_000, rev: 99_003),
            outputWidth: 320, outputHeight: 180, readbackImage: false, nowNsOverride: mBaseNs + 99_000_000
        )
        let st12 = renderer.motionRenderStats()
        guard st12.applied == 2, abs(st12.appliedSumU - 0.09) < 1e-4 else {
            return fail("motion_phase M1b missed-tick 10->11->12 composition failed: \(st12)")
        }
        // Two repeated draws at Seq 12 (60 Hz) -> applied stays 2, skippedDup >= 2.
        for k in 1...2 {
            let t = mBaseNs + 99_000_000 + UInt64(k) * 16_000_000
            _ = renderer.renderOffscreen(
                cameraBuffer: loadedFrames[0].pb, overlay: makeOvAt(mBaseNs + 99_000_000, rev: 99_003),
                outputWidth: 320, outputHeight: 180, readbackImage: false, nowNsOverride: t
            )
        }
        let stDup = renderer.motionRenderStats()
        guard stDup.applied == 2, stDup.skippedDup >= 2, abs(stDup.appliedSumU - 0.09) < 1e-4 else {
            return fail("motion_phase M1b repeated draws at 12 double-applied: \(stDup)")
        }
        // Reset WHILE Seq 12 (cumDu=0.09) is still published -> pre-reset delta must NEVER replay!
        renderer.resetParticlesForSelfTest()
        let tAfterReset = mBaseNs + 150_000_000
        _ = renderer.renderOffscreen(
            cameraBuffer: loadedFrames[0].pb, overlay: makeOvAt(tAfterReset, rev: 99_004),
            outputWidth: 320, outputHeight: 180, readbackImage: false, nowNsOverride: tAfterReset
        )
        _ = renderer.renderOffscreen(
            cameraBuffer: loadedFrames[0].pb, overlay: makeOvAt(tAfterReset + 16_000_000, rev: 99_005),
            outputWidth: 320, outputHeight: 180, readbackImage: false, nowNsOverride: tAfterReset + 16_000_000
        )
        let stReset = renderer.motionRenderStats()
        guard stReset.applied == 2, abs(stReset.appliedSumU - 0.09) < 1e-4 else {
            return fail("motion_phase M1b reset while 12 published replayed pre-reset delta: \(stReset)")
        }
        // Seq 13 (+0.11) after reset -> applies ONLY post-reset +0.02!
        let t13 = tAfterReset + 33_000_000
        publishMotion(seq: 13, cumDu: 0.11, cumDv: 0.0, capNs: t13)
        _ = renderer.renderOffscreen(
            cameraBuffer: loadedFrames[0].pb, overlay: makeOvAt(t13, rev: 99_006),
            outputWidth: 320, outputHeight: 180, readbackImage: false, nowNsOverride: t13
        )
        let st13 = renderer.motionRenderStats()
        guard st13.applied == 3, abs(st13.appliedSumU - 0.11) < 1e-4 else {
            return fail("motion_phase M1b post-reset seq 13 delta wrong: \(st13)")
        }
        // Stale Seq 14 (>250 ms old) -> rejected AND advances baseline so Seq 15 only adds its own +0.02!
        let t14Draw = t13 + 33_000_000
        publishMotion(seq: 14, cumDu: 0.19, cumDv: 0.0, capNs: 1_000_000)
        _ = renderer.renderOffscreen(
            cameraBuffer: loadedFrames[0].pb, overlay: makeOvAt(t14Draw, rev: 99_007),
            outputWidth: 320, outputHeight: 180, readbackImage: false, nowNsOverride: t14Draw
        )
        let stStale = renderer.motionRenderStats()
        guard stStale.applied == 3, stStale.rejectedStale >= 1, abs(stStale.appliedSumU - 0.11) < 1e-4 else {
            return fail("motion_phase M1b stale seq 14 was not rejected: \(stStale)")
        }
        let t15Draw = t14Draw + 33_000_000
        publishMotion(seq: 15, cumDu: 0.21, cumDv: 0.0, capNs: t15Draw)
        _ = renderer.renderOffscreen(
            cameraBuffer: loadedFrames[0].pb, overlay: makeOvAt(t15Draw, rev: 99_008),
            outputWidth: 320, outputHeight: 180, readbackImage: false, nowNsOverride: t15Draw
        )
        let st15 = renderer.motionRenderStats()
        guard st15.applied == 4, abs(st15.appliedSumU - 0.13) < 1e-4 else {
            return fail("motion_phase M1b seq 15 after stale rejection replayed stale jump: \(st15)")
        }
        // Discontinuity skip test (Astra #2): missed +0.05 on trackId=1, then 300 ms LiftFeat gap
        // starts trackId=2 with fresh +0.01 before next draw (< 500 ms renderer particle reset).
        // Renderer must apply ONLY +0.01 (0.13 -> 0.14), NEVER +0.06 (0.19)!
        publishMotion(seq: 16, cumDu: 0.26, cumDv: 0.0, capNs: t15Draw + 33_000_000, trackId: 1)
        let tAfterGapDraw = t15Draw + 366_000_000
        publishMotion(seq: 1, cumDu: 0.01, cumDv: 0.0, capNs: tAfterGapDraw, trackId: 2)
        _ = renderer.renderOffscreen(
            cameraBuffer: loadedFrames[0].pb, overlay: makeOvAt(tAfterGapDraw, rev: 99_009),
            outputWidth: 320, outputHeight: 180, readbackImage: false, nowNsOverride: tAfterGapDraw
        )
        let stGap = renderer.motionRenderStats()
        guard stGap.applied == 5, abs(stGap.appliedSumU - 0.14) < 1e-4 else {
            return fail("motion_phase M1b discontinuity skip merged pre-gap +0.05 with post-gap +0.01: \(stGap)")
        }
        controller.latestMotionSlot.set(nil)
        renderer.waitForInFlightDraws()
        if let err = verifyAndResetRenderStats("motion_phase_M1b") { return fail(err) }

        // M1c. 30 Hz vs 60 Hz identical carry distance across 4 steps of +0.04 UV (0.34 -> 0.50).
        func runMovingCarryParity(ticksPerStep: Int, weight: Float) -> Double {
            let dt = Float(1.0 / Double(30 * ticksPerStep))
            let sim0 = makePatchSim(centerU: 0.34, centerV: 0.50, halfW: 0.07, halfH: 0.14)
            _ = renderer.stepSyntheticParticlesForSelfTest(
                simValues: sim0, width: mw, height: mh, peakSim: 0.90,
                ticks: 30 * ticksPerStep, dtSec: dt, resetFirst: true,
                seedSalt: 0x5A17_9002, motionCarryDelta: .zero, motionCarryWeight: 0.0
            )
            for s in 1...4 {
                let uC: Float = 0.34 + 0.04 * Float(s)
                let simS = makePatchSim(centerU: uC, centerV: 0.50, halfW: 0.07, halfH: 0.14)
                _ = renderer.stepSyntheticParticlesForSelfTest(
                    simValues: simS, width: mw, height: mh, peakSim: 0.90,
                    ticks: ticksPerStep, dtSec: dt, resetFirst: false,
                    seedSalt: 0x5A17_9002,
                    motionCarryDelta: SIMD2<Float>(0.04, 0.0),
                    motionCarryWeight: weight,
                    applyMotionOnFirstTickOnly: true
                )
            }
            let box = renderer.readParticleBoxStatsForSelfTest(uMin: 0.20, uMax: 0.70, vMin: 0.25, vMax: 0.75)
            return box.meanU
        }
        let uNoCarry = runMovingCarryParity(ticksPerStep: 1, weight: 0.0)
        let u30Hz = runMovingCarryParity(ticksPerStep: 1, weight: 1.0)
        let u60Hz = runMovingCarryParity(ticksPerStep: 2, weight: 1.0)
        guard abs(u30Hz - u60Hz) < 0.015, u30Hz > uNoCarry + 0.04, u30Hz > 0.45 else {
            return fail(String(format: "motion_phase M1c 30/60Hz parity failed: noCarry=%.4f u30=%.4f u60=%.4f", uNoCarry, u30Hz, u60Hz))
        }

        // M1d. Narrow translating patch with almost zero overlap, DINOv3 overlay 1 frame behind,
        //      and Detail ridge located at the NEW carried position (resampled after carry!).
        let simOld = makePatchSim(centerU: 0.32, centerV: 0.50, halfW: 0.045, halfH: 0.14)
        let simNew = makePatchSim(centerU: 0.41, centerV: 0.50, halfW: 0.045, halfH: 0.14)
        // Build Detail gradient pulling upward (dv = -0.9) ONLY inside the NEW strip u in [0.36, 0.46].
        let dfw = 40
        let dfh = 30
        var detailNewOnly = [Float](repeating: 0.0, count: dfw * dfh * 2)
        for y in 0..<dfh {
            for x in 0..<dfw {
                let u = (Float(x) + 0.5) / Float(dfw)
                if u >= 0.36 && u <= 0.46 {
                    detailNewOnly[(y * dfw + x) * 2] = 0.0
                    detailNewOnly[(y * dfw + x) * 2 + 1] = -0.95
                }
            }
        }
        // (i) Overlay 1 frame behind (`simOld`) + carry (+0.09, 0) + Detail at new strip:
        _ = renderer.stepSyntheticParticlesForSelfTest(
            simValues: simOld, width: mw, height: mh, peakSim: 0.90,
            ticks: 35, dtSec: 1.0 / 30.0, resetFirst: true, seedSalt: 0x5A17_9003
        )
        let beforeNarrow = renderer.readParticleBoxStatsForSelfTest(uMin: 0.25, uMax: 0.50, vMin: 0.30, vMax: 0.70)
        _ = renderer.stepSyntheticParticlesForSelfTest(
            simValues: simOld, width: mw, height: mh, peakSim: 0.90,
            ticks: 1, dtSec: 1.0 / 30.0, resetFirst: false, seedSalt: 0x5A17_9003,
            detailGradXY: detailNewOnly, detailWidth: dfw, detailHeight: dfh, detailPull: 1.0,
            motionCarryDelta: SIMD2<Float>(0.09, 0.0), motionCarryWeight: 1.0
        )
        let afterCarryLag = renderer.readParticleBoxStatsForSelfTest(uMin: 0.25, uMax: 0.50, vMin: 0.30, vMax: 0.70)
        // Compare against Detail=0 with the same carry to verify Detail WAS sampled at the carried position!
        _ = renderer.stepSyntheticParticlesForSelfTest(
            simValues: simOld, width: mw, height: mh, peakSim: 0.90,
            ticks: 35, dtSec: 1.0 / 30.0, resetFirst: true, seedSalt: 0x5A17_9003
        )
        _ = renderer.stepSyntheticParticlesForSelfTest(
            simValues: simOld, width: mw, height: mh, peakSim: 0.90,
            ticks: 1, dtSec: 1.0 / 30.0, resetFirst: false, seedSalt: 0x5A17_9003,
            detailGradXY: detailNewOnly, detailWidth: dfw, detailHeight: dfh, detailPull: 0.0,
            motionCarryDelta: SIMD2<Float>(0.09, 0.0), motionCarryWeight: 1.0
        )
        let afterCarryNoDetail = renderer.readParticleBoxStatsForSelfTest(uMin: 0.25, uMax: 0.50, vMin: 0.30, vMax: 0.70)
        // (ii) Overlay already at `simNew` while particles are still at `simOld`: `max(s0, sCarried)` carries cleanly!
        _ = renderer.stepSyntheticParticlesForSelfTest(
            simValues: simOld, width: mw, height: mh, peakSim: 0.90,
            ticks: 35, dtSec: 1.0 / 30.0, resetFirst: true, seedSalt: 0x5A17_9003
        )
        _ = renderer.stepSyntheticParticlesForSelfTest(
            simValues: simNew, width: mw, height: mh, peakSim: 0.90,
            ticks: 1, dtSec: 1.0 / 30.0, resetFirst: false, seedSalt: 0x5A17_9003,
            motionCarryDelta: SIMD2<Float>(0.09, 0.0), motionCarryWeight: 1.0
        )
        let afterCarryNewOv = renderer.readParticleBoxStatsForSelfTest(uMin: 0.25, uMax: 0.50, vMin: 0.30, vMax: 0.70)
        guard afterCarryLag.meanU > beforeNarrow.meanU + 0.05,
              afterCarryLag.meanV < afterCarryNoDetail.meanV - 0.0002,
              afterCarryNewOv.meanU > beforeNarrow.meanU + 0.05
        else {
            return fail(String(
                format: "motion_phase M1d narrow-patch/Detail-at-carried failed: before=(%.4f,%.4f) lagCarry=(%.4f,%.4f) noDet=(%.4f,%.4f) newOv=%.4f",
                beforeNarrow.meanU, beforeNarrow.meanV,
                afterCarryLag.meanU, afterCarryLag.meanV,
                afterCarryNoDetail.meanU, afterCarryNoDetail.meanV,
                afterCarryNewOv.meanU
            ))
        }

        // M1e. Independent Motion 0 -> on reset while Detail keeps detailWorker alive, plus
        //      Reduce Motion pausing both Detail and Motion.
        if controller.liftfeatModelPath != nil {
            _ = controller.resetProgramSync()
            let fidE = nextFid; nextFid &+= 1
            controller.enqueueFrame(CapturedFrame(
                frameId: fidE, captureNs: monotonicNowNs(),
                pixelBuffer: loadedFrames[0].pb, srcWidth: loadedFrames[0].w, srcHeight: loadedFrames[0].h, mirrored: false
            ))
            controller.flushWorkerSync()
            let selE = DispatchSemaphore(value: 0)
            controller.submitSelect(expectedFrameId: fidE, u: args.clickU, v: args.clickV) { _, _ in selE.signal() }
            selE.wait()
            _ = controller.setParticleDetailPullSyncForSelfTest(0.6)
            _ = controller.setParticleMotionCarrySyncForSelfTest(0.0)
            let mt0 = controller.motionTelemetry()
            _ = controller.setParticleMotionCarrySyncForSelfTest(0.8)
            let mt1 = controller.motionTelemetry()
            guard mt0.wantDetail && !mt0.wantMotion,
                  mt1.wantDetail && mt1.wantMotion,
                  mt1.detailEpoch == mt0.detailEpoch,
                  mt1.motionEpoch == mt0.motionEpoch + 1
            else {
                return fail("motion_phase M1e independent 0->on Motion reset failed: mt0=\(mt0) mt1=\(mt1)")
            }
            controller.setReduceMotionForSelfTest(true)
            let mtRm = controller.motionTelemetry()
            controller.setReduceMotionForSelfTest(false)
            guard !mtRm.wantDetail && !mtRm.wantMotion else {
                return fail("motion_phase M1e Reduce Motion did not pause Detail and Motion: \(mtRm)")
            }
            _ = controller.setParticleDetailPullSyncForSelfTest(0.0)
            _ = controller.setParticleMotionCarrySyncForSelfTest(0.0)
        }

        // M2. Live LiftFeat single-pass Detail+Motion + counter-moving background rejection +
        //     paced 30 Hz DINOv3 + Detail + Motion concurrency check (when --liftfeat provided).
        var liveMotionNote = "skipped (no --liftfeat)"
        if args.liftfeatModelPath != nil {
            // Helper to render a 640x360 BGRA frame with a rich-textured bright box moving right
            // (+16 px/frame) over a rich-textured dark/teal striped background moving left (-16 px/frame).
            func makeCounterMovingFrame(step: Int) -> CVPixelBuffer? {
                let w = 640
                let h = 360
                var pb: CVPixelBuffer?
                let attrs: [String: Any] = [
                    kCVPixelBufferCGImageCompatibilityKey as String: true,
                    kCVPixelBufferCGBitmapContextCompatibilityKey as String: true,
                    kCVPixelBufferMetalCompatibilityKey as String: true,
                    kCVPixelBufferIOSurfacePropertiesKey as String: [:]
                ]
                guard CVPixelBufferCreate(
                    kCFAllocatorDefault, w, h, kCVPixelFormatType_32BGRA, attrs as CFDictionary, &pb
                ) == kCVReturnSuccess, let buf = pb else { return nil }
                CVPixelBufferLockBaseAddress(buf, [])
                defer { CVPixelBufferUnlockBaseAddress(buf, []) }
                guard let base = CVPixelBufferGetBaseAddress(buf) else { return nil }
                let bpr = CVPixelBufferGetBytesPerRow(buf)
                let boxX0 = 120 + step * 16
                let boxX1 = boxX0 + 180
                let boxY0 = 90
                let boxY1 = 270
                let bgShift = -step * 16
                for y in 0..<h {
                    let row = base.advanced(by: y * bpr).assumingMemoryBound(to: UInt8.self)
                    for x in 0..<w {
                        let r: UInt8
                        let g: UInt8
                        let b: UInt8
                        if x >= boxX0 && x < boxX1 && y >= boxY0 && y < boxY1 {
                            let lx = x - boxX0
                            let ly = y - boxY0
                            // Distinct high-contrast checkerboard + corner dots on the foreground box.
                            let c1 = ((lx / 18) + (ly / 18)) % 2 == 0
                            let c2 = ((lx % 18) < 5 && (ly % 18) < 5)
                            r = c2 ? 250 : (c1 ? 235 : 195)
                            g = c2 ? 90 : (c1 ? 180 : 65)
                            b = c2 ? 40 : (c1 ? 45 : 30)
                        } else {
                            // Counter-moving dark blue/teal textured background.
                            let bx = ((x - bgShift) % 640 + 640) % 640
                            let c1 = ((bx / 22) + (y / 22)) % 2 == 0
                            let c2 = ((bx % 22) < 4 && (y % 22) < 4)
                            r = c2 ? 30 : (c1 ? 24 : 42)
                            g = c2 ? 120 : (c1 ? 56 : 86)
                            b = c2 ? 165 : (c1 ? 92 : 128)
                        }
                        row[x * 4] = b
                        row[x * 4 + 1] = g
                        row[x * 4 + 2] = r
                        row[x * 4 + 3] = 255
                    }
                }
                return buf
            }

            _ = controller.resetProgramSync()
            controller.resetDetailStatsForSelfTest()
            controller.resetStatsForSelfTest()
            guard let f0 = makeCounterMovingFrame(step: 0) else {
                return fail("motion_phase M2 failed to synthesize frame 0")
            }
            let t0 = monotonicNowNs()
            let fid0 = nextFid; nextFid &+= 1
            controller.enqueueFrame(CapturedFrame(
                frameId: fid0, captureNs: t0, pixelBuffer: f0, srcWidth: 640, srcHeight: 360, mirrored: false
            ))
            controller.flushWorkerSync()
            // Click directly in the center of the foreground box at step 0: (210/640, 180/360) = (0.328, 0.50).
            let selM2 = DispatchSemaphore(value: 0)
            var selM2Code: Int32 = -1
            controller.submitSelect(expectedFrameId: fid0, u: 210.0 / 640.0, v: 0.50) { code, _ in
                selM2Code = code
                selM2.signal()
            }
            selM2.wait()
            guard selM2Code == BARZ_MIRROR_SELECT_APPLIED else {
                return fail("motion_phase M2 select on moving box failed: \(selM2Code)")
            }
            _ = controller.setParticleDetailPullSyncForSelfTest(0.6)
            _ = controller.setParticleMotionCarrySyncForSelfTest(1.0)
            controller.resetDetailStatsForSelfTest()

            var lastSnap: MotionCarrySnapshot?
            for step in 0..<8 {
                guard let pb = makeCounterMovingFrame(step: step) else {
                    return fail("motion_phase M2 failed to synthesize step \(step)")
                }
                let capNs = t0 + UInt64(step + 1) * 33_333_333
                let fid = nextFid; nextFid &+= 1
                controller.enqueueFrame(CapturedFrame(
                    frameId: fid, captureNs: capNs, pixelBuffer: pb, srcWidth: 640, srcHeight: 360, mirrored: false
                ))
                controller.flushWorkerSync()
                controller.flushDetailWorkerSync()
                if let ov = controller.latestOverlaySlot.get() {
                    _ = renderer.renderOffscreen(
                        cameraBuffer: pb, overlay: ov,
                        outputWidth: 640, outputHeight: 360,
                        readbackImage: false, nowNsOverride: capNs + 5_000_000
                    )
                }
                if let ms = controller.latestMotionSlot.get() {
                    lastSnap = ms
                }
            }
            renderer.waitForInFlightDraws()
            let dTel = controller.detailTelemetry()
            let mTel = controller.motionTelemetry()
            let mRen = renderer.motionRenderStats()
            let netMsP = controller.detailNetworkMsStats.percentiles()
            let motMsP = controller.motionCpuMsStats.percentiles()
            guard dTel.processed == 8, mTel.processed == 8, mTel.emitted >= 4,
                  let snap = lastSnap, snap.cumDu > 0.08, abs(snap.cumDv) < 0.05,
                  mRen.applied >= 4
            else {
                return fail("motion_phase M2 counter-moving single-pass check failed: dTel=\(dTel) mTel=\(mTel) mRen=\(mRen) lastSnap=\(String(describing: lastSnap))")
            }
            // Anti-collapse check on the moving box at step 7: box covers x in [232..412]/640 = [0.36..0.64], y in [0.25..0.75].
            let mGrid = renderer.readParticleRegionGridForSelfTest(
                uMin: 0.36, uMax: 0.64, vMin: 0.25, vMax: 0.75, cols: 4, rows: 4
            )
            guard mGrid.occupiedCells >= 12, mGrid.nanCount == 0, mGrid.oobCount == 0 else {
                return fail("motion_phase M2 moving cloud collapsed or NaN: \(mGrid)")
            }
            if let err = verifyAndResetRenderStats("motion_phase_M2_seq") { return fail(err) }

            // Astra #1: Held worker + queued drain + off/on toggle + mailbox replacement.
            // Hold `detailWorker`, queue a drain with an old-epoch frame, toggle Motion (and
            // Detail) off then on (bumping epochs), replace the mailbox frame with a new-epoch
            // frame, release the worker. Verify the worker resets BEFORE stepping (so zero old
            // cumulative carry leaks under the new epoch, and the subsequent new-epoch step emits
            // with `motionSeq == 1` and is applied by `MirrorRenderer` immediately!).
            let holdEntered = DispatchSemaphore(value: 0)
            let holdRelease = DispatchSemaphore(value: 0)
            controller.enqueueDetailWorkerTask {
                holdEntered.signal()
                holdRelease.wait()
            }
            guard holdEntered.wait(timeout: .now() + .seconds(2)) == .success else {
                return fail("motion_phase M2 held-worker gate did not start")
            }
            guard let pbOld = makeCounterMovingFrame(step: 7),
                  let pbRep1 = makeCounterMovingFrame(step: 1),
                  let pbRep2 = makeCounterMovingFrame(step: 2)
            else {
                holdRelease.signal()
                return fail("motion_phase M2 failed to synthesize replacement frames")
            }
            let tHoldBase = t0 + 10 * 33_333_333
            // 1. Enqueue an old-epoch frame while worker is held -> queues a drain closure!
            let fidOld = nextFid; nextFid &+= 1
            controller.enqueueFrame(CapturedFrame(
                frameId: fidOld, captureNs: tHoldBase, pixelBuffer: pbOld, srcWidth: 640, srcHeight: 360, mirrored: false
            ))
            // 2. Toggle Motion OFF then ON while Detail stays ON (bumps motionEpoch without
            //    clearing detailMailbox, so the replacement frame overwrites `pbOld` in place
            //    and is consumed by the ALREADY-QUEUED drain!).
            _ = controller.setParticleMotionCarrySyncForSelfTest(0.0)
            _ = controller.setParticleMotionCarrySyncForSelfTest(1.0)
            let newMotionEpoch = controller.motionTelemetry().motionEpoch
            // 3. Enqueue replacement frame (new epoch) overwriting `pbOld` in mailbox and release!
            let fidRep1 = nextFid; nextFid &+= 1
            controller.enqueueFrame(CapturedFrame(
                frameId: fidRep1, captureNs: tHoldBase + 33_333_333, pixelBuffer: pbRep1, srcWidth: 640, srcHeight: 360, mirrored: false
            ))
            controller.flushWorkerSync()
            holdRelease.signal()
            controller.flushDetailWorkerSync()
            // The very first frame of the new epoch must have reset the tracker before stepping,
            // setting reference cleanly with NO leaked old cumulative carry!
            if let leaked = controller.latestMotionSlot.get() {
                return fail("motion_phase M2 held-worker replacement leaked pre-reset carry: \(leaked)")
            }
            // Feed the second frame of the new epoch -> must emit with motionSeq == 1 (fresh track)
            // and MirrorRenderer must accept & apply it immediately!
            let fidRep2 = nextFid; nextFid &+= 1
            let tRep2 = tHoldBase + 66_666_666
            controller.enqueueFrame(CapturedFrame(
                frameId: fidRep2, captureNs: tRep2, pixelBuffer: pbRep2, srcWidth: 640, srcHeight: 360, mirrored: false
            ))
            controller.flushWorkerSync()
            controller.flushDetailWorkerSync()
            guard let freshSnap = controller.latestMotionSlot.get(),
                  freshSnap.motionEpoch == newMotionEpoch,
                  freshSnap.motionSeq == 1,
                  freshSnap.cumDu > 0.01 && freshSnap.cumDu < 0.06
            else {
                return fail("motion_phase M2 held-worker post-reset frame did not start fresh seq=1: \(String(describing: controller.latestMotionSlot.get()))")
            }
            // Make sure a draw at tHoldBase happened within 500ms so renderer is NOT particle-resetting!
            renderer.resetRenderStats()
            if let ovRep2 = controller.latestOverlaySlot.get() {
                _ = renderer.renderOffscreen(
                    cameraBuffer: pbRep2, overlay: ovRep2,
                    outputWidth: 640, outputHeight: 360,
                    readbackImage: false, nowNsOverride: tRep2 + 5_000_000
                )
            }
            renderer.waitForInFlightDraws()
            let repRen = renderer.motionRenderStats()
            guard repRen.applied == 1 else {
                return fail("motion_phase M2 renderer ignored post-bounce seq=1 snapshot: \(repRen)")
            }
            if let err = verifyAndResetRenderStats("motion_phase_M2_held_bounce") { return fail(err) }

            // Paced 30 Hz concurrency check with DINOv3 + Detail + Motion all running (60 ticks = 2 s).
            controller.resetDetailStatsForSelfTest()
            controller.resetStatsForSelfTest()
            let pPeriod: UInt64 = 33_333_333
            let pStart = monotonicNowNs()
            for k in 0..<60 {
                let now = monotonicNowNs()
                let item = loadedFrames[k % loadedFrames.count]
                let fid = nextFid; nextFid &+= 1
                controller.enqueueFrame(CapturedFrame(
                    frameId: fid, captureNs: now,
                    pixelBuffer: item.pb, srcWidth: item.w, srcHeight: item.h, mirrored: false
                ))
                if let ov = controller.latestOverlaySlot.get() {
                    let (ok, _) = renderer.renderOffscreen(
                        cameraBuffer: item.pb, overlay: ov,
                        outputWidth: 640, outputHeight: 360, readbackImage: false
                    )
                    if !ok { return fail("motion_phase M2 paced render failed at tick \(k)") }
                }
                let nextDl = pStart &+ UInt64(k + 1) &* pPeriod
                let after = monotonicNowNs()
                if nextDl > after { usleep(UInt32((nextDl - after) / 1_000)) }
            }
            controller.flushWorkerSync()
            controller.flushDetailWorkerSync()
            renderer.waitForInFlightDraws()
            let pAge = renderer.overlayAgeMsStats.percentiles()
            let pNet = controller.detailNetworkMsStats.percentiles()
            let pMot = controller.motionCpuMsStats.percentiles()
            let pDinoDrop = controller.mailbox.droppedCount
            let pLfDrop = controller.detailTelemetry().dropped
            let pBound = renderer.detailRenderStats().boundDraws
            if let err = verifyAndResetRenderStats("motion_phase_M2_paced") { return fail(err) }
            guard pDinoDrop == 0, pBound > 0 else {
                return fail("motion_phase M2 paced concurrency regressed: dinoDrop=\(pDinoDrop) bound=\(pBound)")
            }
            liveMotionNote = String(
                format: "ok (single_pass=%llu/%llu cumDu=%+.3f cumDv=%+.3f spread=%d/16 net=%.2f/%.2fms motCpu=%.2f/%.2fms | 30hz_both: age=%.1f/%.1fms net=%.2f/%.2fms mot=%.2f/%.2fms dinoDrop=%llu lfDrop=%llu bound=%llu)",
                dTel.processed, mTel.processed, snap.cumDu, snap.cumDv, mGrid.occupiedCells,
                netMsP.median, netMsP.p95, motMsP.median, motMsP.p95,
                pAge.median, pAge.p95, pNet.median, pNet.p95, pMot.median, pMot.p95,
                pDinoDrop, pLfDrop, pBound
            )
            _ = controller.setParticleDetailPullSyncForSelfTest(0.0)
            _ = controller.setParticleMotionCarrySyncForSelfTest(0.0)
        }
        print(String(
            format: "motion_check: zero_parity=ok compose_10_11_12_reset_stale=ok hz30_vs_60=%.3f/%.3f(off=%.3f) narrow_lag_detail=ok live=%@",
            u30Hz, u60Hz, uNoCarry, liveMotionNote
        ))
    }

    // Reset back to default state for the sustained loop check (app opens looking like v1).
    _ = controller.resetProgramSync()
    controller.resetColours()
    if !args.enableClick {
        controller.clearSelection()
    }
    _ = ovShift2
    if let err = verifyAndResetRenderStats("pre_sustained_loop") {
        return fail(err)
    }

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

    guard tel.processed > 0,
          renderSt.completed > 0,
          renderSt.errors == 0,
          renderSt.completed == renderSt.submitted,
          renderer.lifetimeRenderErrors == 0
    else {
        return fail("sustained run check failed: processed=\(tel.processed), submitted=\(renderSt.submitted), completed=\(renderSt.completed), errors=\(renderSt.errors), lifetimeErrors=\(renderer.lifetimeRenderErrors), lastErr=\(renderSt.lastError ?? "nil")")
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
