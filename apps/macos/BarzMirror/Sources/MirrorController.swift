import AVFoundation
import AppKit
import CoreVideo
import Foundation
import SwiftUI

enum MirrorPhase: Equatable {
    case loadingWeights
    case missingWeights(searched: [String])
    case weightsError(String)
    case requestingCamera
    case cameraDenied
    case cameraError(String)
    case running
}

struct HudSnapshot {
    var displayHz: Double = 0
    var modelP50Ms: Double = 0
    var modelP95Ms: Double = 0
    var overlayAgeP50Ms: Double = 0
    var overlayAgeP95Ms: Double = 0
    var memoryMiB: Double = 0
    var patchGrid: String = "--"
    var droppedFrames: UInt64 = 0
    var staleClicks: UInt64 = 0
    var basisReady: Bool = false
    var hasQuery: Bool = false
}

/// Validates that a local directory holds the three DINOv3 ViT-S/16 files needed by `barz_mirror_open`.
func isValidWeightsDir(_ path: String) -> Bool {
    let fm = FileManager.default
    return fm.fileExists(atPath: (path as NSString).appendingPathComponent("config.json"))
        && fm.fileExists(atPath: (path as NSString).appendingPathComponent("preprocessor_config.json"))
        && fm.fileExists(atPath: (path as NSString).appendingPathComponent("model.safetensors"))
}

/// Resolves the local DINOv3 weights directory in priority order:
/// 1. `--weights <dir>` CLI flag
/// 2. `BARZ_DINOV3_VITS16` environment variable
/// 3. User-selected path saved in UserDefaults
/// 4. `~/Library/Application Support/BarzMirror/dinov3-vits16`
func resolveWeightsDir(explicitArg: String?) -> (found: String?, searched: [String]) {
    var candidates: [String] = []
    if let explicit = explicitArg, !explicit.isEmpty {
        candidates.append((explicit as NSString).expandingTildeInPath)
    }
    if let env = ProcessInfo.processInfo.environment["BARZ_DINOV3_VITS16"], !env.isEmpty {
        candidates.append((env as NSString).expandingTildeInPath)
    }
    if let saved = UserDefaults.standard.string(forKey: "barzMirrorWeightsDir"), !saved.isEmpty {
        candidates.append((saved as NSString).expandingTildeInPath)
    }
    if let appSupport = FileManager.default.urls(
        for: .applicationSupportDirectory, in: .userDomainMask
    ).first {
        candidates.append(
            appSupport
                .appendingPathComponent("BarzMirror", isDirectory: true)
                .appendingPathComponent("dinov3-vits16", isDirectory: true)
                .path
        )
    }
    for path in candidates {
        if isValidWeightsDir(path) {
            return (path, candidates)
        }
    }
    return (nil, candidates)
}

/// Copies a borrowed `BarzMirrorOverlay` into an immutable Swift `OverlaySnapshot`.
func copyOverlay(_ raw: BarzMirrorOverlay, revision: UInt64) -> OverlaySnapshot {
    let rgb: [UInt8]
    if let p = raw.rgb, raw.rgb_len > 0 {
        rgb = Array(UnsafeBufferPointer(start: p, count: raw.rgb_len))
    } else {
        rgb = []
    }
    let sim: [UInt8]
    if raw.has_query, let p = raw.similarity, raw.similarity_len > 0 {
        sim = Array(UnsafeBufferPointer(start: p, count: raw.similarity_len))
    } else {
        sim = []
    }
    let change: [UInt8]
    if raw.has_feature_change, let p = raw.feature_change, raw.feature_change_len > 0 {
        change = Array(UnsafeBufferPointer(start: p, count: raw.feature_change_len))
    } else {
        change = []
    }
    return OverlaySnapshot(
        revision: revision,
        frameId: raw.frame_id,
        captureNs: raw.capture_ns,
        effectGeneration: raw.effect_generation,
        srcWidth: raw.src_width,
        srcHeight: raw.src_height,
        heightPatches: raw.height_patches,
        widthPatches: raw.width_patches,
        mirrored: raw.mirrored,
        basisReady: raw.basis_ready,
        hasQuery: raw.has_query,
        hasFeatureChange: raw.has_feature_change,
        selectedPy: raw.selected_py,
        selectedPx: raw.selected_px,
        selectedU: raw.selected_u,
        selectedV: raw.selected_v,
        peakPy: raw.peak_py,
        peakPx: raw.peak_px,
        peakSim: raw.peak_sim,
        modelMs: raw.model_ms,
        rgb: rgb,
        similarity: sim,
        featureChange: change
    )
}

/// Owns the camera capture session, bounded latest-frame mailbox, serial MLX inference worker,
/// and Metal renderer. Never records video or images. All visual settings live in Rust's
/// `VisualProgram` as the single source of truth; Swift UI controls and the renderer reflect
/// only the applied program snapshot returned by the worker.
final class MirrorController: NSObject, ObservableObject, AVCaptureVideoDataOutputSampleBufferDelegate {
    @Published var phase: MirrorPhase = .loadingWeights
    @Published private(set) var program: MirrorProgramSnapshot = .defaults
    @Published private(set) var reduceMotion: Bool = NSWorkspace.shared.accessibilityDisplayShouldReduceMotion {
        didSet { syncReduceMotionState() }
    }
    @Published var hud = HudSnapshot()
    @Published var weightsPath: String?

    let displayedFrameSlot = LatestSlot<CapturedFrame>()
    let latestOverlaySlot = LatestSlot<OverlaySnapshot>()
    let mailbox = FrameMailbox<CapturedFrame>()
    let renderer: MirrorRenderer?

    // Dedicated single OS thread exclusively owning `mirrorHandle`, `shrinker`, and `revision`
    // (required because MLX binds its GPU stream to one OS pthread).
    private let inferenceWorker = DedicatedWorkerThread(name: "org.barz.mirror.inference")
    private let captureQueue = DispatchQueue(label: "org.barz.mirror.capture", qos: .userInteractive)
    private var reduceMotionObserver: NSObjectProtocol?

    // Worker-thread-only handle box (allows `deinit` to close the handle on `inferenceWorker`
    // without forming a weak reference to `self` during deallocation).
    private final class HandleBox {
        var ptr: OpaquePointer?
    }
    private let handleBox = HandleBox()
    private let shrinker = FrameShrinker()
    private var overlayRevision: UInt64 = 0
    private var staleClickCount: UInt64 = 0
    private var processedFrameCount: UInt64 = 0
    private var lastPatchGrid: (Int, Int) = (0, 0)
    let modelMsStats = RollingStats(capacity: 2000)
    let vimageShrinkMsStats = RollingStats(capacity: 2000)
    let fullFrameWorkerMsStats = RollingStats(capacity: 2000)

    // Capture state.
    private var captureSession: AVCaptureSession?
    private var nextFrameId: UInt64 = 1
    private var hudTimer: Timer?
    private let explicitWeightsArg: String?

    init(explicitWeightsArg: String?) {
        self.explicitWeightsArg = explicitWeightsArg
        self.renderer = MirrorRenderer(
            displayedFrameSlot: displayedFrameSlot,
            latestOverlaySlot: latestOverlaySlot
        )
        super.init()
        self.renderer?.reduceMotion = self.reduceMotion
        reduceMotionObserver = NSWorkspace.shared.notificationCenter.addObserver(
            forName: NSWorkspace.accessibilityDisplayOptionsDidChangeNotification,
            object: nil,
            queue: .main
        ) { [weak self] _ in
            self?.reduceMotion = NSWorkspace.shared.accessibilityDisplayShouldReduceMotion
        }
    }

    deinit {
        if let obs = reduceMotionObserver {
            NSWorkspace.shared.notificationCenter.removeObserver(obs)
            reduceMotionObserver = nil
        }
        hudTimer?.invalidate()
        hudTimer = nil
        captureSession?.stopRunning()
        captureSession = nil
        mailbox.clear()
        displayedFrameSlot.set(nil)
        let box = handleBox
        inferenceWorker.async {
            if let h = box.ptr {
                barz_mirror_close(h)
                box.ptr = nil
            }
        }
        inferenceWorker.stop()
    }

    func start() {
        let resolved = resolveWeightsDir(explicitArg: explicitWeightsArg)
        if let dir = resolved.found {
            loadWeightsAndStartCamera(dir: dir)
        } else {
            DispatchQueue.main.async {
                self.phase = .missingWeights(searched: resolved.searched)
            }
        }
    }

    func stop() {
        hudTimer?.invalidate()
        hudTimer = nil
        captureSession?.stopRunning()
        captureSession = nil
        mailbox.clear()
        displayedFrameSlot.set(nil)
        let box = handleBox
        inferenceWorker.async {
            if let h = box.ptr {
                barz_mirror_close(h)
                box.ptr = nil
            }
        }
    }

    /// Synchronous stop helper used by `--selftest` to verify prompt shutdown during overload.
    func stopSync() {
        hudTimer?.invalidate()
        hudTimer = nil
        captureSession?.stopRunning()
        captureSession = nil
        mailbox.clear()
        displayedFrameSlot.set(nil)
        let box = handleBox
        inferenceWorker.sync {
            if let h = box.ptr {
                barz_mirror_close(h)
                box.ptr = nil
            }
        }
    }

    /// Opens DINOv3 weights on the controller's dedicated worker thread without touching the
    /// camera or requesting camera permission (used by `--selftest`).
    func openWeightsForSelfTest(dir: String) -> String? {
        return inferenceWorker.sync {
            if let old = self.handleBox.ptr {
                barz_mirror_close(old)
                self.handleBox.ptr = nil
            }
            var errBuf = [CChar](repeating: 0, count: 512)
            let handle: OpaquePointer? = dir.withCString { cdir in
                barz_mirror_open(cdir, true, &errBuf, errBuf.count)
            }
            guard let h = handle else {
                let msg = String(cString: errBuf)
                return msg.isEmpty ? "Failed to open DINOv3 weights." : msg
            }
            self.handleBox.ptr = h
            // Automated self-tests run deterministically with Reduce Motion off unless explicitly
            // toggled via `setReduceMotionForSelfTest`.
            barz_mirror_set_reduce_motion(h, false)
            self.renderer?.reduceMotion = false
            self.overlayRevision = 0
            self.processedFrameCount = 0
            self.staleClickCount = 0
            self.modelMsStats.reset()
            self.vimageShrinkMsStats.reset()
            self.fullFrameWorkerMsStats.reset()
            self.publishCurrentProgramFromWorker(h, forceReplace: true)
            return nil
        }
    }

    var pendingWorkerTasks: Int {
        inferenceWorker.pendingTaskCount
    }

    func flushWorkerSync() {
        inferenceWorker.flushSync()
    }

    func enqueueWorkerTask(_ block: @escaping () -> Void) {
        inferenceWorker.async(block)
    }

    func workerTelemetry() -> (processed: UInt64, grid: (Int, Int), staleClicks: UInt64) {
        inferenceWorker.sync {
            (self.processedFrameCount, self.lastPatchGrid, self.staleClickCount)
        }
    }

    func resetStatsForSelfTest() {
        mailbox.resetCounts()
        renderer?.resetRenderStats()
        inferenceWorker.sync {
            self.processedFrameCount = 0
            self.staleClickCount = 0
            self.modelMsStats.reset()
            self.vimageShrinkMsStats.reset()
            self.fullFrameWorkerMsStats.reset()
        }
    }

    /// Runs `barz_mirror_compare_resized` on the controller's worker thread (used by `--selftest`).
    func compareResizedForSelfTest(
        fullRgb: [UInt8],
        srcWidth: Int,
        srcHeight: Int,
        shrunkRgb: [UInt8],
        targetWidth: Int,
        targetHeight: Int
    ) -> (meanCos: Double, minCos: Double, cpuPreMs: Double)? {
        inferenceWorker.sync {
            guard let h = self.handleBox.ptr else { return nil }
            var meanCos: Double = 0
            var minCos: Double = 0
            var cpuPreMs: Double = 0
            let ok = fullRgb.withUnsafeBufferPointer { fPtr -> Bool in
                shrunkRgb.withUnsafeBufferPointer { sPtr -> Bool in
                    guard let fb = fPtr.baseAddress, let sb = sPtr.baseAddress else { return false }
                    return barz_mirror_compare_resized(
                        h, fb, srcWidth, srcHeight, sb, targetWidth, targetHeight,
                        &meanCos, &minCos, &cpuPreMs
                    )
                }
            }
            return ok ? (meanCos, minCos, cpuPreMs) : nil
        }
    }

    func chooseWeightsFolder() {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.allowsMultipleSelection = false
        panel.prompt = "Use Weights Folder"
        panel.message = "Select the local folder holding config.json, preprocessor_config.json, and model.safetensors for facebook/dinov3-vits16-pretrain-lvd1689m."
        if panel.runModal() == .OK, let url = panel.url {
            let path = url.path
            if isValidWeightsDir(path) {
                UserDefaults.standard.set(path, forKey: "barzMirrorWeightsDir")
                loadWeightsAndStartCamera(dir: path)
            } else {
                phase = .weightsError(
                    "Selected folder is missing config.json, preprocessor_config.json, or model.safetensors."
                )
            }
        }
    }

    func loadWeightsAndStartCamera(dir: String) {
        DispatchQueue.main.async {
            self.phase = .loadingWeights
            self.weightsPath = dir
        }
        inferenceWorker.async { [weak self] in
            guard let self = self else { return }
            if let old = self.handleBox.ptr {
                barz_mirror_close(old)
                self.handleBox.ptr = nil
            }
            var errBuf = [CChar](repeating: 0, count: 512)
            let handle: OpaquePointer? = dir.withCString { cdir in
                barz_mirror_open(cdir, true, &errBuf, errBuf.count)
            }
            guard let h = handle else {
                let msg = String(cString: errBuf)
                DispatchQueue.main.async {
                    self.phase = .weightsError(msg.isEmpty ? "Failed to open DINOv3 weights." : msg)
                }
                return
            }
            self.handleBox.ptr = h
            let rm = self.renderer?.reduceMotion ?? false
            barz_mirror_set_reduce_motion(h, rm)
            self.overlayRevision = 0
            self.modelMsStats.reset()
            self.publishCurrentProgramFromWorker(h, forceReplace: true)
            DispatchQueue.main.async {
                self.requestCameraAndStart()
            }
        }
    }

    func requestCameraAndStart() {
        switch AVCaptureDevice.authorizationStatus(for: .video) {
        case .authorized:
            startCaptureSession()
        case .notDetermined:
            phase = .requestingCamera
            AVCaptureDevice.requestAccess(for: .video) { [weak self] granted in
                DispatchQueue.main.async {
                    guard let self = self else { return }
                    if granted {
                        self.startCaptureSession()
                    } else {
                        self.phase = .cameraDenied
                    }
                }
            }
        case .denied, .restricted:
            phase = .cameraDenied
        @unknown default:
            phase = .cameraDenied
        }
    }

    func openCameraSettings() {
        if let url = URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_Camera") {
            NSWorkspace.shared.open(url)
        }
    }

    /// Prefers the Mac's built-in front camera so Continuity Camera never wakes the user's
    /// iPhone while a built-in camera exists; falls back to an external camera, and only last
    /// to Continuity Camera or the system default.
    private func pickCameraDevice() -> AVCaptureDevice? {
        let builtInFront = AVCaptureDevice.DiscoverySession(
            deviceTypes: [.builtInWideAngleCamera],
            mediaType: .video,
            position: .front
        )
        if let cam = builtInFront.devices.first {
            return cam
        }
        let builtInAny = AVCaptureDevice.DiscoverySession(
            deviceTypes: [.builtInWideAngleCamera],
            mediaType: .video,
            position: .unspecified
        )
        if let cam = builtInAny.devices.first {
            return cam
        }
        let external = AVCaptureDevice.DiscoverySession(
            deviceTypes: [.external],
            mediaType: .video,
            position: .unspecified
        )
        if let cam = external.devices.first {
            return cam
        }
        return AVCaptureDevice.default(for: .video)
    }

    private func startCaptureSession() {
        guard let device = pickCameraDevice() else {
            phase = .cameraError("No camera found on this Mac.")
            return
        }
        let session = AVCaptureSession()
        session.beginConfiguration()
        if session.canSetSessionPreset(.hd1280x720) {
            session.sessionPreset = .hd1280x720
        } else if session.canSetSessionPreset(.vga640x480) {
            session.sessionPreset = .vga640x480
        } else if session.canSetSessionPreset(.medium) {
            session.sessionPreset = .medium
        }

        do {
            let input = try AVCaptureDeviceInput(device: device)
            guard session.canAddInput(input) else {
                session.commitConfiguration()
                phase = .cameraError("Could not attach camera input.")
                return
            }
            session.addInput(input)
        } catch {
            session.commitConfiguration()
            phase = .cameraError("Camera input error: \(error.localizedDescription)")
            return
        }

        let output = AVCaptureVideoDataOutput()
        output.alwaysDiscardsLateVideoFrames = true
        output.videoSettings = [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA
        ]
        output.setSampleBufferDelegate(self, queue: captureQueue)
        guard session.canAddOutput(output) else {
            session.commitConfiguration()
            phase = .cameraError("Could not attach video output.")
            return
        }
        session.addOutput(output)
        session.commitConfiguration()

        captureSession = session
        phase = .running
        startHudTimer()
        captureQueue.async {
            session.startRunning()
        }
    }

    // MARK: - AVCaptureVideoDataOutputSampleBufferDelegate

    func captureOutput(
        _ output: AVCaptureOutput,
        didOutput sampleBuffer: CMSampleBuffer,
        from connection: AVCaptureConnection
    ) {
        guard let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        // Convert the sample buffer's capture presentation timestamp onto the host clock so
        // overlay age measures camera capture -> draw rather than callback arrival -> draw.
        let receivedNs = monotonicNowNs()
        let pts = CMSampleBufferGetPresentationTimeStamp(sampleBuffer)
        let hostClock = CMClockGetHostTimeClock()
        let nowHost = CMClockGetTime(hostClock)
        let ptsHost: CMTime
        if let syncClock = captureSession?.synchronizationClock, pts.isValid {
            ptsHost = CMSyncConvertTime(pts, from: syncClock, to: hostClock)
        } else {
            ptsHost = pts
        }
        let deltaSec = (ptsHost.isValid && nowHost.isValid)
            ? CMTimeGetSeconds(CMTimeSubtract(nowHost, ptsHost))
            : 0.0
        let captureNs: UInt64
        if deltaSec.isFinite && deltaSec >= 0.0 && deltaSec < 2.0 {
            captureNs = receivedNs &- UInt64(deltaSec * 1_000_000_000.0)
        } else {
            captureNs = receivedNs
        }
        let fid = nextFrameId
        nextFrameId &+= 1
        let frame = CapturedFrame(
            frameId: fid,
            captureNs: captureNs,
            pixelBuffer: pixelBuffer,
            srcWidth: CVPixelBufferGetWidth(pixelBuffer),
            srcHeight: CVPixelBufferGetHeight(pixelBuffer),
            mirrored: true
        )
        enqueueFrame(frame)
    }

    /// Production coalesced frame handoff (shared by `captureOutput` and `--selftest`).
    ///
    /// Schedules a drain closure on `inferenceWorker` ONLY on the `empty -> occupied` mailbox
    /// transition (`!mailbox.put(frame)`). Under overload, overwriting the single pending slot
    /// schedules zero additional closures so the worker queue stays bounded at ≤ 1 pending drain
    /// and user clicks/stop are never delayed behind a backlog.
    func enqueueFrame(_ frame: CapturedFrame) {
        // Bounded to at most 3 live CVPixelBuffers: displayedSlot, 1-slot mailbox, and active shrink.
        displayedFrameSlot.set(frame)
        if !mailbox.put(frame) {
            inferenceWorker.async { [weak self] in
                self?.drainLatestFrame()
            }
        }
    }

    /// Runs on `inferenceWorker` only. Takes the single latest frame from the mailbox once,
    /// shrinks it with Accelerate vImage, releases the `CVPixelBuffer` immediately, and runs DINOv3.
    private func drainLatestFrame() {
        guard let handle = handleBox.ptr else { return }
        let t0 = monotonicNowNs()
        let taken: (fid: UInt64, captureNs: UInt64, srcW: Int, srcH: Int, mirrored: Bool, tw: Int, th: Int, rgb: [UInt8])? = {
            guard let f = mailbox.take() else { return nil }
            var tw: Int = 0
            var th: Int = 0
            barz_mirror_target_size(f.srcWidth, f.srcHeight, &tw, &th)
            guard let rgb = shrinker.shrinkBGRAtoRGB(
                f.pixelBuffer, targetWidth: tw, targetHeight: th
            ) else { return nil }
            return (f.frameId, f.captureNs, f.srcWidth, f.srcHeight, f.mirrored, tw, th, rgb)
        }()
        // `f.pixelBuffer` is already released above before DINOv3 inference runs.
        guard let item = taken else { return }
        let t1 = monotonicNowNs()

        var raw = BarzMirrorOverlay()
        let ok: Bool = item.rgb.withUnsafeBufferPointer { ptr in
            guard let base = ptr.baseAddress else { return false }
            return barz_mirror_step(
                handle,
                item.fid,
                item.captureNs,
                base,
                item.tw,
                item.th,
                item.srcW,
                item.srcH,
                item.mirrored,
                &raw
            )
        }
        let t2 = monotonicNowNs()
        guard ok else { return }

        overlayRevision &+= 1
        let snapshot = copyOverlay(raw, revision: overlayRevision)
        lastPatchGrid = (snapshot.heightPatches, snapshot.widthPatches)
        processedFrameCount &+= 1
        vimageShrinkMsStats.add(Double(t1 - t0) / 1_000_000.0)
        modelMsStats.add(snapshot.modelMs)
        fullFrameWorkerMsStats.add(Double(t2 - t0) / 1_000_000.0)
        latestOverlaySlot.set(snapshot)
    }

    // MARK: - User Actions (all serialized onto `inferenceWorker` via Rust `VisualProgram`)

    /// Reads the applied `BarzMirrorProgram` on `inferenceWorker` and publishes it to both the
    /// Metal renderer (synchronously, preserving worker causal order) and SwiftUI (on main).
    @discardableResult
    private func publishAppliedProgram(_ raw: BarzMirrorProgram, forceReplace: Bool = false) -> MirrorProgramSnapshot {
        let snap = MirrorProgramSnapshot(raw: raw)
        renderer?.applyProgram(snap)
        DispatchQueue.main.async { [weak self] in
            guard let self = self else { return }
            if forceReplace || snap.controlRevision >= self.program.controlRevision {
                self.program = snap
            }
        }
        return snap
    }

    @discardableResult
    private func publishCurrentProgramFromWorker(_ handle: OpaquePointer, forceReplace: Bool = false) -> MirrorProgramSnapshot {
        var rawProg = BarzMirrorProgram()
        if barz_mirror_get_program(handle, &rawProg) {
            return publishAppliedProgram(rawProg, forceReplace: forceReplace)
        }
        return .defaults
    }

    func handleClick(viewX: Double, viewY: Double, viewWidth: Double, viewHeight: Double) {
        guard let meta = renderer?.displayedOverlayMeta else { return }
        var u: Float = 0
        var v: Float = 0
        let inside = barz_mirror_view_to_uv(
            viewWidth,
            viewHeight,
            Double(meta.srcWidth),
            Double(meta.srcHeight),
            meta.mirrored,
            Int32(BARZ_MIRROR_FIT),
            viewX,
            viewY,
            &u,
            &v
        )
        guard inside else { return }
        submitSelect(expectedFrameId: meta.frameId, u: u, v: v)
    }

    func submitSelect(
        expectedFrameId: UInt64,
        u: Float,
        v: Float,
        completion: ((Int32, OverlaySnapshot?) -> Void)? = nil
    ) {
        inferenceWorker.async { [weak self] in
            guard let self = self, let handle = self.handleBox.ptr else {
                completion?(Int32(BARZ_MIRROR_SELECT_ERROR), nil)
                return
            }
            var raw = BarzMirrorOverlay()
            let code = barz_mirror_select(handle, expectedFrameId, u, v, &raw)
            if code == BARZ_MIRROR_SELECT_APPLIED {
                self.overlayRevision &+= 1
                let snap = copyOverlay(raw, revision: self.overlayRevision)
                self.renderer?.noteClick()
                self.latestOverlaySlot.set(snap)
                self.publishCurrentProgramFromWorker(handle)
                completion?(code, snap)
            } else {
                if code == BARZ_MIRROR_SELECT_STALE_FRAME {
                    self.staleClickCount &+= 1
                }
                completion?(code, nil)
            }
        }
    }

    func resetColours() {
        inferenceWorker.async { [weak self] in
            guard let self = self, let handle = self.handleBox.ptr else { return }
            barz_mirror_reset_basis(handle)
            self.publishCurrentProgramFromWorker(handle)
        }
    }

    func clearSelection() {
        inferenceWorker.async { [weak self] in
            guard let self = self, let handle = self.handleBox.ptr else { return }
            var raw = BarzMirrorOverlay()
            if barz_mirror_clear_selection(handle, &raw) {
                self.overlayRevision &+= 1
                self.renderer?.clearClick()
                self.latestOverlaySlot.set(copyOverlay(raw, revision: self.overlayRevision))
            }
            self.publishCurrentProgramFromWorker(handle)
        }
    }

    /// Applies a validated patch to Rust's `VisualProgram` on `inferenceWorker` and publishes the
    /// resulting program (carrying its applied `controlRevision`) and any rebuilt overlay.
    func applyProgramPatch(
        recordUndo: Bool = true,
        _ configure: @escaping (inout BarzMirrorProgramPatch) -> Void,
        completion: ((MirrorProgramSnapshot?, String?) -> Void)? = nil
    ) {
        inferenceWorker.async { [weak self] in
            guard let self = self, let handle = self.handleBox.ptr else {
                completion?(nil, "mirror engine is not open")
                return
            }
            var patch = BarzMirrorProgramPatch()
            configure(&patch)
            var rawProg = BarzMirrorProgram()
            var rawOv = BarzMirrorOverlay()
            var hasOv = false
            var errBuf = [CChar](repeating: 0, count: 512)
            let ok = barz_mirror_apply_program_patch(
                handle, &patch, recordUndo, &rawProg, &rawOv, &hasOv, &errBuf, errBuf.count
            )
            if ok {
                let snap = self.publishAppliedProgram(rawProg)
                if hasOv {
                    self.overlayRevision &+= 1
                    let ovSnap = copyOverlay(rawOv, revision: self.overlayRevision)
                    if !ovSnap.hasQuery {
                        self.renderer?.clearClick()
                    }
                    self.latestOverlaySlot.set(ovSnap)
                }
                completion?(snap, nil)
            } else {
                let msg = String(cString: errBuf)
                completion?(nil, msg.isEmpty ? "program patch rejected" : msg)
            }
        }
    }

    /// Atomically undoes the last program or selection change in Rust (restoring both settings
    /// and any prior DINOv3 query vector) and publishes the applied state.
    func undoProgram(completion: ((Bool, MirrorProgramSnapshot?, String?) -> Void)? = nil) {
        inferenceWorker.async { [weak self] in
            guard let self = self, let handle = self.handleBox.ptr else {
                completion?(false, nil, "mirror engine is not open")
                return
            }
            var rawProg = BarzMirrorProgram()
            var rawOv = BarzMirrorOverlay()
            var hasOv = false
            var didUndo = false
            var errBuf = [CChar](repeating: 0, count: 512)
            let ok = barz_mirror_undo_program(
                handle, &rawProg, &rawOv, &hasOv, &didUndo, &errBuf, errBuf.count
            )
            if ok {
                let snap = self.publishAppliedProgram(rawProg)
                if hasOv {
                    self.overlayRevision &+= 1
                    let ovSnap = copyOverlay(rawOv, revision: self.overlayRevision)
                    if !ovSnap.hasQuery {
                        self.renderer?.clearClick()
                    }
                    self.latestOverlaySlot.set(ovSnap)
                }
                completion?(didUndo, snap, nil)
            } else {
                let msg = String(cString: errBuf)
                completion?(false, nil, msg.isEmpty ? "undo failed" : msg)
            }
        }
    }

    /// Atomically resets `VisualProgram` to defaults and clears any active selection (pushing the
    /// prior state onto Rust's undo stack so Reset itself can be undone).
    func resetProgram(completion: ((MirrorProgramSnapshot?, String?) -> Void)? = nil) {
        inferenceWorker.async { [weak self] in
            guard let self = self, let handle = self.handleBox.ptr else {
                completion?(nil, "mirror engine is not open")
                return
            }
            var rawProg = BarzMirrorProgram()
            var rawOv = BarzMirrorOverlay()
            var hasOv = false
            var errBuf = [CChar](repeating: 0, count: 512)
            let ok = barz_mirror_reset_program(
                handle, &rawProg, &rawOv, &hasOv, &errBuf, errBuf.count
            )
            if ok {
                let snap = self.publishAppliedProgram(rawProg)
                if hasOv {
                    self.overlayRevision &+= 1
                    let ovSnap = copyOverlay(rawOv, revision: self.overlayRevision)
                    self.renderer?.clearClick()
                    self.latestOverlaySlot.set(ovSnap)
                }
                completion?(snap, nil)
            } else {
                let msg = String(cString: errBuf)
                completion?(nil, msg.isEmpty ? "reset failed" : msg)
            }
        }
    }

    // Typed UI hand-control setters — every edit goes through Rust `VisualProgram`.

    func setViewMode(_ mode: MirrorViewMode) {
        applyProgramPatch(recordUndo: true) {
            $0.has_view_mode = true
            $0.view_mode = mode.rawValue
        }
    }

    func setBlend(_ value: Float) {
        applyProgramPatch(recordUndo: true) {
            $0.has_blend = true
            $0.blend = value
        }
    }

    func setSmoothing(_ enabled: Bool) {
        applyProgramPatch(recordUndo: true) {
            $0.has_smoothing = true
            $0.smoothing = enabled
        }
    }

    func setTrailsEnabled(_ enabled: Bool) {
        applyProgramPatch(recordUndo: true) {
            $0.has_trails_enabled = true
            $0.trails_enabled = enabled
        }
    }

    func setTrailsTint(_ tint: MirrorTintKind) {
        applyProgramPatch(recordUndo: true) {
            $0.has_trails_tint = true
            $0.trails_tint = tint.rawValue
        }
    }

    func setTrailsHalfLife(_ halfLifeS: Float) {
        applyProgramPatch(recordUndo: true) {
            $0.has_trails_half_life_s = true
            $0.trails_half_life_s = halfLifeS
        }
    }

    func setParticlesEnabled(_ enabled: Bool) {
        applyProgramPatch(recordUndo: true) {
            $0.has_particles_enabled = true
            $0.particles_enabled = enabled
        }
    }

    func setParticlesTint(_ tint: MirrorTintKind) {
        applyProgramPatch(recordUndo: true) {
            $0.has_particles_tint = true
            $0.particles_tint = tint.rawValue
        }
    }

    private func syncReduceMotionState() {
        let rm = reduceMotion
        renderer?.reduceMotion = rm
        inferenceWorker.async { [weak self] in
            guard let self = self, let handle = self.handleBox.ptr else { return }
            barz_mirror_set_reduce_motion(handle, rm)
        }
    }

    // MARK: - Synchronous Self-Test Helpers (exact same Rust VisualProgram path as UI)

    func applyProgramPatchSync(
        recordUndo: Bool = true,
        _ configure: (inout BarzMirrorProgramPatch) -> Void
    ) -> (program: MirrorProgramSnapshot?, overlay: OverlaySnapshot?, error: String?) {
        var patch = BarzMirrorProgramPatch()
        configure(&patch)
        return inferenceWorker.sync {
            guard let handle = self.handleBox.ptr else {
                return (nil, nil, "mirror engine is not open")
            }
            var rawProg = BarzMirrorProgram()
            var rawOv = BarzMirrorOverlay()
            var hasOv = false
            var errBuf = [CChar](repeating: 0, count: 512)
            let ok = barz_mirror_apply_program_patch(
                handle, &patch, recordUndo, &rawProg, &rawOv, &hasOv, &errBuf, errBuf.count
            )
            guard ok else {
                let msg = String(cString: errBuf)
                return (nil, nil, msg.isEmpty ? "program patch rejected" : msg)
            }
            let snap = self.publishAppliedProgram(rawProg)
            var ovSnap: OverlaySnapshot? = nil
            if hasOv {
                self.overlayRevision &+= 1
                let copied = copyOverlay(rawOv, revision: self.overlayRevision)
                if !copied.hasQuery {
                    self.renderer?.clearClick()
                }
                self.latestOverlaySlot.set(copied)
                ovSnap = copied
            }
            return (snap, ovSnap, nil)
        }
    }

    func undoProgramSync() -> (didUndo: Bool, program: MirrorProgramSnapshot?, overlay: OverlaySnapshot?, error: String?) {
        return inferenceWorker.sync {
            guard let handle = self.handleBox.ptr else {
                return (false, nil, nil, "mirror engine is not open")
            }
            var rawProg = BarzMirrorProgram()
            var rawOv = BarzMirrorOverlay()
            var hasOv = false
            var didUndo = false
            var errBuf = [CChar](repeating: 0, count: 512)
            let ok = barz_mirror_undo_program(
                handle, &rawProg, &rawOv, &hasOv, &didUndo, &errBuf, errBuf.count
            )
            guard ok else {
                let msg = String(cString: errBuf)
                return (false, nil, nil, msg.isEmpty ? "undo failed" : msg)
            }
            let snap = self.publishAppliedProgram(rawProg)
            var ovSnap: OverlaySnapshot? = nil
            if hasOv {
                self.overlayRevision &+= 1
                let copied = copyOverlay(rawOv, revision: self.overlayRevision)
                if !copied.hasQuery {
                    self.renderer?.clearClick()
                }
                self.latestOverlaySlot.set(copied)
                ovSnap = copied
            }
            return (didUndo, snap, ovSnap, nil)
        }
    }

    func resetProgramSync() -> (program: MirrorProgramSnapshot?, overlay: OverlaySnapshot?, error: String?) {
        return inferenceWorker.sync {
            guard let handle = self.handleBox.ptr else {
                return (nil, nil, "mirror engine is not open")
            }
            var rawProg = BarzMirrorProgram()
            var rawOv = BarzMirrorOverlay()
            var hasOv = false
            var errBuf = [CChar](repeating: 0, count: 512)
            let ok = barz_mirror_reset_program(
                handle, &rawProg, &rawOv, &hasOv, &errBuf, errBuf.count
            )
            guard ok else {
                let msg = String(cString: errBuf)
                return (nil, nil, msg.isEmpty ? "reset failed" : msg)
            }
            let snap = self.publishAppliedProgram(rawProg)
            var ovSnap: OverlaySnapshot? = nil
            if hasOv {
                self.overlayRevision &+= 1
                let copied = copyOverlay(rawOv, revision: self.overlayRevision)
                self.renderer?.clearClick()
                self.latestOverlaySlot.set(copied)
                ovSnap = copied
            }
            return (snap, ovSnap, nil)
        }
    }

    /// Synchronous trails setter for `--selftest`, routed through Rust's `VisualProgram`.
    func setTrailsForSelfTest(_ enabled: Bool) {
        _ = applyProgramPatchSync(recordUndo: false) {
            $0.has_trails_enabled = true
            $0.trails_enabled = enabled
        }
    }

    /// Synchronous particles setter for `--selftest`, routed through Rust's `VisualProgram`.
    func setParticlesForSelfTest(_ enabled: Bool) {
        _ = applyProgramPatchSync(recordUndo: false) {
            $0.has_particles_enabled = true
            $0.particles_enabled = enabled
        }
    }

    func setReduceMotionForSelfTest(_ enabled: Bool) {
        renderer?.reduceMotion = enabled
        inferenceWorker.sync {
            guard let handle = self.handleBox.ptr else { return }
            barz_mirror_set_reduce_motion(handle, enabled)
        }
    }

    // MARK: - HUD Refresh

    private func startHudTimer() {
        hudTimer?.invalidate()
        hudTimer = Timer.scheduledTimer(withTimeInterval: 0.25, repeats: true) { [weak self] _ in
            self?.refreshHud()
        }
    }

    private func refreshHud() {
        let modelP = modelMsStats.percentiles()
        let dispP = renderer?.displayFrameMsStats.percentiles() ?? (median: 0, p95: 0, count: 0)
        let ageP = renderer?.overlayAgeMsStats.percentiles() ?? (median: 0, p95: 0, count: 0)
        let dispHz = dispP.median > 0.01 ? (1000.0 / dispP.median) : 0.0
        let memMiB = Double(barz_mirror_memory_bytes()) / (1024.0 * 1024.0)
        let overlay = latestOverlaySlot.get()
        let dropped = mailbox.droppedCount
        inferenceWorker.async { [weak self] in
            guard let self = self else { return }
            let stale = self.staleClickCount
            let grid = self.lastPatchGrid
            DispatchQueue.main.async {
                self.hud = HudSnapshot(
                    displayHz: dispHz,
                    modelP50Ms: modelP.median,
                    modelP95Ms: modelP.p95,
                    overlayAgeP50Ms: ageP.median,
                    overlayAgeP95Ms: ageP.p95,
                    memoryMiB: memMiB,
                    patchGrid: grid.0 > 0 ? "\(grid.0)×\(grid.1)" : "--",
                    droppedFrames: dropped,
                    staleClicks: stale,
                    basisReady: overlay?.basisReady ?? false,
                    hasQuery: overlay?.hasQuery ?? false
                )
            }
        }
    }
}
