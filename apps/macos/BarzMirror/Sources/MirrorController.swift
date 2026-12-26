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

/// Validates that a local path points to a LiftFeat `.tflite` model file.
func isValidLiftFeatModelFile(_ path: String) -> Bool {
    var isDir: ObjCBool = false
    return FileManager.default.fileExists(atPath: path, isDirectory: &isDir) && !isDir.boolValue
}

/// Resolves the local LiftFeat `.tflite` model file in priority order:
/// 1. `--liftfeat <file-or-dir>` CLI flag
/// 2. `BARZ_LIFTFEAT_MODEL` environment variable
/// 3. `BARZ_LIFTFEAT_TESTDATA` environment variable (`liftfeat_480x640.tflite` inside it)
/// 4. User-selected path saved in UserDefaults
/// 5. `~/Library/Application Support/BarzMirror/liftfeat_480x640.tflite`
func resolveLiftFeatModelPath(explicitArg: String?) -> (found: String?, searched: [String]) {
    var candidates: [String] = []
    let appendCandidate: (String) -> Void = { raw in
        let expanded = (raw as NSString).expandingTildeInPath
        var isDir: ObjCBool = false
        if FileManager.default.fileExists(atPath: expanded, isDirectory: &isDir), isDir.boolValue {
            candidates.append((expanded as NSString).appendingPathComponent("liftfeat_480x640.tflite"))
        } else {
            candidates.append(expanded)
        }
    }
    if let explicit = explicitArg, !explicit.isEmpty {
        appendCandidate(explicit)
    }
    if let env = ProcessInfo.processInfo.environment["BARZ_LIFTFEAT_MODEL"], !env.isEmpty {
        appendCandidate(env)
    }
    if let env = ProcessInfo.processInfo.environment["BARZ_LIFTFEAT_TESTDATA"], !env.isEmpty {
        appendCandidate(env)
    }
    if let saved = UserDefaults.standard.string(forKey: "barzMirrorLiftFeatModelPath"), !saved.isEmpty {
        appendCandidate(saved)
    }
    if let appSupport = FileManager.default.urls(
        for: .applicationSupportDirectory, in: .userDomainMask
    ).first {
        candidates.append(
            appSupport
                .appendingPathComponent("BarzMirror", isDirectory: true)
                .appendingPathComponent("liftfeat_480x640.tflite")
                .path
        )
    }
    for path in candidates {
        if isValidLiftFeatModelFile(path) {
            return (path, candidates)
        }
    }
    return (nil, candidates)
}

/// Validates that a local directory holds the three DINOv3 ViT-S/16 files needed by `barz_mirror_open`.
func isValidWeightsDir(_ path: String) -> Bool {
    let fm = FileManager.default
    return fm.fileExists(atPath: (path as NSString).appendingPathComponent("config.json"))
        && fm.fileExists(atPath: (path as NSString).appendingPathComponent("preprocessor_config.json"))
        && fm.fileExists(atPath: (path as NSString).appendingPathComponent("model.safetensors"))
}

/// Validates that a local directory holds the Gemma 4 E2B MLX files needed by `barz_mirror_chat_open`.
func isValidChatWeightsDir(_ path: String) -> Bool {
    let fm = FileManager.default
    return fm.fileExists(atPath: (path as NSString).appendingPathComponent("config.json"))
        && fm.fileExists(atPath: (path as NSString).appendingPathComponent("tokenizer.json"))
        && fm.fileExists(atPath: (path as NSString).appendingPathComponent("model.safetensors"))
}

/// Resolves the local Gemma 4 E2B MLX 4-bit weights directory in priority order:
/// 1. `--chat-weights <dir>` CLI flag
/// 2. `BARZ_GEMMA4_MLX_QAT` environment variable
/// 3. `BARZ_GEMMA4_MLX` environment variable
/// 4. User-selected path saved in UserDefaults
/// 5. `~/Library/Application Support/BarzMirror/gemma-4-e2b-it-mlx-4bit`
func resolveChatWeightsDir(explicitArg: String?) -> (found: String?, searched: [String]) {
    var candidates: [String] = []
    if let explicit = explicitArg, !explicit.isEmpty {
        candidates.append((explicit as NSString).expandingTildeInPath)
    }
    if let env = ProcessInfo.processInfo.environment["BARZ_GEMMA4_MLX_QAT"], !env.isEmpty {
        candidates.append((env as NSString).expandingTildeInPath)
    }
    if let env = ProcessInfo.processInfo.environment["BARZ_GEMMA4_MLX"], !env.isEmpty {
        candidates.append((env as NSString).expandingTildeInPath)
    }
    if let saved = UserDefaults.standard.string(forKey: "barzMirrorChatWeightsDir"), !saved.isEmpty {
        candidates.append((saved as NSString).expandingTildeInPath)
    }
    if let appSupport = FileManager.default.urls(
        for: .applicationSupportDirectory, in: .userDomainMask
    ).first {
        candidates.append(
            appSupport
                .appendingPathComponent("BarzMirror", isDirectory: true)
                .appendingPathComponent("gemma-4-e2b-it-mlx-4bit", isDirectory: true)
                .path
        )
    }
    for path in candidates {
        if isValidChatWeightsDir(path) {
            return (path, candidates)
        }
    }
    return (nil, candidates)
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
    @Published var chatMessages: [MirrorChatEntry] = []
    @Published var chatActivity: MirrorChatActivity = .idle
    @Published var chatModelLoaded: Bool = false
    @Published var chatWeightsPath: String?
    @Published var chatWeightsSearched: [String] = []
    @Published var chatError: String?
    @Published var liftfeatModelPath: String?
    @Published var detailModelLoaded: Bool = false
    @Published var detailError: String?

    let displayedFrameSlot = LatestSlot<CapturedFrame>()
    let latestOverlaySlot = LatestSlot<OverlaySnapshot>()
    let latestDetailSlot = LatestSlot<DetailFieldSnapshot>()
    let mailbox = FrameMailbox<CapturedFrame>()
    private struct DetailJob {
        let frame: CapturedFrame
        let epoch: UInt64
    }
    private let detailMailbox = FrameMailbox<DetailJob>()
    let renderer: MirrorRenderer?

    // Dedicated single OS thread exclusively owning `mirrorHandle`, `shrinker`, and `revision`
    // (required because MLX binds its GPU stream to one OS pthread).
    private let inferenceWorker = DedicatedWorkerThread(name: "org.barz.mirror.inference")
    // Separate dedicated OS thread exclusively owning `detailHandle` (LiftFeat LiteRT Metal GPU)
    // so detail extraction runs concurrently without blocking DINOv3 or 60 Hz display.
    private let detailWorker = DedicatedWorkerThread(name: "org.barz.mirror.detail")
    // Separate dedicated OS thread exclusively owning `chatHandle` (Gemma 4 E2B MLX 4-bit) so
    // chat model loading and generation never block DINOv3's `inferenceWorker` or 60 Hz display.
    private let chatWorker = DedicatedWorkerThread(name: "org.barz.mirror.chat")
    private let captureQueue = DispatchQueue(label: "org.barz.mirror.capture", qos: .userInteractive)
    private var reduceMotionObserver: NSObjectProtocol?

    // Worker-thread-only handle box (allows `deinit` to close the handle on its worker thread
    // without forming a weak reference to `self` during deallocation).
    private final class HandleBox {
        var ptr: OpaquePointer?
    }
    // Lifetime-owned lock-free cancellation watermark box: ARC frees `BarzMirrorChatCancel*`
    // only after `MirrorController` and every worker closure referencing it have finished.
    private final class CancelBox {
        let ptr: OpaquePointer?
        init() {
            self.ptr = barz_mirror_chat_cancel_new()
        }
        deinit {
            if let p = ptr {
                barz_mirror_chat_cancel_free(p)
            }
        }
    }
    private let handleBox = HandleBox()
    private let detailHandleBox = HandleBox()
    private let chatHandleBox = HandleBox()
    private let detailStateLock = NSLock()
    private var _detailActive: Bool = false
    private var _detailEpoch: UInt64 = 1
    private var _detailModelPath: String?
    private var _detailModelFailed: Bool = false
    private var _detailOpenAttempts: UInt64 = 0
    private var _detailStepFailures: UInt64 = 0
    private var _detailProcessedCount: UInt64 = 0
    private var _detailDiscardedCount: UInt64 = 0
    private var _detailRevision: UInt64 = 0
    private let detailShrinker = FrameShrinker()
    let detailModelMsStats = RollingStats(capacity: 2000)
    var failNextDetailStepForSelfTest: Bool = false
    private let chatCancelBox = CancelBox() // engine request_id watermark (BarzMirrorChatCancel*)
    private let uiCancelBox = CancelBox()   // main-thread uiSeq watermark (BarzMirrorChatCancel*)
    private let begunIdLock = NSLock()
    private var latestBegunChatRequestId: UInt64 = 0
    private var nextUiChatSeq: UInt64 = 1           // main-thread-only
    private var activeUiChatSeq: UInt64 = 0         // main-thread-only
    private var activeUiChatRequestId: UInt64 = 0   // main-thread-only
    private var chatTranscriptEpoch: UInt64 = 1     // main-thread-only; bumped on New Chat / stop

    // Deterministic self-test hooks (nil in production).
    var chatTurnRunnerOverrideForSelfTest: (
        (BarzMirrorChatSnapshot, String) -> (code: Int32, result: BarzMirrorChatTurnResult, reply: String, filled: String, error: String)
    )?
    var onDeinitForSelfTest: (() -> Void)?
    var onBeforeDetailStepForSelfTest: (() -> Void)?
    private(set) var chatDiscardCountForSelfTest: Int = 0
    private(set) var chatAcceptCountForSelfTest: Int = 0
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
    private let explicitChatWeightsArg: String?
    private let explicitLiftFeatArg: String?

    init(
        explicitWeightsArg: String?,
        explicitChatWeightsArg: String? = nil,
        explicitLiftFeatArg: String? = nil
    ) {
        self.explicitWeightsArg = explicitWeightsArg
        self.explicitChatWeightsArg = explicitChatWeightsArg
        self.explicitLiftFeatArg = explicitLiftFeatArg
        let chatResolved = resolveChatWeightsDir(explicitArg: explicitChatWeightsArg)
        self.chatWeightsPath = chatResolved.found
        self.chatWeightsSearched = chatResolved.searched
        let lfResolved = resolveLiftFeatModelPath(explicitArg: explicitLiftFeatArg)
        self.liftfeatModelPath = lfResolved.found
        self._detailModelPath = lfResolved.found
        self.renderer = MirrorRenderer(
            displayedFrameSlot: displayedFrameSlot,
            latestOverlaySlot: latestOverlaySlot,
            latestDetailSlot: latestDetailSlot
        )
        super.init()
        self.renderer?.setActiveDetailEpoch(1)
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
        detailMailbox.clear()
        displayedFrameSlot.set(nil)
        latestDetailSlot.set(nil)
        detailStateLock.lock()
        _detailActive = false
        _detailEpoch &+= 1
        detailStateLock.unlock()
        if let u = uiCancelBox.ptr {
            barz_mirror_chat_cancel_up_to(u, UInt64.max)
        }
        if let c = chatCancelBox.ptr {
            barz_mirror_chat_cancel_up_to(c, UInt64.max)
        }
        // Never call `sync` in `deinit`: if the last strong reference drops inside a worker
        // closure, `sync` would queue behind itself and deadlock. Enqueue async closes capturing
        // only the handle/cancel boxes and stop all workers (`stop()` drains queued items before
        // exiting; ARC frees `CancelBox` once all workers have dropped their references).
        let box = handleBox
        let dbox = detailHandleBox
        let cbox = chatHandleBox
        let chatCancel = chatCancelBox
        let uiCancel = uiCancelBox
        inferenceWorker.async {
            _ = (chatCancel, uiCancel)
            if let h = box.ptr {
                barz_mirror_close(h)
                box.ptr = nil
            }
        }
        inferenceWorker.stop()
        detailWorker.async {
            if let dh = dbox.ptr {
                barz_mirror_detail_close(dh)
                dbox.ptr = nil
            }
        }
        detailWorker.stop()
        chatWorker.async {
            _ = (chatCancel, uiCancel)
            if let ch = cbox.ptr {
                barz_mirror_chat_close(ch)
                cbox.ptr = nil
            }
        }
        chatWorker.stop()
        onDeinitForSelfTest?()
    }

    private func readLatestBegunRequestId() -> UInt64 {
        begunIdLock.lock()
        defer { begunIdLock.unlock() }
        return latestBegunChatRequestId
    }

    private func recordLatestBegunRequestId(_ id: UInt64) {
        begunIdLock.lock()
        if id > latestBegunChatRequestId {
            latestBegunChatRequestId = id
        }
        begunIdLock.unlock()
    }

    private var lastAllocatedUiSeq: UInt64 {
        nextUiChatSeq > 1 ? nextUiChatSeq - 1 : 0
    }

    private func bumpChatCancelWatermarks(uiSeqMark: UInt64, reqIdMark: UInt64) {
        if uiSeqMark > 0, let u = uiCancelBox.ptr {
            barz_mirror_chat_cancel_up_to(u, uiSeqMark)
        }
        let reqHigh = max(reqIdMark, readLatestBegunRequestId())
        if reqHigh > 0, let c = chatCancelBox.ptr {
            barz_mirror_chat_cancel_up_to(c, reqHigh)
        }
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
        deactivateDetailWorker(clearFailureLatch: true)
        displayedFrameSlot.set(nil)
        let resetUi = {
            self.chatTranscriptEpoch &+= 1
            let seqMark = self.lastAllocatedUiSeq
            let reqMark = self.activeUiChatRequestId
            self.bumpChatCancelWatermarks(uiSeqMark: seqMark, reqIdMark: reqMark)
            self.activeUiChatSeq = 0
            self.activeUiChatRequestId = 0
            self.chatActivity = .idle
            self.chatModelLoaded = false
            self.chatError = nil
            self.detailModelLoaded = false
            self.detailError = nil
        }
        if Thread.isMainThread {
            resetUi()
        } else {
            DispatchQueue.main.async(execute: resetUi)
        }
        let box = handleBox
        let cancelBox = chatCancelBox
        inferenceWorker.async { [weak self] in
            if let last = self?.readLatestBegunRequestId(), last > 0, let c = cancelBox.ptr {
                barz_mirror_chat_cancel_up_to(c, last)
            }
            if let h = box.ptr {
                barz_mirror_close(h)
                box.ptr = nil
            }
        }
        let dbox = detailHandleBox
        detailWorker.async { [weak self] in
            if let dh = dbox.ptr {
                barz_mirror_detail_close(dh)
                dbox.ptr = nil
            }
            DispatchQueue.main.async {
                self?.detailModelLoaded = false
            }
        }
        let cbox = chatHandleBox
        chatWorker.async { [weak self] in
            if let ch = cbox.ptr {
                barz_mirror_chat_close(ch)
                cbox.ptr = nil
            }
            // Publish `chatModelLoaded = false` strictly in FIFO order AFTER closing the handle
            // on `chatWorker` so a late `open` finishing before this close can never leave
            // `chatModelLoaded == true` after `stop()`.
            DispatchQueue.main.async {
                self?.chatModelLoaded = false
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
        deactivateDetailWorker(clearFailureLatch: true)
        displayedFrameSlot.set(nil)
        let resetUi = {
            self.chatTranscriptEpoch &+= 1
            let seqMark = self.lastAllocatedUiSeq
            let reqMark = self.activeUiChatRequestId
            self.bumpChatCancelWatermarks(uiSeqMark: seqMark, reqIdMark: reqMark)
            self.activeUiChatSeq = 0
            self.activeUiChatRequestId = 0
            self.chatActivity = .idle
            self.chatModelLoaded = false
            self.chatError = nil
            self.detailModelLoaded = false
            self.detailError = nil
        }
        if Thread.isMainThread {
            resetUi()
        } else {
            DispatchQueue.main.sync(execute: resetUi)
        }
        let box = handleBox
        inferenceWorker.sync {
            if let h = box.ptr {
                barz_mirror_close(h)
                box.ptr = nil
            }
        }
        let dbox = detailHandleBox
        detailWorker.sync { [weak self] in
            if let dh = dbox.ptr {
                barz_mirror_detail_close(dh)
                dbox.ptr = nil
            }
            DispatchQueue.main.async {
                self?.detailModelLoaded = false
            }
        }
        let cbox = chatHandleBox
        chatWorker.sync { [weak self] in
            if let ch = cbox.ptr {
                barz_mirror_chat_close(ch)
                cbox.ptr = nil
            }
            DispatchQueue.main.async {
                self?.chatModelLoaded = false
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

    func flushChatWorkerSync() {
        chatWorker.flushSync()
    }

    func flushDetailWorkerSync() {
        detailWorker.flushSync()
    }

    func enqueueDetailWorkerTask(_ block: @escaping () -> Void) {
        detailWorker.async(block)
    }

    func detailTelemetry() -> (
        processed: UInt64,
        discarded: UInt64,
        dropped: UInt64,
        openAttempts: UInt64,
        stepFailures: UInt64,
        failed: Bool,
        loaded: Bool,
        active: Bool,
        epoch: UInt64
    ) {
        let isLoaded = detailWorker.sync { self.detailHandleBox.ptr != nil }
        detailStateLock.lock()
        let p = _detailProcessedCount
        let d = _detailDiscardedCount
        let oa = _detailOpenAttempts
        let sf = _detailStepFailures
        let f = _detailModelFailed
        let a = _detailActive
        let e = _detailEpoch
        detailStateLock.unlock()
        return (p, d, detailMailbox.droppedCount, oa, sf, f, isLoaded, a, e)
    }

    func resetDetailStatsForSelfTest() {
        detailMailbox.resetCounts()
        detailModelMsStats.reset()
        detailStateLock.lock()
        _detailProcessedCount = 0
        _detailDiscardedCount = 0
        _detailOpenAttempts = 0
        _detailStepFailures = 0
        detailStateLock.unlock()
    }

    /// Explicitly retries LiftFeat detail loading/stepping after an open or step failure: clears
    /// the error latch, closes any broken handle on `detailWorker`, and re-evaluates activation
    /// against the applied Rust `VisualProgram`.
    func retryDetailModel() {
        detailStateLock.lock()
        _detailModelFailed = false
        _detailActive = false
        _detailEpoch &+= 1
        let newEpoch = _detailEpoch
        detailStateLock.unlock()
        detailMailbox.clear()
        latestDetailSlot.set(nil)
        renderer?.setActiveDetailEpoch(newEpoch)
        let clearUi = {
            self.detailError = nil
            self.detailModelLoaded = false
        }
        if Thread.isMainThread {
            clearUi()
        } else {
            DispatchQueue.main.async(execute: clearUi)
        }
        let dbox = detailHandleBox
        detailWorker.async {
            if let dh = dbox.ptr {
                barz_mirror_detail_close(dh)
                dbox.ptr = nil
            }
        }
        inferenceWorker.async { [weak self] in
            guard let self = self, let handle = self.handleBox.ptr else { return }
            var rawProg = BarzMirrorProgram()
            if barz_mirror_get_program(handle, &rawProg) {
                let rm = self.renderer?.reduceMotion ?? false
                self.syncDetailActivation(for: MirrorProgramSnapshot(raw: rawProg), reduceMotion: rm)
            }
        }
    }

    /// Test-only helper to swap the LiftFeat model path (e.g. an invalid existing file) and
    /// reset the detail worker cleanly.
    func setLiftFeatModelPathForSelfTest(_ path: String?) {
        detailStateLock.lock()
        _detailModelPath = path
        _detailModelFailed = false
        _detailActive = false
        _detailEpoch &+= 1
        let newEpoch = _detailEpoch
        detailStateLock.unlock()
        detailMailbox.clear()
        latestDetailSlot.set(nil)
        renderer?.setActiveDetailEpoch(newEpoch)
        detailWorker.sync {
            if let dh = self.detailHandleBox.ptr {
                barz_mirror_detail_close(dh)
                self.detailHandleBox.ptr = nil
            }
        }
        let updateUi = {
            self.liftfeatModelPath = path
            self.detailModelLoaded = false
            self.detailError = nil
        }
        if Thread.isMainThread {
            updateUi()
        } else {
            DispatchQueue.main.sync(execute: updateUi)
        }
        inferenceWorker.sync {
            guard let handle = self.handleBox.ptr else { return }
            var rawProg = BarzMirrorProgram()
            if barz_mirror_get_program(handle, &rawProg) {
                let rm = self.renderer?.reduceMotion ?? false
                self.syncDetailActivation(for: MirrorProgramSnapshot(raw: rawProg), reduceMotion: rm)
            }
        }
    }

    func enqueueWorkerTask(_ block: @escaping () -> Void) {
        inferenceWorker.async(block)
    }

    func enqueueChatWorkerTask(_ block: @escaping () -> Void) {
        chatWorker.async(block)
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
        let cancelBeforeReload = {
            self.chatTranscriptEpoch &+= 1
            self.bumpChatCancelWatermarks(uiSeqMark: self.lastAllocatedUiSeq, reqIdMark: self.activeUiChatRequestId)
            self.activeUiChatSeq = 0
            self.activeUiChatRequestId = 0
            self.chatActivity = .idle
            self.phase = .loadingWeights
            self.weightsPath = dir
        }
        if Thread.isMainThread {
            cancelBeforeReload()
        } else {
            DispatchQueue.main.async(execute: cancelBeforeReload)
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
        // Only dispatch to the LiftFeat detail worker while particles are truly active (particles
        // on, a target clicked, detail pull > 0, not Camera mode, Reduce Motion off).
        detailStateLock.lock()
        let runDetail = _detailActive
        let epoch = _detailEpoch
        detailStateLock.unlock()
        if runDetail {
            if !detailMailbox.put(DetailJob(frame: frame, epoch: epoch)) {
                detailWorker.async { [weak self] in
                    self?.drainLatestDetailFrame()
                }
            }
        }
    }

    private func deactivateDetailWorker(clearFailureLatch: Bool = false) {
        detailStateLock.lock()
        _detailActive = false
        if clearFailureLatch {
            _detailModelFailed = false
        }
        _detailEpoch &+= 1
        let newEpoch = _detailEpoch
        detailStateLock.unlock()
        detailMailbox.clear()
        latestDetailSlot.set(nil)
        renderer?.setActiveDetailEpoch(newEpoch)
        let dbox = detailHandleBox
        detailWorker.async {
            if let dh = dbox.ptr {
                barz_mirror_detail_reset(dh)
            }
        }
    }

    /// Halts repeated LiftFeat work after an open or step failure, invalidates any published
    /// detail field, bumps the epoch so in-flight draws stop using stale gradients, and surfaces
    /// the error message to the UI (recoverable via `retryDetailModel()` or `stop()`/`start()`).
    private func recordDetailFailure(_ message: String, isStepFailure: Bool) {
        detailStateLock.lock()
        _detailModelFailed = true
        _detailActive = false
        if isStepFailure {
            _detailStepFailures &+= 1
        }
        _detailEpoch &+= 1
        let newEpoch = _detailEpoch
        detailStateLock.unlock()
        detailMailbox.clear()
        latestDetailSlot.set(nil)
        renderer?.setActiveDetailEpoch(newEpoch)
        DispatchQueue.main.async { [weak self] in
            guard let self = self else { return }
            self.detailError = message
            if !isStepFailure {
                self.detailModelLoaded = false
            }
        }
    }

    /// Synchronizes LiftFeat detail-worker activation strictly with the applied Rust program and
    /// Reduce Motion state. Bumps `_detailEpoch` on every transition so any in-flight map from
    /// before a disable/re-enable is discarded before publication and rejected by the renderer.
    private func syncDetailActivation(for snap: MirrorProgramSnapshot, reduceMotion rm: Bool) {
        detailStateLock.lock()
        let shouldRun = snap.particlesEnabled
            && snap.targetKind != .none
            && snap.particleDetailPull > 0.001
            && snap.viewMode != .camera
            && !rm
            && _detailModelPath != nil
            && !_detailModelFailed
        let wasRunning = _detailActive
        var epochToPublish: UInt64? = nil
        if shouldRun != wasRunning {
            _detailActive = shouldRun
            _detailEpoch &+= 1
            epochToPublish = _detailEpoch
        }
        detailStateLock.unlock()

        if let newEpoch = epochToPublish {
            detailMailbox.clear()
            latestDetailSlot.set(nil)
            renderer?.setActiveDetailEpoch(newEpoch)
            let dbox = detailHandleBox
            detailWorker.async {
                if let dh = dbox.ptr {
                    barz_mirror_detail_reset(dh)
                }
            }
        }
    }

    /// Runs on `detailWorker` only. Lazily opens LiftFeat on first active frame, shrinks the
    /// latest `CVPixelBuffer` to 640×480 (or 480×640 for portrait) and releases it before running
    /// LiteRT Metal GPU, then re-checks the activation epoch right before publishing.
    private func drainLatestDetailFrame() {
        let taken: (fid: UInt64, captureNs: UInt64, srcW: Int, srcH: Int, tw: Int, th: Int, epoch: UInt64, rgb: [UInt8])? = {
            guard let job = detailMailbox.take() else { return nil }
            detailStateLock.lock()
            let activeBefore = _detailActive
            let epochBefore = _detailEpoch
            let alreadyFailed = _detailModelFailed
            if !activeBefore || job.epoch != epochBefore || alreadyFailed {
                _detailDiscardedCount &+= 1
                detailStateLock.unlock()
                return nil
            }
            detailStateLock.unlock()

            let srcW = job.frame.srcWidth
            let srcH = job.frame.srcHeight
            let (tw, th) = srcH > srcW ? (480, 640) : (640, 480)
            guard let rgb = detailShrinker.shrinkBGRAtoRGB(
                job.frame.pixelBuffer, targetWidth: tw, targetHeight: th
            ) else { return nil }
            return (job.frame.frameId, job.frame.captureNs, srcW, srcH, tw, th, job.epoch, rgb)
        }()
        // `job.frame.pixelBuffer` is already released above before LiftFeat loads or runs.
        guard let item = taken else { return }

        if detailHandleBox.ptr == nil {
            detailStateLock.lock()
            let modelPath = _detailModelPath
            _detailOpenAttempts &+= 1
            detailStateLock.unlock()
            guard let path = modelPath else { return }
            var errBuf = [CChar](repeating: 0, count: 512)
            let opened: OpaquePointer? = path.withCString { cpath in
                barz_mirror_detail_open(cpath, &errBuf, errBuf.count)
            }
            guard let h = opened else {
                let msg = String(cString: errBuf)
                recordDetailFailure(
                    msg.isEmpty ? "Failed to open LiftFeat detail model." : msg,
                    isStepFailure: false
                )
                return
            }
            detailHandleBox.ptr = h
            DispatchQueue.main.async { [weak self] in
                self?.detailModelLoaded = true
                self?.detailError = nil
            }
        }
        guard let handle = detailHandleBox.ptr else { return }
        onBeforeDetailStepForSelfTest?()

        if failNextDetailStepForSelfTest {
            failNextDetailStepForSelfTest = false
            recordDetailFailure("injected LiftFeat detail step failure", isStepFailure: true)
            return
        }

        var raw = BarzMirrorDetailField()
        var errBuf = [CChar](repeating: 0, count: 256)
        let ok: Bool = item.rgb.withUnsafeBufferPointer { ptr in
            guard let base = ptr.baseAddress else { return false }
            return barz_mirror_detail_step(
                handle,
                item.fid,
                item.captureNs,
                base,
                item.tw,
                item.th,
                item.srcW,
                item.srcH,
                &raw,
                &errBuf,
                errBuf.count
            )
        }
        guard ok, let gradPtr = raw.grad_xy, raw.grad_xy_len == raw.field_w * raw.field_h * 2 else {
            let msg = String(cString: errBuf)
            recordDetailFailure(
                msg.isEmpty ? "LiftFeat detail step failed." : msg,
                isStepFailure: true
            )
            return
        }

        // Re-check activation and epoch AFTER LiftFeat finishes so an in-flight map from before
        // disable/re-enable, clear, or slider-to-zero is discarded instead of published.
        detailStateLock.lock()
        let activeAfter = _detailActive
        let epochAfter = _detailEpoch
        if !activeAfter || item.epoch != epochAfter {
            _detailDiscardedCount &+= 1
            detailStateLock.unlock()
            return
        }
        _detailRevision &+= 1
        let rev = _detailRevision
        _detailProcessedCount &+= 1
        detailStateLock.unlock()

        let gradXY = Array(UnsafeBufferPointer(start: gradPtr, count: raw.grad_xy_len))
        detailModelMsStats.add(raw.model_ms)
        let snap = DetailFieldSnapshot(
            revision: rev,
            epoch: item.epoch,
            frameId: raw.frame_id,
            captureNs: raw.capture_ns,
            srcWidth: raw.src_width,
            srcHeight: raw.src_height,
            fieldW: raw.field_w,
            fieldH: raw.field_h,
            modelMs: raw.model_ms,
            gradXY: gradXY
        )
        latestDetailSlot.set(snap)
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
        let rm = renderer?.reduceMotion ?? false
        syncDetailActivation(for: snap, reduceMotion: rm)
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

    func setParticleDetailPull(_ value: Float) {
        applyProgramPatch(recordUndo: true) {
            $0.has_particle_detail_pull = true
            $0.particle_detail_pull = value
        }
    }

    private func syncReduceMotionState() {
        let rm = reduceMotion
        renderer?.reduceMotion = rm
        inferenceWorker.async { [weak self] in
            guard let self = self, let handle = self.handleBox.ptr else { return }
            barz_mirror_set_reduce_motion(handle, rm)
            var rawProg = BarzMirrorProgram()
            if barz_mirror_get_program(handle, &rawProg) {
                self.syncDetailActivation(for: MirrorProgramSnapshot(raw: rawProg), reduceMotion: rm)
            }
        }
    }

    // MARK: - Image-Free Gemma 4 E2B Chat (separate `chatWorker`, lazy load, atomic commit)

    func refreshChatWeightsPath() {
        let resolved = resolveChatWeightsDir(explicitArg: explicitChatWeightsArg)
        chatWeightsPath = resolved.found
        chatWeightsSearched = resolved.searched
    }

    func chooseChatWeightsFolder() {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.allowsMultipleSelection = false
        panel.prompt = "Use Chat Model Folder"
        panel.message = "Select the local folder holding config.json, tokenizer.json, and model.safetensors for Gemma 4 E2B MLX 4-bit."
        if panel.runModal() == .OK, let url = panel.url {
            let path = url.path
            if isValidChatWeightsDir(path) {
                UserDefaults.standard.set(path, forKey: "barzMirrorChatWeightsDir")
                chatWeightsPath = path
                chatError = nil
                // Unload any previously open chat handle if switching folders.
                unloadChatModel()
            } else {
                chatError = "Selected folder is missing config.json, tokenizer.json, or model.safetensors."
            }
        }
    }

    /// Sends one image-free control message to Gemma 4 E2B on `chatWorker`.
    /// Strict one-request-at-a-time: marks busy synchronously before queueing `begin_request`.
    /// Loads E2B lazily on first use, re-checks atomic cancellation watermarks right before
    /// `begin_request`, before/after load, and right before `commit_action`, validates both active
    /// request ID and submit revision on `inferenceWorker` before mutating anything, and keeps
    /// cancelled/stale turns out of E2B retained history.
    func sendChatMessage(_ rawText: String) {
        guard !chatActivity.isBusy else { return }
        let text = rawText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !text.isEmpty else { return }
        let useOverride = (chatTurnRunnerOverrideForSelfTest != nil)
        if !useOverride && (chatWeightsPath == nil || !(chatWeightsPath.map(isValidChatWeightsDir) ?? false)) {
            refreshChatWeightsPath()
        }
        let weightsDir = chatWeightsPath ?? ""
        if !useOverride && weightsDir.isEmpty {
            chatError = "Choose a local Gemma 4 E2B MLX 4-bit folder first."
            return
        }

        let uiSeq = nextUiChatSeq
        nextUiChatSeq &+= 1
        let epoch = chatTranscriptEpoch
        chatError = nil
        activeUiChatSeq = uiSeq
        activeUiChatRequestId = 0
        chatActivity = (chatModelLoaded || useOverride)
            ? .thinking(requestId: uiSeq)
            : .loadingModel(requestId: uiSeq)
        chatMessages.append(MirrorChatEntry(role: .user, text: text))

        let finishCancelledOnMain: () -> Void = { [weak self] in
            DispatchQueue.main.async {
                guard let self = self else { return }
                if epoch == self.chatTranscriptEpoch && self.activeUiChatSeq == uiSeq {
                    self.chatActivity = .idle
                    self.chatMessages.append(MirrorChatEntry(role: .status, text: "Cancelled"))
                }
            }
        }

        inferenceWorker.async { [weak self] in
            guard let self = self,
                  let uiCancelPtr = self.uiCancelBox.ptr,
                  let chatCancelPtr = self.chatCancelBox.ptr
            else { return }

            // Honour a Cancel or New Chat pressed while `begin_request` was still queued.
            if barz_mirror_chat_cancel_is_cancelled(uiCancelPtr, uiSeq) {
                finishCancelledOnMain()
                return
            }
            guard let mirrorHandle = self.handleBox.ptr else {
                DispatchQueue.main.async {
                    if epoch == self.chatTranscriptEpoch && self.activeUiChatSeq == uiSeq {
                        self.chatError = "Mirror engine is not open."
                        self.chatActivity = .idle
                    }
                }
                return
            }
            var snap = BarzMirrorChatSnapshot()
            guard barz_mirror_chat_begin_request(mirrorHandle, &snap) else {
                DispatchQueue.main.async {
                    if epoch == self.chatTranscriptEpoch && self.activeUiChatSeq == uiSeq {
                        self.chatError = "Could not start chat request."
                        self.chatActivity = .idle
                    }
                }
                return
            }
            self.recordLatestBegunRequestId(snap.request_id)

            // Re-check cancellation right after begin_request in case Cancel/New Chat raced.
            if barz_mirror_chat_cancel_is_cancelled(uiCancelPtr, uiSeq)
                || barz_mirror_chat_cancel_is_cancelled(chatCancelPtr, snap.request_id)
            {
                barz_mirror_chat_cancel_request(mirrorHandle, snap.request_id)
                barz_mirror_chat_cancel_up_to(chatCancelPtr, snap.request_id)
                finishCancelledOnMain()
                return
            }

            DispatchQueue.main.async {
                if epoch == self.chatTranscriptEpoch && self.activeUiChatSeq == uiSeq {
                    self.activeUiChatRequestId = snap.request_id
                }
            }

            self.chatWorker.async { [weak self] in
                guard let self = self,
                      let uiCancelPtr = self.uiCancelBox.ptr,
                      let chatCancelPtr = self.chatCancelBox.ptr
                else { return }
                let isCancelled: () -> Bool = {
                    barz_mirror_chat_cancel_is_cancelled(uiCancelPtr, uiSeq)
                        || barz_mirror_chat_cancel_is_cancelled(chatCancelPtr, snap.request_id)
                }
                if isCancelled() {
                    finishCancelledOnMain()
                    return
                }

                let turnCode: Int32
                let turnRes: BarzMirrorChatTurnResult
                let replyStr: String
                let filledStr: String
                let turnErrStr: String

                if let runner = self.chatTurnRunnerOverrideForSelfTest {
                    let out = runner(snap, text)
                    turnCode = out.code
                    turnRes = out.result
                    replyStr = out.reply.trimmingCharacters(in: .whitespacesAndNewlines)
                    filledStr = out.filled.trimmingCharacters(in: .whitespacesAndNewlines)
                    turnErrStr = out.error
                } else {
                    // Lazy-load E2B on first use without blocking DINOv3 or the 60 Hz display.
                    if self.chatHandleBox.ptr == nil {
                        var openErr = [CChar](repeating: 0, count: 512)
                        let opened: OpaquePointer? = weightsDir.withCString { cdir in
                            barz_mirror_chat_open(cdir, &openErr, openErr.count)
                        }
                        guard let ch = opened else {
                            let msg = String(cString: openErr)
                            let errText = msg.isEmpty ? "Failed to open Gemma 4 E2B weights." : msg
                            DispatchQueue.main.async {
                                if epoch == self.chatTranscriptEpoch && self.activeUiChatSeq == uiSeq {
                                    self.chatError = errText
                                    self.chatActivity = .idle
                                    self.chatMessages.append(MirrorChatEntry(role: .status, text: "Error: \(errText)"))
                                }
                            }
                            return
                        }
                        self.chatHandleBox.ptr = ch
                        DispatchQueue.main.async {
                            self.chatModelLoaded = true
                            if epoch == self.chatTranscriptEpoch && self.activeUiChatSeq == uiSeq,
                               case .loadingModel = self.chatActivity {
                                self.chatActivity = .thinking(requestId: uiSeq)
                            }
                        }
                        // Honour a Cancel or New Chat pressed while loading finished.
                        if isCancelled() {
                            finishCancelledOnMain()
                            return
                        }
                    }

                    guard let chatHandle = self.chatHandleBox.ptr else { return }
                    var snapCopy = snap
                    var res = BarzMirrorChatTurnResult()
                    var replyBuf = [CChar](repeating: 0, count: 4096)
                    var filledBuf = [CChar](repeating: 0, count: 1024)
                    var errBuf = [CChar](repeating: 0, count: 512)
                    turnCode = text.withCString { ctext in
                        barz_mirror_chat_run_turn(
                            chatHandle,
                            chatCancelPtr,
                            &snapCopy,
                            ctext,
                            &res,
                            &replyBuf,
                            replyBuf.count,
                            &filledBuf,
                            filledBuf.count,
                            &errBuf,
                            errBuf.count
                        )
                    }
                    turnRes = res
                    replyStr = String(cString: replyBuf).trimmingCharacters(in: .whitespacesAndNewlines)
                    filledStr = String(cString: filledBuf).trimmingCharacters(in: .whitespacesAndNewlines)
                    turnErrStr = String(cString: errBuf)
                }

                if turnCode == BARZ_MIRROR_CHAT_TURN_CANCELLED {
                    finishCancelledOnMain()
                    return
                }
                if turnCode != BARZ_MIRROR_CHAT_TURN_OK {
                    let errText = turnErrStr.isEmpty ? "Chat turn failed." : turnErrStr
                    DispatchQueue.main.async {
                        if epoch == self.chatTranscriptEpoch && self.activeUiChatSeq == uiSeq {
                            self.chatError = errText
                            self.chatActivity = .idle
                            self.chatMessages.append(MirrorChatEntry(role: .status, text: "Error: \(errText)"))
                        }
                    }
                    return
                }

                let actionCopy = turnRes.action
                let totalMs = turnRes.total_ms

                // Validate atomic cancel watermark, active request ID, and submit revision on
                // inferenceWorker immediately before mutating anything.
                self.inferenceWorker.async { [weak self] in
                    guard let self = self,
                          let mirrorHandle = self.handleBox.ptr,
                          let uiCancelPtr = self.uiCancelBox.ptr,
                          let chatCancelPtr = self.chatCancelBox.ptr
                    else { return }

                    // Check the atomic cancel watermark BEFORE committing so Cancel pressed
                    // after decode finished cannot lose to this already-queued commit block.
                    if barz_mirror_chat_cancel_is_cancelled(uiCancelPtr, uiSeq)
                        || barz_mirror_chat_cancel_is_cancelled(chatCancelPtr, snap.request_id)
                    {
                        barz_mirror_chat_cancel_request(mirrorHandle, snap.request_id)
                        self.chatWorker.async { [weak self] in
                            guard let self = self else { return }
                            self.chatDiscardCountForSelfTest += 1
                            if let ch = self.chatHandleBox.ptr {
                                barz_mirror_chat_discard_turn(ch, snap.request_id)
                            }
                        }
                        finishCancelledOnMain()
                        return
                    }

                    var actionVar = actionCopy
                    var rawProg = BarzMirrorProgram()
                    var rawOv = BarzMirrorOverlay()
                    var hasOv = false
                    var commitStatus: Int32 = Int32(BARZ_MIRROR_CHAT_COMMIT_ERROR)
                    var commitErr = [CChar](repeating: 0, count: 512)
                    let ok = barz_mirror_chat_commit_action(
                        mirrorHandle,
                        snap.request_id,
                        snap.submit_revision,
                        &actionVar,
                        &rawProg,
                        &rawOv,
                        &hasOv,
                        &commitStatus,
                        &commitErr,
                        commitErr.count
                    )

                    if ok && commitStatus == BARZ_MIRROR_CHAT_COMMIT_APPLIED {
                        let appliedSnap = self.publishAppliedProgram(rawProg)
                        if hasOv {
                            self.overlayRevision &+= 1
                            let ovSnap = copyOverlay(rawOv, revision: self.overlayRevision)
                            if !ovSnap.hasQuery {
                                self.renderer?.clearClick()
                            }
                            self.latestOverlaySlot.set(ovSnap)
                        }
                        self.chatWorker.async { [weak self] in
                            guard let self = self else { return }
                            self.chatAcceptCountForSelfTest += 1
                            if let ch = self.chatHandleBox.ptr {
                                _ = barz_mirror_chat_accept_turn(ch, snap.request_id)
                            }
                        }
                        var detailParts: [String] = []
                        if !filledStr.isEmpty {
                            detailParts.append("filled: \(filledStr)")
                        }
                        detailParts.append(String(format: "%.0f ms", totalMs))
                        let fallbackReply: String = {
                            switch actionCopy.kind {
                            case UInt32(BARZ_MIRROR_CHAT_ACTION_UNDO): return "Undid the last change."
                            case UInt32(BARZ_MIRROR_CHAT_ACTION_RESET): return "Reset mirror settings to defaults."
                            case UInt32(BARZ_MIRROR_CHAT_ACTION_SET_PROGRAM): return "Updated mirror settings."
                            default: return "No settings changed."
                            }
                        }()
                        let displayText = replyStr.isEmpty ? fallbackReply : replyStr
                        let detailText = detailParts.joined(separator: "  ·  ")
                        DispatchQueue.main.async {
                            guard epoch == self.chatTranscriptEpoch else { return }
                            // Tag with appliedSnap.controlRevision (never compare submit_revision
                            // against self.program.controlRevision, because this patch itself
                            // bumped the revision).
                            self.chatMessages.append(
                                MirrorChatEntry(
                                    role: .assistant,
                                    text: displayText,
                                    detail: detailText,
                                    appliedRevision: appliedSnap.controlRevision
                                )
                            )
                            if self.activeUiChatSeq == uiSeq {
                                self.chatActivity = .idle
                            }
                        }
                    } else {
                        self.chatWorker.async { [weak self] in
                            guard let self = self else { return }
                            self.chatDiscardCountForSelfTest += 1
                            if let ch = self.chatHandleBox.ptr {
                                barz_mirror_chat_discard_turn(ch, snap.request_id)
                            }
                        }
                        let errMsg = String(cString: commitErr)
                        DispatchQueue.main.async {
                            guard epoch == self.chatTranscriptEpoch else { return }
                            if self.activeUiChatSeq == uiSeq {
                                self.chatActivity = .idle
                            }
                            if commitStatus == BARZ_MIRROR_CHAT_COMMIT_SUPERSEDED {
                                self.chatMessages.append(MirrorChatEntry(role: .status, text: "Cancelled"))
                            } else if commitStatus == BARZ_MIRROR_CHAT_COMMIT_STALE_REVISION {
                                self.chatMessages.append(
                                    MirrorChatEntry(
                                        role: .status,
                                        text: "Discarded: mirror controls changed while replying."
                                    )
                                )
                            } else if commitStatus == BARZ_MIRROR_CHAT_COMMIT_ERROR {
                                let msg = errMsg.isEmpty ? "Change rejected." : errMsg
                                self.chatMessages.append(MirrorChatEntry(role: .status, text: "Rejected: \(msg)"))
                            }
                        }
                    }
                }
            }
        }
    }

    /// Cancels the active chat request. Honest UI: transitions to `.cancelling` ("Cancelling…
    /// (discarding result)") until the worker exits or discards the queued commit.
    func cancelChatRequest() {
        let activeSeq = activeUiChatSeq
        if activeSeq > 0 && chatActivity.isBusy {
            chatActivity = .cancelling(requestId: activeSeq)
        }
        bumpChatCancelWatermarks(uiSeqMark: lastAllocatedUiSeq, reqIdMark: activeUiChatRequestId)
        inferenceWorker.async { [weak self] in
            guard let self = self else { return }
            if let h = self.handleBox.ptr {
                barz_mirror_chat_cancel_request(h, 0)
            }
            let last = self.readLatestBegunRequestId()
            if last > 0, let cancelPtr = self.chatCancelBox.ptr {
                barz_mirror_chat_cancel_up_to(cancelPtr, last)
            }
        }
    }

    /// Unconditionally cancels all outstanding chat work (including any queued `begin_request`),
    /// invalidates every older UI callback via `chatTranscriptEpoch`, clears the transcript, and
    /// clears E2B's retained conversation history ("New Chat").
    func newChat() {
        chatTranscriptEpoch &+= 1
        bumpChatCancelWatermarks(uiSeqMark: lastAllocatedUiSeq, reqIdMark: activeUiChatRequestId)
        activeUiChatSeq = 0
        activeUiChatRequestId = 0
        chatActivity = .idle
        chatMessages.removeAll()
        chatError = nil
        inferenceWorker.async { [weak self] in
            guard let self = self else { return }
            if let h = self.handleBox.ptr {
                barz_mirror_chat_cancel_request(h, 0)
            }
            let last = self.readLatestBegunRequestId()
            if last > 0, let cancelPtr = self.chatCancelBox.ptr {
                barz_mirror_chat_cancel_up_to(cancelPtr, last)
            }
        }
        chatWorker.async { [weak self] in
            guard let self = self, let ch = self.chatHandleBox.ptr else { return }
            barz_mirror_chat_clear_history(ch)
        }
    }

    /// Unloads Gemma 4 E2B from `chatWorker`, freeing its MLX memory while keeping DINOv3 live.
    func unloadChatModel() {
        if chatActivity.isBusy {
            cancelChatRequest()
        }
        chatWorker.async { [weak self] in
            guard let self = self else { return }
            if let ch = self.chatHandleBox.ptr {
                barz_mirror_chat_close(ch)
                self.chatHandleBox.ptr = nil
            }
            DispatchQueue.main.async {
                self.chatModelLoaded = false
            }
        }
    }

    // MARK: - Synchronous Chat Self-Test Helpers

    func beginChatRequestSync() -> BarzMirrorChatSnapshot? {
        inferenceWorker.sync {
            guard let h = self.handleBox.ptr else { return nil }
            var snap = BarzMirrorChatSnapshot()
            guard barz_mirror_chat_begin_request(h, &snap) else { return nil }
            self.recordLatestBegunRequestId(snap.request_id)
            return snap
        }
    }

    func resetChatTestCountersForSelfTest() {
        chatWorker.sync {
            self.chatDiscardCountForSelfTest = 0
            self.chatAcceptCountForSelfTest = 0
        }
    }

    func cancelChatRequestSync(_ requestId: UInt64) {
        if let c = chatCancelBox.ptr, requestId > 0 {
            barz_mirror_chat_cancel_up_to(c, requestId)
        }
        inferenceWorker.sync {
            guard let h = self.handleBox.ptr else { return }
            barz_mirror_chat_cancel_request(h, requestId)
        }
    }

    func isChatCancelledSync(_ requestId: UInt64) -> Bool {
        guard let c = chatCancelBox.ptr else { return false }
        return barz_mirror_chat_cancel_is_cancelled(c, requestId)
    }

    func commitChatActionSync(
        requestId: UInt64,
        submitRevision: UInt64,
        action: BarzMirrorChatAction
    ) -> (ok: Bool, status: Int32, program: MirrorProgramSnapshot?, overlay: OverlaySnapshot?, error: String?) {
        inferenceWorker.sync {
            guard let h = self.handleBox.ptr else {
                return (false, Int32(BARZ_MIRROR_CHAT_COMMIT_ERROR), nil, nil, "mirror engine is not open")
            }
            var actionVar = action
            var rawProg = BarzMirrorProgram()
            var rawOv = BarzMirrorOverlay()
            var hasOv = false
            var status: Int32 = Int32(BARZ_MIRROR_CHAT_COMMIT_ERROR)
            var errBuf = [CChar](repeating: 0, count: 512)
            let ok = barz_mirror_chat_commit_action(
                h, requestId, submitRevision, &actionVar, &rawProg, &rawOv, &hasOv, &status, &errBuf, errBuf.count
            )
            guard ok else {
                return (false, status, nil, nil, String(cString: errBuf))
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
            return (true, status, snap, ovSnap, nil)
        }
    }

    func openChatModelSync(dir: String) -> String? {
        chatWorker.sync {
            if let old = self.chatHandleBox.ptr {
                barz_mirror_chat_close(old)
                self.chatHandleBox.ptr = nil
            }
            var errBuf = [CChar](repeating: 0, count: 512)
            let opened: OpaquePointer? = dir.withCString { cdir in
                barz_mirror_chat_open(cdir, &errBuf, errBuf.count)
            }
            guard let ch = opened else {
                let msg = String(cString: errBuf)
                return msg.isEmpty ? "Failed to open Gemma 4 E2B weights." : msg
            }
            self.chatHandleBox.ptr = ch
            return nil
        }
    }

    func closeChatModelSync() {
        chatWorker.sync {
            if let ch = self.chatHandleBox.ptr {
                barz_mirror_chat_close(ch)
                self.chatHandleBox.ptr = nil
            }
        }
    }

    func runChatTurnSync(
        snapshot: BarzMirrorChatSnapshot,
        userText: String
    ) -> (code: Int32, result: BarzMirrorChatTurnResult, reply: String, filled: String, error: String) {
        chatWorker.sync {
            guard let ch = self.chatHandleBox.ptr, let cancelPtr = self.chatCancelBox.ptr else {
                return (Int32(BARZ_MIRROR_CHAT_TURN_ERROR), BarzMirrorChatTurnResult(), "", "", "chat handle is not open")
            }
            var snapVar = snapshot
            var res = BarzMirrorChatTurnResult()
            var replyBuf = [CChar](repeating: 0, count: 4096)
            var filledBuf = [CChar](repeating: 0, count: 1024)
            var errBuf = [CChar](repeating: 0, count: 512)
            let code: Int32 = userText.withCString { ctext in
                barz_mirror_chat_run_turn(
                    ch, cancelPtr, &snapVar, ctext, &res,
                    &replyBuf, replyBuf.count, &filledBuf, filledBuf.count, &errBuf, errBuf.count
                )
            }
            return (code, res, String(cString: replyBuf), String(cString: filledBuf), String(cString: errBuf))
        }
    }

    func acceptChatTurnSync(_ requestId: UInt64) -> Bool {
        chatWorker.sync {
            guard let ch = self.chatHandleBox.ptr else { return false }
            return barz_mirror_chat_accept_turn(ch, requestId)
        }
    }

    func discardChatTurnSync(_ requestId: UInt64) {
        chatWorker.sync {
            guard let ch = self.chatHandleBox.ptr else { return }
            barz_mirror_chat_discard_turn(ch, requestId)
        }
    }

    func clearChatHistorySync() {
        chatWorker.sync {
            guard let ch = self.chatHandleBox.ptr else { return }
            barz_mirror_chat_clear_history(ch)
        }
    }

    func chatRetainedTurnsSync() -> UInt32 {
        chatWorker.sync {
            guard let ch = self.chatHandleBox.ptr else { return 0 }
            return barz_mirror_chat_retained_turns(ch)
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

    @discardableResult
    func setParticleDetailPullSyncForSelfTest(_ value: Float, recordUndo: Bool = false) -> MirrorProgramSnapshot? {
        applyProgramPatchSync(recordUndo: recordUndo) {
            $0.has_particle_detail_pull = true
            $0.particle_detail_pull = value
        }.program
    }

    func setReduceMotionForSelfTest(_ enabled: Bool) {
        renderer?.reduceMotion = enabled
        inferenceWorker.sync {
            guard let handle = self.handleBox.ptr else { return }
            barz_mirror_set_reduce_motion(handle, enabled)
            var rawProg = BarzMirrorProgram()
            if barz_mirror_get_program(handle, &rawProg) {
                self.syncDetailActivation(for: MirrorProgramSnapshot(raw: rawProg), reduceMotion: enabled)
            }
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
