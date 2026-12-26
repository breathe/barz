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

/// Validates that a local directory holds the expected model type, stored quantization, and
/// required files for `model` using Rust's `barz_mirror_describe_validate_dir` (zero MLX
/// allocation). Returns `nil` when valid, or a clear user-facing error message otherwise.
func validateDescribeWeightsDir(model: MirrorDescribeModel, path: String) -> String? {
    var errBuf = [CChar](repeating: 0, count: 512)
    let ok: Bool = path.withCString { cpath in
        barz_mirror_describe_validate_dir(model.rawValue, cpath, &errBuf, errBuf.count)
    }
    if ok {
        return nil
    }
    let msg = String(cString: errBuf)
    return msg.isEmpty ? "Selected folder is not valid for \(model.displayName)." : msg
}

func isValidQwen4WeightsDir(_ path: String) -> Bool {
    validateDescribeWeightsDir(model: .qwen4Mlx4Bit, path: path) == nil
}

func isValidGemma412BWeightsDir(_ path: String) -> Bool {
    validateDescribeWeightsDir(model: .gemma412BMlx8Bit, path: path) == nil
}

/// Resolves the local Qwen4 35B-A3B HF weights directory in priority order:
/// 1. `--qwen4-weights <dir>` CLI flag
/// 2. `BARZ_QWEN4_HF` environment variable
/// 3. User-selected path saved in UserDefaults
/// 4. `~/Library/Application Support/BarzMirror/qwen4-35b-a3b`
func resolveQwen4WeightsDir(explicitArg: String?) -> (found: String?, searched: [String]) {
    var candidates: [String] = []
    if let explicit = explicitArg, !explicit.isEmpty {
        candidates.append((explicit as NSString).expandingTildeInPath)
    }
    if let env = ProcessInfo.processInfo.environment["BARZ_QWEN4_HF"], !env.isEmpty {
        candidates.append((env as NSString).expandingTildeInPath)
    }
    if let saved = UserDefaults.standard.string(forKey: "barzMirrorQwen4WeightsDir"), !saved.isEmpty {
        candidates.append((saved as NSString).expandingTildeInPath)
    }
    if let appSupport = FileManager.default.urls(
        for: .applicationSupportDirectory, in: .userDomainMask
    ).first {
        candidates.append(
            appSupport
                .appendingPathComponent("BarzMirror", isDirectory: true)
                .appendingPathComponent("qwen4-35b-a3b", isDirectory: true)
                .path
        )
    }
    for path in candidates {
        if isValidQwen4WeightsDir(path) {
            return (path, candidates)
        }
    }
    return (nil, candidates)
}

/// Resolves the local Gemma 4 12B 8-bit MLX weights directory in priority order:
/// 1. `--gemma4-12b-weights <dir>` CLI flag
/// 2. `BARZ_GEMMA4_12B_MLX_8BIT` environment variable
/// 3. User-selected path saved in UserDefaults
/// 4. `~/Library/Application Support/BarzMirror/gemma-4-12b-it-mlx-8bit`
func resolveGemma412BWeightsDir(explicitArg: String?) -> (found: String?, searched: [String]) {
    var candidates: [String] = []
    if let explicit = explicitArg, !explicit.isEmpty {
        candidates.append((explicit as NSString).expandingTildeInPath)
    }
    if let env = ProcessInfo.processInfo.environment["BARZ_GEMMA4_12B_MLX_8BIT"], !env.isEmpty {
        candidates.append((env as NSString).expandingTildeInPath)
    }
    if let saved = UserDefaults.standard.string(forKey: "barzMirrorGemma412BWeightsDir"), !saved.isEmpty {
        candidates.append((saved as NSString).expandingTildeInPath)
    }
    if let appSupport = FileManager.default.urls(
        for: .applicationSupportDirectory, in: .userDomainMask
    ).first {
        candidates.append(
            appSupport
                .appendingPathComponent("BarzMirror", isDirectory: true)
                .appendingPathComponent("gemma-4-12b-it-mlx-8bit", isDirectory: true)
                .path
        )
    }
    for path in candidates {
        if isValidGemma412BWeightsDir(path) {
            return (path, candidates)
        }
    }
    return (nil, candidates)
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
    @Published var describeModel: MirrorDescribeModel = .off
    @Published var describeModelLoaded: Bool = false
    @Published var describeLoadedModel: MirrorDescribeModel = .off
    @Published var describeClosingOldModel: MirrorDescribeModel? = nil
    @Published var describeActivity: MirrorDescribeActivity = .idle
    @Published var qwen4WeightsPath: String?
    @Published var gemma412BWeightsPath: String?
    @Published var describeError: String?
    var describeWeightsPath: String? {
        describeWeightsPath(for: describeModel)
    }
    @Published private(set) var hasPinnedClickStill: Bool = false
    @Published private(set) var activeClickId: UInt64 = 0

    let displayedFrameSlot = LatestSlot<CapturedFrame>()
    let latestOverlaySlot = LatestSlot<OverlaySnapshot>()
    let latestDetailSlot = LatestSlot<DetailFieldSnapshot>()
    let latestMotionSlot = LatestSlot<MotionCarrySnapshot>()
    let overlayMaskRing = OverlayMaskRing(capacity: 4)
    private let latestOverlayGenLock = NSLock()
    private var _latestEffectGeneration: UInt64 = 0
    let mailbox = FrameMailbox<CapturedFrame>()
    private struct DetailJob {
        let frame: CapturedFrame
        let detailEpoch: UInt64
        let motionEpoch: UInt64
        let wantDetail: Bool
        let wantMotion: Bool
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
    // Separate dedicated OS thread exclusively owning `describeHandle` (Qwen4 4-bit MLX) so
    // click description loads/runs independently of E2B control turns and DINOv3.
    private let describeWorker = DedicatedWorkerThread(name: "org.barz.mirror.describe")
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
    private let describeHandleBox = HandleBox()
    private let describeCancelBox = CancelBox()
    private let describeStateLock = NSLock()
    private var _describeEpoch: UInt64 = 1
    private var lockedDescribeLoadedIdentity: DescribeIdentity? = nil
    private var lockedDescribeInFlightLoadModel: MirrorDescribeModel = .off
    private var lockedDescribeInFlightLoadIdentity: DescribeIdentity? = nil
    private var lockedDescribeInFlightLoadEpoch: UInt64 = 0
    private var workerLoadedIdentity: DescribeIdentity? = nil // describeWorker-only
    private var nextDescribeSeq: UInt64 = 1           // main-thread-only
    private var activeDescribeSeq: UInt64 = 0         // main-thread-only
    private var activeDescribeClickId: UInt64 = 0     // main-thread-only
    private var latestDescribeIntentSeq: UInt64 = 0   // main-thread-only; newer button/Send beats older E2B route
    private let latestClickIdLock = NSLock()
    private var _latestActiveClickId: UInt64 = 0
    private let detailStateLock = NSLock()
    private var _detailActive: Bool = false
    private var _detailWantDetail: Bool = false
    private var _detailWantMotion: Bool = false
    private var _detailEpoch: UInt64 = 1
    private var _motionEpoch: UInt64 = 1
    private var _detailModelPath: String?
    private var _detailModelFailed: Bool = false
    private var _detailOpenAttempts: UInt64 = 0
    private var _detailStepFailures: UInt64 = 0
    private var _detailProcessedCount: UInt64 = 0
    private var _detailDiscardedCount: UInt64 = 0
    private var _detailRevision: UInt64 = 0
    private var _motionRevision: UInt64 = 0
    private var _motionProcessedCount: UInt64 = 0
    private var _motionEmittedCount: UInt64 = 0
    private var _motionDiscardedCount: UInt64 = 0
    private var motionLastCaptureNs: UInt64 = 0 // detailWorker-only
    private var workerLastDetailEpoch: UInt64 = 0 // detailWorker-only
    private var workerLastMotionEpoch: UInt64 = 0 // detailWorker-only
    private let detailShrinker = FrameShrinker()
    let detailModelMsStats = RollingStats(capacity: 2000)
    let detailNetworkMsStats = RollingStats(capacity: 2000)
    let motionCpuMsStats = RollingStats(capacity: 2000)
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
    var describeRunnerOverrideForSelfTest: (
        (UInt64, MirrorDescribeModel, PinnedClickStillSnapshot, String) -> (code: Int32, result: BarzMirrorDescribeResult, answer: String, error: String)
    )?
    var onDescribeLoadForSelfTest: (() -> Void)?
    var onDescribeLoadIdentityForSelfTest: ((MirrorDescribeModel, String) -> Void)?
    var onDescribeCloseIdentityForSelfTest: ((MirrorDescribeModel, String) -> Void)?
    var describeLoadErrorOverrideForSelfTest: ((MirrorDescribeModel, String) -> String?)?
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
    private let explicitQwen4WeightsArg: String?
    private let explicitGemma412BWeightsArg: String?

    init(
        explicitWeightsArg: String?,
        explicitChatWeightsArg: String? = nil,
        explicitLiftFeatArg: String? = nil,
        explicitQwen4WeightsArg: String? = nil,
        explicitGemma412BWeightsArg: String? = nil
    ) {
        self.explicitWeightsArg = explicitWeightsArg
        self.explicitChatWeightsArg = explicitChatWeightsArg
        self.explicitLiftFeatArg = explicitLiftFeatArg
        self.explicitQwen4WeightsArg = explicitQwen4WeightsArg
        self.explicitGemma412BWeightsArg = explicitGemma412BWeightsArg
        let chatResolved = resolveChatWeightsDir(explicitArg: explicitChatWeightsArg)
        self.chatWeightsPath = chatResolved.found
        self.chatWeightsSearched = chatResolved.searched
        let lfResolved = resolveLiftFeatModelPath(explicitArg: explicitLiftFeatArg)
        self.liftfeatModelPath = lfResolved.found
        self._detailModelPath = lfResolved.found
        let qwenResolved = resolveQwen4WeightsDir(explicitArg: explicitQwen4WeightsArg)
        self.qwen4WeightsPath = qwenResolved.found
        let g12bResolved = resolveGemma412BWeightsDir(explicitArg: explicitGemma412BWeightsArg)
        self.gemma412BWeightsPath = g12bResolved.found
        self.renderer = MirrorRenderer(
            displayedFrameSlot: displayedFrameSlot,
            latestOverlaySlot: latestOverlaySlot,
            latestDetailSlot: latestDetailSlot,
            latestMotionSlot: latestMotionSlot
        )
        super.init()
        self.renderer?.setActiveDetailEpoch(1)
        self.renderer?.setActiveMotionEpoch(1)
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
        latestMotionSlot.set(nil)
        overlayMaskRing.clear()
        detailStateLock.lock()
        _detailActive = false
        _detailWantDetail = false
        _detailWantMotion = false
        _detailEpoch &+= 1
        _motionEpoch &+= 1
        detailStateLock.unlock()
        if let u = uiCancelBox.ptr {
            barz_mirror_chat_cancel_up_to(u, UInt64.max)
        }
        if let c = chatCancelBox.ptr {
            barz_mirror_chat_cancel_up_to(c, UInt64.max)
        }
        if let dc = describeCancelBox.ptr {
            barz_mirror_chat_cancel_up_to(dc, UInt64.max)
        }
        describeStateLock.lock()
        _describeEpoch &+= 1
        lockedDescribeLoadedIdentity = nil
        describeStateLock.unlock()
        // Never call `sync` in `deinit`: if the last strong reference drops inside a worker
        // closure, `sync` would queue behind itself and deadlock. Enqueue async closes capturing
        // only the handle/cancel boxes and stop all workers (`stop()` drains queued items before
        // exiting; ARC frees `CancelBox` once all workers have dropped their references).
        let box = handleBox
        let dbox = detailHandleBox
        let cbox = chatHandleBox
        let qbox = describeHandleBox
        let chatCancel = chatCancelBox
        let uiCancel = uiCancelBox
        let descCancel = describeCancelBox
        inferenceWorker.async {
            _ = (chatCancel, uiCancel, descCancel)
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
        describeWorker.async {
            _ = descCancel
            if let qh = qbox.ptr {
                barz_mirror_describe_close(qh)
                qbox.ptr = nil
            }
        }
        describeWorker.stop()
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
        describeStateLock.lock()
        _describeEpoch &+= 1
        lockedDescribeLoadedIdentity = nil
        describeStateLock.unlock()
        latestClickIdLock.lock()
        _latestActiveClickId = 0
        latestClickIdLock.unlock()
        displayedFrameSlot.set(nil)
        let resetUi = {
            self.chatTranscriptEpoch &+= 1
            let seqMark = self.lastAllocatedUiSeq
            let reqMark = self.activeUiChatRequestId
            self.bumpChatCancelWatermarks(uiSeqMark: seqMark, reqIdMark: reqMark)
            self.bumpDescribeCancelWatermark(self.lastAllocatedDescribeSeq)
            self.activeUiChatSeq = 0
            self.activeUiChatRequestId = 0
            self.activeDescribeSeq = 0
            self.activeDescribeClickId = 0
            self.chatActivity = .idle
            self.chatModelLoaded = false
            self.chatError = nil
            self.describeActivity = .idle
            self.describeModelLoaded = false
            self.describeLoadedModel = .off
            self.describeClosingOldModel = nil
            self.describeError = nil
            self.hasPinnedClickStill = false
            self.activeClickId = 0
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
            self?.motionLastCaptureNs = 0
            self?.workerLastDetailEpoch = 0
            self?.workerLastMotionEpoch = 0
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
        let qbox = describeHandleBox
        describeWorker.async { [weak self] in
            if let qh = qbox.ptr {
                barz_mirror_describe_close(qh)
                qbox.ptr = nil
            }
            if let self = self, let prev = self.workerLoadedIdentity {
                self.workerLoadedIdentity = nil
                self.onDescribeCloseIdentityForSelfTest?(prev.model, prev.weightsDir)
            }
            self?.syncDescribeLoadedStateOnMain()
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
        describeStateLock.lock()
        _describeEpoch &+= 1
        lockedDescribeLoadedIdentity = nil
        describeStateLock.unlock()
        latestClickIdLock.lock()
        _latestActiveClickId = 0
        latestClickIdLock.unlock()
        displayedFrameSlot.set(nil)
        let resetUi = {
            self.chatTranscriptEpoch &+= 1
            let seqMark = self.lastAllocatedUiSeq
            let reqMark = self.activeUiChatRequestId
            self.bumpChatCancelWatermarks(uiSeqMark: seqMark, reqIdMark: reqMark)
            self.bumpDescribeCancelWatermark(self.lastAllocatedDescribeSeq)
            self.activeUiChatSeq = 0
            self.activeUiChatRequestId = 0
            self.activeDescribeSeq = 0
            self.activeDescribeClickId = 0
            self.chatActivity = .idle
            self.chatModelLoaded = false
            self.chatError = nil
            self.describeActivity = .idle
            self.describeModelLoaded = false
            self.describeLoadedModel = .off
            self.describeClosingOldModel = nil
            self.describeError = nil
            self.hasPinnedClickStill = false
            self.activeClickId = 0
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
            self?.motionLastCaptureNs = 0
            self?.workerLastDetailEpoch = 0
            self?.workerLastMotionEpoch = 0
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
        let qbox = describeHandleBox
        describeWorker.sync { [weak self] in
            if let qh = qbox.ptr {
                barz_mirror_describe_close(qh)
                qbox.ptr = nil
            }
            if let self = self, let prev = self.workerLoadedIdentity {
                self.workerLoadedIdentity = nil
                self.onDescribeCloseIdentityForSelfTest?(prev.model, prev.weightsDir)
            }
            self?.syncDescribeLoadedStateOnMain()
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

    func motionTelemetry() -> (
        processed: UInt64,
        emitted: UInt64,
        discarded: UInt64,
        wantDetail: Bool,
        wantMotion: Bool,
        detailEpoch: UInt64,
        motionEpoch: UInt64
    ) {
        detailStateLock.lock()
        defer { detailStateLock.unlock() }
        return (
            _motionProcessedCount,
            _motionEmittedCount,
            _motionDiscardedCount,
            _detailWantDetail,
            _detailWantMotion,
            _detailEpoch,
            _motionEpoch
        )
    }

    func resetDetailStatsForSelfTest() {
        detailMailbox.resetCounts()
        detailModelMsStats.reset()
        detailNetworkMsStats.reset()
        motionCpuMsStats.reset()
        detailStateLock.lock()
        _detailProcessedCount = 0
        _detailDiscardedCount = 0
        _detailOpenAttempts = 0
        _detailStepFailures = 0
        _motionProcessedCount = 0
        _motionEmittedCount = 0
        _motionDiscardedCount = 0
        detailStateLock.unlock()
    }

    /// Explicitly retries LiftFeat detail/motion loading/stepping after an open or step failure:
    /// clears the error latch, closes any broken handle on `detailWorker`, and re-evaluates
    /// activation against the applied Rust `VisualProgram`.
    func retryDetailModel() {
        detailStateLock.lock()
        _detailModelFailed = false
        _detailActive = false
        _detailWantDetail = false
        _detailWantMotion = false
        _detailEpoch &+= 1
        _motionEpoch &+= 1
        let newDetailEpoch = _detailEpoch
        let newMotionEpoch = _motionEpoch
        detailStateLock.unlock()
        detailMailbox.clear()
        latestDetailSlot.set(nil)
        latestMotionSlot.set(nil)
        renderer?.setActiveDetailEpoch(newDetailEpoch)
        renderer?.setActiveMotionEpoch(newMotionEpoch)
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
        detailWorker.async { [weak self] in
            self?.motionLastCaptureNs = 0
            self?.workerLastDetailEpoch = 0
            self?.workerLastMotionEpoch = 0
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
        _detailWantDetail = false
        _detailWantMotion = false
        _detailEpoch &+= 1
        _motionEpoch &+= 1
        let newDetailEpoch = _detailEpoch
        let newMotionEpoch = _motionEpoch
        detailStateLock.unlock()
        detailMailbox.clear()
        latestDetailSlot.set(nil)
        latestMotionSlot.set(nil)
        renderer?.setActiveDetailEpoch(newDetailEpoch)
        renderer?.setActiveMotionEpoch(newMotionEpoch)
        detailWorker.sync {
            self.motionLastCaptureNs = 0
            self.workerLastDetailEpoch = 0
            self.workerLastMotionEpoch = 0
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
        // Only dispatch to the LiftFeat worker while particles are truly active (particles on,
        // a target clicked, Detail > 0 or Motion > 0, not Camera mode, Reduce Motion off).
        detailStateLock.lock()
        let runLiftFeat = _detailActive
        let detailEpoch = _detailEpoch
        let motionEpoch = _motionEpoch
        let wantDetail = _detailWantDetail
        let wantMotion = _detailWantMotion
        detailStateLock.unlock()
        if runLiftFeat {
            let job = DetailJob(
                frame: frame,
                detailEpoch: detailEpoch,
                motionEpoch: motionEpoch,
                wantDetail: wantDetail,
                wantMotion: wantMotion
            )
            if !detailMailbox.put(job) {
                detailWorker.async { [weak self] in
                    self?.drainLatestDetailFrame()
                }
            }
        }
    }

    private func deactivateDetailWorker(clearFailureLatch: Bool = false) {
        detailStateLock.lock()
        _detailActive = false
        _detailWantDetail = false
        _detailWantMotion = false
        if clearFailureLatch {
            _detailModelFailed = false
        }
        _detailEpoch &+= 1
        _motionEpoch &+= 1
        let newDetailEpoch = _detailEpoch
        let newMotionEpoch = _motionEpoch
        detailStateLock.unlock()
        detailMailbox.clear()
        latestDetailSlot.set(nil)
        latestMotionSlot.set(nil)
        overlayMaskRing.clear()
        renderer?.setActiveDetailEpoch(newDetailEpoch)
        renderer?.setActiveMotionEpoch(newMotionEpoch)
    }

    /// Halts repeated LiftFeat work after an open or step failure, invalidates any published
    /// detail/motion fields, bumps both epochs so in-flight draws stop using stale data, and
    /// surfaces the error message to the UI (recoverable via `retryDetailModel()` or `stop()`/`start()`).
    /// Ignores failures belonging to older epochs so a job that started before `stop()` or
    /// `retryDetailModel()` cannot re-set the latch or error after they were cleared.
    private func recordDetailFailure(
        _ message: String,
        detailEpoch: UInt64,
        motionEpoch: UInt64,
        wantDetail: Bool,
        wantMotion: Bool,
        isStepFailure: Bool
    ) {
        detailStateLock.lock()
        let detailMatches = wantDetail && detailEpoch == _detailEpoch
        let motionMatches = wantMotion && motionEpoch == _motionEpoch
        guard detailMatches || motionMatches else {
            _detailDiscardedCount &+= 1
            detailStateLock.unlock()
            return
        }
        _detailModelFailed = true
        _detailActive = false
        _detailWantDetail = false
        _detailWantMotion = false
        if isStepFailure {
            _detailStepFailures &+= 1
        }
        _detailEpoch &+= 1
        _motionEpoch &+= 1
        let newDetailEpoch = _detailEpoch
        let newMotionEpoch = _motionEpoch
        detailStateLock.unlock()
        detailMailbox.clear()
        latestDetailSlot.set(nil)
        latestMotionSlot.set(nil)
        renderer?.setActiveDetailEpoch(newDetailEpoch)
        renderer?.setActiveMotionEpoch(newMotionEpoch)
        DispatchQueue.main.async { [weak self] in
            guard let self = self else { return }
            self.detailStateLock.lock()
            let stillCurrent = (
                self._detailEpoch == newDetailEpoch
                    && self._motionEpoch == newMotionEpoch
                    && self._detailModelFailed
            )
            self.detailStateLock.unlock()
            if stillCurrent {
                self.detailError = message
                if !isStepFailure {
                    self.detailModelLoaded = false
                }
            }
        }
    }

    /// Synchronizes LiftFeat worker activation strictly with the applied Rust program and Reduce
    /// Motion state. Detail and Motion track independent epochs so toggling Motion `0 -> on`
    /// while Detail keeps the worker alive resets Motion cleanly without disrupting Detail.
    private func syncDetailActivation(for snap: MirrorProgramSnapshot, reduceMotion rm: Bool) {
        detailStateLock.lock()
        let baseActive = snap.particlesEnabled
            && snap.targetKind != .none
            && snap.viewMode != .camera
            && !rm
            && _detailModelPath != nil
            && !_detailModelFailed
        let wantDetail = baseActive && snap.particleDetailPull > 0.001
        let wantMotion = baseActive && snap.particleMotionCarry > 0.001
        let shouldRun = wantDetail || wantMotion
        var newDetailEpoch: UInt64? = nil
        var newMotionEpoch: UInt64? = nil
        if wantDetail != _detailWantDetail {
            _detailWantDetail = wantDetail
            _detailEpoch &+= 1
            newDetailEpoch = _detailEpoch
        }
        if wantMotion != _detailWantMotion {
            _detailWantMotion = wantMotion
            _motionEpoch &+= 1
            newMotionEpoch = _motionEpoch
        }
        _detailActive = shouldRun
        detailStateLock.unlock()

        if !shouldRun {
            detailMailbox.clear()
        }
        if let de = newDetailEpoch {
            latestDetailSlot.set(nil)
            renderer?.setActiveDetailEpoch(de)
        }
        if let me = newMotionEpoch {
            latestMotionSlot.set(nil)
            renderer?.setActiveMotionEpoch(me)
        }
    }

    private func withOptionalSimMask<R>(
        _ entry: OverlayMaskEntry?,
        _ body: (UnsafePointer<BarzMirrorSimMask>?) -> R
    ) -> R {
        guard let e = entry else { return body(nil) }
        return e.similarity.withUnsafeBufferPointer { buf in
            var raw = BarzMirrorSimMask(
                width_patches: e.widthPatches,
                height_patches: e.heightPatches,
                capture_ns: e.captureNs,
                effect_generation: e.effectGeneration,
                similarity: buf.baseAddress,
                similarity_len: buf.count
            )
            return withUnsafePointer(to: &raw) { body($0) }
        }
    }

    /// Runs on `detailWorker` only. Lazily opens LiftFeat on first active frame, shrinks the
    /// latest `CVPixelBuffer` to 640×480 (or 480×640 for portrait) and releases it before running
    /// LiteRT Metal GPU ONCE per frame:
    /// 1. When Detail is active, publishes `DetailFieldSnapshot` immediately BEFORE running
    ///    Motion matching so Motion never adds latency to Detail.
    /// 2. When Motion is active, looks up timestamp-matched previous/current DINOv3 masks from
    ///    `overlayMaskRing`, computes robust in-region translation from the same LiftFeat pass,
    ///    and publishes composable cumulative `MotionCarrySnapshot`.
    private func drainLatestDetailFrame() {
        let taken: (
            fid: UInt64,
            captureNs: UInt64,
            srcW: Int,
            srcH: Int,
            tw: Int,
            th: Int,
            detailEpoch: UInt64,
            motionEpoch: UInt64,
            runDetail: Bool,
            runMotion: Bool,
            rgb: [UInt8]
        )? = {
            guard let job = detailMailbox.take() else { return nil }
            detailStateLock.lock()
            let activeBefore = _detailActive
            let alreadyFailed = _detailModelFailed
            let runDetail = job.wantDetail && _detailWantDetail && job.detailEpoch == _detailEpoch
            let runMotion = job.wantMotion && _detailWantMotion && job.motionEpoch == _motionEpoch
            if !activeBefore || alreadyFailed || (!runDetail && !runMotion) {
                if job.wantDetail { _detailDiscardedCount &+= 1 }
                if job.wantMotion { _motionDiscardedCount &+= 1 }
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
            return (
                job.frame.frameId,
                job.frame.captureNs,
                srcW,
                srcH,
                tw,
                th,
                job.detailEpoch,
                job.motionEpoch,
                runDetail,
                runMotion,
                rgb
            )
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
                    detailEpoch: item.detailEpoch,
                    motionEpoch: item.motionEpoch,
                    wantDetail: item.runDetail,
                    wantMotion: item.runMotion,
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

        // Reset Detail / Motion state directly on `detailWorker` whenever the taken job's epoch
        // differs from the last epoch this worker ran, strictly BEFORE stepping. This guarantees
        // an already-queued drain that consumes a replacement frame of a new epoch never runs on
        // stale tracker state or lets a separately queued reset rewind `motion_seq` afterwards.
        if item.runDetail && workerLastDetailEpoch != item.detailEpoch {
            barz_mirror_detail_reset_detail(handle)
            workerLastDetailEpoch = item.detailEpoch
        }
        if item.runMotion && workerLastMotionEpoch != item.motionEpoch {
            barz_mirror_detail_reset_motion(handle)
            motionLastCaptureNs = 0
            workerLastMotionEpoch = item.motionEpoch
        }

        if failNextDetailStepForSelfTest {
            failNextDetailStepForSelfTest = false
            recordDetailFailure(
                "injected LiftFeat detail step failure",
                detailEpoch: item.detailEpoch,
                motionEpoch: item.motionEpoch,
                wantDetail: item.runDetail,
                wantMotion: item.runMotion,
                isStepFailure: true
            )
            return
        }

        // 1. Run LiftFeat GPU ONCE per frame.
        var rawDetail = BarzMirrorDetailField()
        var hasDetail = false
        var networkMs: Double = 0
        var errBuf = [CChar](repeating: 0, count: 256)
        let ok: Bool = item.rgb.withUnsafeBufferPointer { ptr in
            guard let base = ptr.baseAddress else { return false }
            return barz_mirror_detail_step_frame(
                handle,
                item.fid,
                item.captureNs,
                base,
                item.tw,
                item.th,
                item.srcW,
                item.srcH,
                item.runDetail,
                item.runMotion,
                &rawDetail,
                &hasDetail,
                &networkMs,
                &errBuf,
                errBuf.count
            )
        }
        guard ok else {
            let msg = String(cString: errBuf)
            recordDetailFailure(
                msg.isEmpty ? "LiftFeat step failed." : msg,
                detailEpoch: item.detailEpoch,
                motionEpoch: item.motionEpoch,
                wantDetail: item.runDetail,
                wantMotion: item.runMotion,
                isStepFailure: true
            )
            return
        }
        detailNetworkMsStats.add(networkMs)

        // 2. Publish Detail IMMEDIATELY before Motion matching runs (zero added Detail lag).
        if item.runDetail {
            guard hasDetail,
                  let gradPtr = rawDetail.grad_xy,
                  rawDetail.grad_xy_len == rawDetail.field_w * rawDetail.field_h * 2
            else {
                recordDetailFailure(
                    "LiftFeat detail field missing after step.",
                    detailEpoch: item.detailEpoch,
                    motionEpoch: item.motionEpoch,
                    wantDetail: item.runDetail,
                    wantMotion: item.runMotion,
                    isStepFailure: true
                )
                return
            }
            detailStateLock.lock()
            let detailStillValid = _detailWantDetail && item.detailEpoch == _detailEpoch
            if detailStillValid {
                _detailRevision &+= 1
                let rev = _detailRevision
                _detailProcessedCount &+= 1
                detailStateLock.unlock()

                let gradXY = Array(UnsafeBufferPointer(start: gradPtr, count: rawDetail.grad_xy_len))
                detailModelMsStats.add(rawDetail.model_ms)
                let snap = DetailFieldSnapshot(
                    revision: rev,
                    epoch: item.detailEpoch,
                    frameId: rawDetail.frame_id,
                    captureNs: rawDetail.capture_ns,
                    srcWidth: rawDetail.src_width,
                    srcHeight: rawDetail.src_height,
                    fieldW: rawDetail.field_w,
                    fieldH: rawDetail.field_h,
                    modelMs: rawDetail.model_ms,
                    gradXY: gradXY
                )
                latestDetailSlot.set(snap)
            } else {
                _detailDiscardedCount &+= 1
                detailStateLock.unlock()
            }
        }

        // 3. Run in-region Motion matching from the SAME LiftFeat pass, pairing each endpoint
        //    with its timestamp-matched DINOv3 similarity mask.
        if item.runMotion {
            detailStateLock.lock()
            let motionStillValidBefore = _detailWantMotion && item.motionEpoch == _motionEpoch
            if !motionStillValidBefore {
                _motionDiscardedCount &+= 1
                detailStateLock.unlock()
                return
            }
            detailStateLock.unlock()

            latestOverlayGenLock.lock()
            let curEffectGen = _latestEffectGeneration
            latestOverlayGenLock.unlock()
            guard curEffectGen != 0 else { return }

            let maxSkewNs: UInt64 = 250_000_000
            let prevMaskEntry = overlayMaskRing.closest(
                to: motionLastCaptureNs,
                effectGeneration: curEffectGen,
                maxSkewNs: maxSkewNs
            )
            let curMaskEntry = overlayMaskRing.closest(
                to: item.captureNs,
                effectGeneration: curEffectGen,
                maxSkewNs: maxSkewNs
            )

            var rawMotion = BarzMirrorMotionStep()
            var motionErrBuf = [CChar](repeating: 0, count: 256)
            let mOk: Bool = withOptionalSimMask(prevMaskEntry) { prevPtr in
                withOptionalSimMask(curMaskEntry) { curPtr in
                    barz_mirror_detail_compute_motion(
                        handle,
                        curEffectGen,
                        prevPtr,
                        curPtr,
                        &rawMotion,
                        &motionErrBuf,
                        motionErrBuf.count
                    )
                }
            }
            guard mOk else {
                let msg = String(cString: motionErrBuf)
                recordDetailFailure(
                    msg.isEmpty ? "LiftFeat motion step failed." : msg,
                    detailEpoch: item.detailEpoch,
                    motionEpoch: item.motionEpoch,
                    wantDetail: item.runDetail,
                    wantMotion: item.runMotion,
                    isStepFailure: true
                )
                return
            }
            motionLastCaptureNs = item.captureNs
            motionCpuMsStats.add(rawMotion.motion_ms)

            detailStateLock.lock()
            let motionStillValidAfter = _detailWantMotion && item.motionEpoch == _motionEpoch
            if !motionStillValidAfter {
                _motionDiscardedCount &+= 1
                detailStateLock.unlock()
                return
            }
            _motionProcessedCount &+= 1
            if rawMotion.emitted {
                _motionRevision &+= 1
                let mrev = _motionRevision
                _motionEmittedCount &+= 1
                detailStateLock.unlock()

                let mSnap = MotionCarrySnapshot(
                    revision: mrev,
                    motionEpoch: item.motionEpoch,
                    effectGeneration: rawMotion.effect_generation,
                    trackId: rawMotion.track_id,
                    frameId: rawMotion.frame_id,
                    prevCaptureNs: rawMotion.prev_capture_ns,
                    captureNs: rawMotion.capture_ns,
                    motionSeq: rawMotion.motion_seq,
                    stepDu: rawMotion.step_du,
                    stepDv: rawMotion.step_dv,
                    cumDu: rawMotion.cum_du,
                    cumDv: rawMotion.cum_dv,
                    inliers: rawMotion.inliers,
                    regionMatches: rawMotion.region_matches,
                    emitted: rawMotion.emitted,
                    motionMs: rawMotion.motion_ms
                )
                latestMotionSlot.set(mSnap)
            } else {
                detailStateLock.unlock()
            }
        }
    }

    /// Publishes an immutable `OverlaySnapshot` to the Metal renderer and updates the bounded
    /// timestamped DINOv3 mask ring used by LiftFeat Motion.
    private func publishOverlaySnapshot(_ snapshot: OverlaySnapshot) {
        latestOverlayGenLock.lock()
        let prevGen = _latestEffectGeneration
        _latestEffectGeneration = snapshot.effectGeneration
        latestOverlayGenLock.unlock()
        if !snapshot.hasQuery {
            overlayMaskRing.clear()
            latestMotionSlot.set(nil)
        } else {
            if prevGen != 0 && prevGen != snapshot.effectGeneration {
                latestMotionSlot.set(nil)
            }
            overlayMaskRing.push(snapshot)
        }
        latestOverlaySlot.set(snapshot)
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
        publishOverlaySnapshot(snapshot)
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
        syncPinnedClickStateFromWorker(handle)
        var rawProg = BarzMirrorProgram()
        if barz_mirror_get_program(handle, &rawProg) {
            return publishAppliedProgram(rawProg, forceReplace: forceReplace)
        }
        return .defaults
    }

    /// Reads the active pinned still state on `inferenceWorker`, cancels any in-flight describe
    /// request if the active click changed or was cleared (leaving loaded weights intact!), and
    /// publishes `hasPinnedClickStill` + `activeClickId` to the UI.
    private func syncPinnedClickStateFromWorker(_ handle: OpaquePointer) {
        var rawStill = BarzMirrorPinnedStill()
        let hasStill = barz_mirror_get_pinned_still(handle, &rawStill)
        let newClickId: UInt64 = hasStill ? rawStill.click_id : 0
        latestClickIdLock.lock()
        let prevClickId = _latestActiveClickId
        _latestActiveClickId = newClickId
        latestClickIdLock.unlock()

        let clickChanged = (newClickId != prevClickId)
        DispatchQueue.main.async { [weak self] in
            guard let self = self else { return }
            self.hasPinnedClickStill = hasStill
            self.activeClickId = newClickId
            if clickChanged && self.describeActivity.isBusy && self.activeDescribeClickId != newClickId {
                self.stopActiveDescribeOnMain(
                    reason: newClickId == 0 ? "Stopped: click cleared" : "Stopped: click changed"
                )
            }
        }
    }

    private func readDescribeEpoch() -> UInt64 {
        describeStateLock.lock()
        defer { describeStateLock.unlock() }
        return _describeEpoch
    }

    /// Stops any active describe request immediately on the main thread, posting an explicit
    /// status line so the user's question is never left unanswered silently, while keeping
    /// loaded describer weights resident.
    private func stopActiveDescribeOnMain(reason: String) {
        bumpDescribeCancelWatermark(lastAllocatedDescribeSeq)
        if describeActivity.isBusy {
            activeDescribeSeq = 0
            activeDescribeClickId = 0
            describeActivity = .idle
            chatMessages.append(MirrorChatEntry(role: .status, text: reason))
        }
    }

    private func readLatestActiveClickId() -> UInt64 {
        latestClickIdLock.lock()
        defer { latestClickIdLock.unlock() }
        return _latestActiveClickId
    }

    private var lastAllocatedDescribeSeq: UInt64 {
        nextDescribeSeq > 1 ? nextDescribeSeq - 1 : 0
    }

    private func bumpDescribeCancelWatermark(_ seq: UInt64) {
        if seq > 0, let dc = describeCancelBox.ptr {
            barz_mirror_chat_cancel_up_to(dc, seq)
        }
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
                self.publishOverlaySnapshot(snap)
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
                self.publishOverlaySnapshot(copyOverlay(raw, revision: self.overlayRevision))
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
                self.syncPinnedClickStateFromWorker(handle)
                let snap = self.publishAppliedProgram(rawProg)
                if hasOv {
                    self.overlayRevision &+= 1
                    let ovSnap = copyOverlay(rawOv, revision: self.overlayRevision)
                    if !ovSnap.hasQuery {
                        self.renderer?.clearClick()
                    }
                    self.publishOverlaySnapshot(ovSnap)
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
                self.syncPinnedClickStateFromWorker(handle)
                let snap = self.publishAppliedProgram(rawProg)
                if hasOv {
                    self.overlayRevision &+= 1
                    let ovSnap = copyOverlay(rawOv, revision: self.overlayRevision)
                    if !ovSnap.hasQuery {
                        self.renderer?.clearClick()
                    }
                    self.publishOverlaySnapshot(ovSnap)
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
                self.syncPinnedClickStateFromWorker(handle)
                let snap = self.publishAppliedProgram(rawProg)
                if hasOv {
                    self.overlayRevision &+= 1
                    let ovSnap = copyOverlay(rawOv, revision: self.overlayRevision)
                    self.renderer?.clearClick()
                    self.publishOverlaySnapshot(ovSnap)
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

    func setParticleMotionCarry(_ value: Float) {
        applyProgramPatch(recordUndo: true) {
            $0.has_particle_motion_carry = true
            $0.particle_motion_carry = value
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
        let sendDescribeEpoch = readDescribeEpoch()
        latestDescribeIntentSeq &+= 1
        let sendDescribeIntentSeq = latestDescribeIntentSeq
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
                        self.syncPinnedClickStateFromWorker(mirrorHandle)
                        let appliedSnap = self.publishAppliedProgram(rawProg)
                        if hasOv {
                            self.overlayRevision &+= 1
                            let ovSnap = copyOverlay(rawOv, revision: self.overlayRevision)
                            if !ovSnap.hasQuery {
                                self.renderer?.clearClick()
                            }
                            self.publishOverlaySnapshot(ovSnap)
                        }
                        self.chatWorker.async { [weak self] in
                            guard let self = self else { return }
                            self.chatAcceptCountForSelfTest += 1
                            if let ch = self.chatHandleBox.ptr {
                                _ = barz_mirror_chat_accept_turn(ch, snap.request_id)
                            }
                        }
                        if actionCopy.kind == UInt32(BARZ_MIRROR_CHAT_ACTION_DESCRIBE_CLICK) {
                            // Hand off verbatim user question directly to the describer worker
                            // bound to `snap.active_click_id`, checking the Send-time describe
                            // epoch (so Unload/Off during E2B routing never silently reloads
                            // ~22 GB) and intent order (so a newer direct button press wins).
                            DispatchQueue.main.async {
                                guard epoch == self.chatTranscriptEpoch else { return }
                                if self.activeUiChatSeq == uiSeq {
                                    self.chatActivity = .idle
                                }
                                guard self.readDescribeEpoch() == sendDescribeEpoch else {
                                    self.chatMessages.append(
                                        MirrorChatEntry(
                                            role: .status,
                                            text: "Stopped: describer was unloaded or changed while routing."
                                        )
                                    )
                                    return
                                }
                                guard self.latestDescribeIntentSeq == sendDescribeIntentSeq else {
                                    // A newer direct "What's this?" button press or Send superseded
                                    // this older routed question.
                                    self.chatMessages.append(
                                        MirrorChatEntry(
                                            role: .status,
                                            text: "Stopped: replaced by newer question"
                                        )
                                    )
                                    return
                                }
                                self.describeCurrentClick(
                                    question: text,
                                    expectedClickId: snap.active_click_id,
                                    requiredDescribeEpoch: sendDescribeEpoch,
                                    appendUserBubble: false
                                )
                            }
                            return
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
    /// invalidates every older UI callback via `chatTranscriptEpoch`, cancels any in-flight
    /// describe request (while keeping loaded describer weights resident), clears the transcript,
    /// and clears E2B's retained conversation history ("New Chat").
    func newChat() {
        chatTranscriptEpoch &+= 1
        bumpChatCancelWatermarks(uiSeqMark: lastAllocatedUiSeq, reqIdMark: activeUiChatRequestId)
        bumpDescribeCancelWatermark(lastAllocatedDescribeSeq)
        activeUiChatSeq = 0
        activeUiChatRequestId = 0
        activeDescribeSeq = 0
        activeDescribeClickId = 0
        chatActivity = .idle
        describeActivity = .idle
        chatMessages.removeAll()
        chatError = nil
        describeError = nil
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

    // MARK: - Click-Grounded Describer ("What's this?" on separate `describeWorker`)

    func describeWeightsPath(for model: MirrorDescribeModel) -> String? {
        switch model {
        case .off: return nil
        case .qwen4Mlx4Bit: return qwen4WeightsPath
        case .gemma412BMlx8Bit: return gemma412BWeightsPath
        }
    }

    /// Reconciles published describer loaded/closing state on the main thread directly from
    /// the authoritative locked identity (`lockedDescribeLoadedIdentity` and
    /// `lockedDescribeInFlightLoadModel`), so epoch bumps across rapid switches (such as warm
    /// `A → B → A`) or failed opens after closing an old handle can never leave stale state.
    private func syncDescribeLoadedStateOnMain() {
        DispatchQueue.main.async { [weak self] in
            guard let self = self else { return }
            self.describeStateLock.lock()
            let ident = self.lockedDescribeLoadedIdentity
            let inFlight = self.lockedDescribeInFlightLoadModel
            self.describeStateLock.unlock()
            if let ident = ident {
                self.describeModelLoaded = true
                self.describeLoadedModel = ident.model
            } else {
                self.describeModelLoaded = false
                self.describeLoadedModel = .off
            }
            if inFlight == .off {
                self.describeClosingOldModel = nil
            }
        }
    }

    func refreshDescribeWeightsPath(for model: MirrorDescribeModel? = nil) {
        let target = model ?? describeModel
        switch target {
        case .off:
            break
        case .qwen4Mlx4Bit:
            let found = resolveQwen4WeightsDir(explicitArg: explicitQwen4WeightsArg).found
            setDescribeWeightsPath(found, for: .qwen4Mlx4Bit)
        case .gemma412BMlx8Bit:
            let found = resolveGemma412BWeightsDir(explicitArg: explicitGemma412BWeightsArg).found
            setDescribeWeightsPath(found, for: .gemma412BMlx8Bit)
        }
    }

    /// Updates the weights directory for `model` (used by folder picker, `refreshDescribeWeightsPath`,
    /// and self-tests). Because loaded identity is `(model, weightsDir)`, changing the folder of a
    /// loaded or currently-loading model immediately cancels and unloads it, and changing the active
    /// model's folder while idle still bumps `_describeEpoch` so any pending E2B `describe_click`
    /// handoff is invalidated.
    func setDescribeWeightsPath(_ path: String?, for model: MirrorDescribeModel) {
        let oldPath = describeWeightsPath(for: model)
        switch model {
        case .off:
            return
        case .qwen4Mlx4Bit:
            qwen4WeightsPath = path
        case .gemma412BMlx8Bit:
            gemma412BWeightsPath = path
        }
        guard oldPath != path else { return }
        describeStateLock.lock()
        let loadedMatchesModel = (lockedDescribeLoadedIdentity?.model == model)
        let loadingMatchesModel = (lockedDescribeInFlightLoadModel == model)
        describeStateLock.unlock()
        if loadedMatchesModel || loadingMatchesModel || (describeModel == model && describeActivity.isBusy) {
            unloadDescribeModel(reason: "Stopped: \(model.displayName) folder changed")
        } else if describeModel == model {
            describeStateLock.lock()
            _describeEpoch &+= 1
            describeStateLock.unlock()
        }
    }

    func chooseDescribeWeightsFolder() {
        let target = describeModel
        guard target != .off else { return }
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.allowsMultipleSelection = false
        switch target {
        case .off:
            return
        case .qwen4Mlx4Bit:
            panel.prompt = "Use Qwen4 Folder"
            panel.message = "Select the local Qwen4 35B-A3B Hugging Face folder (config.json with model_type \"qwen4_moe\", model.safetensors.index.json, and tokenizer.json)."
        case .gemma412BMlx8Bit:
            panel.prompt = "Use Gemma 4 12B Folder"
            panel.message = "Select the local Gemma 4 12B 8-bit MLX folder (config.json with model_type \"gemma4_unified\" and 8-bit quantization, model.safetensors, tokenizer.json, and chat_template.jinja)."
        }
        if panel.runModal() == .OK, let url = panel.url {
            let path = url.path
            if let err = validateDescribeWeightsDir(model: target, path: path) {
                describeError = err
                chatMessages.append(MirrorChatEntry(role: .status, text: "Invalid folder: \(err)"))
            } else {
                let defaultsKey = target == .qwen4Mlx4Bit
                    ? "barzMirrorQwen4WeightsDir"
                    : "barzMirrorGemma412BWeightsDir"
                UserDefaults.standard.set(path, forKey: defaultsKey)
                describeError = nil
                setDescribeWeightsPath(path, for: target)
            }
        }
    }

    /// Switches the concrete click-describer model (`Off`, `Qwen4 (~22 GB)`, or `Gemma 4 12B (~13 GB)`).
    /// Unloads any currently loaded or currently-loading model before switching and never
    /// auto-loads on selection; loading happens lazily only on the first "What's this?" request.
    func setDescribeModel(_ next: MirrorDescribeModel) {
        guard next != describeModel else { return }
        describeModel = next
        describeError = nil
        describeStateLock.lock()
        let hasLoadedOther = (lockedDescribeLoadedIdentity != nil && lockedDescribeLoadedIdentity?.model != next)
        let inFlightLoad = lockedDescribeInFlightLoadModel
        describeStateLock.unlock()
        if next == .off {
            unloadDescribeModel(reason: "Stopped: What's this? turned Off")
        } else if hasLoadedOther || (inFlightLoad != .off && inFlightLoad != next) {
            unloadDescribeModel(reason: "Stopped: switched describer model")
        } else {
            describeStateLock.lock()
            _describeEpoch &+= 1
            describeStateLock.unlock()
            if describeActivity.isBusy {
                stopActiveDescribeOnMain(reason: "Stopped: describer model changed")
            }
        }
    }

    /// Cancels only the active click-description request. Keeps any loaded describer weights
    /// warm for the next click (even if cancelled while loading!).
    func cancelDescribeRequest(postStatus: Bool = true) {
        let activeSeq = activeDescribeSeq
        let seqMark = lastAllocatedDescribeSeq
        bumpDescribeCancelWatermark(seqMark)
        if activeSeq > 0 && describeActivity.isBusy {
            if postStatus {
                switch describeActivity {
                case .waitingToClose(let id, let model, _),
                     .loadingModel(let id, let model),
                     .describing(let id, let model),
                     .cancelling(let id, let model):
                    describeActivity = .cancelling(requestId: id, model: model)
                case .idle:
                    break
                }
            } else {
                activeDescribeSeq = 0
                activeDescribeClickId = 0
                describeActivity = .idle
            }
        }
    }

    /// Explicitly drops the loaded describer weights and clears MLX's buffer cache on
    /// `describeWorker`, bumping `_describeEpoch` so any late load, routed handoff, or failure
    /// is discarded without reopening weights. If a load is currently running on `describeWorker`,
    /// publishes `describeClosingOldModel` so the UI honestly tells the user it is waiting for
    /// the old model to finish and close.
    func unloadDescribeModel(reason: String = "Stopped: describer unloaded") {
        describeStateLock.lock()
        _describeEpoch &+= 1
        let inFlightLoad = lockedDescribeInFlightLoadModel
        lockedDescribeLoadedIdentity = nil
        describeStateLock.unlock()
        bumpDescribeCancelWatermark(lastAllocatedDescribeSeq)
        let wasBusy = describeActivity.isBusy
        activeDescribeSeq = 0
        activeDescribeClickId = 0
        describeActivity = .idle
        describeError = nil
        // Clear published loaded state synchronously at invalidation so rapid switches (e.g.
        // warm A -> B -> A while describeWorker is held) never leave a stale "loaded" label.
        describeModelLoaded = false
        describeLoadedModel = .off
        if inFlightLoad != .off {
            describeClosingOldModel = inFlightLoad
        }
        if wasBusy {
            chatMessages.append(MirrorChatEntry(role: .status, text: reason))
        }
        let qbox = describeHandleBox
        describeWorker.async { [weak self] in
            if let qh = qbox.ptr {
                barz_mirror_describe_close(qh)
                qbox.ptr = nil
            }
            if let self = self, let prev = self.workerLoadedIdentity {
                self.workerLoadedIdentity = nil
                self.onDescribeCloseIdentityForSelfTest?(prev.model, prev.weightsDir)
            }
            self?.syncDescribeLoadedStateOnMain()
        }
    }

    private enum DescribeFinishOutcome {
        case answer(text: String, detail: String, modelBadge: String)
        case cancelled
        case error(String)
        case status(String)
    }

    /// Single shared main-thread completion handler for every describe request (success, error,
    /// or cancellation), cleanly distinguishing three cases:
    /// 1. Superseded (`transcriptEpoch` or `activeDescribeSeq` moved on) -> do nothing.
    /// 2. Still current (`activeDescribeSeq == seq`) but cancelled, epoch-invalidated, or click
    ///    changed (checking both main-thread `activeClickId` and locked `_latestActiveClickId`)
    ///    -> ALWAYS restore `.idle` and post a cancellation/stop line so Cancel can never stick.
    /// 3. Current and valid -> restore `.idle` and publish the answer, error, or status.
    private func finishDescribeOnMain(
        seq: UInt64,
        transcriptEpoch: UInt64,
        loadEpoch: UInt64,
        pinnedClickId: UInt64,
        outcome: DescribeFinishOutcome
    ) {
        DispatchQueue.main.async { [weak self] in
            guard let self = self else { return }
            // Case 1: Superseded by a newer describe request, New Chat, Unload, or stop().
            guard transcriptEpoch == self.chatTranscriptEpoch && self.activeDescribeSeq == seq else {
                return
            }
            let cancelledNow: Bool = {
                if let ptr = self.describeCancelBox.ptr, barz_mirror_chat_cancel_is_cancelled(ptr, seq) {
                    return true
                }
                return false
            }()
            let epochMoved = (self.readDescribeEpoch() != loadEpoch)
            let clickChanged = pinnedClickId != 0
                && (self.activeClickId != pinnedClickId || self.readLatestActiveClickId() != pinnedClickId)

            // Always restore idle for the current request before returning.
            self.describeActivity = .idle
            self.activeDescribeSeq = 0
            self.activeDescribeClickId = 0

            // Case 2: Still current, but cancelled / epoch-invalidated / click changed before
            // this main-thread callback ran.
            if cancelledNow || epochMoved || clickChanged {
                let note: String
                if epochMoved {
                    note = "Stopped: describer unloaded"
                } else if clickChanged {
                    note = self.readLatestActiveClickId() == 0
                        ? "Stopped: click cleared"
                        : "Stopped: click changed"
                } else {
                    note = "Description cancelled"
                }
                self.chatMessages.append(MirrorChatEntry(role: .status, text: note))
                return
            }

            // Case 3: Current and valid.
            switch outcome {
            case .answer(let text, let detail, let badge):
                self.chatMessages.append(
                    MirrorChatEntry(role: .assistant, text: text, detail: detail, modelBadge: badge)
                )
            case .cancelled:
                self.chatMessages.append(MirrorChatEntry(role: .status, text: "Description cancelled"))
            case .error(let errText):
                self.describeError = errText
                self.chatMessages.append(MirrorChatEntry(role: .status, text: "Error: \(errText)"))
            case .status(let msg):
                self.chatMessages.append(MirrorChatEntry(role: .status, text: msg))
            }
        }
    }

    /// Describes the active click using the pinned unmirrored RGB still captured on
    /// `expected_frame_id` when the click was accepted.
    ///
    /// Never auto-loads when `describeModel == .off`; forwards `question` verbatim (or the
    /// default "What's this?" prompt when nil/empty); captures concrete `boundClickId` when
    /// pressed and always validates against it; replaces any prior in-flight describe with an
    /// explicit status line without discarding loaded weights; prints the model's verbatim
    /// answer labelled with the model name (`Qwen4 4-bit`).
    func describeCurrentClick(
        question: String? = nil,
        expectedClickId: UInt64? = nil,
        requiredDescribeEpoch: UInt64? = nil,
        appendUserBubble: Bool = true
    ) {
        let selectedModel = describeModel
        let useOverride = (describeRunnerOverrideForSelfTest != nil)
        let trimmedQ = (question ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        let displayQ = trimmedQ.isEmpty ? "What's this?" : trimmedQ

        // Direct UI button press bumps `latestDescribeIntentSeq` so it beats any older E2B
        // turn still routing in the background.
        if appendUserBubble {
            latestDescribeIntentSeq &+= 1
        }

        if let reqEpoch = requiredDescribeEpoch, readDescribeEpoch() != reqEpoch {
            chatMessages.append(
                MirrorChatEntry(role: .status, text: "Stopped: describer was unloaded or changed while routing.")
            )
            return
        }

        guard selectedModel != .off else {
            chatMessages.append(
                MirrorChatEntry(
                    role: .status,
                    text: "What's this? is Off — choose Gemma 4 12B (~13 GB) or Qwen4 (~22 GB) in the panel to describe clicked objects."
                )
            )
            return
        }
        if !useOverride {
            let currentPath = describeWeightsPath(for: selectedModel)
            if currentPath == nil || validateDescribeWeightsDir(model: selectedModel, path: currentPath!) != nil {
                refreshDescribeWeightsPath(for: selectedModel)
            }
        }
        let weightsDir = describeWeightsPath(for: selectedModel) ?? ""
        if !useOverride && weightsDir.isEmpty {
            let msg = "Choose a local \(selectedModel.displayName) folder first (~\(selectedModel.estimatedMemoryGB) GB)."
            describeError = msg
            chatMessages.append(MirrorChatEntry(role: .status, text: msg))
            return
        }
        if !useOverride, let err = validateDescribeWeightsDir(model: selectedModel, path: weightsDir) {
            describeError = err
            chatMessages.append(MirrorChatEntry(role: .status, text: "Invalid folder: \(err)"))
            return
        }

        // Capture a concrete click ID right when invoked (never skip click validation).
        let boundClickId = expectedClickId ?? activeClickId
        guard boundClickId != 0 else {
            chatMessages.append(
                MirrorChatEntry(
                    role: .status,
                    text: "No pinned frame for this click — click the object again to describe it."
                )
            )
            return
        }

        // Cancel any earlier in-flight describe request with an explicit status line while
        // keeping loaded weights warm.
        if describeActivity.isBusy {
            stopActiveDescribeOnMain(reason: "Stopped: replaced by newer question")
        } else if activeDescribeSeq > 0 {
            bumpDescribeCancelWatermark(lastAllocatedDescribeSeq)
        }

        let seq = nextDescribeSeq
        nextDescribeSeq &+= 1
        let transcriptEpoch = chatTranscriptEpoch
        let targetIdentity = DescribeIdentity(model: selectedModel, weightsDir: weightsDir)
        describeStateLock.lock()
        let loadEpoch = _describeEpoch
        let alreadyLoaded = (lockedDescribeLoadedIdentity == targetIdentity)
        let inFlightOther = lockedDescribeInFlightLoadModel
        let waitingForOldClose = (inFlightOther != .off)
            && (lockedDescribeInFlightLoadEpoch != loadEpoch
                || lockedDescribeInFlightLoadIdentity != targetIdentity)
        describeStateLock.unlock()

        describeError = nil
        activeDescribeSeq = seq
        activeDescribeClickId = boundClickId
        if alreadyLoaded {
            describeActivity = .describing(requestId: seq, model: selectedModel)
        } else if waitingForOldClose {
            describeActivity = .waitingToClose(requestId: seq, model: selectedModel, previousModel: inFlightOther)
        } else {
            describeActivity = .loadingModel(requestId: seq, model: selectedModel)
        }
        if appendUserBubble {
            chatMessages.append(MirrorChatEntry(role: .user, text: displayQ))
        }

        // Step 1: Copy the exact pinned still on `inferenceWorker`, strictly validating `boundClickId`.
        inferenceWorker.async { [weak self] in
            guard let self = self,
                  let descCancelPtr = self.describeCancelBox.ptr
            else { return }
            if barz_mirror_chat_cancel_is_cancelled(descCancelPtr, seq) {
                self.finishDescribeOnMain(
                    seq: seq, transcriptEpoch: transcriptEpoch, loadEpoch: loadEpoch,
                    pinnedClickId: boundClickId, outcome: .cancelled
                )
                return
            }
            guard let mirrorHandle = self.handleBox.ptr else {
                self.finishDescribeOnMain(
                    seq: seq, transcriptEpoch: transcriptEpoch, loadEpoch: loadEpoch,
                    pinnedClickId: boundClickId, outcome: .error("Mirror engine is not open.")
                )
                return
            }
            var rawStill = BarzMirrorPinnedStill()
            guard barz_mirror_get_pinned_still(mirrorHandle, &rawStill),
                  let rgbPtr = rawStill.rgb,
                  rawStill.rgb_len == rawStill.width * rawStill.height * 3
            else {
                self.finishDescribeOnMain(
                    seq: seq, transcriptEpoch: transcriptEpoch, loadEpoch: loadEpoch,
                    pinnedClickId: 0,
                    outcome: .status("No pinned frame for this click — click the object again to describe it.")
                )
                return
            }
            guard rawStill.click_id == boundClickId else {
                self.finishDescribeOnMain(
                    seq: seq, transcriptEpoch: transcriptEpoch, loadEpoch: loadEpoch,
                    pinnedClickId: 0,
                    outcome: .status("Stopped: click changed before description started.")
                )
                return
            }
            let pinned = PinnedClickStillSnapshot(
                clickId: rawStill.click_id,
                frameId: rawStill.frame_id,
                u: rawStill.u,
                v: rawStill.v,
                width: rawStill.width,
                height: rawStill.height,
                rgb: Array(UnsafeBufferPointer(start: rgbPtr, count: rawStill.rgb_len))
            )

            // Step 2: Run lazy load + stateless description on `describeWorker`.
            self.describeWorker.async { [weak self] in
                guard let self = self,
                      let descCancelPtr = self.describeCancelBox.ptr
                else { return }
                let isEpochCurrent: () -> Bool = {
                    self.readDescribeEpoch() == loadEpoch
                }
                let isCancelled: () -> Bool = {
                    barz_mirror_chat_cancel_is_cancelled(descCancelPtr, seq)
                        || self.readLatestActiveClickId() != pinned.clickId
                        || !isEpochCurrent()
                }
                let markLoadingOnMain: () -> Void = {
                    DispatchQueue.main.async {
                        if self.readDescribeEpoch() == loadEpoch {
                            self.describeClosingOldModel = nil
                        }
                        if transcriptEpoch == self.chatTranscriptEpoch && self.activeDescribeSeq == seq {
                            if case .waitingToClose = self.describeActivity {
                                self.describeActivity = .loadingModel(requestId: seq, model: selectedModel)
                            }
                        }
                    }
                }
                let markDescribingOnMain: () -> Void = {
                    DispatchQueue.main.async {
                        if self.readDescribeEpoch() == loadEpoch {
                            self.describeClosingOldModel = nil
                        }
                        if transcriptEpoch == self.chatTranscriptEpoch && self.activeDescribeSeq == seq {
                            switch self.describeActivity {
                            case .waitingToClose, .loadingModel:
                                self.describeActivity = .describing(requestId: seq, model: selectedModel)
                            default:
                                break
                            }
                        }
                    }
                }
                if !isEpochCurrent() {
                    self.finishDescribeOnMain(
                        seq: seq, transcriptEpoch: transcriptEpoch, loadEpoch: loadEpoch,
                        pinnedClickId: pinned.clickId, outcome: .cancelled
                    )
                    return
                }

                let code: Int32
                let res: BarzMirrorDescribeResult
                let answerStr: String
                let errStr: String

                if let runner = self.describeRunnerOverrideForSelfTest {
                    // Close any previously loaded mock identity before loading a different
                    // `(model, weightsDir)` identity so two identities never coexist.
                    if let prev = self.workerLoadedIdentity, prev != targetIdentity {
                        self.workerLoadedIdentity = nil
                        self.onDescribeCloseIdentityForSelfTest?(prev.model, prev.weightsDir)
                        self.describeStateLock.lock()
                        if self._describeEpoch == loadEpoch {
                            self.lockedDescribeLoadedIdentity = nil
                        }
                        self.describeStateLock.unlock()
                        self.syncDescribeLoadedStateOnMain()
                    }
                    if self.workerLoadedIdentity != targetIdentity {
                        if isCancelled() {
                            self.finishDescribeOnMain(
                                seq: seq, transcriptEpoch: transcriptEpoch, loadEpoch: loadEpoch,
                                pinnedClickId: pinned.clickId, outcome: .cancelled
                            )
                            return
                        }
                        markLoadingOnMain()
                        self.describeStateLock.lock()
                        self.lockedDescribeInFlightLoadModel = selectedModel
                        self.lockedDescribeInFlightLoadIdentity = targetIdentity
                        self.lockedDescribeInFlightLoadEpoch = loadEpoch
                        self.describeStateLock.unlock()
                        self.onDescribeLoadForSelfTest?()
                        if let mockErr = self.describeLoadErrorOverrideForSelfTest?(selectedModel, weightsDir) {
                            self.describeStateLock.lock()
                            self.lockedDescribeInFlightLoadModel = .off
                            self.lockedDescribeInFlightLoadIdentity = nil
                            self.lockedDescribeInFlightLoadEpoch = 0
                            if self._describeEpoch == loadEpoch {
                                self.lockedDescribeLoadedIdentity = nil
                            }
                            self.describeStateLock.unlock()
                            self.syncDescribeLoadedStateOnMain()
                            self.finishDescribeOnMain(
                                seq: seq, transcriptEpoch: transcriptEpoch, loadEpoch: loadEpoch,
                                pinnedClickId: pinned.clickId, outcome: .error(mockErr)
                            )
                            return
                        }
                        self.onDescribeLoadIdentityForSelfTest?(selectedModel, weightsDir)
                        self.describeStateLock.lock()
                        self.lockedDescribeInFlightLoadModel = .off
                        self.lockedDescribeInFlightLoadIdentity = nil
                        self.lockedDescribeInFlightLoadEpoch = 0
                        let stillSameEpoch = (self._describeEpoch == loadEpoch)
                        if stillSameEpoch {
                            self.lockedDescribeLoadedIdentity = targetIdentity
                        }
                        self.describeStateLock.unlock()
                        guard stillSameEpoch else {
                            self.onDescribeCloseIdentityForSelfTest?(selectedModel, weightsDir)
                            self.syncDescribeLoadedStateOnMain()
                            self.finishDescribeOnMain(
                                seq: seq, transcriptEpoch: transcriptEpoch, loadEpoch: loadEpoch,
                                pinnedClickId: pinned.clickId, outcome: .cancelled
                            )
                            return
                        }
                        self.workerLoadedIdentity = targetIdentity
                        self.syncDescribeLoadedStateOnMain()
                    }
                    if isCancelled() {
                        self.finishDescribeOnMain(
                            seq: seq, transcriptEpoch: transcriptEpoch, loadEpoch: loadEpoch,
                            pinnedClickId: pinned.clickId, outcome: .cancelled
                        )
                        return
                    }
                    markDescribingOnMain()
                    let out = runner(seq, selectedModel, pinned, trimmedQ)
                    code = out.code
                    res = out.result
                    answerStr = out.answer.trimmingCharacters(in: .whitespacesAndNewlines)
                    errStr = out.error
                } else {
                    // If a different `(model, weightsDir)` handle is still live on this worker,
                    // ALWAYS drop it, clear locked/published loaded state, and clear MLX cache
                    // BEFORE opening the new model.
                    if let oldHandle = self.describeHandleBox.ptr, self.workerLoadedIdentity != targetIdentity {
                        barz_mirror_describe_close(oldHandle)
                        self.describeHandleBox.ptr = nil
                        if let prev = self.workerLoadedIdentity {
                            self.workerLoadedIdentity = nil
                            self.onDescribeCloseIdentityForSelfTest?(prev.model, prev.weightsDir)
                        }
                        self.describeStateLock.lock()
                        if self._describeEpoch == loadEpoch {
                            self.lockedDescribeLoadedIdentity = nil
                        }
                        self.describeStateLock.unlock()
                        self.syncDescribeLoadedStateOnMain()
                    }
                    // Lazy-load model if not loaded yet for `targetIdentity`.
                    if self.describeHandleBox.ptr == nil {
                        if isCancelled() {
                            self.finishDescribeOnMain(
                                seq: seq, transcriptEpoch: transcriptEpoch, loadEpoch: loadEpoch,
                                pinnedClickId: pinned.clickId, outcome: .cancelled
                            )
                            return
                        }
                        markLoadingOnMain()
                        self.describeStateLock.lock()
                        self.lockedDescribeInFlightLoadModel = selectedModel
                        self.lockedDescribeInFlightLoadIdentity = targetIdentity
                        self.lockedDescribeInFlightLoadEpoch = loadEpoch
                        self.describeStateLock.unlock()
                        var openErr = [CChar](repeating: 0, count: 512)
                        let opened: OpaquePointer? = weightsDir.withCString { cdir in
                            barz_mirror_describe_open(selectedModel.rawValue, cdir, &openErr, openErr.count)
                        }
                        self.describeStateLock.lock()
                        self.lockedDescribeInFlightLoadModel = .off
                        self.lockedDescribeInFlightLoadIdentity = nil
                        self.lockedDescribeInFlightLoadEpoch = 0
                        let stillSameEpochAfterOpen = (self._describeEpoch == loadEpoch)
                        if opened != nil && stillSameEpochAfterOpen {
                            self.lockedDescribeLoadedIdentity = targetIdentity
                        } else if stillSameEpochAfterOpen {
                            self.lockedDescribeLoadedIdentity = nil
                        }
                        self.describeStateLock.unlock()
                        guard let qh = opened else {
                            self.syncDescribeLoadedStateOnMain()
                            let msg = String(cString: openErr)
                            let errText = msg.isEmpty ? "Failed to open \(selectedModel.displayName) weights." : msg
                            self.finishDescribeOnMain(
                                seq: seq, transcriptEpoch: transcriptEpoch, loadEpoch: loadEpoch,
                                pinnedClickId: pinned.clickId, outcome: .error(errText)
                            )
                            return
                        }
                        // If Unload / Off / model switch / folder change / stop happened during
                        // load, drop the weights immediately BEFORE returning so two models are
                        // never resident together, and do NOT publish loaded = true.
                        if !stillSameEpochAfterOpen {
                            barz_mirror_describe_close(qh)
                            self.syncDescribeLoadedStateOnMain()
                            self.finishDescribeOnMain(
                                seq: seq, transcriptEpoch: transcriptEpoch, loadEpoch: loadEpoch,
                                pinnedClickId: pinned.clickId, outcome: .cancelled
                            )
                            return
                        }
                        self.describeHandleBox.ptr = qh
                        self.workerLoadedIdentity = targetIdentity
                        self.syncDescribeLoadedStateOnMain()
                    }
                    // If ONLY the request was cancelled while the first load finished, keep
                    // the loaded weights warm for the next request and discard only this one.
                    if isCancelled() {
                        self.finishDescribeOnMain(
                            seq: seq, transcriptEpoch: transcriptEpoch, loadEpoch: loadEpoch,
                            pinnedClickId: pinned.clickId, outcome: .cancelled
                        )
                        return
                    }
                    // Always move `.loadingModel` -> `.describing` when work actually starts
                    // on `describeWorker` (fixes queued B staying stuck on "Loading…").
                    markDescribingOnMain()

                    guard let qh = self.describeHandleBox.ptr else { return }
                    var rawRes = BarzMirrorDescribeResult()
                    var ansBuf = [CChar](repeating: 0, count: 4096)
                    var errBuf = [CChar](repeating: 0, count: 512)
                    code = pinned.rgb.withUnsafeBufferPointer { rgbPtr in
                        guard let base = rgbPtr.baseAddress else {
                            return Int32(BARZ_MIRROR_DESCRIBE_ERROR)
                        }
                        return trimmedQ.withCString { cq in
                            barz_mirror_describe_click(
                                qh,
                                descCancelPtr,
                                seq,
                                base,
                                pinned.width,
                                pinned.height,
                                pinned.u,
                                pinned.v,
                                trimmedQ.isEmpty ? nil : cq,
                                0,
                                &rawRes,
                                &ansBuf,
                                ansBuf.count,
                                &errBuf,
                                errBuf.count
                            )
                        }
                    }
                    res = rawRes
                    answerStr = String(cString: ansBuf).trimmingCharacters(in: .whitespacesAndNewlines)
                    errStr = String(cString: errBuf)
                }

                if !isEpochCurrent() || code == BARZ_MIRROR_DESCRIBE_CANCELLED || isCancelled() {
                    self.finishDescribeOnMain(
                        seq: seq, transcriptEpoch: transcriptEpoch, loadEpoch: loadEpoch,
                        pinnedClickId: pinned.clickId, outcome: .cancelled
                    )
                    return
                }
                if code != BARZ_MIRROR_DESCRIBE_OK {
                    let errText = errStr.isEmpty ? "\(selectedModel.displayName) failed." : errStr
                    self.finishDescribeOnMain(
                        seq: seq, transcriptEpoch: transcriptEpoch, loadEpoch: loadEpoch,
                        pinnedClickId: pinned.clickId, outcome: .error(errText)
                    )
                    return
                }

                let finalText: String
                if answerStr.isEmpty {
                    finalText = "(no description returned)"
                } else if res.truncated {
                    finalText = "\(answerStr) (answer truncated)"
                } else {
                    finalText = answerStr
                }
                let detailText = String(
                    format: "%@  ·  %.0f ms (vis %.0f + pre %.0f + dec %.0f)",
                    selectedModel.displayName,
                    res.total_ms,
                    res.vision_ms,
                    res.prefill_ms,
                    res.decode_ms
                )
                self.finishDescribeOnMain(
                    seq: seq,
                    transcriptEpoch: transcriptEpoch,
                    loadEpoch: loadEpoch,
                    pinnedClickId: pinned.clickId,
                    outcome: .answer(text: finalText, detail: detailText, modelBadge: selectedModel.displayName)
                )
            }
        }
    }

    // MARK: - Synchronous Describer Self-Test Helpers

    func flushDescribeWorkerSync() {
        describeWorker.flushSync()
    }

    func enqueueDescribeWorkerTask(_ block: @escaping () -> Void) {
        describeWorker.async(block)
    }

    func getPinnedStillSync() -> PinnedClickStillSnapshot? {
        inferenceWorker.sync {
            guard let h = self.handleBox.ptr else { return nil }
            var raw = BarzMirrorPinnedStill()
            guard barz_mirror_get_pinned_still(h, &raw),
                  let ptr = raw.rgb,
                  raw.rgb_len == raw.width * raw.height * 3
            else { return nil }
            return PinnedClickStillSnapshot(
                clickId: raw.click_id,
                frameId: raw.frame_id,
                u: raw.u,
                v: raw.v,
                width: raw.width,
                height: raw.height,
                rgb: Array(UnsafeBufferPointer(start: ptr, count: raw.rgb_len))
            )
        }
    }

    func openDescribeModelSync(model: MirrorDescribeModel, dir: String) -> String? {
        describeWorker.sync {
            if let old = self.describeHandleBox.ptr {
                barz_mirror_describe_close(old)
                self.describeHandleBox.ptr = nil
                self.workerLoadedIdentity = nil
            }
            var errBuf = [CChar](repeating: 0, count: 512)
            let opened: OpaquePointer? = dir.withCString { cdir in
                barz_mirror_describe_open(model.rawValue, cdir, &errBuf, errBuf.count)
            }
            guard let qh = opened else {
                let msg = String(cString: errBuf)
                return msg.isEmpty ? "Failed to open \(model.displayName)." : msg
            }
            let ident = DescribeIdentity(model: model, weightsDir: dir)
            self.describeHandleBox.ptr = qh
            self.workerLoadedIdentity = ident
            self.describeStateLock.lock()
            self.lockedDescribeLoadedIdentity = ident
            self.describeStateLock.unlock()
            return nil
        }
    }

    func closeDescribeModelSync() {
        describeWorker.sync {
            if let qh = self.describeHandleBox.ptr {
                barz_mirror_describe_close(qh)
                self.describeHandleBox.ptr = nil
            }
            self.workerLoadedIdentity = nil
            self.describeStateLock.lock()
            self.lockedDescribeLoadedIdentity = nil
            self.describeStateLock.unlock()
        }
    }

    func isDescribeHandleLoadedSync() -> Bool {
        describeWorker.sync { self.describeHandleBox.ptr != nil }
    }

    func setDescribePrefillChunkSync(_ chunkTokens: Int) {
        describeWorker.sync {
            if let qh = self.describeHandleBox.ptr {
                barz_mirror_describe_set_prefill_chunk(qh, chunkTokens)
            }
        }
    }

    func describePinnedStillSync(
        still: PinnedClickStillSnapshot,
        question: String = "",
        useSystemPrompt: Bool = true,
        maxAnswerTokens: UInt32 = 64
    ) -> (code: Int32, result: BarzMirrorDescribeResult, answer: String, error: String) {
        let reqId = nextDescribeSeq
        nextDescribeSeq &+= 1
        return describeWorker.sync {
            guard let qh = self.describeHandleBox.ptr, let cancelPtr = self.describeCancelBox.ptr else {
                return (Int32(BARZ_MIRROR_DESCRIBE_ERROR), BarzMirrorDescribeResult(), "", "describer not loaded")
            }
            var res = BarzMirrorDescribeResult()
            var ansBuf = [CChar](repeating: 0, count: 4096)
            var errBuf = [CChar](repeating: 0, count: 512)
            let code: Int32 = still.rgb.withUnsafeBufferPointer { rgbPtr in
                guard let base = rgbPtr.baseAddress else {
                    return Int32(BARZ_MIRROR_DESCRIBE_ERROR)
                }
                return question.withCString { cq in
                    if useSystemPrompt {
                        return barz_mirror_describe_click(
                            qh, cancelPtr, reqId, base, still.width, still.height, still.u, still.v,
                            question.isEmpty ? nil : cq, maxAnswerTokens,
                            &res, &ansBuf, ansBuf.count, &errBuf, errBuf.count
                        )
                    } else {
                        return barz_mirror_describe_click_eval(
                            qh, cancelPtr, reqId, base, still.width, still.height, still.u, still.v,
                            question.isEmpty ? nil : cq, false, maxAnswerTokens,
                            &res, &ansBuf, ansBuf.count, &errBuf, errBuf.count
                        )
                    }
                }
            }
            return (code, res, String(cString: ansBuf), String(cString: errBuf))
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
                self.publishOverlaySnapshot(copied)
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
            self.syncPinnedClickStateFromWorker(handle)
            let snap = self.publishAppliedProgram(rawProg)
            var ovSnap: OverlaySnapshot? = nil
            if hasOv {
                self.overlayRevision &+= 1
                let copied = copyOverlay(rawOv, revision: self.overlayRevision)
                if !copied.hasQuery {
                    self.renderer?.clearClick()
                }
                self.publishOverlaySnapshot(copied)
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
            self.syncPinnedClickStateFromWorker(handle)
            let snap = self.publishAppliedProgram(rawProg)
            var ovSnap: OverlaySnapshot? = nil
            if hasOv {
                self.overlayRevision &+= 1
                let copied = copyOverlay(rawOv, revision: self.overlayRevision)
                if !copied.hasQuery {
                    self.renderer?.clearClick()
                }
                self.publishOverlaySnapshot(copied)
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
            self.syncPinnedClickStateFromWorker(handle)
            let snap = self.publishAppliedProgram(rawProg)
            var ovSnap: OverlaySnapshot? = nil
            if hasOv {
                self.overlayRevision &+= 1
                let copied = copyOverlay(rawOv, revision: self.overlayRevision)
                self.renderer?.clearClick()
                self.publishOverlaySnapshot(copied)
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

    @discardableResult
    func setParticleMotionCarrySyncForSelfTest(_ value: Float, recordUndo: Bool = false) -> MirrorProgramSnapshot? {
        applyProgramPatchSync(recordUndo: recordUndo) {
            $0.has_particle_motion_carry = true
            $0.particle_motion_carry = value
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
