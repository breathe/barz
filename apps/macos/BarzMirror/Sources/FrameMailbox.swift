import CoreVideo
import Dispatch
import Foundation

@inline(__always)
func monotonicNowNs() -> UInt64 {
    DispatchTime.now().uptimeNanoseconds
}

/// One captured camera (or self-test) frame carrying its monotonic ID and capture timestamp.
struct CapturedFrame {
    let frameId: UInt64
    let captureNs: UInt64
    let pixelBuffer: CVPixelBuffer
    let srcWidth: Int
    let srcHeight: Int
    let mirrored: Bool
}

/// Immutable overlay snapshot published from the serial inference worker to the Metal renderer.
struct OverlaySnapshot {
    let revision: UInt64
    let frameId: UInt64
    let captureNs: UInt64
    let effectGeneration: UInt64
    let srcWidth: Int
    let srcHeight: Int
    let heightPatches: Int
    let widthPatches: Int
    let mirrored: Bool
    let basisReady: Bool
    let hasQuery: Bool
    let hasFeatureChange: Bool
    let selectedPy: Int
    let selectedPx: Int
    let selectedU: Float
    let selectedV: Float
    let peakPy: Int
    let peakPx: Int
    let peakSim: Float
    let modelMs: Double
    let rgb: [UInt8]
    let similarity: [UInt8]
    let featureChange: [UInt8]
}

/// Immutable LiftFeat detail-gradient snapshot published from the dedicated detail worker to
/// the Metal renderer, carrying the activation epoch and capture timestamp for stale checks.
struct DetailFieldSnapshot {
    let revision: UInt64
    let epoch: UInt64
    let frameId: UInt64
    let captureNs: UInt64
    let srcWidth: Int
    let srcHeight: Int
    let fieldW: Int
    let fieldH: Int
    let modelMs: Double
    /// Interleaved `(du, dv)` UV pull vectors (`fieldW * fieldH * 2` floats).
    let gradXY: [Float]
}

enum MirrorTargetKind: UInt32, Equatable {
    case none = 0
    case currentClick = 1
    case detected = 2
}

enum MirrorTintKind: UInt32, CaseIterable, Identifiable, Equatable {
    case semantic = 0
    case gold = 1
    case cyan = 2
    case magenta = 3
    case white = 4

    var id: UInt32 { rawValue }

    var label: String {
        switch self {
        case .semantic: return "Semantic"
        case .gold: return "Gold"
        case .cyan: return "Cyan"
        case .magenta: return "Magenta"
        case .white: return "White"
        }
    }

    /// Reads the authoritative RGB palette from Rust (`barz_mirror_tint_rgb`), encoding `.w = 1`
    /// when a named tint overrides semantic colour and `.w = 0` for `.semantic`.
    func shaderVec4() -> SIMD4<Float> {
        var r: Float = 0
        var g: Float = 0
        var b: Float = 0
        if barz_mirror_tint_rgb(rawValue, &r, &g, &b) {
            return SIMD4<Float>(r, g, b, 1.0)
        }
        return SIMD4<Float>(0, 0, 0, 0)
    }
}

/// Immutable snapshot of Rust's `VisualProgram` (the single source of truth for all mirror
/// settings), carrying the applied `controlRevision` and undo availability.
struct MirrorProgramSnapshot: Equatable {
    var controlRevision: UInt64 = 1
    var viewMode: MirrorViewMode = .overlay
    var blend: Float = 0.55
    var smoothing: Bool = false
    var targetKind: MirrorTargetKind = .none
    var dimBackground: Float = 0.70
    var trailsEnabled: Bool = false
    var trailsHalfLifeS: Float = 0.35
    var trailsIntensity: Float = 0.88
    var trailsTint: MirrorTintKind = .semantic
    var particlesEnabled: Bool = false
    var particlesTint: MirrorTintKind = .semantic
    var particleDetailPull: Float = 0.0
    var canUndo: Bool = false
    var undoDepth: UInt32 = 0

    static let defaults = MirrorProgramSnapshot()

    init() {}

    init(raw: BarzMirrorProgram) {
        self.controlRevision = raw.control_revision
        self.viewMode = MirrorViewMode(rawValue: raw.view_mode) ?? .overlay
        self.blend = raw.blend
        self.smoothing = raw.smoothing
        self.targetKind = MirrorTargetKind(rawValue: raw.target_kind) ?? .none
        self.dimBackground = raw.dim_background
        self.trailsEnabled = raw.trails_enabled
        self.trailsHalfLifeS = raw.trails_half_life_s
        self.trailsIntensity = raw.trails_intensity
        self.trailsTint = MirrorTintKind(rawValue: raw.trails_tint) ?? .semantic
        self.particlesEnabled = raw.particles_enabled
        self.particlesTint = MirrorTintKind(rawValue: raw.particles_tint) ?? .semantic
        self.particleDetailPull = raw.particle_detail_pull
        self.canUndo = raw.can_undo
        self.undoDepth = raw.undo_depth
    }

    /// Honest status summary built strictly from applied Rust program state, system Reduce Motion,
    /// and live LiftFeat detail availability/error state.
    func statusSummary(
        reduceMotion: Bool,
        detailAvailable: Bool = true,
        detailError: String? = nil
    ) -> String {
        var parts: [String] = []
        switch viewMode {
        case .overlay:
            parts.append("Overlay \(Int((blend * 100.0).rounded()))%")
        case .semantic:
            parts.append("Semantic")
        case .camera:
            parts.append("Camera")
        }
        if targetKind == .currentClick {
            parts.append("Click active")
        } else if targetKind == .detected {
            parts.append("Region active")
        }
        if viewMode == .camera && (trailsEnabled || particlesEnabled) {
            parts.append("Effects hidden (Camera)")
        } else if reduceMotion && (trailsEnabled || particlesEnabled) {
            if trailsEnabled && particlesEnabled {
                parts.append("Trails & Particles paused (Reduce Motion)")
            } else if trailsEnabled {
                parts.append("Trails paused (Reduce Motion)")
            } else {
                parts.append("Particles paused (Reduce Motion)")
            }
        } else {
            if trailsEnabled {
                parts.append(String(format: "Trails (%@, %.2fs)", trailsTint.label.lowercased(), trailsHalfLifeS))
            }
            if particlesEnabled {
                let detailSuffix: String
                if particleDetailPull > 0.005 {
                    if detailError != nil {
                        detailSuffix = ", detail failed"
                    } else if !detailAvailable {
                        detailSuffix = ", detail unavailable"
                    } else {
                        detailSuffix = ", detail \(Int((particleDetailPull * 100.0).rounded()))%"
                    }
                } else {
                    detailSuffix = ""
                }
                if targetKind == .none {
                    parts.append("Particles (\(particlesTint.label.lowercased())\(detailSuffix), click to activate)")
                } else {
                    parts.append("Particles (\(particlesTint.label.lowercased())\(detailSuffix))")
                }
            }
        }
        if smoothing {
            parts.append("Smooth")
        }
        return parts.joined(separator: "  ·  ")
    }
}

/// Immutable unmirrored RGB8 source still pinned at the exact clicked frame (`expected_frame_id`).
struct PinnedClickStillSnapshot {
    let clickId: UInt64
    let frameId: UInt64
    let u: Float
    let v: Float
    let width: Int
    let height: Int
    let rgb: [UInt8]
}

/// Concrete click-describer model choice (no general backend layer; Commit D adds Gemma 4 12B).
enum MirrorDescribeModel: UInt32, CaseIterable, Identifiable, Equatable {
    case off = 0
    case qwen4Mlx4Bit = 1

    var id: UInt32 { rawValue }

    var pickerLabel: String {
        switch self {
        case .off: return "Off"
        case .qwen4Mlx4Bit: return "Qwen4 (~22 GB)"
        }
    }

    var displayName: String {
        switch self {
        case .off: return "Off"
        case .qwen4Mlx4Bit: return "Qwen4 4-bit"
        }
    }

    var estimatedMemoryGB: Int {
        switch self {
        case .off: return 0
        case .qwen4Mlx4Bit: return 22
        }
    }
}

/// Honest live status of the single active click-description request (independent of E2B chat).
enum MirrorDescribeActivity: Equatable {
    case idle
    case loadingModel(requestId: UInt64, model: MirrorDescribeModel)
    case describing(requestId: UInt64, model: MirrorDescribeModel)
    case cancelling(requestId: UInt64, model: MirrorDescribeModel)

    var isBusy: Bool {
        self != .idle
    }

    var isCancelling: Bool {
        if case .cancelling = self { return true }
        return false
    }

    var label: String {
        switch self {
        case .idle:
            return ""
        case .loadingModel(_, let model):
            return "Loading \(model.displayName) (~\(model.estimatedMemoryGB) GB)…"
        case .describing(_, let model):
            return "Describing with \(model.displayName)…"
        case .cancelling:
            return "Cancelling… (discarding result)"
        }
    }
}

/// One entry in the mirror's collapsible chat transcript (UI only; model history lives in Rust).
struct MirrorChatEntry: Identifiable, Equatable {
    enum Role: Equatable {
        case user
        case assistant
        case status
    }

    let id = UUID()
    let role: Role
    let text: String
    let detail: String?
    let modelBadge: String?
    let appliedRevision: UInt64?

    init(
        role: Role,
        text: String,
        detail: String? = nil,
        modelBadge: String? = nil,
        appliedRevision: UInt64? = nil
    ) {
        self.role = role
        self.text = text
        self.detail = detail
        self.modelBadge = modelBadge
        self.appliedRevision = appliedRevision
    }
}

/// Honest live status of the single active chat request.
enum MirrorChatActivity: Equatable {
    case idle
    case loadingModel(requestId: UInt64)
    case thinking(requestId: UInt64)
    case cancelling(requestId: UInt64)

    var isBusy: Bool {
        self != .idle
    }

    var isCancelling: Bool {
        if case .cancelling = self { return true }
        return false
    }

    var activeRequestId: UInt64? {
        switch self {
        case .idle: return nil
        case .loadingModel(let id), .thinking(let id), .cancelling(let id): return id
        }
    }

    var label: String {
        switch self {
        case .idle: return ""
        case .loadingModel: return "Loading Gemma 4 E2B (~3.1 GB)…"
        case .thinking: return "Thinking…"
        case .cancelling: return "Cancelling… (discarding result)"
        }
    }
}

/// Bounded capacity-1 latest-frame mailbox.
///
/// Overwrites any unconsumed waiting frame immediately so the inference worker always runs on
/// the freshest frame and `AVCaptureSession` never backs up or stalls on retained buffers.
final class FrameMailbox<Item> {
    private let lock = NSLock()
    private var pending: Item?
    private var dropped: UInt64 = 0
    private var pushed: UInt64 = 0

    /// Stores `item` as the single pending frame, dropping any previously unconsumed frame.
    /// Returns true if an older waiting frame was replaced and dropped.
    @discardableResult
    func put(_ item: Item) -> Bool {
        lock.lock()
        let didDrop = pending != nil
        if didDrop {
            dropped &+= 1
        }
        pending = item
        pushed &+= 1
        lock.unlock()
        return didDrop
    }

    /// Takes and clears the pending frame, if any.
    func take() -> Item? {
        lock.lock()
        let item = pending
        pending = nil
        lock.unlock()
        return item
    }

    /// Clears any waiting frame (e.g. on session stop).
    func clear() {
        lock.lock()
        pending = nil
        lock.unlock()
    }

    var hasPending: Bool {
        lock.lock()
        defer { lock.unlock() }
        return pending != nil
    }

    var droppedCount: UInt64 {
        lock.lock()
        defer { lock.unlock() }
        return dropped
    }

    var pushedCount: UInt64 {
        lock.lock()
        defer { lock.unlock() }
        return pushed
    }

    func resetCounts() {
        lock.lock()
        dropped = 0
        pushed = 0
        lock.unlock()
    }
}

/// Bounded 1-slot holder for the most recent value (used for the displayed camera buffer and
/// the latest published overlay snapshot so at most 3 camera buffers are ever live at once:
/// displayed, pending in mailbox, and currently converting on the worker).
final class LatestSlot<Item> {
    private let lock = NSLock()
    private var value: Item?

    func set(_ item: Item?) {
        lock.lock()
        value = item
        lock.unlock()
    }

    func get() -> Item? {
        lock.lock()
        defer { lock.unlock() }
        return value
    }
}

/// Fixed-window rolling percentile tracker for HUD & self-test telemetry.
final class RollingStats {
    private let lock = NSLock()
    private let capacity: Int
    private var samples: [Double] = []
    private var nextIndex: Int = 0

    init(capacity: Int = 120) {
        self.capacity = max(1, capacity)
        self.samples.reserveCapacity(self.capacity)
    }

    func add(_ value: Double) {
        guard value.isFinite else { return }
        lock.lock()
        if samples.count < capacity {
            samples.append(value)
        } else {
            samples[nextIndex] = value
            nextIndex = (nextIndex + 1) % capacity
        }
        lock.unlock()
    }

    func reset() {
        lock.lock()
        samples.removeAll(keepingCapacity: true)
        nextIndex = 0
        lock.unlock()
    }

    func percentiles() -> (median: Double, p95: Double, count: Int) {
        lock.lock()
        let copy = samples
        lock.unlock()
        guard !copy.isEmpty else { return (0, 0, 0) }
        let sorted = copy.sorted()
        let med = sorted[sorted.count / 2]
        let p95Idx = min(sorted.count - 1, max(0, Int(ceil(Double(sorted.count) * 0.95)) - 1))
        return (med, sorted[p95Idx], sorted.count)
    }
}

/// Dedicated single OS thread (fixed pthread) with a FIFO work queue.
///
/// MLX binds its GPU stream per OS thread (`Stream(gpu, 0)`), whereas a GCD `DispatchQueue`
/// may hop across pool pthreads between tasks. Running `barz_mirror_open`, every call, and
/// `barz_mirror_close` on one `DedicatedWorkerThread` guarantees a single persistent pthread.
final class DedicatedWorkerThread: @unchecked Sendable {
    private let cond = NSCondition()
    private var queue: [() -> Void] = []
    private var stopped = false
    private var thread: Thread?

    init(name: String, qualityOfService: QualityOfService = .userInitiated) {
        let t = Thread { [weak self] in
            self?.runLoop()
        }
        t.name = name
        t.qualityOfService = qualityOfService
        self.thread = t
        t.start()
    }

    func async(_ work: @escaping () -> Void) {
        cond.lock()
        if !stopped {
            queue.append(work)
            cond.signal()
        }
        cond.unlock()
    }

    func sync<T>(_ work: @escaping () -> T) -> T {
        let sem = DispatchSemaphore(value: 0)
        var result: T!
        async {
            result = work()
            sem.signal()
        }
        sem.wait()
        return result
    }

    var pendingTaskCount: Int {
        cond.lock()
        defer { cond.unlock() }
        return queue.count
    }

    func flushSync() {
        sync {}
    }

    func stop() {
        cond.lock()
        stopped = true
        cond.signal()
        cond.unlock()
    }

    private func runLoop() {
        while true {
            var next: (() -> Void)?
            cond.lock()
            while queue.isEmpty && !stopped {
                cond.wait()
            }
            if !queue.isEmpty {
                next = queue.removeFirst()
            } else if stopped {
                cond.unlock()
                return
            }
            cond.unlock()
            if let task = next {
                autoreleasepool {
                    task()
                }
            }
        }
    }
}
