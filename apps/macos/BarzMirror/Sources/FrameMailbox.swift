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

    func sync<T>(_ work: () -> T) -> T {
        let sem = DispatchSemaphore(value: 0)
        var result: T!
        withoutActuallyEscaping(work) { escaping in
            async {
                result = escaping()
                sem.signal()
            }
            sem.wait()
        }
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
