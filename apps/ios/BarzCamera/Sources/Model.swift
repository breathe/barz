// What the app is doing, for the screen: built from barz's events and nothing else. The
// screen never asks barz what state it is in; it shows what barz said happened.
import CoreGraphics
import Foundation
import Observation

/// A box on the photo, in fractions of it.
struct DrawnBox: Identifiable {
    let id = UUID()
    let label: String
    let rect: CGRect
}

/// How a followed box is presented on screen.
enum FollowedBoxStyle: Equatable {
    /// Placed by local keypoint matches inside the box itself (`By::Own`): solid green outline and pill.
    case confirmed
    /// Placed by dense template matching (`By::Dense`, or any non-`"own"` source): faded dashed
    /// outline, muted pill, and `· estimated` suffix; never counted as matched.
    case estimated
}

/// A box where it is in a live frame: its four corners, in fractions of the frame.
struct FollowedBox: Identifiable {
    let id = UUID()
    let label: String
    let corners: [CGPoint]
    /// Placed by local keypoint matches inside the box itself (`"own"`), not an estimated match.
    let byItsOwn: Bool

    var style: FollowedBoxStyle { byItsOwn ? .confirmed : .estimated }

    /// The rendered parts of a box's label: `qualifier` stays at higher layout priority so
    /// long names truncate without dropping the estimated suffix.
    var labelParts: (name: String, qualifier: String?) {
        switch style {
        case .confirmed: (label, nil)
        case .estimated: label.isEmpty ? ("", "estimated") : (label, " · estimated")
        }
    }

    var displayLabel: String {
        let parts = labelParts
        return parts.name + (parts.qualifier ?? "")
    }

    /// Natural VoiceOver label (`"cup"` or `"cup, estimated"`).
    var voiceOverLabel: String {
        switch style {
        case .confirmed: label.isEmpty ? "matched" : label
        case .estimated: label.isEmpty ? "estimated" : "\(label), estimated"
        }
    }

    /// Whether the projected box's bounding rectangle intersects the visible picture `[0, 1] × [0, 1]`.
    var intersectsPicture: Bool { Self.intersectsPicture(corners: corners) }

    static func intersectsPicture(corners: [CGPoint]) -> Bool {
        guard let first = corners.first else { return false }
        var minX = first.x, maxX = first.x, minY = first.y, maxY = first.y
        for p in corners.dropFirst() {
            if p.x < minX { minX = p.x }
            if p.x > maxX { maxX = p.x }
            if p.y < minY { minY = p.y }
            if p.y > maxY { maxY = p.y }
        }
        return maxX >= 0 && minX <= 1 && maxY >= 0 && minY <= 1
    }
}

/// Pure label origin placement: places a pill of `labelSize` above `point` when `frame` has
/// room (otherwise just below `point`), clamping both x and y strictly inside `frame`.
func clampedLabelOrigin(point: CGPoint, labelSize: CGSize, in frame: CGRect) -> CGPoint {
    let width = min(max(0, labelSize.width), max(0, frame.width))
    let height = min(max(0, labelSize.height), max(0, frame.height))
    let maxX = max(frame.minX, frame.maxX - width)
    let maxY = max(frame.minY, frame.maxY - height)
    let x = min(max(frame.minX, point.x), maxX)
    let above = point.y - height
    let rawY = above >= frame.minY ? above : point.y + 2
    let y = min(max(frame.minY, rawY), maxY)
    return CGPoint(x: x, y: y)
}

struct ChatLine: Identifiable {
    /// `thought` is the model's thinking before it answers or calls a tool.
    enum Who { case user, model, thought, tool, problem }
    let id = UUID()
    let who: Who
    var text: String
}

/// One model's loading, as barz told it.
struct LoadStep: Identifiable {
    var id: String { model }
    let model: String
    let device: String
    /// Nil while it loads.
    var seconds: Double?
}

/// Where the models are found and the record is kept: the app's Documents folder, which
/// Finder and the Files app can reach.
enum Files {
    static var documents: URL { FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0] }
    static var bundle: URL { documents.appendingPathComponent("model.litertlm") }
    static var tracker: URL { documents.appendingPathComponent("liftfeat_480x640.tflite") }

    /// A new record file for this launch, under Documents/events.
    static func record() -> URL {
        let folder = documents.appendingPathComponent("events")
        try? FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        let stamp = ISO8601DateFormatter().string(from: Date()).replacingOccurrences(of: ":", with: "")
        return folder.appendingPathComponent("session-\(stamp).jsonl")
    }

    static func config(record: URL) -> [String: Any] {
        var config: [String: Any] = [
            "model": bundle.path,
            "device": "gpu",
            "events": record.path,
        ]
        if FileManager.default.fileExists(atPath: tracker.path) { config["tracker"] = tracker.path }
        return config
    }
}

/// Main-thread state machine for explicit multi-frame `--photo` stepping.
struct StandInStepper {
    private(set) var step = 0
    private(set) var stepping = false
    private(set) var token = 0

    /// Starts stepping to `step + 1` when idle and another frame exists.
    mutating func begin(frameCount: Int) -> (targetStep: Int, token: Int)? {
        let target = step + 1
        guard !stepping, target < frameCount else { return nil }
        stepping = true
        token += 1
        return (target, token)
    }

    /// Accepts a `track_frame` update if it is the initial frame (`token == nil`) or matches the
    /// active step token. Returns false for stale step tokens.
    mutating func acceptFrame(step: Int, token: Int?) -> Bool {
        if let token {
            guard token == self.token else { return false }
            self.step = step
            self.stepping = false
            return true
        }
        self.step = step
        return true
    }

    /// Completes a queued step, returning an error message when the active step failed or
    /// returned without delivering a `track_frame` for `targetStep`.
    mutating func finish(token: Int, targetStep: Int, succeeded: Bool, stopped: Bool, following: Bool) -> String? {
        guard token == self.token else { return nil }
        stepping = false
        guard !stopped, following else { return nil }
        if !succeeded || step != targetStep {
            return "Could not track frame \(targetStep + 1)."
        }
        return nil
    }

    /// Resets back to frame 0 and invalidates any in-flight step token.
    mutating func reset() {
        token += 1
        step = 0
        stepping = false
    }

    /// Invalidates any in-flight step token without changing `step`.
    mutating func invalidate() {
        token += 1
        stepping = false
    }
}

@Observable
final class AppModel {
    enum Phase: Equatable {
        case loading
        case failed(String)
        /// The camera, live; nothing photographed.
        case live
        /// A photo, being talked about.
        case photo
        /// The camera, live again, the photo's boxes followed in it.
        case following
    }

    var phase = Phase.loading
    /// What barz is doing now, or last did, in a few words: the newest event's.
    var activity = "Starting"
    /// Whether barz is at work on something that will end: loading, or a turn.
    var working = true
    var loads: [LoadStep] = []
    var chat: [ChatLine] = []
    var boxes: [DrawnBox] = []
    var followed: [FollowedBox] = []
    var photo: CGImage?
    /// Stand-in frame currently shown when `--photo` is active, updated in lockstep with `followed`.
    var standInFrame: CGImage?
    private var standInStepper = StandInStepper()
    var standInStep: Int { standInStepper.step }
    var steppingStandIn: Bool { standInStepper.stepping }
    /// A turn is running.
    var busy = false
    /// Whether the model thinks before it answers, as barz last said.
    var thinking = true
    /// The model's speeds, from the last round long enough to time: inputs a second reading
    /// the prompt, tokens a second writing.
    var prefillPerSecond: Double?
    var decodePerSecond: Double?
    /// Every event of this launch.
    let log = EventLog()
    /// The record of this launch, for whoever wants the evidence.
    private(set) var record = Files.record()

    let camera: Camera
    private let queue = DispatchQueue(label: "barz.assistant")
    private var assistant: Assistant?
    /// The photo taken and not yet sent: it goes with the next message.
    private var unsent: RGBImage?
    /// Read and written on `queue`: whether frames are being followed.
    private var followingOnQueue = false
    /// Read and written on `queue`: stand-in frame synchronized with the `track_frame` in flight.
    /// The third field stamps explicit `stepStandInFrame()` calls (nil for initial frame 0).
    private var pendingStandInOnQueue: (CGImage, Int, Int?)?

    init(camera: Camera = Camera()) {
        self.camera = camera
    }

    var isStandIn: Bool { camera.isStandIn }
    var canStepStandIn: Bool { phase == .following && camera.standInCount > 1 }
    var hasMoreStandInFrames: Bool { standInStep + 1 < camera.standInCount }

    func start() {
        if let error = camera.standInError {
            phase = .failed(error)
            activity = "Failed: \(error)"
            working = false
            return
        }
        guard FileManager.default.fileExists(atPath: Files.bundle.path) else {
            phase = .failed("Copy model.litertlm into this app's Documents folder (Finder, or barz-dev ios app data).")
            working = false
            return
        }
        if camera.isStandIn {
            standInFrame = camera.standInFrame(at: 0)?.cgImage
            standInStepper.reset()
        } else {
            camera.start { started in
                DispatchQueue.main.async { if !started { self.chat.append(ChatLine(who: .problem, text: "No camera.")) } }
            }
        }
        let config = Files.config(record: record)
        queue.async {
            let assistant = Assistant(config: config) { event in
                // Told on the assistant's queue; the screen is the main thread's.
                if event.name == "tracking" { self.followingOnQueue = event.flag("on") ?? false }
                let standInUpdate = event.name == "track_frame" ? self.pendingStandInOnQueue : nil
                DispatchQueue.main.async { self.heard(event, standIn: standInUpdate) }
                if event.name == "tracking", event.flag("on") == true { self.followNextFrame() }
            }
            DispatchQueue.main.async {
                self.assistant = assistant
                self.working = false
                if assistant != nil {
                    self.phase = .live
                    self.activity = "Ready. Take a photo."
                }
            }
        }
    }

    /// Takes the photo: the camera's newest frame (or frame 0 of a `--photo` stand-in list).
    func shutter() {
        let frame = camera.latest
        guard let frame else { return }
        stopFollowing()
        unsent = frame
        photo = frame.cgImage
        if camera.isStandIn {
            standInFrame = photo
            standInStepper.reset()
        }
        boxes = []
        followed = []
        chat = []
        phase = .photo
        activity = "A photo, \(frame.width) by \(frame.height). Ask about it."
    }

    /// Back to the live camera (or frame 0 of `--photo`), the photo left behind.
    func retake() {
        stopFollowing()
        unsent = nil
        photo = nil
        if camera.isStandIn {
            standInFrame = camera.standInFrame(at: 0)?.cgImage
            standInStepper.reset()
        }
        boxes = []
        followed = []
        phase = .live
        activity = "Ready. Take a photo."
    }

    func stopFollowing() {
        standInStepper.invalidate()
        guard let assistant else { return }
        queue.async { assistant.stopTracking() }
    }

    /// Asks barz to turn the model's thinking on or off; `thinking` follows when barz says
    /// it has.
    func setThinking(_ on: Bool) {
        guard let assistant else { return }
        queue.async { assistant.setThinking(on) }
    }

    /// Sends the user's message, if barz can take it now: whether it did. When it cannot,
    /// `activity` says why.
    @discardableResult
    func send(_ text: String) -> Bool {
        guard let assistant else {
            activity = "Still loading: wait for the models"
            return false
        }
        guard !busy else {
            activity = "Still answering the last message"
            return false
        }
        guard phase == .photo || phase == .following else {
            activity = "Take a photo first"
            return false
        }
        chat.append(ChatLine(who: .user, text: text))
        busy = true
        working = true
        let photo = unsent
        unsent = nil
        queue.async {
            assistant.send(text, photo: photo)
            DispatchQueue.main.async {
                self.busy = false
                self.working = false
            }
        }
        return true
    }

    /// On the assistant's queue: follows the boxes in the camera's newest frame, then asks
    /// for the next, so that a message sent meanwhile takes its turn between frames.
    /// In `--photo` stand-in mode, tracks frame 0 once and waits for explicit
    /// `stepStandInFrame()` calls so displayed pixels and boxes stay in lockstep.
    private func followNextFrame() {
        queue.async {
            guard self.followingOnQueue, let assistant = self.assistant else { return }
            if let frame = self.camera.latest {
                if self.camera.isStandIn, let cg = frame.cgImage {
                    self.pendingStandInOnQueue = (cg, 0, nil)
                }
                let ok = assistant.track(frame)
                self.pendingStandInOnQueue = nil
                if !ok, self.camera.isStandIn {
                    DispatchQueue.main.async {
                        if self.phase == .following {
                            let message = "Could not track frame 1."
                            self.chat.append(ChatLine(who: .problem, text: message))
                            self.activity = "Failed: \(message)"
                        }
                    }
                }
            }
            if !self.camera.isStandIn {
                self.followNextFrame()
            }
        }
    }

    /// Explicitly tracks the next frame in a multi-frame `--photo` sequence. All stand-in
    /// cursor state lives on the main thread inside `standInStepper`; `standInStep` advances
    /// only when tracking succeeds and emits `track_frame`.
    func stepStandInFrame() {
        guard phase == .following, let assistant,
            let nextImage = camera.standInFrame(at: standInStepper.step + 1),
            let next = standInStepper.begin(frameCount: camera.standInCount)
        else { return }
        queue.async {
            guard self.followingOnQueue else {
                DispatchQueue.main.async {
                    _ = self.standInStepper.finish(
                        token: next.token, targetStep: next.targetStep,
                        succeeded: false, stopped: true, following: self.phase == .following)
                }
                return
            }
            if let cg = nextImage.cgImage {
                self.pendingStandInOnQueue = (cg, next.targetStep, next.token)
            }
            let ok = assistant.track(nextImage)
            self.pendingStandInOnQueue = nil
            DispatchQueue.main.async {
                if let message = self.standInStepper.finish(
                    token: next.token, targetStep: next.targetStep,
                    succeeded: ok, stopped: false, following: self.phase == .following)
                {
                    self.chat.append(ChatLine(who: .problem, text: message))
                    self.activity = "Failed: \(message)"
                }
            }
        }
    }

    /// One event, on the main thread: into the log, and into what the screen shows.
    func heard(_ event: BarzEvent, standIn: (CGImage, Int, Int?)? = nil) {
        log.add(event)
        let said = EventLog.summary(of: event)
        switch event.name {
        case "loading":
            loads.append(LoadStep(model: event.string("model") ?? "?", device: event.string("device") ?? "?"))
            activity = "Loading the \(said)"
        case "loaded":
            if let at = loads.firstIndex(where: { $0.model == event.string("model") }) {
                loads[at].seconds = (event.number("load_ms") ?? 0) / 1000
            }
            activity = "Loaded the \(said)"
        case "turn_start":
            activity = event.fields["photo"] is [String: Any] ? "Encoding the photo" : "Making the prompt"
        case "prompt":
            activity = "Reading the prompt, \(Int(event.number("inputs") ?? 0)) inputs"
        case "first_token":
            activity = "Writing"
        case "thinking":
            let delta = event.string("delta") ?? ""
            if let last = chat.indices.last, chat[last].who == .thought {
                chat[last].text += delta
            } else {
                chat.append(ChatLine(who: .thought, text: delta))
            }
            activity = "Thinking"
        case "text":
            let delta = event.string("delta") ?? ""
            activity = "Answering"
            if let last = chat.indices.last, chat[last].who == .model {
                chat[last].text += delta
            } else {
                chat.append(ChatLine(who: .model, text: delta))
            }
        case "tool_call":
            chat.append(ChatLine(who: .tool, text: said))
            activity = "Calling \(event.string("name") ?? "a tool")"
        case "session":
            thinking = event.flag("thinking") ?? thinking
        case "thinking_set":
            thinking = event.flag("on") ?? thinking
            activity = thinking ? "Thinking is on: slower, and it takes a request in steps" : "Thinking is off: faster, one step at a time"
        case "round":
            if let speed = event.number("prefill_per_s") { prefillPerSecond = speed }
            if let speed = event.number("decode_per_s") { decodePerSecond = speed }
        case "detect":
            activity = "Detected: \(said)"
        case "tool_result":
            activity = "The tool answered; back to the model"
        case "context_rebuilt":
            activity = "The cache was rebuilt (\(said))"
        case "boxes":
            let list = (event.fields["boxes"] as? [[String: Any]]) ?? []
            boxes = list.compactMap { box in
                guard let x0 = box["x0"] as? Double, let y0 = box["y0"] as? Double,
                    let x1 = box["x1"] as? Double, let y1 = box["y1"] as? Double
                else { return nil }
                return DrawnBox(label: box["label"] as? String ?? "", rect: CGRect(x: x0, y: y0, width: x1 - x0, height: y1 - y0))
            }
        case "tracking":
            if event.flag("on") == true {
                phase = .following
                if camera.isStandIn {
                    standInStepper.reset()
                    standInFrame = camera.standInFrame(at: 0)?.cgImage
                }
                activity = "Following \(boxes.count) box\(boxes.count == 1 ? "" : "es"), by \(Int(event.number("keypoints") ?? 0)) points"
            } else {
                followed = []
                standInStepper.invalidate()
                if phase == .following { phase = .photo }
                activity = "Not following: \(event.string("reason") ?? "stopped")"
            }
        case "track_frame":
            guard phase == .following else { break }
            if let (image, step, token) = standIn {
                guard standInStepper.acceptFrame(step: step, token: token) else { break }
                standInFrame = image
            }
            let list = (event.fields["boxes"] as? [[String: Any]]) ?? []
            followed = list.compactMap { box in
                guard box["found"] as? Bool == true, let corners = box["corners"] as? [[Double]] else { return nil }
                return FollowedBox(
                    label: box["label"] as? String ?? "",
                    corners: corners.map { CGPoint(x: $0[0], y: $0[1]) },
                    byItsOwn: box["by"] as? String == "own")
            }
            activity = "Following: \(said)"
        case "turn_end":
            activity = "Done in \(said)"
        case "error":
            if phase == .loading {
                phase = .failed(said)
                working = false
            } else {
                chat.append(ChatLine(who: .problem, text: said))
            }
            activity = "Failed: \(said)"
        default:
            break
        }
    }
}
