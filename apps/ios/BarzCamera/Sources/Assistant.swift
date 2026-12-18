// barz from Swift: the camera's C interface (apps/camera/core, the BarzCameraCore module) behind
// one class.
//
// Everything barz does comes back as events, each a JSON object with the order it came in
// (`seq`), milliseconds since the session opened (`ms`) and what happened (`event`). The
// answer's text is among them, a piece at a time.
//
// One thread at a time: every method runs its work before it returns and tells its events
// from the calling thread. Call from one serial queue, never the main thread.
import BarzCameraCore
import Foundation

/// One event barz told.
struct BarzEvent {
    let seq: Int
    let ms: Double
    let name: String
    let fields: [String: Any]
    /// The event as barz wrote it: one line of JSON.
    let line: String

    func string(_ key: String) -> String? { fields[key] as? String }
    func number(_ key: String) -> Double? { (fields[key] as? NSNumber)?.doubleValue }
    func flag(_ key: String) -> Bool? { fields[key] as? Bool }
}

/// An image as barz takes it: `height` rows of `width` RGB pixels, a byte a channel.
struct RGBImage {
    let width: Int
    let height: Int
    let rgb: [UInt8]
}

/// Keeps the closure events are told to alive for as long as barz may call it.
private final class Sink {
    let tell: (BarzEvent) -> Void
    init(_ tell: @escaping (BarzEvent) -> Void) { self.tell = tell }
}

private func onEvent(_ context: UnsafeMutableRawPointer?, _ json: UnsafePointer<CChar>?, _ len: Int) {
    guard let context, let json else { return }
    let sink = Unmanaged<Sink>.fromOpaque(context).takeUnretainedValue()
    let data = Data(bytes: json, count: len)
    guard let line = String(data: data, encoding: .utf8),
        let fields = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any]
    else { return }
    sink.tell(
        BarzEvent(
            seq: (fields["seq"] as? NSNumber)?.intValue ?? -1,
            ms: (fields["ms"] as? NSNumber)?.doubleValue ?? 0,
            name: fields["event"] as? String ?? "",
            fields: fields,
            line: line))
}

/// The assistant: Gemma 4 looking at a photo, drawing boxes, and following them.
final class Assistant {
    private let handle: OpaquePointer
    private let sink: Sink

    /// Loads the models `config` names (apps/camera/core, `Config::from_json`), telling
    /// `tell` every event from the first. Nil if it could not be opened; the last event
    /// then says why.
    init?(config: [String: Any], tell: @escaping (BarzEvent) -> Void) {
        let sink = Sink(tell)
        guard let json = try? JSONSerialization.data(withJSONObject: config),
            let text = String(data: json, encoding: .utf8),
            let handle = text.withCString({ barz_camera_open($0, onEvent, Unmanaged.passUnretained(sink).toOpaque()) })
        else { return nil }
        self.handle = handle
        self.sink = sink
    }

    deinit { barz_camera_close(handle) }

    /// The user's turn, with a new photo or about the one it has. Returns when the turn is
    /// over; false if it failed (an `error` event says why).
    @discardableResult
    func send(_ text: String, photo: RGBImage? = nil) -> Bool {
        text.withCString { text in
            guard let photo else { return barz_camera_send(handle, text, nil, 0, 0) }
            return photo.rgb.withUnsafeBufferPointer {
                barz_camera_send(handle, text, $0.baseAddress, photo.width, photo.height)
            }
        }
    }

    /// One later frame of the scene being followed: tells a `track_frame` event.
    @discardableResult
    func track(_ frame: RGBImage) -> Bool {
        frame.rgb.withUnsafeBufferPointer { barz_camera_track_frame(handle, $0.baseAddress, frame.width, frame.height) }
    }

    func stopTracking() { barz_camera_stop_tracking(handle) }

    /// Turns the model's thinking on or off, from its next turn.
    func setThinking(_ on: Bool) { barz_camera_set_thinking(handle, on) }
}
