// The app checked on a phone without its camera: a session on an image file in Documents,
// through the same Swift class and C interface the screen uses, every event printed as barz
// wrote it and shown on the screen as it comes. It ends with "selftest: ok" or
// "selftest: FAILED" and why.
//
// What it asks of the session is what scripts/ios/app.sh selftest expects of coffee.png:
// an answer in pieces, a box from draw_box, following begun by track, and the box found
// again in the image itself as a later frame.
import Foundation
import Observation
import SwiftUI

@Observable
final class SelfTest {
    static let shared = SelfTest()
    let log = EventLog()
    var verdict = "Running a session"

    func run(image name: String, frames: Int = 5) {
        DispatchQueue(label: "barz.selftest").async {
            let failure = self.session(image: name, frames: frames)
            let verdict = failure.map { "selftest: FAILED: \($0)" } ?? "selftest: ok"
            print(verdict)
            DispatchQueue.main.async { self.verdict = verdict }
            // Long enough for the screen to show the verdict; the console already has it.
            Thread.sleep(forTimeInterval: 2)
            exit(failure == nil ? 0 : 1)
        }
    }

    private static func saneMemory(_ event: BarzEvent, at expected: String) -> String? {
        guard event.string("at") == expected else { return "memory at \(event.string("at") ?? "nil"), expected \(expected)" }
        guard let now = event.number("now_bytes"), let peak = event.number("peak_bytes"), now > 0, peak >= now else {
            return "insane memory reading at \(expected): \(event.line)"
        }
        if expected == "turn" {
            guard let turnPeak = event.number("turn_peak_bytes"), turnPeak >= now, peak >= turnPeak else {
                return "missing or insane turn_peak_bytes at \(expected): \(event.line)"
            }
        }
        guard let avail = event.number("available_bytes"), avail >= 0 else {
            return "missing available_bytes at \(expected): \(event.line)"
        }
        return nil
    }

    private static func memoryLine(_ label: String, _ event: BarzEvent) -> String {
        let mib = { (v: Double?) -> String in String(format: "%.0f", (v ?? 0) / 1_048_576) }
        var desc = "\(label) \(mib(event.number("now_bytes")))"
        if let turnPeak = event.number("turn_peak_bytes") { desc += "/\(mib(turnPeak))" }
        desc += "/\(mib(event.number("peak_bytes")))"
        if let avail = event.number("available_bytes") { desc += " (\(mib(avail)) left)" }
        return desc
    }

    /// Nil if the session did all it should; else what it did not.
    private func session(image name: String, frames frameCount: Int) -> String? {
        guard let image = RGBImage(file: Files.documents.appendingPathComponent(name)) else {
            return "no image \(name) in Documents"
        }
        guard FileManager.default.fileExists(atPath: Files.bundle.path) else { return "no model.litertlm in Documents" }
        var events: [BarzEvent] = []
        guard
            let assistant = Assistant(
                config: Files.config(record: Files.record()),
                tell: { event in
                    print(event.line)
                    events.append(event)
                    DispatchQueue.main.async { self.log.add(event) }
                })
        else { return "the assistant did not open" }

        func since(_ from: Int, _ name: String) -> [BarzEvent] { events[from...].filter { $0.name == name } }

        guard let memLoaded = since(0, "memory").first(where: { $0.string("at") == "loaded" }) else {
            return "no loaded memory event"
        }
        if let bad = Self.saneMemory(memLoaded, at: "loaded") { return bad }

        var from = events.count
        guard assistant.send("What is in this photo? One sentence.", photo: image) else { return "the first turn failed" }
        let pieces = since(from, "text")
        if pieces.count < 3 { return "the answer came in \(pieces.count) pieces" }
        if since(from, "prompt").isEmpty || since(from, "first_token").isEmpty { return "the turn's steps were not told" }
        guard let memPhoto = since(from, "memory").first(where: { $0.string("at") == "turn" && $0.flag("photo") == true })
        else { return "no photo-turn memory event" }
        if let bad = Self.saneMemory(memPhoto, at: "turn") { return bad }
        let answer = pieces.compactMap { $0.string("delta") }.joined()
        print("selftest: answered \(answer.debugDescription)")

        from = events.count
        guard assistant.send("Find the cup.") else { return "the second turn failed" }
        guard let boxes = since(from, "boxes").last?.fields["boxes"] as? [[String: Any]], let cup = boxes.first else {
            return "no box was drawn"
        }
        print("selftest: drew \(cup)")

        from = events.count
        guard assistant.send("Now track it.") else { return "the third turn failed" }
        guard since(from, "tracking").last?.flag("on") == true else { return "following did not begin" }

        from = events.count
        for _ in 0..<frameCount { guard assistant.track(image) else { return "a frame was not followed" } }
        let frames = since(from, "track_frame")
        guard let found = (frames.last?.fields["boxes"] as? [[String: Any]])?.first, found["found"] as? Bool == true,
            let corner = (found["corners"] as? [[Double]])?.first, let x0 = cup["x0"] as? Double, let y0 = cup["y0"] as? Double
        else { return "the box was lost in its own photo" }
        if abs(corner[0] - x0) > 0.01 || abs(corner[1] - y0) > 0.01 {
            return "the box moved in its own photo: \(corner) from (\(x0), \(y0))"
        }
        let followMem = since(from, "memory").filter { $0.string("at") == "following" }
        guard let memFollow = followMem.first else { return "no following memory event" }
        if let bad = Self.saneMemory(memFollow, at: "following") { return bad }
        if memFollow.number("frame") != 1 { return "first following memory frame was \(memFollow.number("frame") ?? -1), expected 1" }

        let stopFrom = events.count
        assistant.stopTracking()
        guard let memStopped = since(stopFrom, "memory").first(where: { $0.string("at") == "stopped" }) else {
            return "no stopped memory event"
        }
        if let bad = Self.saneMemory(memStopped, at: "stopped") { return bad }
        if memStopped.number("frames") != Double(frameCount) {
            return "stopped memory frames was \(memStopped.number("frames") ?? -1), expected \(frameCount)"
        }

        let network = frames.compactMap { $0.number("network_ms") }.min() ?? 0
        let match = frames.compactMap { $0.number("match_ms") }.min() ?? 0
        print("selftest: a frame at best: network \(network) ms, matching \(match) ms")
        print(
            "selftest: memory (MiB, now[/turn_peak]/peak): "
                + [
                    Self.memoryLine("loaded", memLoaded),
                    Self.memoryLine("photo", memPhoto),
                    Self.memoryLine("following#1", memFollow),
                    Self.memoryLine("stopped(\(frameCount))", memStopped),
                ].joined(separator: ", "))
        return nil
    }
}

/// The self-test's screen: its verdict, and every event as it comes.
struct SelfTestView: View {
    let test = SelfTest.shared

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            Text(test.verdict).font(.headline).padding()
            EventList(log: test.log)
        }
    }
}
