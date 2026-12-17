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

    func run(image name: String) {
        DispatchQueue(label: "barz.selftest").async {
            let failure = self.session(image: name)
            let verdict = failure.map { "selftest: FAILED: \($0)" } ?? "selftest: ok"
            print(verdict)
            DispatchQueue.main.async { self.verdict = verdict }
            // Long enough for the screen to show the verdict; the console already has it.
            Thread.sleep(forTimeInterval: 2)
            exit(failure == nil ? 0 : 1)
        }
    }

    /// Nil if the session did all it should; else what it did not.
    private func session(image name: String) -> String? {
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

        var from = events.count
        guard assistant.send("What is in this photo? One sentence.", photo: image) else { return "the first turn failed" }
        let pieces = since(from, "text")
        if pieces.count < 3 { return "the answer came in \(pieces.count) pieces" }
        if since(from, "prompt").isEmpty || since(from, "first_token").isEmpty { return "the turn's steps were not told" }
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
        for _ in 0..<5 { guard assistant.track(image) else { return "a frame was not followed" } }
        let frames = since(from, "track_frame")
        guard let found = (frames.last?.fields["boxes"] as? [[String: Any]])?.first, found["found"] as? Bool == true,
            let corner = (found["corners"] as? [[Double]])?.first, let x0 = cup["x0"] as? Double, let y0 = cup["y0"] as? Double
        else { return "the box was lost in its own photo" }
        if abs(corner[0] - x0) > 0.01 || abs(corner[1] - y0) > 0.01 {
            return "the box moved in its own photo: \(corner) from (\(x0), \(y0))"
        }
        let network = frames.compactMap { $0.number("network_ms") }.min() ?? 0
        let match = frames.compactMap { $0.number("match_ms") }.min() ?? 0
        print("selftest: a frame at best: network \(network) ms, matching \(match) ms")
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
