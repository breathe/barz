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

    func runEvents() {
        let failure = Self.verifyTrackFramePresentation()
        let verdict = failure.map { "selftest-events: FAILED: \($0)" } ?? "selftest-events: ok"
        print(verdict)
        fflush(stdout)
        self.verdict = verdict
        exit(failure == nil ? 0 : 1)
    }

    private static func syntheticEvent(seq: Int, name: String, fields: [String: Any]) -> BarzEvent {
        var all = fields
        all["seq"] = seq
        all["ms"] = Double(seq * 33)
        all["event"] = name
        let data = (try? JSONSerialization.data(withJSONObject: all)) ?? Data()
        let line = String(data: data, encoding: .utf8) ?? "{}"
        return BarzEvent(seq: seq, ms: Double(seq * 33), name: name, fields: all, line: line)
    }

    /// Synthetic-event verification of `track_frame` UI, status line, and `EventLog` consistency:
    /// first-frame `whole` (no prior `own`), immediate `own -> whole -> none -> own` transitions
    /// with zero hold, mixed multi-box frames, and empty-label edge cases.
    static func verifyTrackFramePresentation() -> String? {
        let corners: [[Double]] = [[0.2, 0.2], [0.5, 0.2], [0.5, 0.6], [0.2, 0.6]]
        func trackEvent(seq: Int, boxes: [[String: Any]]) -> BarzEvent {
            syntheticEvent(
                seq: seq, name: "track_frame",
                fields: ["keypoints": 512, "network_ms": 25.0, "match_ms": 17.0, "boxes": boxes])
        }

        // Case 1: First-frame `whole` with no prior `own`.
        let firstWhole = AppModel()
        firstWhole.heard(syntheticEvent(seq: 1, name: "tracking", fields: ["on": true, "keypoints": 512, "network_ms": 25.0]))
        let ev1 = trackEvent(
            seq: 2,
            boxes: [["label": "cup", "found": true, "by": "whole", "agreed": 42, "corners": corners]])
        firstWhole.heard(ev1)
        guard firstWhole.phase == .following else { return "first-frame whole: phase was \(firstWhole.phase)" }
        guard firstWhole.followed.count == 1 else { return "first-frame whole: expected 1 box, got \(firstWhole.followed.count)" }
        let b1 = firstWhole.followed[0]
        guard !b1.byItsOwn, b1.style == .estimated else { return "first-frame whole: box was not demoted to estimated" }
        guard b1.labelParts.name == "cup", b1.labelParts.qualifier == " · estimated",
            b1.displayLabel == "cup · estimated"
        else {
            return "first-frame whole: labelParts=\(b1.labelParts), displayLabel=\(b1.displayLabel.debugDescription)"
        }
        let sum1 = EventLog.summary(of: ev1)
        let wantSum1 = "0 of 1 matched, 1 estimated, network 25 ms, matching 17 ms"
        guard sum1 == wantSum1, !sum1.contains("found") else { return "first-frame whole: summary was \(sum1.debugDescription)" }
        guard firstWhole.activity == "Following: \(wantSum1)", !firstWhole.activity.contains("found") else {
            return "first-frame whole: activity was \(firstWhole.activity.debugDescription)"
        }
        guard firstWhole.log.rows.last?.summary == wantSum1 else {
            return "first-frame whole: EventLog row was \(firstWhole.log.rows.last?.summary.debugDescription ?? "nil")"
        }

        // Case 2: Own -> Whole -> none -> Own (immediate demotion, no hold).
        let seqModel = AppModel()
        seqModel.heard(syntheticEvent(seq: 1, name: "tracking", fields: ["on": true, "keypoints": 512, "network_ms": 25.0]))

        let evOwn1 = trackEvent(
            seq: 2,
            boxes: [["label": "cup", "found": true, "by": "own", "agreed": 18, "corners": corners]])
        seqModel.heard(evOwn1)
        guard seqModel.followed.count == 1, seqModel.followed[0].byItsOwn, seqModel.followed[0].style == .confirmed,
            seqModel.followed[0].displayLabel == "cup"
        else { return "own1: box was not confirmed" }
        let wantOwn = "1 of 1 matched, network 25 ms, matching 17 ms"
        guard EventLog.summary(of: evOwn1) == wantOwn, seqModel.activity == "Following: \(wantOwn)",
            seqModel.log.rows.last?.summary == wantOwn
        else { return "own1: unexpected status \(seqModel.activity.debugDescription)" }

        let evWhole = trackEvent(
            seq: 3,
            boxes: [["label": "cup", "found": true, "by": "whole", "agreed": 67, "corners": corners]])
        seqModel.heard(evWhole)
        guard seqModel.followed.count == 1, !seqModel.followed[0].byItsOwn, seqModel.followed[0].style == .estimated,
            seqModel.followed[0].displayLabel == "cup · estimated"
        else { return "own->whole: box was not demoted immediately" }
        guard EventLog.summary(of: evWhole) == wantSum1, seqModel.activity == "Following: \(wantSum1)",
            seqModel.log.rows.last?.summary == wantSum1, !seqModel.activity.contains("found")
        else { return "own->whole: unexpected status \(seqModel.activity.debugDescription)" }

        let evNone = trackEvent(seq: 4, boxes: [["label": "cup", "found": false]])
        seqModel.heard(evNone)
        guard seqModel.followed.isEmpty else { return "whole->none: expected 0 boxes, got \(seqModel.followed.count)" }
        let wantNone = "0 of 1 matched, network 25 ms, matching 17 ms"
        guard EventLog.summary(of: evNone) == wantNone, seqModel.activity == "Following: \(wantNone)",
            seqModel.log.rows.last?.summary == wantNone, !seqModel.activity.contains("estimated"),
            !seqModel.activity.contains("found")
        else { return "whole->none: unexpected status \(seqModel.activity.debugDescription)" }

        let evOwn2 = trackEvent(
            seq: 5,
            boxes: [["label": "cup", "found": true, "by": "own", "agreed": 14, "corners": corners]])
        seqModel.heard(evOwn2)
        guard seqModel.followed.count == 1, seqModel.followed[0].byItsOwn, seqModel.followed[0].style == .confirmed,
            seqModel.followed[0].displayLabel == "cup", seqModel.activity == "Following: \(wantOwn)"
        else { return "none->own: box did not recover to confirmed" }

        // Case 3: Mixed multi-box frame (1 own + 1 whole + 1 none) and empty-label estimated box.
        let evMixed = trackEvent(
            seq: 6,
            boxes: [
                ["label": "cup", "found": true, "by": "own", "agreed": 12, "corners": corners],
                ["label": "", "found": true, "by": "whole", "agreed": 30, "corners": corners],
                ["label": "book", "found": false],
            ])
        seqModel.heard(evMixed)
        guard seqModel.followed.count == 2,
            seqModel.followed[0].style == .confirmed, seqModel.followed[0].labelParts == ("cup", nil),
            seqModel.followed[0].displayLabel == "cup",
            seqModel.followed[1].style == .estimated, seqModel.followed[1].labelParts == ("", "estimated"),
            seqModel.followed[1].displayLabel == "estimated"
        else { return "mixed: unexpected followed boxes" }
        let wantMixed = "1 of 3 matched, 1 estimated, network 25 ms, matching 17 ms"
        guard EventLog.summary(of: evMixed) == wantMixed, seqModel.activity == "Following: \(wantMixed)",
            seqModel.log.rows.last?.summary == wantMixed
        else { return "mixed: unexpected status \(seqModel.activity.debugDescription)" }

        // Case 4: Offscreen label suppression & clamped placement across all four edges + large text.
        func rectCorners(_ x0: CGFloat, _ y0: CGFloat, _ x1: CGFloat, _ y1: CGFloat) -> [CGPoint] {
            [CGPoint(x: x0, y: y0), CGPoint(x: x1, y: y0), CGPoint(x: x1, y: y1), CGPoint(x: x0, y: y1)]
        }
        let whollyOff: [(String, [CGPoint])] = [
            ("empty", []),
            ("off-left", rectCorners(-0.4, 0.2, -0.05, 0.5)),
            ("off-right", rectCorners(1.05, 0.2, 1.4, 0.5)),
            ("off-top", rectCorners(0.2, -0.4, 0.5, -0.02)),
            ("off-bottom", rectCorners(0.2, 1.02, 0.5, 1.4)),
        ]
        for (name, c) in whollyOff {
            guard !FollowedBox.intersectsPicture(corners: c) else {
                return "layout \(name): wholly offscreen box should suppress label"
            }
        }
        let frame = CGRect(x: 10, y: 100, width: 360, height: 480)
        let place = { (p: CGPoint) in CGPoint(x: frame.minX + p.x * frame.width, y: frame.minY + p.y * frame.height) }
        func checkInside(_ name: String, origin: CGPoint, size: CGSize) -> String? {
            let w = min(size.width, frame.width)
            let h = min(size.height, frame.height)
            guard origin.x >= frame.minX - 1e-6, origin.x + w <= frame.maxX + 1e-6,
                origin.y >= frame.minY - 1e-6, origin.y + h <= frame.maxY + 1e-6
            else {
                return "layout \(name): origin \(origin) size \(size) outside frame \(frame)"
            }
            return nil
        }
        let partlyVisible: [(String, [CGPoint], CGSize)] = [
            ("part-left", rectCorners(-0.2, 0.3, 0.15, 0.6), CGSize(width: 110, height: 20)),
            ("part-right", rectCorners(0.88, 0.3, 1.2, 0.6), CGSize(width: 110, height: 20)),
            ("part-top", rectCorners(0.3, -0.2, 0.6, 0.15), CGSize(width: 110, height: 20)),
            ("part-bottom", rectCorners(0.3, 0.85, 0.6, 1.2), CGSize(width: 110, height: 20)),
            // Rotated box partly visible at bottom whose first corner lies below frame.maxY.
            (
                "part-bottom-corner-below",
                [CGPoint(x: 0.4, y: 1.08), CGPoint(x: 0.6, y: 0.92), CGPoint(x: 0.5, y: 0.88), CGPoint(x: 0.3, y: 1.04)],
                CGSize(width: 110, height: 20)
            ),
            // Oversized Accessibility text wider than the picture at the right edge.
            ("right-large-text", rectCorners(0.90, 0.5, 0.98, 0.7), CGSize(width: 480, height: 46)),
        ]
        for (name, c, sz) in partlyVisible {
            guard FollowedBox.intersectsPicture(corners: c) else {
                return "layout \(name): partly visible box should remain visible"
            }
            let o = clampedLabelOrigin(point: place(c[0]), labelSize: sz, in: frame)
            if let err = checkInside(name, origin: o, size: sz) { return err }
            if name == "part-right", o.x + sz.width > frame.maxX + 1e-6 {
                return "layout part-right: right edge not clamped (\(o.x + sz.width) > \(frame.maxX))"
            }
            if name == "part-bottom-corner-below", o.y + sz.height > frame.maxY + 1e-6 {
                return "layout part-bottom-corner-below: bottom not clamped (\(o.y + sz.height) > \(frame.maxY))"
            }
            if name == "right-large-text", abs(o.x - frame.minX) > 1e-6 {
                return "layout right-large-text: expected x=\(frame.minX), got \(o.x)"
            }
        }

        return nil
    }

    /// Nil if the session did all it should; else what it did not.
    private func session(image name: String, frames frameCount: Int) -> String? {
        if let bad = Self.verifyTrackFramePresentation() { return "event presentation: \(bad)" }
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
