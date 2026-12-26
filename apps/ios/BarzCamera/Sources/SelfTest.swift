// The app checked on a phone without its camera: a session on an image file in Documents,
// through the same Swift class and C interface the screen uses, every event printed as barz
// wrote it and shown on the screen as it comes. It ends with "selftest: ok" or
// "selftest: FAILED" and why.
//
// What it asks of the session is what scripts/ios/app.sh selftest expects of coffee.png:
// an answer in pieces, a box from draw_box, following begun by track, and the box found
// again in the image itself as a later frame.
import Foundation
import ImageIO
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

        // Case 5: In-memory moving-sequence image derivation helpers.
        let (w, h) = (32, 24)
        var basePixels = [UInt8](repeating: 40, count: w * h * 3)
        let mark = (10 * w + 12) * 3
        basePixels[mark] = 250
        basePixels[mark + 1] = 10
        basePixels[mark + 2] = 200
        let sample = RGBImage(width: w, height: h, rgb: basePixels)

        let shifted = Self.shiftedImage(sample, dx: 4, dy: -2)
        let moved = (8 * w + 16) * 3
        guard shifted.width == w, shifted.height == h,
            shifted.rgb[moved] == 250, shifted.rgb[moved + 1] == 10, shifted.rgb[moved + 2] == 200,
            shifted.rgb[0] == 128, shifted.rgb[(h - 1) * w * 3] == 128
        else { return "moving helper: shiftedImage pixel mismatch" }

        let masked = Self.maskedImage(sample, x0: 0.25, y0: 0.25, x1: 0.5, y1: 0.5, padPx: 2)
        guard masked.rgb[mark] == 128, masked.rgb[mark + 1] == 128, masked.rgb[mark + 2] == 128,
            masked.rgb[0] == 40
        else { return "moving helper: maskedImage pixel mismatch" }

        let blank = Self.blankImage(width: w, height: h)
        guard blank.rgb.count == w * h * 3, blank.rgb.allSatisfy({ $0 == 128 }) else {
            return "moving helper: blankImage not uniform 128"
        }

        let unrelated = Self.unrelatedPatternImage(width: w, height: h)
        guard unrelated.rgb.count == w * h * 3,
            let minPx = unrelated.rgb.min(), let maxPx = unrelated.rgb.max(), maxPx - minPx > 100
        else { return "moving helper: unrelatedPatternImage lacks contrast" }

        // Case 6: Strict `parseFirstTrackBox` rejects missing/empty boxes, missing `found`,
        // invalid `by`, or missing/non-finite corners instead of silently returning `found=false`.
        let malformedEvents: [(String, BarzEvent)] = [
            ("missing-boxes", syntheticEvent(seq: 10, name: "track_frame", fields: ["keypoints": 0])),
            ("empty-boxes", syntheticEvent(seq: 11, name: "track_frame", fields: ["boxes": []])),
            ("missing-found", syntheticEvent(seq: 12, name: "track_frame", fields: ["boxes": [["label": "cup"]]])),
            (
                "bad-by",
                syntheticEvent(
                    seq: 13, name: "track_frame",
                    fields: ["boxes": [["label": "cup", "found": true, "by": "other", "corners": corners]]])
            ),
            (
                "short-corners",
                syntheticEvent(
                    seq: 14, name: "track_frame",
                    fields: ["boxes": [["label": "cup", "found": true, "by": "own", "corners": [[0.1, 0.1], [0.2, 0.2]]]]])
            ),
            (
                "non-finite-corner",
                BarzEvent(
                    seq: 15, ms: 500, name: "track_frame",
                    fields: [
                        "boxes": [
                            [
                                "label": "cup", "found": true, "by": "own",
                                "corners": [[Double.nan, 0.2], [0.5, 0.2], [0.5, 0.6], [0.2, 0.6]],
                            ]
                        ]
                    ],
                    line: "{}")
            ),
        ]
        for (name, ev) in malformedEvents {
            if case .ok = Self.parseFirstTrackBox(ev) {
                return "parseFirstTrackBox \(name): malformed event unexpectedly succeeded"
            }
        }
        guard case .ok(let validMissing) = Self.parseFirstTrackBox(evNone), !validMissing.found else {
            return "parseFirstTrackBox valid-not-found failed"
        }
        guard case .ok(let validOwn) = Self.parseFirstTrackBox(evOwn1), validOwn.found, validOwn.by == "own",
            validOwn.corners.count == 4
        else { return "parseFirstTrackBox valid-own failed" }

        // Case 7: VoiceOver labels, camera-free `--photo` parsing/failure, and explicit advance.
        guard seqModel.followed[0].voiceOverLabel == "cup",
            seqModel.followed[1].voiceOverLabel == "estimated",
            b1.voiceOverLabel == "cup, estimated"
        else { return "voiceOverLabel mismatch" }

        let tmpDir = FileManager.default.temporaryDirectory.appendingPathComponent("barz-photo-test-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: tmpDir) }
        do {
            try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
            func writeTestPNG(_ name: String, value: UInt8) -> Bool {
                let img = RGBImage(width: 8, height: 8, rgb: [UInt8](repeating: value, count: 8 * 8 * 3))
                guard let cg = img.cgImage,
                    let dest = CGImageDestinationCreateWithURL(
                        tmpDir.appendingPathComponent(name) as CFURL, "public.png" as CFString, 1, nil)
                else { return false }
                CGImageDestinationAddImage(dest, cg, nil)
                return CGImageDestinationFinalize(dest)
            }
            guard writeTestPNG("a.png", value: 30), writeTestPNG("b.png", value: 210) else {
                return "standIn test: failed to write temp PNGs"
            }

            if case .liveCamera = Camera.loadStandIn(arguments: ["BarzCamera"], in: tmpDir) {} else {
                return "standIn: absent --photo should select liveCamera"
            }
            if case .failed = Camera.loadStandIn(arguments: ["BarzCamera", "--photo"], in: tmpDir) {} else {
                return "standIn: missing value after --photo should fail"
            }
            if case .failed = Camera.loadStandIn(arguments: ["BarzCamera", "--photo", "missing.png"], in: tmpDir) {} else {
                return "standIn: unreadable file should fail instead of falling back"
            }
            if case .failed = Camera.loadStandIn(arguments: ["BarzCamera", "--photo", "a.png,"], in: tmpDir) {} else {
                return "standIn: empty list entry should fail"
            }
            if case .failed = Camera.loadStandIn(arguments: ["BarzCamera", "--photo", "a.png,missing.png"], in: tmpDir) {} else {
                return "standIn: partial list with missing file should fail"
            }
            guard case .loaded(let one) = Camera.loadStandIn(arguments: ["BarzCamera", "--photo", "a.png"], in: tmpDir),
                one.count == 1
            else { return "standIn: single file failed to load" }

            let loadedTwo = Camera.loadStandIn(arguments: ["BarzCamera", "--photo", "a.png,b.png"], in: tmpDir)
            guard case .loaded(let two) = loadedTwo, two.count == 2 else {
                return "standIn: comma list failed to load"
            }
            let cam = Camera(standIn: loadedTwo)
            guard cam.isStandIn, cam.standInError == nil, cam.standInCount == 2 else {
                return "standIn: camera metadata mismatch"
            }
            // Repeated latest reads must always return frame 0 without advancing.
            for _ in 0..<3 {
                guard cam.latest?.rgb.first == 30 else {
                    return "standIn: latest read did not stay on frame 0"
                }
            }
            guard cam.standInFrame(at: 0)?.rgb.first == 30,
                cam.standInFrame(at: 1)?.rgb.first == 210,
                cam.standInFrame(at: 2) == nil,
                cam.standInFrame(at: -1) == nil
            else { return "standIn: standInFrame(at:) lookup mismatch" }

            // Failed stand-in must surface .failed on AppModel.start() without opening live camera.
            let failModel = AppModel(camera: Camera(standIn: .failed("could not read --photo image missing.png")))
            failModel.start()
            guard case .failed(let msg) = failModel.phase, msg.contains("missing.png"), !failModel.working else {
                return "standIn: failed fixture did not fail AppModel cleanly"
            }

            // Deterministic delivery queue for testing real AppModel.stepStandInFrame() without
            // deadlocking whether verifyTrackFramePresentation runs on main or background thread.
            let deliveryLock = NSLock()
            var deliveries: [() -> Void] = []
            let enqueueDelivery: (@escaping () -> Void) -> Void = { block in
                deliveryLock.lock()
                deliveries.append(block)
                deliveryLock.unlock()
            }
            func drainDeliveries() {
                while true {
                    deliveryLock.lock()
                    let batch = deliveries
                    deliveries.removeAll()
                    deliveryLock.unlock()
                    if batch.isEmpty { break }
                    for work in batch { work() }
                }
            }

            // Failed step test: assistant.track returning false (or true without track_frame) must
            // surface a problem without advancing standInStep or skipping the image, and retry works.
            var trackerMode = 0  // 0 = return false, 1 = return true without event, 2 = emit event + return true
            guard let cgB = two[1].cgImage else { return "standIn: cgImage nil" }
            var stepModelRef: AppModel?
            let stepModel = AppModel(
                camera: cam,
                deliver: enqueueDelivery,
                standInTracker: { img, step, token in
                    guard img.rgb.first == 210, step == 1 else { return false }
                    switch trackerMode {
                    case 0: return false
                    case 1: return true
                    default:
                        enqueueDelivery { stepModelRef?.heard(evWhole, standIn: (cgB, step, token)) }
                        return true
                    }
                })
            stepModelRef = stepModel
            stepModel.heard(syntheticEvent(seq: 1, name: "tracking", fields: ["on": true, "keypoints": 512, "network_ms": 25.0]))
            stepModel.setFollowingOnQueueForTest(true)

            // 7a: track() returns false -> cursor stays at 0, Next frame stays available, problem surfaced.
            trackerMode = 0
            stepModel.stepStandInFrame()
            stepModel.flushQueueForTest()
            drainDeliveries()
            guard stepModel.standInStep == 0, !stepModel.steppingStandIn, stepModel.hasMoreStandInFrames,
                stepModel.chat.last?.who == .problem, stepModel.activity.hasPrefix("Failed:")
            else { return "standIn: failed step did not preserve cursor and surface error" }

            // 7b: track() returns true without emitting track_frame -> also treated as failure, no skip.
            let prevProblems = stepModel.chat.filter { $0.who == .problem }.count
            trackerMode = 1
            stepModel.stepStandInFrame()
            stepModel.flushQueueForTest()
            drainDeliveries()
            guard stepModel.standInStep == 0, !stepModel.steppingStandIn, stepModel.hasMoreStandInFrames,
                stepModel.chat.filter({ $0.who == .problem }).count == prevProblems + 1,
                stepModel.activity.hasPrefix("Failed:")
            else { return "standIn: silent-drop step did not preserve cursor and surface error" }

            // 7c: retry succeeds -> advances atomically to step 1 and disables Next frame at end.
            trackerMode = 2
            stepModel.stepStandInFrame()
            stepModel.flushQueueForTest()
            drainDeliveries()
            guard stepModel.standInStep == 1, stepModel.standInFrame != nil, !stepModel.steppingStandIn,
                !stepModel.hasMoreStandInFrames,
                stepModel.followed.count == 1, stepModel.followed[0].style == .estimated
            else { return "standIn: retry after failed step did not advance cleanly" }

            // 7d: Interleaving test — step 1 blocks on queue, retake() resets to frame 0, a new
            // tracking session starts step 2; releasing step 1 and draining its stale callbacks
            // must NOT clear step 2's steppingStandIn, advance standInStep, or surface an error.
            let step1Entered = DispatchSemaphore(value: 0)
            let step1Release = DispatchSemaphore(value: 0)
            let step2Entered = DispatchSemaphore(value: 0)
            let step2Release = DispatchSemaphore(value: 0)
            var callCount = 0
            var raceModelRef: AppModel?
            let raceModel = AppModel(
                camera: cam,
                deliver: enqueueDelivery,
                standInTracker: { _, step, token in
                    callCount += 1
                    if callCount == 1 {
                        step1Entered.signal()
                        step1Release.wait()
                        // Emit a stale track_frame AND return false to exercise both stale paths.
                        enqueueDelivery { raceModelRef?.heard(evWhole, standIn: (cgB, step, token)) }
                        return false
                    } else {
                        step2Entered.signal()
                        step2Release.wait()
                        enqueueDelivery { raceModelRef?.heard(evOwn1, standIn: (cgB, step, token)) }
                        return true
                    }
                })
            raceModelRef = raceModel
            raceModel.heard(syntheticEvent(seq: 1, name: "tracking", fields: ["on": true, "keypoints": 512, "network_ms": 25.0]))
            raceModel.setFollowingOnQueueForTest(true)
            raceModel.stepStandInFrame()  // step 1
            guard step1Entered.wait(timeout: .now() + 5) == .success else {
                return "standIn race: step 1 never entered tracker"
            }

            // Reset while step 1 is in flight, then start a new tracking session and step 2.
            raceModel.retake()
            raceModel.heard(syntheticEvent(seq: 2, name: "tracking", fields: ["on": true, "keypoints": 512, "network_ms": 25.0]))
            raceModel.stepStandInFrame()  // step 2 (queued behind step 1 on serial queue)
            guard raceModel.steppingStandIn, raceModel.standInStep == 0 else {
                return "standIn race: step 2 did not arm cleanly"
            }

            // Release step 1 and wait until step 2 starts (guaranteeing step 1's callbacks are queued).
            step1Release.signal()
            guard step2Entered.wait(timeout: .now() + 5) == .success else {
                return "standIn race: step 2 never entered tracker"
            }
            // Drain step 1's stale heard() and finishStandInStep() while step 2 is still in flight!
            drainDeliveries()
            guard raceModel.steppingStandIn, raceModel.standInStep == 0, raceModel.followed.isEmpty,
                raceModel.chat.filter({ $0.who == .problem }).isEmpty
            else {
                step2Release.signal()
                return "standIn race: stale step 1 callback corrupted in-flight step 2"
            }

            // Now release step 2 and verify it completes cleanly.
            step2Release.signal()
            raceModel.flushQueueForTest()
            drainDeliveries()
            guard !raceModel.steppingStandIn, raceModel.standInStep == 1,
                raceModel.followed.count == 1, raceModel.followed[0].style == .confirmed,
                raceModel.chat.filter({ $0.who == .problem }).isEmpty
            else { return "standIn race: step 2 did not finish cleanly after stale step 1" }
        } catch {
            return "standIn test: \(error)"
        }

        return nil
    }

    /// Shifts `image` by `(dx, dy)` pixels, filling exposed borders with mid-gray `(128, 128, 128)`.
    static func shiftedImage(_ image: RGBImage, dx: Int, dy: Int) -> RGBImage {
        let (w, h) = (image.width, image.height)
        var out = [UInt8](repeating: 128, count: w * h * 3)
        for y in 0..<h {
            let sy = y - dy
            guard sy >= 0, sy < h else { continue }
            for x in 0..<w {
                let sx = x - dx
                guard sx >= 0, sx < w else { continue }
                let src = (sy * w + sx) * 3
                let dst = (y * w + x) * 3
                out[dst] = image.rgb[src]
                out[dst + 1] = image.rgb[src + 1]
                out[dst + 2] = image.rgb[src + 2]
            }
        }
        return RGBImage(width: w, height: h, rgb: out)
    }

    /// Paints a flat mid-gray rectangle over `[x0, x1] × [y0, y1]` expanded by `padPx` pixels.
    static func maskedImage(_ image: RGBImage, x0: Double, y0: Double, x1: Double, y1: Double, padPx: Int = 12) -> RGBImage {
        let (w, h) = (image.width, image.height)
        var out = image.rgb
        let px0 = max(0, Int(floor(x0 * Double(w))) - padPx)
        let py0 = max(0, Int(floor(y0 * Double(h))) - padPx)
        let px1 = min(w - 1, Int(ceil(x1 * Double(w))) + padPx)
        let py1 = min(h - 1, Int(ceil(y1 * Double(h))) + padPx)
        if px0 <= px1, py0 <= py1 {
            for y in py0...py1 {
                for x in px0...px1 {
                    let off = (y * w + x) * 3
                    out[off] = 128
                    out[off + 1] = 128
                    out[off + 2] = 128
                }
            }
        }
        return RGBImage(width: w, height: h, rgb: out)
    }

    /// Uniform mid-gray frame (zero keypoints, zero matches).
    static func blankImage(width: Int, height: Int) -> RGBImage {
        RGBImage(width: width, height: height, rgb: [UInt8](repeating: 128, count: width * height * 3))
    }

    /// Deterministic high-contrast textured synthetic frame unrelated to any real photo.
    static func unrelatedPatternImage(width: Int, height: Int) -> RGBImage {
        var out = [UInt8](repeating: 0, count: width * height * 3)
        for y in 0..<height {
            for x in 0..<width {
                let cx = (x / 16) & 1
                let cy = (y / 16) & 1
                let diag = ((x + y) / 11) & 1
                let checker = (cx ^ cy) == 0
                let v: UInt8 = checker ? (diag == 0 ? 235 : 190) : (diag == 0 ? 25 : 65)
                let off = (y * width + x) * 3
                out[off] = v
                out[off + 1] = checker ? v : UInt8(min(255, Int(v) + 40))
                out[off + 2] = checker ? UInt8(max(0, Int(v) - 35)) : v
            }
        }
        return RGBImage(width: width, height: height, rgb: out)
    }

    struct ParsedTrackBox {
        let found: Bool
        let by: String?
        let corners: [[Double]]
    }

    enum TrackBoxParseResult {
        case ok(ParsedTrackBox)
        case invalid(String)
    }

    static func parseFirstTrackBox(_ event: BarzEvent?) -> TrackBoxParseResult {
        guard let event else { return .invalid("missing track_frame event") }
        guard let boxes = event.fields["boxes"] as? [[String: Any]], let box = boxes.first else {
            return .invalid("missing or empty boxes in track_frame")
        }
        guard let found = box["found"] as? Bool else {
            return .invalid("missing Bool 'found' in track_frame box")
        }
        if !found {
            return .ok(ParsedTrackBox(found: false, by: nil, corners: []))
        }
        guard let by = box["by"] as? String, by == "own" || by == "whole" else {
            return .invalid("invalid 'by' for found box: \(box["by"] ?? "nil")")
        }
        guard let corners = box["corners"] as? [[Double]], corners.count == 4,
            corners.allSatisfy({ $0.count == 2 && $0[0].isFinite && $0[1].isFinite })
        else {
            return .invalid("invalid or non-finite 4x2 corners for found box")
        }
        return .ok(ParsedTrackBox(found: true, by: by, corners: corners))
    }

    static func maxCornerError(_ actual: [[Double]], expected: [[Double]]) -> Double {
        guard actual.count == 4, expected.count == 4 else { return .infinity }
        return zip(actual, expected).map { max(abs($0[0] - $1[0]), abs($0[1] - $1[1])) }.max() ?? .infinity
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
            let corner = (found["corners"] as? [[Double]])?.first,
            let x0 = cup["x0"] as? Double, let y0 = cup["y0"] as? Double,
            let x1 = cup["x1"] as? Double, let y1 = cup["y1"] as? Double
        else { return "the box was lost in its own photo" }
        if abs(corner[0] - x0) > 0.01 || abs(corner[1] - y0) > 0.01 {
            return "the box moved in its own photo: \(corner) from (\(x0), \(y0))"
        }
        let followMem = since(from, "memory").filter { $0.string("at") == "following" }
        guard let memFollow = followMem.first else { return "no following memory event" }
        if let bad = Self.saneMemory(memFollow, at: "following") { return bad }
        if memFollow.number("frame") != 1 { return "first following memory frame was \(memFollow.number("frame") ?? -1), expected 1" }

        // Derived 5-frame moving sequence in memory (no extra files on device):
        // 1. shifted -> must follow as `own` by the known displacement
        // 2. masked target -> must not be `own` (report `whole` vs `none`)
        // 3. blank frame -> must be `found == false`
        // 4. unrelated synthetic texture -> must not be `own` (report `whole` vs `none`)
        // 5. original image -> must recover as `own` at the original corners
        let stepX = max(16, image.width / 16)
        let stepY = max(16, image.height / 16)
        let dx = ((x0 + x1) * 0.5 < 0.5) ? stepX : -stepX
        let dy = ((y0 + y1) * 0.5 < 0.5) ? stepY : -stepY
        let fx = Double(dx) / Double(image.width)
        let fy = Double(dy) / Double(image.height)
        let expectedOrig: [[Double]] = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
        let expectedShifted: [[Double]] = [[x0 + fx, y0 + fy], [x1 + fx, y0 + fy], [x1 + fx, y1 + fy], [x0 + fx, y1 + fy]]

        let moveStart = events.count
        let shiftedFrame = Self.shiftedImage(image, dx: dx, dy: dy)
        let maskedFrame = Self.maskedImage(image, x0: x0, y0: y0, x1: x1, y1: y1, padPx: 12)
        let blankFrame = Self.blankImage(width: image.width, height: image.height)
        let unrelatedFrame = Self.unrelatedPatternImage(width: image.width, height: image.height)
        for frame in [shiftedFrame, maskedFrame, blankFrame, unrelatedFrame, image] {
            guard assistant.track(frame) else { return "a moving-sequence frame was not followed" }
        }
        let moveFrames = since(moveStart, "track_frame")
        guard moveFrames.count == 5 else { return "expected 5 moving-sequence track_frame events, got \(moveFrames.count)" }

        let rShift: ParsedTrackBox
        switch Self.parseFirstTrackBox(moveFrames[0]) {
        case .ok(let b): rShift = b
        case .invalid(let e): return "moving shifted: \(e)"
        }
        guard rShift.found, rShift.by == "own" else {
            return "moving shifted: expected found by own, got found=\(rShift.found) by=\(rShift.by ?? "nil")"
        }
        let maxShiftErr = Self.maxCornerError(rShift.corners, expected: expectedShifted)
        if maxShiftErr > 0.03 {
            return String(format: "moving shifted: max corner err %.4f > 0.03 (dx=%d dy=%d)", maxShiftErr, dx, dy)
        }

        let rMask: ParsedTrackBox
        switch Self.parseFirstTrackBox(moveFrames[1]) {
        case .ok(let b): rMask = b
        case .invalid(let e): return "moving masked: \(e)"
        }
        if rMask.found && rMask.by == "own" {
            return "moving masked: unexpectedly matched by own"
        }
        let maskState = rMask.found ? (rMask.by ?? "other") : "none"

        let rBlank: ParsedTrackBox
        switch Self.parseFirstTrackBox(moveFrames[2]) {
        case .ok(let b): rBlank = b
        case .invalid(let e): return "moving blank: \(e)"
        }
        if rBlank.found {
            return "moving blank: expected found=false, got by=\(rBlank.by ?? "nil")"
        }

        let rUnrel: ParsedTrackBox
        switch Self.parseFirstTrackBox(moveFrames[3]) {
        case .ok(let b): rUnrel = b
        case .invalid(let e): return "moving unrelated: \(e)"
        }
        if rUnrel.found && rUnrel.by == "own" {
            return "moving unrelated: unexpectedly matched by own"
        }
        let unrelState = rUnrel.found ? (rUnrel.by ?? "other") : "none"

        let rRecov: ParsedTrackBox
        switch Self.parseFirstTrackBox(moveFrames[4]) {
        case .ok(let b): rRecov = b
        case .invalid(let e): return "moving recovered: \(e)"
        }
        guard rRecov.found, rRecov.by == "own" else {
            return "moving recovered: expected found by own, got found=\(rRecov.found) by=\(rRecov.by ?? "nil")"
        }
        let maxRecovErr = Self.maxCornerError(rRecov.corners, expected: expectedOrig)
        if maxRecovErr > 0.01 {
            return String(format: "moving recovered: max corner err %.4f > 0.01", maxRecovErr)
        }
        print(
            String(
                format: "selftest: moving seq ok (shifted own err=%.4f dx=%d dy=%d, masked=%@, blank=none, synthetic-unrelated=%@, recovered own err=%.4f)",
                maxShiftErr, dx, dy, maskState, unrelState, maxRecovErr))

        let totalFrames = frameCount + 5
        let stopFrom = events.count
        assistant.stopTracking()
        guard let memStopped = since(stopFrom, "memory").first(where: { $0.string("at") == "stopped" }) else {
            return "no stopped memory event"
        }
        if let bad = Self.saneMemory(memStopped, at: "stopped") { return bad }
        if memStopped.number("frames") != Double(totalFrames) {
            return "stopped memory frames was \(memStopped.number("frames") ?? -1), expected \(totalFrames)"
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
                    Self.memoryLine("stopped(\(totalFrames))", memStopped),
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
