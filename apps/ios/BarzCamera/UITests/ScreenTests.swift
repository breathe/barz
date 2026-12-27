// The screen itself, driven as a person would: a photo taken with the shutter, requests
// typed on the keyboard, and a picture of the screen kept at each step, for someone to look
// at (`nix run .#barz-dev -- ios app screens`). It asserts that each turn completes with no failure
// status or `.problem` chat line, that `Following:` never reports `found`, and — when
// `BARZ_PHOTO` names multiple images — that following starts, every frame `1..N` steps via
// `Next frame`, the button disables at `N of N`, and accessible `box.followed` pills match
// the status counts (assuming tracked objects stay in view across the fixture frames, plus
// optional `BARZ_EXPECT_STATES` / `BARZ_EXPECT_LABEL`).
//
// Environment:
// - `BARZ_ASK`: requests separated by `|`.
// - `BARZ_PHOTO`: file name (or comma-separated list) in Documents standing in for the camera.
// - `BARZ_EXPECT_STATES`: optional comma-separated per-frame states (`matched`, `estimated`,
//   `none`); requires following to start even on a single-image run.
// - `BARZ_EXPECT_LABEL`: optional case-insensitive substring expected in box pill labels.
import XCTest

final class ScreenTests: XCTestCase {
    private let app = XCUIApplication()

    override func setUp() {
        continueAfterFailure = false
    }

    func testASession() {
        let env = ProcessInfo.processInfo.environment
        let asked = (env["BARZ_ASK"] ?? "Describe this photo in one sentence.")
            .split(separator: "|").map(String.init)
        // BARZ_PHOTO names an image (or comma-separated list) in Documents to stand in for the camera.
        let photoRaw = env["BARZ_PHOTO"] ?? ""
        let photoNames = photoRaw
            .split(separator: ",", omittingEmptySubsequences: false)
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty }
        let expectStatesRaw = env["BARZ_EXPECT_STATES"] ?? ""
        let expectStates = expectStatesRaw
            .split(separator: ",", omittingEmptySubsequences: false)
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() }
            .filter { !$0.isEmpty }
        let expectLabel = (env["BARZ_EXPECT_LABEL"] ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        if !photoRaw.isEmpty {
            app.launchArguments = ["--photo", photoRaw]
        }
        if !expectStates.isEmpty {
            XCTAssertEqual(
                expectStates.count, photoNames.count,
                "BARZ_EXPECT_STATES count (\(expectStates.count)) must match BARZ_PHOTO count (\(photoNames.count))")
        }
        app.launch()

        // The models load first; the shutter is dimmed until they have.
        let shutter = app.buttons["Take the photo"]
        XCTAssertTrue(shutter.waitForExistence(timeout: 30), "no shutter")
        XCTAssertTrue(enabled(shutter, within: 90), "the models did not load")
        keep("camera")
        shutter.tap()

        let field = app.textFields["Ask about the photo"]
        XCTAssertTrue(field.waitForExistence(timeout: 20), "no field to ask in after the photo")
        keep("photo")

        for (n, request) in asked.enumerated() {
            field.tap()
            field.typeText(request)
            keep("\(n + 1)-typing")
            field.typeText("\n")
            // The camera button is dimmed for as long as the turn runs.
            sleep(1)
            keep("\(n + 1)-answering")
            XCTAssertTrue(enabled(cameraButton, within: 180), "the turn did not end: \(request)")
            sleep(1)
            keep("\(n + 1)-answered")
            assertNotFailed()
        }

        if photoNames.count > 1 {
            // Explicit multi-frame tracking scenario: require following to start, step through
            // every frame 1..N, verify synchronized status + exact accessible box pills on every
            // frame, and confirm the button disables at the final frame.
            let totalFrames = photoNames.count
            let nextFrame = app.buttons["Next frame"]
            XCTAssertTrue(
                nextFrame.waitForExistence(timeout: 15),
                "multi-frame BARZ_PHOTO (\(totalFrames) frames) did not enter following with Next frame button")
            waitForValue("1 of \(totalFrames)", on: nextFrame, timeout: 15)
            assertNotFailed()
            let status1 = assertFollowingStatus()
            assertBoxPillsMatch(
                status: status1, exactCounts: true, requireAnyBox: true,
                expectedState: expectStates.isEmpty ? nil : expectStates[0],
                expectedLabel: expectLabel.isEmpty ? nil : expectLabel)
            keep("frame-1")

            for step in 2...totalFrames {
                XCTAssertTrue(
                    enabled(nextFrame, within: 15),
                    "Next frame was not enabled before step \(step) of \(totalFrames)")
                nextFrame.tap()
                waitForValue("\(step) of \(totalFrames)", on: nextFrame, timeout: 15)
                assertNotFailed()
                let status = assertFollowingStatus()
                assertBoxPillsMatch(
                    status: status, exactCounts: true, requireAnyBox: false,
                    expectedState: expectStates.isEmpty ? nil : expectStates[step - 1],
                    expectedLabel: expectLabel.isEmpty ? nil : expectLabel)
                keep("frame-\(step)")
            }
            XCTAssertEqual(nextFrame.value as? String, "\(totalFrames) of \(totalFrames)")
            XCTAssertFalse(nextFrame.isEnabled, "Next frame should be disabled after final frame \(totalFrames)")
        } else {
            // General photo-only prompt or single-frame/live follow: capture the screen a moment later.
            let stopTracking = app.buttons["Stop tracking"]
            if !expectStates.isEmpty {
                XCTAssertTrue(
                    stopTracking.waitForExistence(timeout: 15),
                    "BARZ_EXPECT_STATES supplied but following did not start (missing Stop tracking button)")
            } else {
                sleep(2)
            }
            assertNotFailed()
            keep("last")
            if stopTracking.exists {
                let status = assertFollowingStatus()
                assertBoxPillsMatch(
                    status: status, exactCounts: !expectStates.isEmpty, requireAnyBox: false,
                    expectedState: expectStates.first,
                    expectedLabel: expectLabel.isEmpty ? nil : expectLabel)
            }
        }
    }

    private func waitForValue(_ expected: String, on element: XCUIElement, timeout: TimeInterval) {
        let expectation = XCTNSPredicateExpectation(
            predicate: NSPredicate(format: "value == %@", expected),
            object: element)
        XCTAssertEqual(
            XCTWaiter().wait(for: [expectation], timeout: timeout), .completed,
            "expected \(element.label) value \(expected.debugDescription), got \((element.value as? String).debugDescription)")
    }

    private func assertNotFailed() {
        let failed = app.staticTexts.matching(NSPredicate(format: "label BEGINSWITH %@", "Failed:")).firstMatch
        XCTAssertFalse(failed.exists, "unexpected failure status: \(failed.label)")
        let problems = app.descendants(matching: .any).matching(identifier: "chat.problem")
        if problems.count > 0 {
            XCTFail("unexpected problem line in chat: \(problems.firstMatch.label)")
        }
    }

    @discardableResult
    private func assertFollowingStatus() -> String {
        let status = app.staticTexts.matching(NSPredicate(format: "label BEGINSWITH %@", "Following:")).firstMatch
        XCTAssertTrue(status.waitForExistence(timeout: 15), "missing Following status line")
        XCTAssertFalse(status.label.contains("found"), "Following status should not report 'found': \(status.label)")
        return status.label
    }

    /// Parses `"Following: M of T matched[, E estimated], ..."` and checks accessible `box.followed`
    /// pills against the matched/estimated counts, VoiceOver labels, and optional expected state.
    private func assertBoxPillsMatch(
        status: String, exactCounts: Bool, requireAnyBox: Bool,
        expectedState: String?, expectedLabel: String?
    ) {
        let matchedRegex = try! NSRegularExpression(pattern: #"Following: (\d+) of (\d+) matched"#)
        let fullRange = NSRange(status.startIndex..., in: status)
        guard let m = matchedRegex.firstMatch(in: status, range: fullRange),
            let rMatched = Range(m.range(at: 1), in: status),
            let rTotal = Range(m.range(at: 2), in: status),
            let matched = Int(status[rMatched]),
            let total = Int(status[rTotal])
        else {
            XCTFail("could not parse Following status: \(status)")
            return
        }
        XCTAssertGreaterThan(total, 0, "expected at least one tracked box in \(status)")
        let estRegex = try! NSRegularExpression(pattern: #"(\d+) estimated"#)
        let estimated: Int
        if let e = estRegex.firstMatch(in: status, range: fullRange),
            let rEst = Range(e.range(at: 1), in: status),
            let parsed = Int(status[rEst])
        {
            estimated = parsed
        } else {
            estimated = 0
        }
        if requireAnyBox {
            XCTAssertGreaterThan(matched + estimated, 0, "expected at least one matched or estimated box in \(status)")
        }

        let pills = app.descendants(matching: .any).matching(identifier: "box.followed").allElementsBoundByIndex
        var confirmedLabels: [String] = []
        var estimatedLabels: [String] = []
        for pill in pills {
            let label = pill.label.trimmingCharacters(in: .whitespacesAndNewlines)
            XCTAssertFalse(label.isEmpty, "followed box pill had empty accessibility label")
            if label == "estimated" || label.hasSuffix(", estimated") {
                estimatedLabels.append(label)
            } else {
                confirmedLabels.append(label)
            }
        }
        if exactCounts || (matched == 0 && estimated == 0) {
            XCTAssertEqual(confirmedLabels.count, matched, "confirmed box pill count mismatch for \(status)")
            XCTAssertEqual(estimatedLabels.count, estimated, "estimated box pill count mismatch for \(status)")
        } else {
            XCTAssertLessThanOrEqual(confirmedLabels.count, matched, "too many confirmed box pills for \(status)")
            XCTAssertLessThanOrEqual(estimatedLabels.count, estimated, "too many estimated box pills for \(status)")
        }

        if let expectedState {
            switch expectedState {
            case "matched":
                XCTAssertGreaterThan(matched, 0, "expected matched state in \(status)")
                XCTAssertEqual(confirmedLabels.count, matched, "expected confirmed pills for \(status)")
                if let expectedLabel {
                    XCTAssertTrue(
                        confirmedLabels.contains { $0.localizedCaseInsensitiveContains(expectedLabel) },
                        "expected confirmed pill containing \(expectedLabel.debugDescription), got \(confirmedLabels)")
                }
            case "estimated":
                XCTAssertEqual(matched, 0, "expected estimated-only state (0 matched) in \(status)")
                XCTAssertGreaterThan(estimated, 0, "expected estimated state in \(status)")
                XCTAssertEqual(estimatedLabels.count, estimated, "expected estimated pills for \(status)")
                if let expectedLabel {
                    XCTAssertTrue(
                        estimatedLabels.contains { $0.localizedCaseInsensitiveContains(expectedLabel) },
                        "expected estimated pill containing \(expectedLabel.debugDescription), got \(estimatedLabels)")
                }
            case "none":
                XCTAssertEqual(matched, 0, "expected none state (0 matched) in \(status)")
                XCTAssertEqual(estimated, 0, "expected none state (0 estimated) in \(status)")
                XCTAssertTrue(pills.isEmpty, "expected zero pills for none state, got \(pills.count)")
            default:
                XCTFail("unknown BARZ_EXPECT_STATES entry: \(expectedState)")
            }
        }
    }

    /// The row's camera button, whichever of its two names it has now.
    private var cameraButton: XCUIElement {
        app.buttons.matching(NSPredicate(format: "label IN %@", ["Take the photo", "A new photo"])).firstMatch
    }

    private func enabled(_ element: XCUIElement, within seconds: TimeInterval) -> Bool {
        let wait = XCTNSPredicateExpectation(predicate: NSPredicate(format: "exists == true AND enabled == true"), object: element)
        return XCTWaiter().wait(for: [wait], timeout: seconds) == .completed
    }

    private func keep(_ name: String) {
        let picture = XCTAttachment(screenshot: XCUIScreen.main.screenshot())
        picture.name = name
        picture.lifetime = .keepAlways
        add(picture)
    }
}
