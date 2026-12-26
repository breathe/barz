// The screen itself, driven on a phone as a person would: a photo taken with the shutter,
// requests typed on the keyboard, and a picture of the screen kept at each step, for someone
// to look at (scripts/ios/app.sh screens). It asserts only that each step could be taken:
// whether the screen looks right is what the pictures are for.
//
// What to ask comes from the environment, BARZ_ASK, requests separated by "|".
import XCTest

final class ScreenTests: XCTestCase {
    private let app = XCUIApplication()

    override func setUp() {
        continueAfterFailure = false
    }

    func testASession() {
        let asked = (ProcessInfo.processInfo.environment["BARZ_ASK"] ?? "Describe this photo in one sentence.")
            .split(separator: "|").map(String.init)
        // BARZ_PHOTO names an image (or comma-separated list) in Documents to stand in for the camera.
        let photoRaw = ProcessInfo.processInfo.environment["BARZ_PHOTO"] ?? ""
        let photoNames = photoRaw
            .split(separator: ",", omittingEmptySubsequences: false)
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty }
        if !photoRaw.isEmpty {
            app.launchArguments = ["--photo", photoRaw]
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
            // every frame 1..N, verify synchronized status + accessible box pills, and confirm
            // the button disables at the final frame.
            let totalFrames = photoNames.count
            let nextFrame = app.buttons["Next frame"]
            XCTAssertTrue(
                nextFrame.waitForExistence(timeout: 15),
                "multi-frame BARZ_PHOTO (\(totalFrames) frames) did not enter following with Next frame button")
            waitForValue("1 of \(totalFrames)", on: nextFrame, timeout: 15)
            assertNotFailed()
            let status1 = assertFollowingStatus()
            assertBoxPillsMatch(status: status1, requireAllVisible: true)
            keep("frame-1")

            for step in 2...totalFrames {
                XCTAssertTrue(
                    enabled(nextFrame, within: 15),
                    "Next frame was not enabled before step \(step) of \(totalFrames)")
                nextFrame.tap()
                waitForValue("\(step) of \(totalFrames)", on: nextFrame, timeout: 15)
                assertNotFailed()
                let status = assertFollowingStatus()
                assertBoxPillsMatch(status: status, requireAllVisible: false)
                keep("frame-\(step)")
            }
            XCTAssertEqual(nextFrame.value as? String, "\(totalFrames) of \(totalFrames)")
            XCTAssertFalse(nextFrame.isEnabled, "Next frame should be disabled after final frame \(totalFrames)")
        } else {
            // General photo-only prompt or single-frame/live follow: capture the screen a moment later.
            sleep(2)
            assertNotFailed()
            keep("last")
            if app.buttons["Stop tracking"].exists {
                let status = assertFollowingStatus()
                assertBoxPillsMatch(status: status, requireAllVisible: false)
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
    /// pills against the matched/estimated counts and VoiceOver labels.
    private func assertBoxPillsMatch(status: String, requireAllVisible: Bool) {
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

        let pills = app.descendants(matching: .any).matching(identifier: "box.followed").allElementsBoundByIndex
        var confirmedPills = 0
        var estimatedPills = 0
        for pill in pills {
            let label = pill.label.trimmingCharacters(in: .whitespacesAndNewlines)
            XCTAssertFalse(label.isEmpty, "followed box pill had empty accessibility label")
            if label == "estimated" || label.hasSuffix(", estimated") {
                estimatedPills += 1
            } else {
                confirmedPills += 1
            }
        }
        if requireAllVisible || (matched == 0 && estimated == 0) {
            XCTAssertEqual(confirmedPills, matched, "confirmed box pill count mismatch for \(status)")
            XCTAssertEqual(estimatedPills, estimated, "estimated box pill count mismatch for \(status)")
        } else {
            XCTAssertLessThanOrEqual(confirmedPills, matched, "too many confirmed box pills for \(status)")
            XCTAssertLessThanOrEqual(estimatedPills, estimated, "too many estimated box pills for \(status)")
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
