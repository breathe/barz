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
        // BARZ_PHOTO names a file in the app's Documents to stand in for the camera's frames.
        if let photo = ProcessInfo.processInfo.environment["BARZ_PHOTO"], !photo.isEmpty {
            app.launchArguments = ["--photo", photo]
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

        // If following with a multi-frame `--photo` list, explicitly step through each frame
        // and verify synchronized status text without relying on a live camera.
        let nextFrame = app.buttons["Next frame"]
        if nextFrame.waitForExistence(timeout: 5) {
            var step = 1
            assertFollowingStatus()
            keep("frame-\(step)")
            while nextFrame.isEnabled && step < 20 {
                nextFrame.tap()
                step += 1
                let advanced = XCTNSPredicateExpectation(
                    predicate: NSPredicate(format: "value BEGINSWITH %@", "\(step) of "),
                    object: nextFrame)
                XCTAssertEqual(
                    XCTWaiter().wait(for: [advanced], timeout: 15), .completed,
                    "frame \(step) did not complete tracking")
                assertFollowingStatus()
                keep("frame-\(step)")
            }
        } else {
            // Single-frame or live follow: capture the screen a moment later.
            sleep(2)
            keep("last")
            if app.buttons["Stop tracking"].exists {
                assertFollowingStatus()
            }
        }
    }

    private func assertNotFailed() {
        let failed = app.staticTexts.matching(NSPredicate(format: "label BEGINSWITH %@", "Failed:")).firstMatch
        XCTAssertFalse(failed.exists, "unexpected failure status: \(failed.label)")
    }

    private func assertFollowingStatus() {
        let status = app.staticTexts.matching(NSPredicate(format: "label BEGINSWITH %@", "Following:")).firstMatch
        XCTAssertTrue(status.waitForExistence(timeout: 5), "missing Following status line")
        XCTAssertFalse(status.label.contains("found"), "Following status should not report 'found': \(status.label)")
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
