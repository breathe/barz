import SwiftUI

@main
struct BarzCameraApp: App {
    /// Launched with --selftest IMAGE [--frames N], the app runs a session on that image
    /// without the camera and exits (SelfTest.swift): how it is checked on a phone from a
    /// terminal.
    private let selfTest: (image: String, frames: Int)? = {
        guard let at = CommandLine.arguments.firstIndex(of: "--selftest"), CommandLine.arguments.count > at + 1 else {
            return nil
        }
        var frames = 5
        if let f = CommandLine.arguments.firstIndex(of: "--frames"), CommandLine.arguments.count > f + 1,
            let parsed = Int(CommandLine.arguments[f + 1]), parsed > 0
        {
            frames = parsed
        }
        return (CommandLine.arguments[at + 1], frames)
    }()

    private let selfTestEvents = CommandLine.arguments.contains("--selftest-events")

    init() {
        if selfTestEvents {
            SelfTest.shared.runEvents()
        } else if let selfTest {
            SelfTest.shared.run(image: selfTest.image, frames: selfTest.frames)
        }
    }

    var body: some Scene {
        WindowGroup {
            if selfTestEvents || selfTest != nil { SelfTestView() } else { ContentView() }
        }
    }
}
