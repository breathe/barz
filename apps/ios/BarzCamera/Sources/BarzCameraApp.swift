import SwiftUI

@main
struct BarzCameraApp: App {
    /// Launched with --selftest IMAGE, the app runs a session on that image without the
    /// camera and exits (SelfTest.swift): how it is checked on a phone from a terminal.
    private let selfTest: String? = {
        guard let at = CommandLine.arguments.firstIndex(of: "--selftest"), CommandLine.arguments.count > at + 1 else {
            return nil
        }
        return CommandLine.arguments[at + 1]
    }()

    init() {
        if let selfTest { SelfTest.shared.run(image: selfTest) }
    }

    var body: some Scene {
        WindowGroup {
            if selfTest != nil { SelfTestView() } else { ContentView() }
        }
    }
}
