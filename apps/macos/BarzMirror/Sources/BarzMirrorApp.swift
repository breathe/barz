import Foundation
import SwiftUI

struct LaunchArgs {
    var selftest = false
    var weightsDir: String?
    var chatWeightsDir: String?
    var qwen4WeightsDir: String?
    var gemma412BWeightsDir: String?
    var liftfeatModelPath: String?
    var clickEvalManifestPath: String?
    var clickEvalFramesDir: String?
    var clickEvalOutPath: String?
    var imagePaths: [String] = []
    var durationSec: Double = 10.0
    var targetHz: Double = 30.0
    var snapshotPath: String?
    var trailsSnapshotPath: String?
    var particlesSnapshotPath: String?
    var detailSnapshotPath: String?
    var cutoutDir: String?
    var clickU: Float = 0.50
    var clickV: Float = 0.50
    var enableClick = true
    var checkResizes = false
    var scaleWidth: Int?
    var scaleHeight: Int?

    static func parse(_ args: [String] = CommandLine.arguments) -> LaunchArgs {
        var out = LaunchArgs()
        var i = 1
        while i < args.count {
            let a = args[i]
            switch a {
            case "--selftest":
                out.selftest = true
            case "--weights":
                if i + 1 < args.count { i += 1; out.weightsDir = args[i] }
            case "--chat-weights":
                if i + 1 < args.count { i += 1; out.chatWeightsDir = args[i] }
            case "--qwen4-weights":
                if i + 1 < args.count { i += 1; out.qwen4WeightsDir = args[i] }
            case "--gemma4-12b-weights":
                if i + 1 < args.count { i += 1; out.gemma412BWeightsDir = args[i] }
            case "--liftfeat":
                if i + 1 < args.count { i += 1; out.liftfeatModelPath = args[i] }
            case "--click-eval-manifest":
                if i + 1 < args.count { i += 1; out.clickEvalManifestPath = args[i] }
            case "--click-eval-frames":
                if i + 1 < args.count { i += 1; out.clickEvalFramesDir = args[i] }
            case "--click-eval-out":
                if i + 1 < args.count { i += 1; out.clickEvalOutPath = args[i] }
            case "--images":
                if i + 1 < args.count {
                    i += 1
                    out.imagePaths = args[i].split(separator: ",").map(String.init)
                }
            case "--duration":
                if i + 1 < args.count { i += 1; out.durationSec = Double(args[i]) ?? out.durationSec }
            case "--hz":
                if i + 1 < args.count { i += 1; out.targetHz = Double(args[i]) ?? out.targetHz }
            case "--snapshot":
                if i + 1 < args.count { i += 1; out.snapshotPath = args[i] }
            case "--trails-snapshot":
                if i + 1 < args.count { i += 1; out.trailsSnapshotPath = args[i] }
            case "--particles-snapshot":
                if i + 1 < args.count { i += 1; out.particlesSnapshotPath = args[i] }
            case "--detail-snapshot":
                if i + 1 < args.count { i += 1; out.detailSnapshotPath = args[i] }
            case "--cutout-dir":
                if i + 1 < args.count { i += 1; out.cutoutDir = args[i] }
            case "--scale":
                if i + 1 < args.count {
                    i += 1
                    let parts = args[i].lowercased().split(separator: "x").compactMap { Int($0) }
                    if parts.count == 2 && parts[0] > 0 && parts[1] > 0 {
                        out.scaleWidth = parts[0]
                        out.scaleHeight = parts[1]
                    }
                }
            case "--click":
                if i + 1 < args.count {
                    i += 1
                    let parts = args[i].split(separator: ",").compactMap { Float($0) }
                    if parts.count == 2 {
                        out.clickU = parts[0]
                        out.clickV = parts[1]
                        out.enableClick = true
                    }
                }
            case "--no-click":
                out.enableClick = false
            case "--check-resizes":
                out.checkResizes = true
            default:
                break
            }
            i += 1
        }
        return out
    }
}

@main
struct BarzMirrorApp: App {
    private let args: LaunchArgs
    @StateObject private var controller: MirrorController

    init() {
        let parsed = LaunchArgs.parse()
        if parsed.selftest {
            let code = runSelfTest(args: parsed)
            exit(code)
        }
        self.args = parsed
        _controller = StateObject(
            wrappedValue: MirrorController(
                explicitWeightsArg: parsed.weightsDir,
                explicitChatWeightsArg: parsed.chatWeightsDir,
                explicitLiftFeatArg: parsed.liftfeatModelPath,
                explicitQwen4WeightsArg: parsed.qwen4WeightsDir,
                explicitGemma412BWeightsArg: parsed.gemma412BWeightsDir
            )
        )
    }

    var body: some Scene {
        WindowGroup("Barz Mirror") {
            ContentView(controller: controller)
        }
        .windowStyle(.titleBar)
    }
}
