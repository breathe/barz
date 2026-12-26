import AppKit
import CoreGraphics
import CoreVideo
import Foundation
import ImageIO
import Metal
import MetalKit
import SwiftUI
import UniformTypeIdentifiers
import simd

enum MirrorViewMode: UInt32, CaseIterable, Identifiable {
    case overlay = 0
    case semantic = 1
    case camera = 2

    var id: UInt32 { rawValue }

    var label: String {
        switch self {
        case .overlay: return "Overlay"
        case .semantic: return "Semantic"
        case .camera: return "Camera"
        }
    }
}

/// Layout-matched to `MirrorUniforms` in `MirrorShaders.metal` (80 bytes, 16-byte aligned).
struct MirrorUniforms {
    var drawRect: SIMD4<Float>
    var patchGrid: SIMD2<Float>
    var selectedUV: SIMD2<Float>
    var blend: Float
    var viewMode: UInt32
    var mirrored: UInt32
    var hasOverlay: UInt32
    var hasQuery: UInt32
    var ringAlpha: Float
    var hasTrails: UInt32
    var trailIntensity: Float
    var hasChange: UInt32
    var dimBackground: Float
    var _pad1: UInt32 = 0
    var _pad2: UInt32 = 0
}

/// Layout-matched to `TrailUpdateUniforms` in `MirrorShaders.metal` (32 bytes, 16-byte aligned).
struct TrailUpdateUniforms {
    var trailTint: SIMD4<Float>
    var decay: Float
    var mode: UInt32
    var _pad0: UInt32 = 0
    var _pad1: UInt32 = 0
}

/// Layout-matched to `Particle` in `MirrorShaders.metal` (32 bytes, 8-byte aligned).
struct ParticleState {
    var pos: SIMD2<Float>
    var vel: SIMD2<Float>
    var alpha: Float
    var phase: Float
    var seed: UInt32
    var life: Float
}

/// Layout-matched to `ParticleUpdateUniforms` in `MirrorShaders.metal` (64 bytes, 16-byte aligned).
struct ParticleUpdateUniforms {
    var dt: Float
    var peakSim: Float
    var simFloor: Float
    var maxStep: Float
    var count: UInt32
    var reset: UInt32
    var hasQuery: UInt32
    var seedSalt: UInt32
    var detailPull: Float = 0.0
    var hasDetailField: UInt32 = 0
    var motionCarryWeight: Float = 0.0
    var hasMotionCarry: UInt32 = 0
    var motionCarryDelta: SIMD2<Float> = .zero
    var _pad0: UInt32 = 0
    var _pad1: UInt32 = 0
}

/// Layout-matched to `ParticleDrawUniforms` in `MirrorShaders.metal` (48 bytes, 16-byte aligned).
struct ParticleDrawUniforms {
    var drawRect: SIMD4<Float>
    var particleTint: SIMD4<Float>
    var viewportSize: SIMD2<Float>
    var mirrored: UInt32
    var baseRadiusPx: Float
}

struct DisplayedOverlayMeta {
    let frameId: UInt64
    let srcWidth: Int
    let srcHeight: Int
    let mirrored: Bool
}

/// Metal renderer driving both live `MTKView` display and offscreen `--selftest` rendering
/// through the exact same Catmull-Rom fragment shader.
final class MirrorRenderer: NSObject, MTKViewDelegate {
    let device: MTLDevice
    private let commandQueue: MTLCommandQueue
    private let pipeline: MTLRenderPipelineState
    private let trailPipeline: MTLComputePipelineState
    private let particleUpdatePipeline: MTLComputePipelineState
    private let particleRenderPipeline: MTLRenderPipelineState
    private var textureCache: CVMetalTextureCache?

    private let displayedFrameSlot: LatestSlot<CapturedFrame>
    private let latestOverlaySlot: LatestSlot<OverlaySnapshot>
    private let latestDetailSlot: LatestSlot<DetailFieldSnapshot>
    private let latestMotionSlot: LatestSlot<MotionCarrySnapshot>

    private var semanticTex: MTLTexture?
    private var simTex: MTLTexture?
    private var changeTex: MTLTexture?
    private var detailGradTex: MTLTexture?
    private var lastUploadedDetailRevision: UInt64 = 0
    private var trailTexA: MTLTexture?
    private var trailTexB: MTLTexture?
    private var trailReadIsA: Bool = true
    private var trailGrid: (Int, Int) = (0, 0)
    private var lastTrailGeneration: UInt64 = 0
    private var lastTrailTickNs: UInt64 = 0
    private var lastInjectedTrailKey: (frameId: UInt64, generation: UInt64)? = nil
    private var particleBuffer: MTLBuffer?
    private var particleGrid: (Int, Int) = (0, 0)
    private var lastParticleGeneration: UInt64 = 0
    private var lastParticleTickNs: UInt64 = 0
    private var particlesWereActive: Bool = false
    private var appliedMotionEpoch: UInt64 = 0
    private var appliedMotionGen: UInt64 = 0
    private var appliedMotionTrackId: UInt64 = 0
    private var lastAppliedMotionSeq: UInt64 = 0
    private var appliedCumDu: Double = 0.0
    private var appliedCumDv: Double = 0.0
    private var offscreenTarget: MTLTexture?
    private let fallbackRGBA: MTLTexture
    private let fallbackR8: MTLTexture
    private let fallbackRG32F: MTLTexture
    private var rgbaScratch: [UInt8] = []
    private var lastUploadedRevision: UInt64 = 0

    /// Trail persistence dimensions (`320×240` RGBA16Float × 2 ≈ 1.2 MiB, allocated lazily only
    /// when Trails are turned on) and frame-rate-independent half-life (0.35 s).
    private static let trailWidth: Int = 320
    private static let trailHeight: Int = 240
    static let trailHalfLifeSec: Double = 0.35

    /// Preallocated particle buffer constants (2,048 × 32 B = 64 KiB, allocated lazily only
    /// when Particles are enabled and a click query is active).
    static let particleCount: Int = 2048
    static let particlePeakSimFloor: Float = 0.62
    static let particleMaxStepUV: Float = 0.025

    // Render parameters mirrored from Rust's applied `VisualProgram` (single source of truth).
    private let stateLock = NSLock()
    private var _program: MirrorProgramSnapshot = .defaults
    private var _reduceMotion: Bool = false
    private var _trailsNeedReset: Bool = true
    private var _particlesNeedReset: Bool = true
    private var _displayedMeta: DisplayedOverlayMeta?
    private var _clickTimeNs: UInt64 = 0
    private var _activeDetailEpoch: UInt64 = 0
    private var _activeMotionEpoch: UInt64 = 1

    // Telemetry: display draw-start rate, actual presentation / GPU-completion gaps, overlay age
    // at draw start, Metal GPU draw duration, and completed renders.
    private var lastDrawNs: UInt64 = 0
    let displayFrameMsStats = RollingStats(capacity: 2000)
    let presentedGapMsStats = RollingStats(capacity: 2000)
    let overlayAgeMsStats = RollingStats(capacity: 2000)
    let gpuDrawMsStats = RollingStats(capacity: 2000)
    let detailSkewMsStats = RollingStats(capacity: 2000)
    private var _lastPresentedTimeSec: Double = 0
    private var _maxPresentedGapMs: Double = 0
    private var _presentedCount: Int = 0
    private var _detailBoundDrawCount: UInt64 = 0
    private var _detailRejectedStaleCount: UInt64 = 0
    private var _motionAppliedCount: UInt64 = 0
    private var _motionRejectedStaleCount: UInt64 = 0
    private var _motionSkippedDupCount: UInt64 = 0
    private var _motionAppliedDeltaSumU: Double = 0.0
    private var _motionAppliedDeltaSumV: Double = 0.0
    private var _submittedDrawCount: UInt64 = 0
    private var _completedRenderCount: UInt64 = 0
    private var _completedByGrid: [String: UInt64] = [:]
    private var _renderErrorCount: UInt64 = 0
    private var _lifetimeRenderErrorCount: UInt64 = 0
    private var _lastRenderError: String?
    private let inFlightDraws = DispatchGroup()

    /// Maximum allowed capture-timestamp skew between DINOv3 overlay and LiftFeat detail field
    /// (or capture age of a LiftFeat motion carry step) before it is rejected as stale (`250 ms`).
    static let maxDetailSkewNs: Int64 = 250_000_000
    static let maxMotionAgeNs: UInt64 = 250_000_000
    /// Safety cap on a single composed carry delta after severe display hitches (0.35 UV).
    static let maxComposedMotionDeltaUV: Float = 0.35

    init?(
        displayedFrameSlot: LatestSlot<CapturedFrame>,
        latestOverlaySlot: LatestSlot<OverlaySnapshot>,
        latestDetailSlot: LatestSlot<DetailFieldSnapshot> = LatestSlot<DetailFieldSnapshot>(),
        latestMotionSlot: LatestSlot<MotionCarrySnapshot> = LatestSlot<MotionCarrySnapshot>()
    ) {
        guard let device = MTLCreateSystemDefaultDevice(),
              let queue = device.makeCommandQueue(),
              let library = device.makeDefaultLibrary(),
              let vertexFn = library.makeFunction(name: "mirrorVertex"),
              let fragmentFn = library.makeFunction(name: "mirrorFragment"),
              let trailFn = library.makeFunction(name: "trailUpdateKernel"),
              let trailPipeline = try? device.makeComputePipelineState(function: trailFn),
              let partUpdateFn = library.makeFunction(name: "particleUpdateKernel"),
              let particleUpdatePipeline = try? device.makeComputePipelineState(function: partUpdateFn),
              let partVertFn = library.makeFunction(name: "particleVertex"),
              let partFragFn = library.makeFunction(name: "particleFragment")
        else { return nil }

        let desc = MTLRenderPipelineDescriptor()
        desc.vertexFunction = vertexFn
        desc.fragmentFunction = fragmentFn
        desc.colorAttachments[0].pixelFormat = .bgra8Unorm
        guard let pipeline = try? device.makeRenderPipelineState(descriptor: desc) else {
            return nil
        }

        let partDesc = MTLRenderPipelineDescriptor()
        partDesc.vertexFunction = partVertFn
        partDesc.fragmentFunction = partFragFn
        if let att = partDesc.colorAttachments[0] {
            att.pixelFormat = .bgra8Unorm
            att.isBlendingEnabled = true
            att.rgbBlendOperation = .add
            att.alphaBlendOperation = .add
            // Alpha-over keeps overlapping particles in the region's semantic colour instead of
            // additively saturating dense clusters into blown-out white.
            att.sourceRGBBlendFactor = .sourceAlpha
            att.destinationRGBBlendFactor = .oneMinusSourceAlpha
            att.sourceAlphaBlendFactor = .zero
            att.destinationAlphaBlendFactor = .one
        }
        guard let particleRenderPipeline = try? device.makeRenderPipelineState(descriptor: partDesc) else {
            return nil
        }

        // 1x1 fallback textures so Metal bindings are always valid before the first frame.
        let rgbaDesc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rgba8Unorm, width: 1, height: 1, mipmapped: false
        )
        rgbaDesc.usage = [.shaderRead]
        let r8Desc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .r8Unorm, width: 1, height: 1, mipmapped: false
        )
        r8Desc.usage = [.shaderRead]
        let rg32Desc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rg32Float, width: 1, height: 1, mipmapped: false
        )
        rg32Desc.usage = [.shaderRead]
        guard let fallbackRGBA = device.makeTexture(descriptor: rgbaDesc),
              let fallbackR8 = device.makeTexture(descriptor: r8Desc),
              let fallbackRG32F = device.makeTexture(descriptor: rg32Desc)
        else { return nil }
        let zeroRGBA: [UInt8] = [0, 0, 0, 255]
        let zeroR8: [UInt8] = [0]
        let zeroRG32F: [Float] = [0.0, 0.0]
        fallbackRGBA.replace(
            region: MTLRegionMake2D(0, 0, 1, 1), mipmapLevel: 0, withBytes: zeroRGBA, bytesPerRow: 4
        )
        fallbackR8.replace(
            region: MTLRegionMake2D(0, 0, 1, 1), mipmapLevel: 0, withBytes: zeroR8, bytesPerRow: 1
        )
        fallbackRG32F.replace(
            region: MTLRegionMake2D(0, 0, 1, 1), mipmapLevel: 0, withBytes: zeroRG32F, bytesPerRow: 8
        )

        var cache: CVMetalTextureCache?
        CVMetalTextureCacheCreate(kCFAllocatorDefault, nil, device, nil, &cache)

        self.device = device
        self.commandQueue = queue
        self.pipeline = pipeline
        self.trailPipeline = trailPipeline
        self.particleUpdatePipeline = particleUpdatePipeline
        self.particleRenderPipeline = particleRenderPipeline
        self.textureCache = cache
        self.displayedFrameSlot = displayedFrameSlot
        self.latestOverlaySlot = latestOverlaySlot
        self.latestDetailSlot = latestDetailSlot
        self.latestMotionSlot = latestMotionSlot
        self.fallbackRGBA = fallbackRGBA
        self.fallbackR8 = fallbackR8
        self.fallbackRG32F = fallbackRG32F
        super.init()
    }

    var program: MirrorProgramSnapshot {
        stateLock.lock()
        defer { stateLock.unlock() }
        return _program
    }

    var reduceMotion: Bool {
        get { stateLock.lock(); defer { stateLock.unlock() }; return _reduceMotion }
        set {
            stateLock.lock()
            let oldTrails = _program.trailsEnabled && !_reduceMotion
            let oldParticles = _program.particlesEnabled && !_reduceMotion
            _reduceMotion = newValue
            let newTrails = _program.trailsEnabled && !_reduceMotion
            let newParticles = _program.particlesEnabled && !_reduceMotion
            if oldTrails != newTrails { _trailsNeedReset = true }
            if oldParticles != newParticles { _particlesNeedReset = true }
            stateLock.unlock()
        }
    }

    /// Publishes an applied Rust `VisualProgram` snapshot to the Metal renderer atomically.
    func applyProgram(_ next: MirrorProgramSnapshot) {
        stateLock.lock()
        let oldTrails = _program.trailsEnabled && !_reduceMotion
        let oldParticles = _program.particlesEnabled && !_reduceMotion
        _program = next
        let newTrails = _program.trailsEnabled && !_reduceMotion
        let newParticles = _program.particlesEnabled && !_reduceMotion
        if oldTrails != newTrails { _trailsNeedReset = true }
        if oldParticles != newParticles { _particlesNeedReset = true }
        stateLock.unlock()
    }

    func setActiveDetailEpoch(_ epoch: UInt64) {
        stateLock.lock()
        _activeDetailEpoch = epoch
        stateLock.unlock()
    }

    func setActiveMotionEpoch(_ epoch: UInt64) {
        stateLock.lock()
        _activeMotionEpoch = epoch
        stateLock.unlock()
    }

    func detailRenderStats() -> (boundDraws: UInt64, rejectedStale: UInt64) {
        stateLock.lock()
        defer { stateLock.unlock() }
        return (_detailBoundDrawCount, _detailRejectedStaleCount)
    }

    func motionRenderStats() -> (
        applied: UInt64,
        rejectedStale: UInt64,
        skippedDup: UInt64,
        appliedSumU: Double,
        appliedSumV: Double
    ) {
        stateLock.lock()
        defer { stateLock.unlock() }
        return (
            _motionAppliedCount,
            _motionRejectedStaleCount,
            _motionSkippedDupCount,
            _motionAppliedDeltaSumU,
            _motionAppliedDeltaSumV
        )
    }

    /// Test-only helper to start an independent `--selftest` trail sub-check from a blank slate
    /// (production code resets trail history strictly via immutable `overlay.effectGeneration`).
    func resetTrailsForSelfTest() {
        waitForInFlightDraws()
        stateLock.lock()
        _trailsNeedReset = true
        stateLock.unlock()
        lastTrailGeneration = 0
        lastTrailTickNs = 0
        lastInjectedTrailKey = nil
        trailGrid = (0, 0)
    }

    /// Test-only helper to start an independent `--selftest` particle sub-check cleanly.
    func resetParticlesForSelfTest() {
        waitForInFlightDraws()
        stateLock.lock()
        _particlesNeedReset = true
        stateLock.unlock()
        lastParticleGeneration = 0
        lastParticleTickNs = 0
        particleGrid = (0, 0)
        particlesWereActive = false
        appliedMotionEpoch = 0
        appliedMotionGen = 0
        appliedMotionTrackId = 0
        lastAppliedMotionSeq = 0
        appliedCumDu = 0.0
        appliedCumDv = 0.0
    }

    /// Runs the production `particleUpdateKernel` over a synthetic `R8Unorm` similarity grid
    /// (`width × height`) for deterministic seeded `--selftest` checks (two-peak convergence,
    /// flat/absent dispersion, discontinuity reset, and 30/60 Hz wall-time stability).
    @discardableResult
    func stepSyntheticParticlesForSelfTest(
        simValues: [UInt8],
        width: Int,
        height: Int,
        peakSim: Float,
        ticks: Int,
        dtSec: Float,
        resetFirst: Bool,
        hasQuery: Bool = true,
        seedSalt: UInt32 = 0x5A17_0001,
        detailGradXY: [Float]? = nil,
        detailWidth: Int = 0,
        detailHeight: Int = 0,
        detailPull: Float = 0.0,
        motionCarryDelta: SIMD2<Float> = .zero,
        motionCarryWeight: Float = 0.0,
        applyMotionOnFirstTickOnly: Bool = true
    ) -> Bool {
        waitForInFlightDraws()
        guard width > 0, height > 0, simValues.count == width * height, ensureParticleBuffer(),
              let pbuf = particleBuffer
        else { return false }

        let desc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .r8Unorm, width: width, height: height, mipmapped: false
        )
        desc.usage = [.shaderRead]
        guard let synthSimTex = device.makeTexture(descriptor: desc) else { return false }
        synthSimTex.replace(
            region: MTLRegionMake2D(0, 0, width, height),
            mipmapLevel: 0,
            withBytes: simValues,
            bytesPerRow: width
        )

        var synthDetailTex: MTLTexture = fallbackRG32F
        var hasDetail: UInt32 = 0
        if let dg = detailGradXY, detailWidth > 0, detailHeight > 0,
           dg.count == detailWidth * detailHeight * 2
        {
            let ddesc = MTLTextureDescriptor.texture2DDescriptor(
                pixelFormat: .rg32Float, width: detailWidth, height: detailHeight, mipmapped: false
            )
            ddesc.usage = [.shaderRead]
            guard let dt = device.makeTexture(descriptor: ddesc) else { return false }
            dg.withUnsafeBytes { raw in
                guard let base = raw.baseAddress else { return }
                dt.replace(
                    region: MTLRegionMake2D(0, 0, detailWidth, detailHeight),
                    mipmapLevel: 0,
                    withBytes: base,
                    bytesPerRow: detailWidth * 2 * MemoryLayout<Float>.stride
                )
            }
            synthDetailTex = dt
            hasDetail = 1
        }

        guard let cmd = commandQueue.makeCommandBuffer(),
              let cenc = cmd.makeComputeCommandEncoder()
        else { return false }
        cenc.setComputePipelineState(particleUpdatePipeline)
        let tg = MTLSize(width: 64, height: 1, depth: 1)
        let grid = MTLSize(width: (Self.particleCount + 63) / 64, height: 1, depth: 1)

        if resetFirst {
            var ru = ParticleUpdateUniforms(
                dt: 0,
                peakSim: peakSim,
                simFloor: Self.particlePeakSimFloor,
                maxStep: Self.particleMaxStepUV,
                count: UInt32(Self.particleCount),
                reset: 1,
                hasQuery: hasQuery ? 1 : 0,
                seedSalt: seedSalt,
                detailPull: detailPull,
                hasDetailField: hasDetail
            )
            cenc.setBytes(&ru, length: MemoryLayout<ParticleUpdateUniforms>.stride, index: 0)
            cenc.setBuffer(pbuf, offset: 0, index: 1)
            cenc.setTexture(synthSimTex, index: 0)
            cenc.setTexture(synthDetailTex, index: 1)
            cenc.dispatchThreadgroups(grid, threadsPerThreadgroup: tg)
        }

        for tickIdx in 0..<ticks {
            let applyMotionThisTick = motionCarryWeight > 0.001
                && (abs(motionCarryDelta.x) > 1e-6 || abs(motionCarryDelta.y) > 1e-6)
                && (!applyMotionOnFirstTickOnly || tickIdx == 0)
            var pu = ParticleUpdateUniforms(
                dt: dtSec,
                peakSim: peakSim,
                simFloor: Self.particlePeakSimFloor,
                maxStep: Self.particleMaxStepUV,
                count: UInt32(Self.particleCount),
                reset: 0,
                hasQuery: hasQuery ? 1 : 0,
                seedSalt: seedSalt,
                detailPull: detailPull,
                hasDetailField: hasDetail,
                motionCarryWeight: motionCarryWeight,
                hasMotionCarry: applyMotionThisTick ? 1 : 0,
                motionCarryDelta: applyMotionThisTick ? motionCarryDelta : .zero
            )
            cenc.setBytes(&pu, length: MemoryLayout<ParticleUpdateUniforms>.stride, index: 0)
            cenc.setBuffer(pbuf, offset: 0, index: 1)
            cenc.setTexture(synthSimTex, index: 0)
            cenc.setTexture(synthDetailTex, index: 1)
            cenc.dispatchThreadgroups(grid, threadsPerThreadgroup: tg)
        }
        cenc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        return cmd.status == .completed
    }

    /// Reads back particle statistics from the shared `64 KiB` GPU particle buffer for
    /// `--selftest` assertions (call only after `waitForInFlightDraws()`).
    func readParticleStatsForSelfTest(
        peaks: [(Float, Float)] = [],
        radius: Float = 0.16
    ) -> (meanAlpha: Float, maxAlpha: Float, nanCount: Int, oobCount: Int, peakFractions: [Double]) {
        waitForInFlightDraws()
        guard let pbuf = particleBuffer else {
            return (0, 0, 0, 0, Array(repeating: 0.0, count: peaks.count))
        }
        let ptr = pbuf.contents().bindMemory(to: ParticleState.self, capacity: Self.particleCount)
        var alphaSum: Double = 0
        var maxAlpha: Float = 0
        var nanCount = 0
        var oobCount = 0
        var counts = Array(repeating: 0, count: peaks.count)
        let r2 = radius * radius
        for i in 0..<Self.particleCount {
            let p = ptr[i]
            if !p.pos.x.isFinite || !p.pos.y.isFinite || !p.vel.x.isFinite || !p.vel.y.isFinite || !p.alpha.isFinite {
                nanCount += 1
                continue
            }
            if p.pos.x < 0.0 || p.pos.x > 1.0 || p.pos.y < 0.0 || p.pos.y > 1.0 {
                oobCount += 1
            }
            alphaSum += Double(p.alpha)
            if p.alpha > maxAlpha { maxAlpha = p.alpha }
            for (k, pk) in peaks.enumerated() {
                let dx = p.pos.x - pk.0
                let dy = p.pos.y - pk.1
                if dx * dx + dy * dy <= r2 {
                    counts[k] += 1
                }
            }
        }
        let fracs = counts.map { Double($0) / Double(Self.particleCount) }
        return (Float(alphaSum / Double(Self.particleCount)), maxAlpha, nanCount, oobCount, fracs)
    }

    /// Evaluates spatial uniformity over a rectangular UV region split into `cols × rows` cells
    /// (`--selftest` anti-collapse check on a broad flat-topped region).
    func readParticleRegionGridForSelfTest(
        uMin: Float,
        uMax: Float,
        vMin: Float,
        vMax: Float,
        cols: Int,
        rows: Int
    ) -> (totalInRegion: Int, occupiedCells: Int, maxToFairRatio: Double, nanCount: Int, oobCount: Int) {
        waitForInFlightDraws()
        guard let pbuf = particleBuffer, cols > 0, rows > 0 else {
            return (0, 0, 0, 0, 0)
        }
        let ptr = pbuf.contents().bindMemory(to: ParticleState.self, capacity: Self.particleCount)
        var cells = Array(repeating: 0, count: cols * rows)
        var total = 0
        var nanCount = 0
        var oobCount = 0
        let du = max(1e-5, uMax - uMin)
        let dv = max(1e-5, vMax - vMin)
        for i in 0..<Self.particleCount {
            let p = ptr[i]
            if !p.pos.x.isFinite || !p.pos.y.isFinite || !p.vel.x.isFinite || !p.vel.y.isFinite || !p.alpha.isFinite {
                nanCount += 1
                continue
            }
            if p.pos.x < 0.0 || p.pos.x > 1.0 || p.pos.y < 0.0 || p.pos.y > 1.0 {
                oobCount += 1
            }
            if p.pos.x >= uMin && p.pos.x <= uMax && p.pos.y >= vMin && p.pos.y <= vMax {
                let cx = min(cols - 1, max(0, Int(((p.pos.x - uMin) / du) * Float(cols))))
                let cy = min(rows - 1, max(0, Int(((p.pos.y - vMin) / dv) * Float(rows))))
                cells[cy * cols + cx] += 1
                total += 1
            }
        }
        let occupied = cells.filter { $0 > 0 }.count
        let maxCell = cells.max() ?? 0
        let fair = Double(total) / Double(cols * rows)
        let ratio = fair > 0 ? Double(maxCell) / fair : 0.0
        return (total, occupied, ratio, nanCount, oobCount)
    }

    /// Reads back particle count and mean `(u, v)` inside a UV rectangle (`--selftest` detail
    /// ridge pull, moving-ridge lag, and border-safety checks).
    func readParticleBoxStatsForSelfTest(
        uMin: Float,
        uMax: Float,
        vMin: Float,
        vMax: Float
    ) -> (count: Int, meanU: Double, meanV: Double, nanCount: Int, oobCount: Int) {
        waitForInFlightDraws()
        guard let pbuf = particleBuffer else { return (0, 0, 0, 0, 0) }
        let ptr = pbuf.contents().bindMemory(to: ParticleState.self, capacity: Self.particleCount)
        var count = 0
        var sumU = 0.0
        var sumV = 0.0
        var nanCount = 0
        var oobCount = 0
        for i in 0..<Self.particleCount {
            let p = ptr[i]
            if !p.pos.x.isFinite || !p.pos.y.isFinite || !p.vel.x.isFinite || !p.vel.y.isFinite || !p.alpha.isFinite {
                nanCount += 1
                continue
            }
            if p.pos.x < 0.0 || p.pos.x > 1.0 || p.pos.y < 0.0 || p.pos.y > 1.0 {
                oobCount += 1
            }
            if p.pos.x >= uMin && p.pos.x <= uMax && p.pos.y >= vMin && p.pos.y <= vMax {
                count += 1
                sumU += Double(p.pos.x)
                sumV += Double(p.pos.y)
            }
        }
        return (count, count > 0 ? sumU / Double(count) : 0.0, count > 0 ? sumV / Double(count) : 0.0, nanCount, oobCount)
    }

    var lifetimeRenderErrors: UInt64 {
        stateLock.lock()
        defer { stateLock.unlock() }
        return _lifetimeRenderErrorCount
    }

    var displayedOverlayMeta: DisplayedOverlayMeta? {
        stateLock.lock()
        defer { stateLock.unlock() }
        return _displayedMeta
    }

    var drawCount: UInt64 {
        stateLock.lock()
        defer { stateLock.unlock() }
        return _submittedDrawCount
    }

    func waitForInFlightDraws() {
        inFlightDraws.wait()
    }

    func renderStatus() -> (
        submitted: UInt64,
        completed: UInt64,
        completedByGrid: [String: UInt64],
        errors: UInt64,
        lastError: String?
    ) {
        stateLock.lock()
        defer { stateLock.unlock() }
        return (_submittedDrawCount, _completedRenderCount, _completedByGrid, _renderErrorCount, _lastRenderError)
    }

    func presentedGapStats() -> (median: Double, p95: Double, max: Double, count: Int) {
        let p = presentedGapMsStats.percentiles()
        stateLock.lock()
        let mx = _maxPresentedGapMs
        let cnt = _presentedCount
        stateLock.unlock()
        return (p.median, p.p95, mx, cnt)
    }

    private func recordPresentedTimestamp(_ tSec: Double) {
        guard tSec.isFinite && tSec > 0 else { return }
        stateLock.lock()
        let prev = _lastPresentedTimeSec
        if tSec > prev {
            _lastPresentedTimeSec = tSec
            if prev > 0 {
                let gapMs = (tSec - prev) * 1000.0
                if gapMs > _maxPresentedGapMs {
                    _maxPresentedGapMs = gapMs
                }
                _presentedCount += 1
                stateLock.unlock()
                presentedGapMsStats.add(gapMs)
                return
            }
        }
        stateLock.unlock()
    }

    func resetRenderStats() {
        waitForInFlightDraws()
        displayFrameMsStats.reset()
        presentedGapMsStats.reset()
        overlayAgeMsStats.reset()
        gpuDrawMsStats.reset()
        detailSkewMsStats.reset()
        lastDrawNs = 0
        stateLock.lock()
        _lastPresentedTimeSec = 0
        _maxPresentedGapMs = 0
        _presentedCount = 0
        _submittedDrawCount = 0
        _completedRenderCount = 0
        _completedByGrid.removeAll()
        _renderErrorCount = 0
        _lastRenderError = nil
        _detailBoundDrawCount = 0
        _detailRejectedStaleCount = 0
        _motionAppliedCount = 0
        _motionRejectedStaleCount = 0
        _motionSkippedDupCount = 0
        _motionAppliedDeltaSumU = 0.0
        _motionAppliedDeltaSumV = 0.0
        stateLock.unlock()
    }

    /// Reads back `(meanAlpha, maxAlpha)` from the current trail persistence buffer for
    /// `--selftest` assertions (call only after `waitForInFlightDraws()`).
    func readTrailAlphaStatsForSelfTest() -> (mean: Float, max: Float) {
        waitForInFlightDraws()
        guard let tex = trailReadIsA ? trailTexA : trailTexB else { return (0, 0) }
        let w = tex.width
        let h = tex.height
        let count = w * h * 4
        var vals = [Float16](repeating: 0, count: count)
        vals.withUnsafeMutableBytes { raw in
            guard let base = raw.baseAddress else { return }
            tex.getBytes(
                base,
                bytesPerRow: w * 4 * MemoryLayout<Float16>.stride,
                from: MTLRegionMake2D(0, 0, w, h),
                mipmapLevel: 0
            )
        }
        var sum: Double = 0
        var mx: Float = 0
        for i in stride(from: 3, to: count, by: 4) {
            let a = Float(vals[i])
            sum += Double(a)
            if a > mx { mx = a }
        }
        return (Float(sum / Double(w * h)), mx)
    }

    /// Marks the moment a click selection was applied so the white click ring fades out ~1 s later.
    func noteClick(at ns: UInt64 = monotonicNowNs()) {
        stateLock.lock()
        _clickTimeNs = ns
        stateLock.unlock()
    }

    func clearClick() {
        stateLock.lock()
        _clickTimeNs = 0
        stateLock.unlock()
    }

    private func currentRingAlpha(nowNs: UInt64) -> Float {
        stateLock.lock()
        let clickNs = _clickTimeNs
        stateLock.unlock()
        guard clickNs != 0, nowNs >= clickNs else { return 0.0 }
        let elapsed = Double(nowNs - clickNs) / 1_000_000_000.0
        // Hold full brightness for 0.25 s, then fade smoothly to 0 by 1.1 s.
        if elapsed <= 0.25 { return 1.0 }
        if elapsed >= 1.10 { return 0.0 }
        return Float(1.0 - (elapsed - 0.25) / 0.85)
    }

    func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {}

    func draw(in view: MTKView) {
        let nowNs = monotonicNowNs()
        if lastDrawNs != 0 && nowNs > lastDrawNs {
            let dtMs = Double(nowNs - lastDrawNs) / 1_000_000.0
            displayFrameMsStats.add(dtMs)
        }
        lastDrawNs = nowNs

        guard let drawable = view.currentDrawable,
              let rpd = view.currentRenderPassDescriptor
        else { return }

        let viewW = max(1.0, Double(view.drawableSize.width))
        let viewH = max(1.0, Double(view.drawableSize.height))
        let frame = displayedFrameSlot.get()
        let overlay = latestOverlaySlot.get()

        if let overlay = overlay {
            if nowNs >= overlay.captureNs {
                overlayAgeMsStats.add(Double(nowNs - overlay.captureNs) / 1_000_000.0)
            }
            stateLock.lock()
            _displayedMeta = DisplayedOverlayMeta(
                frameId: overlay.frameId,
                srcWidth: overlay.srcWidth,
                srcHeight: overlay.srcHeight,
                mirrored: overlay.mirrored
            )
            stateLock.unlock()
        }

        var camTexture: MTLTexture = fallbackRGBA
        var cvMetalTex: CVMetalTexture?
        if let frame = frame, let cache = textureCache {
            let w = CVPixelBufferGetWidth(frame.pixelBuffer)
            let h = CVPixelBufferGetHeight(frame.pixelBuffer)
            var outTex: CVMetalTexture?
            let status = CVMetalTextureCacheCreateTextureFromImage(
                kCFAllocatorDefault,
                cache,
                frame.pixelBuffer,
                nil,
                .bgra8Unorm,
                w,
                h,
                0,
                &outTex
            )
            if status == kCVReturnSuccess, let t = outTex, let mtl = CVMetalTextureGetTexture(t) {
                cvMetalTex = t
                camTexture = mtl
            }
            CVMetalTextureCacheFlush(cache, 0)
        }
        let curProg = self.program
        // `cvMetalTex` is retained inside `cmd.addCompletedHandler` until GPU completion.
        _ = encodeDraw(
            renderPassDescriptor: rpd,
            drawable: drawable,
            viewWidth: viewW,
            viewHeight: viewH,
            cameraTexture: camTexture,
            retainedCameraTexture: cvMetalTex,
            cameraWidth: frame?.srcWidth ?? overlay?.srcWidth ?? 1,
            cameraHeight: frame?.srcHeight ?? overlay?.srcHeight ?? 1,
            mirrored: frame?.mirrored ?? overlay?.mirrored ?? true,
            overlay: overlay,
            program: curProg,
            ringAlpha: currentRingAlpha(nowNs: nowNs),
            nowNs: nowNs,
            waitUntilCompleted: false
        )
    }

    /// Runs the exact same Metal Catmull-Rom shader offscreen into a `bgra8Unorm` texture and
    /// optionally reads back a `CGImage` (for `--selftest --snapshot`).
    /// Returns `(submitted, image)` so callers never count aborted draws.
    ///
    /// When `viewMode` or `blend` are omitted, uses the renderer's currently applied Rust
    /// `VisualProgram` directly.
    @discardableResult
    func renderOffscreen(
        cameraBuffer: CVPixelBuffer,
        overlay: OverlaySnapshot,
        viewMode: MirrorViewMode? = nil,
        blend: Float? = nil,
        outputWidth: Int,
        outputHeight: Int,
        readbackImage: Bool,
        ringAlpha: Float = 1.0,
        nowNsOverride: UInt64? = nil
    ) -> (submitted: Bool, image: CGImage?) {
        let nowNs = nowNsOverride ?? monotonicNowNs()
        if lastDrawNs != 0 && nowNs > lastDrawNs {
            let dtMs = Double(nowNs - lastDrawNs) / 1_000_000.0
            displayFrameMsStats.add(dtMs)
        }
        lastDrawNs = nowNs
        if nowNs >= overlay.captureNs {
            overlayAgeMsStats.add(Double(nowNs - overlay.captureNs) / 1_000_000.0)
        }
        stateLock.lock()
        _displayedMeta = DisplayedOverlayMeta(
            frameId: overlay.frameId,
            srcWidth: overlay.srcWidth,
            srcHeight: overlay.srcHeight,
            mirrored: overlay.mirrored
        )
        stateLock.unlock()

        if offscreenTarget == nil
            || offscreenTarget!.width != outputWidth
            || offscreenTarget!.height != outputHeight
        {
            let desc = MTLTextureDescriptor.texture2DDescriptor(
                pixelFormat: .bgra8Unorm,
                width: outputWidth,
                height: outputHeight,
                mipmapped: false
            )
            desc.usage = [.renderTarget, .shaderRead]
            desc.storageMode = .shared
            offscreenTarget = device.makeTexture(descriptor: desc)
        }
        guard let target = offscreenTarget else { return (false, nil) }

        let rpd = MTLRenderPassDescriptor()
        rpd.colorAttachments[0].texture = target
        rpd.colorAttachments[0].loadAction = .clear
        rpd.colorAttachments[0].clearColor = MTLClearColorMake(0.06, 0.06, 0.07, 1.0)
        rpd.colorAttachments[0].storeAction = .store

        var camTexture: MTLTexture = fallbackRGBA
        var cvMetalTex: CVMetalTexture?
        if let cache = textureCache {
            let w = CVPixelBufferGetWidth(cameraBuffer)
            let h = CVPixelBufferGetHeight(cameraBuffer)
            var outTex: CVMetalTexture?
            let status = CVMetalTextureCacheCreateTextureFromImage(
                kCFAllocatorDefault,
                cache,
                cameraBuffer,
                nil,
                .bgra8Unorm,
                w,
                h,
                0,
                &outTex
            )
            if status == kCVReturnSuccess, let t = outTex, let mtl = CVMetalTextureGetTexture(t) {
                cvMetalTex = t
                camTexture = mtl
            }
            CVMetalTextureCacheFlush(cache, 0)
        }

        var effProgram = self.program
        if let vm = viewMode { effProgram.viewMode = vm }
        if let b = blend { effProgram.blend = b }

        let submitted = encodeDraw(
            renderPassDescriptor: rpd,
            drawable: nil,
            viewWidth: Double(outputWidth),
            viewHeight: Double(outputHeight),
            cameraTexture: camTexture,
            retainedCameraTexture: cvMetalTex,
            cameraWidth: overlay.srcWidth,
            cameraHeight: overlay.srcHeight,
            mirrored: overlay.mirrored,
            overlay: overlay,
            program: effProgram,
            ringAlpha: ringAlpha,
            nowNs: nowNs,
            waitUntilCompleted: readbackImage
        )
        guard submitted else { return (false, nil) }
        guard readbackImage else { return (true, nil) }

        let bytesPerRow = outputWidth * 4
        var bytes = [UInt8](repeating: 0, count: bytesPerRow * outputHeight)
        target.getBytes(
            &bytes,
            bytesPerRow: bytesPerRow,
            from: MTLRegionMake2D(0, 0, outputWidth, outputHeight),
            mipmapLevel: 0
        )
        let data = Data(bytes)
        guard let provider = CGDataProvider(data: data as CFData) else { return (true, nil) }
        let colorSpace = CGColorSpaceCreateDeviceRGB()
        let bitmapInfo = CGBitmapInfo.byteOrder32Little.rawValue | CGImageAlphaInfo.premultipliedFirst.rawValue
        let cg = CGImage(
            width: outputWidth,
            height: outputHeight,
            bitsPerComponent: 8,
            bitsPerPixel: 32,
            bytesPerRow: bytesPerRow,
            space: colorSpace,
            bitmapInfo: CGBitmapInfo(rawValue: bitmapInfo),
            provider: provider,
            decode: nil,
            shouldInterpolate: false,
            intent: .defaultIntent
        )
        return (true, cg)
    }

    private func ensureTrailTextures() -> Bool {
        if trailTexA != nil && trailTexB != nil { return true }
        let desc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rgba16Float,
            width: Self.trailWidth,
            height: Self.trailHeight,
            mipmapped: false
        )
        desc.usage = [.shaderRead, .shaderWrite]
        desc.storageMode = .shared
        guard let a = device.makeTexture(descriptor: desc),
              let b = device.makeTexture(descriptor: desc)
        else { return false }
        trailTexA = a
        trailTexB = b
        trailReadIsA = true
        return true
    }

    private func ensureParticleBuffer() -> Bool {
        if particleBuffer != nil { return true }
        let byteLen = Self.particleCount * MemoryLayout<ParticleState>.stride
        guard let buf = device.makeBuffer(length: byteLen, options: .storageModeShared) else {
            return false
        }
        particleBuffer = buf
        return true
    }

    private func encodeDraw(
        renderPassDescriptor: MTLRenderPassDescriptor,
        drawable: CAMetalDrawable?,
        viewWidth: Double,
        viewHeight: Double,
        cameraTexture: MTLTexture,
        retainedCameraTexture: CVMetalTexture?,
        cameraWidth: Int,
        cameraHeight: Int,
        mirrored: Bool,
        overlay: OverlaySnapshot?,
        program: MirrorProgramSnapshot,
        ringAlpha: Float,
        nowNs: UInt64,
        waitUntilCompleted: Bool
    ) -> Bool {
        if let overlay = overlay {
            uploadOverlayIfNeeded(overlay)
        }

        let drawRect = computeFitDrawRect(
            viewWidth: viewWidth,
            viewHeight: viewHeight,
            imgWidth: Double(max(1, cameraWidth)),
            imgHeight: Double(max(1, cameraHeight))
        )

        let wp = Float(max(1, overlay?.widthPatches ?? 1))
        let hp = Float(max(1, overlay?.heightPatches ?? 1))
        // Use the clicked grid's normalized UV directly so a mixed-grid click never divides an
        // old patch index by a newer, narrower grid's width.
        let selU: Float = overlay?.selectedU ?? 0.5
        let selV: Float = overlay?.selectedV ?? 0.5
        let gridKey: String? = overlay.map { "\($0.heightPatches)x\($0.widthPatches)" }

        stateLock.lock()
        let reduceMotionActive = _reduceMotion
        let needReset = _trailsNeedReset
        _trailsNeedReset = false
        let needParticleReset = _particlesNeedReset
        _particlesNeedReset = false
        let activeDetailEpoch = _activeDetailEpoch
        let activeMotionEpoch = _activeMotionEpoch
        stateLock.unlock()

        let viewMode = program.viewMode
        let blend = program.blend
        let trailsOn = program.trailsEnabled && !reduceMotionActive
        let particlesOn = program.particlesEnabled && !reduceMotionActive
        let trailHalfLifeSec = max(0.10, Double(program.trailsHalfLifeS))
        let trailTintVec = program.trailsTint.shaderVec4()
        let particleTintVec = program.particlesTint.shaderVec4()

        guard let cmd = commandQueue.makeCommandBuffer() else {
            stateLock.lock()
            _renderErrorCount &+= 1
            _lifetimeRenderErrorCount &+= 1
            _lastRenderError = "failed to create Metal command buffer"
            stateLock.unlock()
            return false
        }

        // Trails update pass: runs ONLY when Trails are enabled (zero GPU work while off).
        // Clears history (decay = 0) on toggle, effectGeneration change, grid change, or >0.5 s
        // display gap, while keeping `lastInjectedTrailKey = (frameId, effectGeneration)` across
        // gaps so a frozen overlay never re-lights after a pause.
        var activeTrailTex: MTLTexture = fallbackRGBA
        var hasTrailsFlag: UInt32 = 0
        if trailsOn && overlay != nil && semanticTex != nil && ensureTrailTextures(),
           let texA = trailTexA, let texB = trailTexB,
           let ov = overlay
        {
            let curGrid = (ov.heightPatches, ov.widthPatches)
            let rawDtSec: Double = (lastTrailTickNs != 0 && nowNs > lastTrailTickNs)
                ? Double(nowNs - lastTrailTickNs) / 1_000_000_000.0
                : 0.0
            let genChanged = (lastTrailGeneration != ov.effectGeneration)
            let gridChanged = (curGrid != trailGrid)
            let timeGap = (rawDtSec > 0.5)
            let clearHistory = needReset || genChanged || gridChanged || timeGap
            let decay: Float
            if clearHistory {
                decay = 0.0
                trailGrid = curGrid
                lastTrailGeneration = ov.effectGeneration
            } else {
                let dtClamped = min(rawDtSec, 0.05)
                decay = dtClamped > 0.0 ? Float(exp2(-dtClamped / trailHalfLifeSec)) : 1.0
            }
            lastTrailTickNs = nowNs

            let key = (frameId: ov.frameId, generation: ov.effectGeneration)
            let isNewFrameOrGen: Bool = {
                guard let prev = lastInjectedTrailKey else { return true }
                return prev.frameId != key.frameId || prev.generation != key.generation
            }()
            var mode: UInt32 = 0
            if isNewFrameOrGen {
                if ov.hasQuery && simTex != nil {
                    mode = 1
                } else if ov.hasFeatureChange && changeTex != nil {
                    mode = 2
                }
                lastInjectedTrailKey = key
            }

            let readTex = trailReadIsA ? texA : texB
            let writeTex = trailReadIsA ? texB : texA
            if let cenc = cmd.makeComputeCommandEncoder() {
                var tu = TrailUpdateUniforms(trailTint: trailTintVec, decay: decay, mode: mode)
                cenc.setComputePipelineState(trailPipeline)
                cenc.setBytes(&tu, length: MemoryLayout<TrailUpdateUniforms>.stride, index: 0)
                cenc.setTexture(readTex, index: 0)
                cenc.setTexture(writeTex, index: 1)
                cenc.setTexture(semanticTex ?? fallbackRGBA, index: 2)
                cenc.setTexture(simTex ?? fallbackR8, index: 3)
                cenc.setTexture(changeTex ?? fallbackR8, index: 4)
                let tg = MTLSize(width: 8, height: 8, depth: 1)
                let grid = MTLSize(
                    width: (Self.trailWidth + tg.width - 1) / tg.width,
                    height: (Self.trailHeight + tg.height - 1) / tg.height,
                    depth: 1
                )
                cenc.dispatchThreadgroups(grid, threadsPerThreadgroup: tg)
                cenc.endEncoding()
                trailReadIsA.toggle()
                activeTrailTex = writeTex
                hasTrailsFlag = 1
            }
        } else if !trailsOn {
            lastTrailTickNs = 0
            lastTrailGeneration = 0
            trailGrid = (0, 0)
        }

        // Particles compute pass: runs ONLY when Particles are enabled AND a click query is
        // active (`ov.hasQuery == true && simTex != nil`), incurring zero GPU allocation or
        // compute/draw work while off or unselected. Resets deterministically on toggle,
        // `effectGeneration` change, grid change, >0.5 s pause, or fresh click activation.
        var drawParticles = false
        if particlesOn && viewMode != .camera,
           let ov = overlay, ov.hasQuery, let curSimTex = simTex, semanticTex != nil,
           ensureParticleBuffer(), let pbuf = particleBuffer
        {
            let curGrid = (ov.heightPatches, ov.widthPatches)
            let rawDtSec: Double = (lastParticleTickNs != 0 && nowNs > lastParticleTickNs)
                ? Double(nowNs - lastParticleTickNs) / 1_000_000_000.0
                : 0.0
            let genChanged = (lastParticleGeneration != ov.effectGeneration)
            let gridChanged = (curGrid != particleGrid)
            let timeGap = (rawDtSec > 0.5)
            let doReset = needParticleReset || !particlesWereActive || genChanged || gridChanged || timeGap
            let dtClamped: Float = doReset ? 0.0 : Float(min(rawDtSec, 0.05))
            if doReset {
                particleGrid = curGrid
                lastParticleGeneration = ov.effectGeneration
            }
            lastParticleTickNs = nowNs
            particlesWereActive = true

            var activeDetailTex: MTLTexture = fallbackRG32F
            var hasDetailFlag: UInt32 = 0
            let detailPull = max(0.0, min(1.0, program.particleDetailPull))
            if detailPull > 0.001, let detail = latestDetailSlot.get() {
                let skewNs: Int64 = (ov.captureNs >= detail.captureNs)
                    ? Int64(clamping: ov.captureNs - detail.captureNs)
                    : Int64(clamping: detail.captureNs - ov.captureNs)
                let epochOk = (activeDetailEpoch == 0 || detail.epoch == activeDetailEpoch)
                let dimsOk = (detail.srcWidth == ov.srcWidth && detail.srcHeight == ov.srcHeight)
                let skewOk = (skewNs <= Self.maxDetailSkewNs)
                let lenOk = (detail.fieldW > 0 && detail.fieldH > 0 && detail.gradXY.count == detail.fieldW * detail.fieldH * 2)
                if epochOk && dimsOk && skewOk && lenOk {
                    if let tex = uploadDetailFieldIfNeeded(detail) {
                        activeDetailTex = tex
                        hasDetailFlag = 1
                        detailSkewMsStats.add(Double(skewNs) / 1_000_000.0)
                        stateLock.lock()
                        _detailBoundDrawCount &+= 1
                        stateLock.unlock()
                    }
                } else {
                    stateLock.lock()
                    _detailRejectedStaleCount &+= 1
                    stateLock.unlock()
                }
            }

            // Composable cumulative in-region motion carry:
            // - On particle reset, anchor the baseline to any already-published snapshot for this
            //   `(activeMotionEpoch, ov.effectGeneration)` so a pre-reset delta is NEVER replayed.
            // - On normal ticks with `motionCarryWeight > 0`, compute `delta = cum - appliedCum`
            //   once per newer `motionSeq` so missed display ticks compose automatically while
            //   repeated 60 Hz draws apply 0. Stale snapshots (>250 ms old or skew) advance the
            //   baseline without applying so they cannot replay later.
            let motionCarryWeight = max(0.0, min(1.0, program.particleMotionCarry))
            var motionCarryDelta = SIMD2<Float>(0, 0)
            var hasMotionCarryFlag: UInt32 = 0
            if doReset {
                appliedMotionEpoch = activeMotionEpoch
                appliedMotionGen = ov.effectGeneration
                if let snap = latestMotionSlot.get(),
                   snap.motionEpoch == activeMotionEpoch,
                   snap.effectGeneration == ov.effectGeneration
                {
                    appliedMotionTrackId = snap.trackId
                    lastAppliedMotionSeq = snap.motionSeq
                    appliedCumDu = snap.cumDu
                    appliedCumDv = snap.cumDv
                } else {
                    appliedMotionTrackId = 0
                    lastAppliedMotionSeq = 0
                    appliedCumDu = 0.0
                    appliedCumDv = 0.0
                }
            } else if motionCarryWeight > 0.001 {
                if appliedMotionEpoch != activeMotionEpoch || appliedMotionGen != ov.effectGeneration {
                    appliedMotionEpoch = activeMotionEpoch
                    appliedMotionGen = ov.effectGeneration
                    appliedMotionTrackId = 0
                    lastAppliedMotionSeq = 0
                    appliedCumDu = 0.0
                    appliedCumDv = 0.0
                }
                if let snap = latestMotionSlot.get() {
                    if snap.motionEpoch != activeMotionEpoch
                        || snap.effectGeneration != ov.effectGeneration
                        || (appliedMotionTrackId != 0 && snap.trackId < appliedMotionTrackId)
                    {
                        stateLock.lock()
                        _motionRejectedStaleCount &+= 1
                        stateLock.unlock()
                    } else {
                        // A new `trackId` means LiftFeat crossed a discontinuity (gap > 250 ms or
                        // geometry change) and restarted cumulative totals from 0. Start a fresh
                        // baseline so a missed pre-gap delta can never merge with post-gap motion.
                        if snap.trackId > appliedMotionTrackId {
                            appliedMotionTrackId = snap.trackId
                            lastAppliedMotionSeq = 0
                            appliedCumDu = 0.0
                            appliedCumDv = 0.0
                        }
                        if snap.motionSeq <= lastAppliedMotionSeq {
                            stateLock.lock()
                            _motionSkippedDupCount &+= 1
                            stateLock.unlock()
                        } else {
                            let ageNs: UInt64 = nowNs > snap.captureNs ? (nowNs - snap.captureNs) : 0
                            let skewNs: Int64 = (ov.captureNs >= snap.captureNs)
                                ? Int64(clamping: ov.captureNs - snap.captureNs)
                                : Int64(clamping: snap.captureNs - ov.captureNs)
                            let rawDu = snap.cumDu - appliedCumDu
                            let rawDv = snap.cumDv - appliedCumDv
                            lastAppliedMotionSeq = snap.motionSeq
                            appliedCumDu = snap.cumDu
                            appliedCumDv = snap.cumDv
                            if ageNs <= Self.maxMotionAgeNs && skewNs <= Self.maxDetailSkewNs && rawDu.isFinite && rawDv.isFinite {
                                var dU = Float(rawDu)
                                var dV = Float(rawDv)
                                let mag = hypot(dU, dV)
                                if mag > Self.maxComposedMotionDeltaUV && mag > 1e-6 {
                                    let s = Self.maxComposedMotionDeltaUV / mag
                                    dU *= s
                                    dV *= s
                                }
                                if abs(dU) > 1e-6 || abs(dV) > 1e-6 {
                                    motionCarryDelta = SIMD2<Float>(dU, dV)
                                    hasMotionCarryFlag = 1
                                    stateLock.lock()
                                    _motionAppliedCount &+= 1
                                    _motionAppliedDeltaSumU += Double(dU)
                                    _motionAppliedDeltaSumV += Double(dV)
                                    stateLock.unlock()
                                }
                            } else {
                                stateLock.lock()
                                _motionRejectedStaleCount &+= 1
                                stateLock.unlock()
                            }
                        }
                    }
                }
            }

            if let cenc = cmd.makeComputeCommandEncoder() {
                var pu = ParticleUpdateUniforms(
                    dt: dtClamped,
                    peakSim: ov.peakSim,
                    simFloor: Self.particlePeakSimFloor,
                    maxStep: Self.particleMaxStepUV,
                    count: UInt32(Self.particleCount),
                    reset: doReset ? 1 : 0,
                    hasQuery: 1,
                    seedSalt: UInt32(truncatingIfNeeded: ov.effectGeneration &* 2_654_435_761),
                    detailPull: detailPull,
                    hasDetailField: hasDetailFlag,
                    motionCarryWeight: motionCarryWeight,
                    hasMotionCarry: hasMotionCarryFlag,
                    motionCarryDelta: motionCarryDelta
                )
                cenc.setComputePipelineState(particleUpdatePipeline)
                cenc.setBytes(&pu, length: MemoryLayout<ParticleUpdateUniforms>.stride, index: 0)
                cenc.setBuffer(pbuf, offset: 0, index: 1)
                cenc.setTexture(curSimTex, index: 0)
                cenc.setTexture(activeDetailTex, index: 1)
                let tg = MTLSize(width: 64, height: 1, depth: 1)
                let grid = MTLSize(width: (Self.particleCount + 63) / 64, height: 1, depth: 1)
                cenc.dispatchThreadgroups(grid, threadsPerThreadgroup: tg)
                cenc.endEncoding()
                drawParticles = true
            }
        } else {
            particlesWereActive = false
            lastParticleTickNs = 0
            if !particlesOn {
                lastParticleGeneration = 0
                particleGrid = (0, 0)
            }
        }

        var uniforms = MirrorUniforms(
            drawRect: drawRect,
            patchGrid: SIMD2<Float>(wp, hp),
            selectedUV: SIMD2<Float>(selU, selV),
            blend: blend,
            viewMode: viewMode.rawValue,
            mirrored: mirrored ? 1 : 0,
            hasOverlay: (overlay != nil && semanticTex != nil) ? 1 : 0,
            hasQuery: (overlay?.hasQuery == true && simTex != nil) ? 1 : 0,
            ringAlpha: ringAlpha,
            hasTrails: hasTrailsFlag,
            trailIntensity: program.trailsIntensity,
            hasChange: (overlay?.hasFeatureChange == true && changeTex != nil) ? 1 : 0,
            dimBackground: program.dimBackground
        )

        guard let enc = cmd.makeRenderCommandEncoder(descriptor: renderPassDescriptor) else {
            stateLock.lock()
            _renderErrorCount &+= 1
            _lifetimeRenderErrorCount &+= 1
            _lastRenderError = "failed to create Metal render encoder"
            stateLock.unlock()
            return false
        }
        enc.setRenderPipelineState(pipeline)
        enc.setFragmentBytes(&uniforms, length: MemoryLayout<MirrorUniforms>.stride, index: 0)
        enc.setFragmentTexture(cameraTexture, index: 0)
        enc.setFragmentTexture(semanticTex ?? fallbackRGBA, index: 1)
        enc.setFragmentTexture(simTex ?? fallbackR8, index: 2)
        enc.setFragmentTexture(activeTrailTex, index: 3)
        enc.setFragmentTexture(changeTex ?? fallbackR8, index: 4)
        enc.drawPrimitives(type: .triangleStrip, vertexStart: 0, vertexCount: 4)

        if drawParticles, let pbuf = particleBuffer {
            var pdu = ParticleDrawUniforms(
                drawRect: drawRect,
                particleTint: particleTintVec,
                viewportSize: SIMD2<Float>(Float(viewWidth), Float(viewHeight)),
                mirrored: mirrored ? 1 : 0,
                baseRadiusPx: max(3.0, Float(min(viewWidth, viewHeight)) * 0.0062)
            )
            enc.setRenderPipelineState(particleRenderPipeline)
            enc.setVertexBytes(&pdu, length: MemoryLayout<ParticleDrawUniforms>.stride, index: 0)
            enc.setVertexBuffer(pbuf, offset: 0, index: 1)
            enc.setVertexTexture(semanticTex ?? fallbackRGBA, index: 0)
            enc.drawPrimitives(
                type: .triangleStrip,
                vertexStart: 0,
                vertexCount: 4,
                instanceCount: Self.particleCount
            )
        }
        enc.endEncoding()

        let hasDrawable = (drawable != nil)
        if let drawable = drawable {
            drawable.addPresentedHandler { [weak self] presented in
                let ts = presented.presentedTime > 0 ? presented.presentedTime : CACurrentMediaTime()
                self?.recordPresentedTimestamp(ts)
            }
            cmd.present(drawable)
        }
        let group = inFlightDraws
        let keepCV = retainedCameraTexture
        stateLock.lock()
        _submittedDrawCount &+= 1
        stateLock.unlock()
        group.enter()
        cmd.addCompletedHandler { [weak self] buffer in
            // Keep CVMetalTexture (and its backing IOSurface) alive until GPU execution finishes.
            _ = keepCV
            if let self = self {
                if buffer.status == .completed && buffer.gpuEndTime > buffer.gpuStartTime {
                    self.gpuDrawMsStats.add((buffer.gpuEndTime - buffer.gpuStartTime) * 1000.0)
                }
                if !hasDrawable && buffer.status == .completed {
                    // For offscreen draws (no CAMetalDrawable), track actual GPU completion
                    // timestamps separately from CPU draw-start intervals to expose GPU queue
                    // stalls caused by concurrent MLX work.
                    let ts = buffer.gpuEndTime > 0 ? buffer.gpuEndTime : CACurrentMediaTime()
                    self.recordPresentedTimestamp(ts)
                }
                self.stateLock.lock()
                if buffer.status == .completed {
                    self._completedRenderCount &+= 1
                    if let key = gridKey {
                        self._completedByGrid[key, default: 0] &+= 1
                    }
                } else {
                    self._renderErrorCount &+= 1
                    self._lifetimeRenderErrorCount &+= 1
                    self._lastRenderError = buffer.error?.localizedDescription
                        ?? "MTLCommandBuffer failed with status \(buffer.status.rawValue)"
                }
                self.stateLock.unlock()
            }
            group.leave()
        }
        cmd.commit()
        if waitUntilCompleted {
            cmd.waitUntilCompleted()
        }
        return true
    }

    /// Allocates fresh immutable tiny textures (`wp × hp`, ~4 KB RGBA8 + ~1 KB R8) on each new
    /// overlay revision so earlier in-flight GPU draws never race with CPU `.replace(...)` calls.
    private func uploadOverlayIfNeeded(_ overlay: OverlaySnapshot) {
        guard overlay.revision != lastUploadedRevision else { return }
        let wp = overlay.widthPatches
        let hp = overlay.heightPatches
        guard wp > 0, hp > 0, overlay.rgb.count == wp * hp * 3 else { return }

        let n = wp * hp
        if rgbaScratch.count != n * 4 {
            rgbaScratch = [UInt8](repeating: 255, count: n * 4)
        }
        overlay.rgb.withUnsafeBufferPointer { src in
            rgbaScratch.withUnsafeMutableBufferPointer { dst in
                for i in 0..<n {
                    dst[i * 4] = src[i * 3]
                    dst[i * 4 + 1] = src[i * 3 + 1]
                    dst[i * 4 + 2] = src[i * 3 + 2]
                    dst[i * 4 + 3] = 255
                }
            }
        }

        let semDesc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rgba8Unorm, width: wp, height: hp, mipmapped: false
        )
        semDesc.usage = [.shaderRead]
        guard let newSem = device.makeTexture(descriptor: semDesc) else { return }
        newSem.replace(
            region: MTLRegionMake2D(0, 0, wp, hp),
            mipmapLevel: 0,
            withBytes: rgbaScratch,
            bytesPerRow: wp * 4
        )
        semanticTex = newSem

        if overlay.hasQuery && overlay.similarity.count == n {
            let simDesc = MTLTextureDescriptor.texture2DDescriptor(
                pixelFormat: .r8Unorm, width: wp, height: hp, mipmapped: false
            )
            simDesc.usage = [.shaderRead]
            if let newSim = device.makeTexture(descriptor: simDesc) {
                newSim.replace(
                    region: MTLRegionMake2D(0, 0, wp, hp),
                    mipmapLevel: 0,
                    withBytes: overlay.similarity,
                    bytesPerRow: wp
                )
                simTex = newSim
            }
        } else {
            simTex = nil
        }

        if overlay.hasFeatureChange && overlay.featureChange.count == n {
            let chDesc = MTLTextureDescriptor.texture2DDescriptor(
                pixelFormat: .r8Unorm, width: wp, height: hp, mipmapped: false
            )
            chDesc.usage = [.shaderRead]
            if let newCh = device.makeTexture(descriptor: chDesc) {
                newCh.replace(
                    region: MTLRegionMake2D(0, 0, wp, hp),
                    mipmapLevel: 0,
                    withBytes: overlay.featureChange,
                    bytesPerRow: wp
                )
                changeTex = newCh
            }
        } else {
            changeTex = nil
        }
        lastUploadedRevision = overlay.revision
    }

    /// Allocates a fresh tiny immutable `RG32Float` texture (`fieldW × fieldH`, ~38 KB) on each
    /// new LiftFeat detail revision so in-flight GPU draws never race with CPU uploads.
    private func uploadDetailFieldIfNeeded(_ detail: DetailFieldSnapshot) -> MTLTexture? {
        if detail.revision == lastUploadedDetailRevision, let existing = detailGradTex {
            return existing
        }
        guard detail.fieldW > 0, detail.fieldH > 0,
              detail.gradXY.count == detail.fieldW * detail.fieldH * 2
        else { return nil }
        let desc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rg32Float, width: detail.fieldW, height: detail.fieldH, mipmapped: false
        )
        desc.usage = [.shaderRead]
        guard let tex = device.makeTexture(descriptor: desc) else { return nil }
        detail.gradXY.withUnsafeBytes { raw in
            guard let base = raw.baseAddress else { return }
            tex.replace(
                region: MTLRegionMake2D(0, 0, detail.fieldW, detail.fieldH),
                mipmapLevel: 0,
                withBytes: base,
                bytesPerRow: detail.fieldW * 2 * MemoryLayout<Float>.stride
            )
        }
        detailGradTex = tex
        lastUploadedDetailRevision = detail.revision
        return tex
    }

    /// Exact aspect-fit rectangle in normalized view coordinates `[0, 1]^2`, matching
    /// `DisplayTransform::view_to_uv` (`BARZ_MIRROR_FIT`) in `apps/mirror/core/src/state.rs`.
    private func computeFitDrawRect(
        viewWidth: Double,
        viewHeight: Double,
        imgWidth: Double,
        imgHeight: Double
    ) -> SIMD4<Float> {
        let sx = viewWidth / imgWidth
        let sy = viewHeight / imgHeight
        let scale = min(sx, sy)
        let drawnW = imgWidth * scale
        let drawnH = imgHeight * scale
        let ox = (viewWidth - drawnW) * 0.5
        let oy = (viewHeight - drawnH) * 0.5
        return SIMD4<Float>(
            Float(ox / viewWidth),
            Float(oy / viewHeight),
            Float(drawnW / viewWidth),
            Float(drawnH / viewHeight)
        )
    }
}

/// Writes a `CGImage` to disk as PNG (used only by CLI `--selftest --snapshot`).
func writePNG(_ image: CGImage, to url: URL) -> Bool {
    guard let dest = CGImageDestinationCreateWithURL(
        url as CFURL, UTType.png.identifier as CFString, 1, nil
    ) else { return false }
    CGImageDestinationAddImage(dest, image, nil)
    return CGImageDestinationFinalize(dest)
}

/// `MTKView` subclass forwarding mouse clicks in top-left view coordinates.
final class ClickableMTKView: MTKView {
    var onClick: ((Double, Double, Double, Double) -> Void)?

    override func mouseDown(with event: NSEvent) {
        let p = convert(event.locationInWindow, from: nil)
        let w = Double(bounds.width)
        let h = Double(bounds.height)
        guard w > 0, h > 0 else { return }
        // Convert AppKit bottom-left origin to top-left origin matching DisplayTransform.
        let topLeftY = h - Double(p.y)
        onClick?(Double(p.x), topLeftY, w, h)
    }
}

struct MirrorMetalView: NSViewRepresentable {
    let renderer: MirrorRenderer
    let onClick: (Double, Double, Double, Double) -> Void

    func makeNSView(context: Context) -> ClickableMTKView {
        let view = ClickableMTKView(frame: .zero, device: renderer.device)
        view.colorPixelFormat = .bgra8Unorm
        view.clearColor = MTLClearColorMake(0.06, 0.06, 0.07, 1.0)
        view.preferredFramesPerSecond = 60
        view.isPaused = false
        view.enableSetNeedsDisplay = false
        view.delegate = renderer
        view.onClick = onClick
        return view
    }

    func updateNSView(_ nsView: ClickableMTKView, context: Context) {
        nsView.onClick = onClick
    }
}
