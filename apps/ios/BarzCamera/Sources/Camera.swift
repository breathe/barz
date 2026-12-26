// The back camera as upright 480 by 640 frames: small on purpose. It is LiftFeat's size
// turned on its side, so a frame is followed without resampling, and the photo is one of
// these frames, so what is followed is what was photographed.
import AVFoundation
import CoreGraphics

/// Fixture mode selected by `--photo`: either the real back camera, a loaded list of
/// comma-separated stand-in frames, or an explicit load failure (never falling back to live).
enum StandInState {
    case liveCamera
    case loaded([RGBImage])
    case failed(String)
}

final class Camera: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate {
    let session = AVCaptureSession()
    private let queue = DispatchQueue(label: "barz.camera")
    private let lock = NSLock()
    private var newest: RGBImage?
    private var standInPosition = 0
    /// Launched with `--photo IMAGE[,IMAGE...]`, the app runs completely camera-free on
    /// those files in Documents (no capture permission request, no capture session). An
    /// unreadable or missing file fails clearly instead of falling back to the live camera.
    let standIn: StandInState

    override convenience init() {
        self.init(standIn: Self.loadStandIn(arguments: CommandLine.arguments, in: Files.documents))
    }

    init(standIn: StandInState) {
        self.standIn = standIn
        super.init()
    }

    static func loadStandIn(arguments: [String], in directory: URL) -> StandInState {
        guard let at = arguments.firstIndex(of: "--photo") else { return .liveCamera }
        guard arguments.count > at + 1 else { return .failed("missing image name after --photo") }
        let raw = arguments[at + 1]
        let names = raw.split(separator: ",", omittingEmptySubsequences: false).map {
            $0.trimmingCharacters(in: .whitespacesAndNewlines)
        }
        guard !names.isEmpty, names.allSatisfy({ !$0.isEmpty }) else {
            return .failed("empty image name in --photo \(raw.debugDescription)")
        }
        var images: [RGBImage] = []
        images.reserveCapacity(names.count)
        for name in names {
            let url = directory.appendingPathComponent(name)
            guard let img = RGBImage(file: url) else {
                return .failed("could not read --photo image \(name) in Documents")
            }
            images.append(img)
        }
        return .loaded(images)
    }

    var isStandIn: Bool {
        if case .liveCamera = standIn { return false }
        return true
    }

    var standInError: String? {
        if case .failed(let message) = standIn { return message }
        return nil
    }

    var standInCount: Int {
        if case .loaded(let frames) = standIn { return frames.count }
        return 0
    }

    var standInIndex: Int {
        lock.lock()
        defer { lock.unlock() }
        return standInPosition
    }

    /// The newest frame, if the camera has given one. Pure read: never advances stand-in frames.
    var latest: RGBImage? {
        lock.lock()
        defer { lock.unlock() }
        switch standIn {
        case .liveCamera: return newest
        case .loaded(let frames): return frames[standInPosition]
        case .failed: return nil
        }
    }

    /// Resets a stand-in sequence back to frame 0 and returns it.
    @discardableResult
    func resetStandIn() -> RGBImage? {
        lock.lock()
        defer { lock.unlock() }
        guard case .loaded(let frames) = standIn else { return nil }
        standInPosition = 0
        return frames[0]
    }

    /// Explicitly advances a multi-frame stand-in sequence by one frame, returning the new
    /// frame and its index, or nil when already at the last frame.
    func advanceStandIn() -> (image: RGBImage, index: Int)? {
        lock.lock()
        defer { lock.unlock() }
        guard case .loaded(let frames) = standIn, standInPosition + 1 < frames.count else { return nil }
        standInPosition += 1
        return (frames[standInPosition], standInPosition)
    }

    /// Asks for the camera if it must, then starts it. `done` hears whether it started.
    /// Bypassed completely when `--photo` stand-in mode is active.
    func start(_ done: @escaping (Bool) -> Void) {
        if isStandIn {
            done(standInError == nil)
            return
        }
        AVCaptureDevice.requestAccess(for: .video) { granted in
            guard granted else { return done(false) }
            self.queue.async { done(self.configure()) }
        }
    }

    private func configure() -> Bool {
        guard let device = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .back),
            let input = try? AVCaptureDeviceInput(device: device)
        else { return false }
        session.beginConfiguration()
        session.sessionPreset = .vga640x480
        guard session.canAddInput(input) else { return false }
        session.addInput(input)
        let output = AVCaptureVideoDataOutput()
        output.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA]
        output.alwaysDiscardsLateVideoFrames = true
        output.setSampleBufferDelegate(self, queue: queue)
        guard session.canAddOutput(output) else { return false }
        session.addOutput(output)
        // Upright frames: the sensor's are on their side.
        if let connection = output.connection(with: .video), connection.isVideoRotationAngleSupported(90) {
            connection.videoRotationAngle = 90
        }
        session.commitConfiguration()
        session.startRunning()
        return true
    }

    func captureOutput(_ output: AVCaptureOutput, didOutput buffer: CMSampleBuffer, from connection: AVCaptureConnection) {
        guard let pixels = CMSampleBufferGetImageBuffer(buffer) else { return }
        CVPixelBufferLockBaseAddress(pixels, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pixels, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(pixels) else { return }
        let (width, height) = (CVPixelBufferGetWidth(pixels), CVPixelBufferGetHeight(pixels))
        let stride = CVPixelBufferGetBytesPerRow(pixels)
        var rgb = [UInt8](repeating: 0, count: width * height * 3)
        rgb.withUnsafeMutableBufferPointer { out in
            for y in 0..<height {
                let row = base.advanced(by: y * stride).assumingMemoryBound(to: UInt8.self)
                var at = y * width * 3
                for x in 0..<width {
                    // BGRA to RGB.
                    out[at] = row[x * 4 + 2]
                    out[at + 1] = row[x * 4 + 1]
                    out[at + 2] = row[x * 4]
                    at += 3
                }
            }
        }
        let frame = RGBImage(width: width, height: height, rgb: rgb)
        lock.lock()
        newest = frame
        lock.unlock()
    }
}

extension RGBImage {
    /// The image for the screen.
    var cgImage: CGImage? {
        guard let provider = CGDataProvider(data: Data(rgb) as CFData) else { return nil }
        return CGImage(
            width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 24, bytesPerRow: width * 3,
            space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue),
            provider: provider, decode: nil, shouldInterpolate: true, intent: .defaultIntent)
    }

    /// An image file as RGB, drawn at its own size.
    init?(file: URL) {
        guard let source = CGImageSourceCreateWithURL(file as CFURL, nil),
            let image = CGImageSourceCreateImageAtIndex(source, 0, nil)
        else { return nil }
        let (width, height) = (image.width, image.height)
        var rgba = [UInt8](repeating: 0, count: width * height * 4)
        let drawn = rgba.withUnsafeMutableBytes { bytes -> Bool in
            guard
                let context = CGContext(
                    data: bytes.baseAddress, width: width, height: height, bitsPerComponent: 8, bytesPerRow: width * 4,
                    space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)
            else { return false }
            context.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))
            return true
        }
        guard drawn else { return nil }
        var rgb = [UInt8](repeating: 0, count: width * height * 3)
        for i in 0..<(width * height) {
            rgb[i * 3] = rgba[i * 4]
            rgb[i * 3 + 1] = rgba[i * 4 + 1]
            rgb[i * 3 + 2] = rgba[i * 4 + 2]
        }
        self.init(width: width, height: height, rgb: rgb)
    }
}
