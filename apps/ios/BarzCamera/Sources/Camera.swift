// The back camera as upright 480 by 640 frames: small on purpose. It is LiftFeat's size
// turned on its side, so a frame is followed without resampling, and the photo is one of
// these frames, so what is followed is what was photographed.
import AVFoundation
import CoreGraphics

final class Camera: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate {
    let session = AVCaptureSession()
    private let queue = DispatchQueue(label: "barz.camera")
    private let lock = NSLock()
    private var newest: RGBImage?
    /// Launched with --photo IMAGE, the app takes that file in Documents for every frame
    /// the camera gives: the screen can then be driven on a known picture wherever the
    /// phone happens to point (scripts/ios/app.sh screens). The preview stays the camera's.
    private let standIn: RGBImage? = {
        let arguments = CommandLine.arguments
        guard let at = arguments.firstIndex(of: "--photo"), arguments.count > at + 1 else { return nil }
        return RGBImage(file: Files.documents.appendingPathComponent(arguments[at + 1]))
    }()

    /// The newest frame, if the camera has given one.
    var latest: RGBImage? {
        if let standIn { return standIn }
        lock.lock()
        defer { lock.unlock() }
        return newest
    }

    /// Asks for the camera if it must, then starts it. `done` hears whether it started.
    func start(_ done: @escaping (Bool) -> Void) {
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
