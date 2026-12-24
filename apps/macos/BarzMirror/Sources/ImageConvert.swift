import Accelerate
import CoreGraphics
import CoreVideo
import Foundation
import ImageIO

/// Fast Accelerate `vImage` BGRA `CVPixelBuffer` -> shrunk RGB8 converter owned exclusively by
/// the serial inference worker thread (reuses scratch buffers so steady-state frames do zero
/// heap allocations).
final class FrameShrinker {
    private var scaledBGRA: [UInt8] = []
    private var rgbOut: [UInt8] = []
    private var tempBuffer: [UInt8] = []

    /// Shrinks a `kCVPixelFormatType_32BGRA` pixel buffer directly to `(targetWidth, targetHeight)`
    /// via `vImageScale_ARGB8888`, then converts BGRA -> RGB8 into a reused buffer.
    ///
    /// Releases the pixel buffer base-address lock before returning so the caller can drop the
    /// `CVPixelBuffer` reference before running DINOv3 inference.
    func shrinkBGRAtoRGB(_ pixelBuffer: CVPixelBuffer, targetWidth: Int, targetHeight: Int) -> [UInt8]? {
        CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }

        guard let base = CVPixelBufferGetBaseAddress(pixelBuffer) else { return nil }
        let srcW = CVPixelBufferGetWidth(pixelBuffer)
        let srcH = CVPixelBufferGetHeight(pixelBuffer)
        let srcStride = CVPixelBufferGetBytesPerRow(pixelBuffer)
        guard srcW > 0, srcH > 0, targetWidth > 0, targetHeight > 0 else { return nil }

        let bgraStride = targetWidth * 4
        let bgraBytes = bgraStride * targetHeight
        if scaledBGRA.count != bgraBytes {
            scaledBGRA = [UInt8](repeating: 0, count: bgraBytes)
        }
        let rgbStride = targetWidth * 3
        let rgbBytes = rgbStride * targetHeight
        if rgbOut.count != rgbBytes {
            rgbOut = [UInt8](repeating: 0, count: rgbBytes)
        }

        var srcBuf = vImage_Buffer(
            data: base,
            height: vImagePixelCount(srcH),
            width: vImagePixelCount(srcW),
            rowBytes: srcStride
        )

        let ok: Bool = scaledBGRA.withUnsafeMutableBytes { bgraPtr in
            var dstBGRA = vImage_Buffer(
                data: bgraPtr.baseAddress!,
                height: vImagePixelCount(targetHeight),
                width: vImagePixelCount(targetWidth),
                rowBytes: bgraStride
            )

            if srcW == targetWidth && srcH == targetHeight {
                // Direct row copy (handles padded CVPixelBuffer strides).
                for y in 0..<srcH {
                    memcpy(
                        bgraPtr.baseAddress!.advanced(by: y * bgraStride),
                        base.advanced(by: y * srcStride),
                        bgraStride
                    )
                }
            } else {
                // Fast hardware-accelerated vImage downscale matching DINOv3's linear/area resize.
                let flags = vImage_Flags(kvImageNoFlags)
                let needed = vImageScale_ARGB8888(&srcBuf, &dstBGRA, nil, flags | vImage_Flags(kvImageGetTempBufferSize))
                if needed < 0 { return false }
                if tempBuffer.count < needed {
                    tempBuffer = [UInt8](repeating: 0, count: needed)
                }
                let err = tempBuffer.withUnsafeMutableBytes { tmpPtr in
                    vImageScale_ARGB8888(&srcBuf, &dstBGRA, tmpPtr.baseAddress, flags)
                }
                if err != kvImageNoError { return false }
            }

            return rgbOut.withUnsafeMutableBytes { rgbPtr in
                var dstRGB = vImage_Buffer(
                    data: rgbPtr.baseAddress!,
                    height: vImagePixelCount(targetHeight),
                    width: vImagePixelCount(targetWidth),
                    rowBytes: rgbStride
                )
                let err = vImageConvert_BGRA8888toRGB888(&dstBGRA, &dstRGB, vImage_Flags(kvImageNoFlags))
                return err == kvImageNoError
            }
        }
        return ok ? rgbOut : nil
    }
}

/// Loads a PNG or JPEG image into a Metal-compatible `kCVPixelFormatType_32BGRA` `CVPixelBuffer`
/// (used by `--selftest` so non-person image files traverse the exact same pipeline as camera frames).
/// When `overrideSize` is set, draws the image into a buffer of that size (e.g. 1280×720 to match
/// the live camera preset).
func loadImageAsPixelBuffer(url: URL, overrideSize: (Int, Int)? = nil) -> (CVPixelBuffer, Int, Int)? {
    guard let src = CGImageSourceCreateWithURL(url as CFURL, nil),
          let cg = CGImageSourceCreateImageAtIndex(src, 0, nil)
    else { return nil }

    let width = overrideSize?.0 ?? cg.width
    let height = overrideSize?.1 ?? cg.height
    var pb: CVPixelBuffer?
    let attrs: [CFString: Any] = [
        kCVPixelBufferCGImageCompatibilityKey: true,
        kCVPixelBufferCGBitmapContextCompatibilityKey: true,
        kCVPixelBufferMetalCompatibilityKey: true,
        kCVPixelBufferIOSurfacePropertiesKey: [:] as [String: Any],
    ]
    let status = CVPixelBufferCreate(
        kCFAllocatorDefault,
        width,
        height,
        kCVPixelFormatType_32BGRA,
        attrs as CFDictionary,
        &pb
    )
    guard status == kCVReturnSuccess, let pixelBuffer = pb else { return nil }

    CVPixelBufferLockBaseAddress(pixelBuffer, [])
    defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, []) }
    guard let base = CVPixelBufferGetBaseAddress(pixelBuffer) else { return nil }
    let bytesPerRow = CVPixelBufferGetBytesPerRow(pixelBuffer)
    let colorSpace = CGColorSpaceCreateDeviceRGB()
    let bitmapInfo = CGBitmapInfo.byteOrder32Little.rawValue | CGImageAlphaInfo.premultipliedFirst.rawValue
    guard let ctx = CGContext(
        data: base,
        width: width,
        height: height,
        bitsPerComponent: 8,
        bytesPerRow: bytesPerRow,
        space: colorSpace,
        bitmapInfo: bitmapInfo
    ) else { return nil }
    ctx.draw(cg, in: CGRect(x: 0, y: 0, width: width, height: height))
    return (pixelBuffer, width, height)
}
