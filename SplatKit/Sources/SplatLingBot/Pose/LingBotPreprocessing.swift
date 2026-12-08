import CoreGraphics
import Foundation
import ImageIO

// Swift counterpart of lingbot_map `load_and_preprocess_images`, mode "crop":
// - EXIF orientation is applied (ImageIO thumbnail with transform, so the result is upright at full size).
// - Alpha is composited on white.
// - Width is set to `imageSize`; height is scaled and rounded to a multiple of `patchSize`
//   (round half to even, as Python's round); a taller result is centre-cropped to `imageSize`.
//
// Resampling uses Core Graphics high-quality interpolation, not PIL's bicubic filter. The pixels therefore differ a
// little from the Python reference. The PyTorch comparison has not been repeated with this path.

public enum LingBotPreprocessing {
    /// Model input size and the width every frame is resized to.
    public static let imageSize: Int = 518
    /// Patch size of the DINO backbone. Heights are multiples of it.
    public static let patchSize: Int = 14

    public enum DecodeError: Error, Equatable, Sendable {
        case undecodable(String)
    }

    /// One preprocessed frame: RGB values in [0, 1], row-major, `height` x `width` x 3.
    public struct Frame: Sendable {
        /// Model input width (always `imageSize`).
        public let width: Int
        /// Model input height after the centre crop.
        public let height: Int
        /// Upright frame size before the resize. Intrinsics are scaled back to this size.
        public let originalWidth: Int
        public let originalHeight: Int
        /// Height after the resize and before the crop.
        public let resizedHeight: Int
        /// Rows removed from the top by the centre crop, in resized pixels.
        public let cropTop: Int
        public let rgb: [Float]
    }

    /// Decodes and preprocesses one encoded image (JPEG, PNG, HEIC, ...).
    public static func preprocess(_ data: Data) throws -> Frame {
        guard let source = CGImageSourceCreateWithData(data as CFData, nil) else {
            throw DecodeError.undecodable("the data is not an image")
        }
        guard let properties = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any],
              let pixelWidth = properties[kCGImagePropertyPixelWidth] as? Int,
              let pixelHeight = properties[kCGImagePropertyPixelHeight] as? Int else {
            throw DecodeError.undecodable("the image size is unknown")
        }
        let thumbnailOptions: [CFString: Any] = [
            kCGImageSourceCreateThumbnailFromImageAlways: true,
            kCGImageSourceCreateThumbnailWithTransform: true,
            kCGImageSourceThumbnailMaxPixelSize: max(pixelWidth, pixelHeight),
        ]
        guard let upright = CGImageSourceCreateThumbnailAtIndex(source, 0, thumbnailOptions as CFDictionary) else {
            throw DecodeError.undecodable("the image could not be decoded")
        }
        return try preprocess(upright: upright)
    }

    /// Preprocesses an image whose orientation is already applied (for example a decoded training view).
    public static func preprocess(upright: CGImage) throws -> Frame {
        let originalWidth: Int = upright.width
        let originalHeight: Int = upright.height

        let target: Int = imageSize
        let scale: Double = Double(target) / Double(originalWidth)
        let scaledHeight: Double = Double(originalHeight) * scale / Double(patchSize)
        let resizedHeight: Int = Int(scaledHeight.rounded(.toNearestOrEven)) * patchSize

        // PIL, which the reference uses, does not convert colour spaces: it keeps the stored values. Drawing in the
        // image's own RGB space keeps them too. Grey or CMYK images fall back to device RGB.
        let imageSpace: CGColorSpace? = upright.colorSpace
        let colorSpace: CGColorSpace = (imageSpace?.model == .rgb) ? imageSpace! : CGColorSpaceCreateDeviceRGB()
        guard let context = CGContext(
            data: nil,
            width: target,
            height: resizedHeight,
            bitsPerComponent: 8,
            bytesPerRow: target * 4,
            space: colorSpace,
            bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue
        ) else {
            throw DecodeError.undecodable("the resize buffer could not be created")
        }
        context.setFillColor(CGColor(red: 1, green: 1, blue: 1, alpha: 1))
        context.fill(CGRect(x: 0, y: 0, width: target, height: resizedHeight))
        context.interpolationQuality = .high
        context.draw(upright, in: CGRect(x: 0, y: 0, width: target, height: resizedHeight))

        let cropTop: Int = resizedHeight > target ? (resizedHeight - target) / 2 : 0
        let outputHeight: Int = min(resizedHeight, target)

        guard let rawBuffer = context.data else {
            throw DecodeError.undecodable("the resized pixels are missing")
        }
        let pixels: UnsafeMutablePointer<UInt8> = rawBuffer.assumingMemoryBound(to: UInt8.self)
        let bytesPerRow: Int = target * 4
        let inverse: Float = 1.0 / 255.0
        var rgb: [Float] = [Float](repeating: 0, count: outputHeight * target * 3)
        for row in 0 ..< outputHeight {
            let sourceRow: Int = (cropTop + row) * bytesPerRow
            for column in 0 ..< target {
                let sourceIndex: Int = sourceRow + column * 4
                let destinationIndex: Int = (row * target + column) * 3
                rgb[destinationIndex] = Float(pixels[sourceIndex]) * inverse
                rgb[destinationIndex + 1] = Float(pixels[sourceIndex + 1]) * inverse
                rgb[destinationIndex + 2] = Float(pixels[sourceIndex + 2]) * inverse
            }
        }

        return Frame(
            width: target,
            height: outputHeight,
            originalWidth: originalWidth,
            originalHeight: originalHeight,
            resizedHeight: resizedHeight,
            cropTop: cropTop,
            rgb: rgb
        )
    }
}
