import CoreGraphics
import Foundation
import SplatCore

extension LingBotPreprocessing {
    /// Preprocesses a decoded training view. The pixels are sRGB values in [0, 1]; they become 8-bit sRGB here,
    /// the same values the photos hold after decoding.
    public static func preprocess(rgb image: RGBImage) throws -> Frame {
        let count: Int = image.width * image.height
        guard image.width > 0, image.height > 0, image.pixels.count == count else {
            throw DecodeError.undecodable("the view image is empty or inconsistent")
        }
        var bytes: [UInt8] = [UInt8](repeating: 255, count: count * 4)
        for index in 0 ..< count {
            let pixel: SIMD3<Float> = image.pixels[index]
            bytes[index * 4] = byte(pixel.x)
            bytes[index * 4 + 1] = byte(pixel.y)
            bytes[index * 4 + 2] = byte(pixel.z)
        }
        guard let colorSpace = CGColorSpace(name: CGColorSpace.sRGB),
              let provider = CGDataProvider(data: Data(bytes) as CFData),
              let cgImage = CGImage(
                  width: image.width,
                  height: image.height,
                  bitsPerComponent: 8,
                  bitsPerPixel: 32,
                  bytesPerRow: image.width * 4,
                  space: colorSpace,
                  bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue),
                  provider: provider,
                  decode: nil,
                  shouldInterpolate: false,
                  intent: .defaultIntent
              ) else {
            throw DecodeError.undecodable("the view image could not be turned into pixels")
        }
        return try preprocess(upright: cgImage)
    }

    private static func byte(_ value: Float) -> UInt8 {
        guard value.isFinite else {
            return 0
        }
        return UInt8(max(0, min(255, (value * 255).rounded())))
    }
}
