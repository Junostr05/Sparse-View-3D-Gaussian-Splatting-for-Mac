import CoreGraphics
import Foundation
import ImageIO
import SplatLingBot
import Testing

@Suite struct LingBotPreprocessingTests {
    /// An encoded PNG of the given size, optionally with an EXIF orientation tag.
    static func makePNG(width: Int, height: Int, orientation: Int? = nil) throws -> Data {
        // sRGB, like the photos: the stored values are then the values the preprocessing must keep.
        let colorSpace: CGColorSpace = try #require(CGColorSpace(name: CGColorSpace.sRGB))
        let context: CGContext = try #require(CGContext(
            data: nil, width: width, height: height, bitsPerComponent: 8, bytesPerRow: 0, space: colorSpace,
            bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue))
        context.setFillColor(CGColor(srgbRed: 0.2, green: 0.5, blue: 0.8, alpha: 1))
        context.fill(CGRect(x: 0, y: 0, width: width, height: height))
        let image: CGImage = try #require(context.makeImage())

        let data: NSMutableData = NSMutableData()
        let destination: CGImageDestination = try #require(
            CGImageDestinationCreateWithData(data, "public.png" as CFString, 1, nil))
        var properties: [CFString: Any] = [:]
        if let orientation {
            properties[kCGImagePropertyOrientation] = orientation
        }
        CGImageDestinationAddImage(destination, image, properties as CFDictionary)
        #expect(CGImageDestinationFinalize(destination))
        return data as Data
    }

    @Test func landscapeFrameKeepsItsHeightAfterRounding() throws {
        // 800 x 600 -> width 518, height 600 * 518 / 800 = 388.5 -> 27.75 patches -> 28 * 14 = 392. No crop.
        let frame = try LingBotPreprocessing.preprocess(try Self.makePNG(width: 800, height: 600))
        #expect(frame.width == 518)
        #expect(frame.resizedHeight == 392)
        #expect(frame.height == 392)
        #expect(frame.cropTop == 0)
        #expect(frame.originalWidth == 800)
        #expect(frame.originalHeight == 600)
        #expect(frame.rgb.count == 392 * 518 * 3)
    }

    @Test func tallFrameIsCentreCroppedToTheModelSize() throws {
        // 300 x 1000 -> height 1000 * 518 / 300 = 1726.7 -> 123.3 patches -> 123 * 14 = 1722, cropped to 518 from the middle.
        let frame = try LingBotPreprocessing.preprocess(try Self.makePNG(width: 300, height: 1000))
        #expect(frame.resizedHeight == 1722)
        #expect(frame.height == 518)
        #expect(frame.cropTop == (1722 - 518) / 2)
        #expect(frame.rgb.count == 518 * 518 * 3)
    }

    @Test func pixelsAreNormalisedToUnitRange() throws {
        let frame = try LingBotPreprocessing.preprocess(try Self.makePNG(width: 64, height: 48))
        #expect(frame.rgb.allSatisfy { $0 >= 0 && $0 <= 1 })
        // The fill colour is (0.2, 0.5, 0.8). Checked at the centre: the edges mix with the white background of the resize.
        let centre: Int = ((frame.height / 2) * frame.width + frame.width / 2) * 3
        let observed: String = "centre \(frame.rgb[centre]) \(frame.rgb[centre + 1]) \(frame.rgb[centre + 2]) first \(frame.rgb[0]) \(frame.rgb[1]) \(frame.rgb[2])"
        #expect(abs(frame.rgb[centre] - 0.2) < 0.02, "\(observed)")
        #expect(abs(frame.rgb[centre + 1] - 0.5) < 0.02, "\(observed)")
        #expect(abs(frame.rgb[centre + 2] - 0.8) < 0.02, "\(observed)")
    }

    @Test func exifOrientationIsAppliedBeforeTheResize() throws {
        // Stored as 800 x 600 with orientation 6 (rotate 90): upright it is 600 x 800.
        let frame = try LingBotPreprocessing.preprocess(try Self.makePNG(width: 800, height: 600, orientation: 6))
        #expect(frame.originalWidth == 600)
        #expect(frame.originalHeight == 800)
        #expect(frame.height == 518)
    }

    @Test func rejectsDataThatIsNotAnImage() {
        #expect(throws: LingBotPreprocessing.DecodeError.self) {
            try LingBotPreprocessing.preprocess(Data("not an image".utf8))
        }
    }
}
