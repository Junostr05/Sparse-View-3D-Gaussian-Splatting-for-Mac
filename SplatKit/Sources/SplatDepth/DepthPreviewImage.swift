import CoreGraphics
import Foundation
import SplatCore

/// A small grayscale picture of one view's depth, for showing progress while depth is computed. Near is bright, far is
/// dark, invalid pixels are black. Brightness is spread between the 2nd and 98th percentile of the valid depth, so a few
/// outliers do not flatten the picture.
public struct DepthPreviewImage: Sendable, Equatable {
    public let viewName: String
    public let width: Int
    public let height: Int
    /// One byte per pixel, row-major.
    public let gray: [UInt8]

    public init(viewName: String, width: Int, height: Int, gray: [UInt8]) {
        self.viewName = viewName
        self.width = width
        self.height = height
        self.gray = gray
    }

    /// The preview of `prior`, scaled down so the longer side is at most `maxSide`. `nil` when the prior has no valid
    /// pixel.
    public static func make(viewName: String, prior: DepthPrior, maxSide: Int = 320) -> DepthPreviewImage? {
        let sourceWidth: Int = prior.width
        let sourceHeight: Int = prior.height
        let values: [Float] = prior.correlationTarget
        guard sourceWidth > 0, sourceHeight > 0, values.count == sourceWidth * sourceHeight else {
            return nil
        }
        let step: Int = max(1, Int((Double(max(sourceWidth, sourceHeight)) / Double(maxSide)).rounded(.up)))
        let width: Int = (sourceWidth + step - 1) / step
        let height: Int = (sourceHeight + step - 1) / step

        var samples: [Float] = []
        samples.reserveCapacity(width * height)
        for y in 0 ..< height {
            for x in 0 ..< width {
                samples.append(values[(y * step) * sourceWidth + x * step])
            }
        }
        let valid: [Float] = samples.filter { $0.isFinite && $0 > 0 }.sorted()
        guard !valid.isEmpty else {
            return nil
        }
        let low: Float = valid[Int(Double(valid.count - 1) * 0.02)]
        let high: Float = valid[Int(Double(valid.count - 1) * 0.98)]
        let range: Float = max(high - low, 1e-6)
        // Depth: near is small, so invert. Inverse depth: near is already large.
        let nearIsLarge: Bool = prior.domain == .inverseDepth

        var gray: [UInt8] = [UInt8](repeating: 0, count: samples.count)
        for index in 0 ..< samples.count {
            let value: Float = samples[index]
            guard value.isFinite, value > 0 else {
                continue
            }
            var t: Float = min(1, max(0, (value - low) / range))
            if !nearIsLarge {
                t = 1 - t
            }
            gray[index] = UInt8(30 + t * 225)
        }
        return DepthPreviewImage(viewName: viewName, width: width, height: height, gray: gray)
    }

    /// The picture as a grayscale image for display.
    public func makeCGImage() -> CGImage? {
        guard let provider = CGDataProvider(data: Data(gray) as CFData) else {
            return nil
        }
        return CGImage(width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 8, bytesPerRow: width,
                       space: CGColorSpaceCreateDeviceGray(), bitmapInfo: CGBitmapInfo(rawValue: 0),
                       provider: provider, decode: nil, shouldInterpolate: true, intent: .defaultIntent)
    }
}
