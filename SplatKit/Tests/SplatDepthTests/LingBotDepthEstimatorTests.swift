import Foundation
import SplatCore
import SplatDepth
import SplatLingBot
import Testing
@testable import SplatDepth

@Suite struct LingBotDepthEstimatorTests {
    /// A model output whose depth encodes its own position: value = row * 1000 + column + 1.
    static func output(modelWidth: Int, modelHeight: Int, originalWidth: Int, originalHeight: Int,
                       resizedHeight: Int, cropTop: Int) -> LingBotDepthOutput {
        var depth: [Float] = []
        for row in 0 ..< modelHeight {
            for column in 0 ..< modelWidth {
                depth.append(Float(row * 1000 + column + 1))
            }
        }
        return LingBotDepthOutput(
            width: modelWidth, height: modelHeight, depth: depth,
            confidence: [Float](repeating: 2, count: modelWidth * modelHeight),
            originalWidth: originalWidth, originalHeight: originalHeight,
            resizedHeight: resizedHeight, cropTop: cropTop)
    }

    @Test func landscapeViewTakesTheModelPixelThatCoversIt() {
        // 800 x 600 frame, model 518 wide and 392 high, no crop. Pixel (400, 300) lies at model (259, 196).
        let output = Self.output(modelWidth: 518, modelHeight: 392, originalWidth: 800, originalHeight: 600,
                                 resizedHeight: 392, cropTop: 0)
        let map: DepthMap = LingBotDepthEstimator.map(output, width: 800, height: 600)
        #expect(map.kind == .relativeDepth)
        #expect(map.isEstimated)
        #expect(map.values[300 * 800 + 400] == Float(196 * 1000 + 259 + 1))
        #expect(map.weights?[300 * 800 + 400] == 2)
    }

    @Test func cropOffsetIsRemovedBeforeTheLookup() {
        // 300 x 1000 frame: resized to 518 x 1722, centre crop removes 602 rows, so the model sees rows 602 ..< 1120.
        let output = Self.output(modelWidth: 518, modelHeight: 518, originalWidth: 300, originalHeight: 1000,
                                 resizedHeight: 1722, cropTop: 602)
        let map: DepthMap = LingBotDepthEstimator.map(output, width: 300, height: 1000)
        // Top of the frame lies above the crop: no depth there.
        #expect(map.values[0] == 0)
        // Row 500 of the frame is row 861 of the resized frame, row 259 of the model.
        let row: Int = Int((500.0 + 0.5) * (1722.0 / 1000.0)) - 602
        #expect(map.values[500 * 300 + 150] == Float(row * 1000 + Int((150.0 + 0.5) * (518.0 / 300.0)) + 1))
    }

    @Test func checkpointDescriptorHasNoDownloadSource() {
        #expect(LingBotDepthEstimator.checkpointDescriptor.baseURL == nil)
        #expect(LingBotDepthEstimator.checkpointDescriptor.isConfigured == false)
    }

    @Test func lingBotIsAnEstimatorKindThatRoundTrips() throws {
        #expect(DepthEstimatorKind.lingBot.rawValue == "lingBot")
        #expect(DepthEstimatorKind.lingBot.resolved(isDepthAnything3Available: true) == .lingBot)
        let data: Data = try JSONEncoder().encode(DepthEstimatorKind.lingBot)
        #expect(try JSONDecoder().decode(DepthEstimatorKind.self, from: data) == .lingBot)
        #expect(DepthEstimatorKind.lingBot.descriptor.id == "lingbot-map")
    }

    @Test func viewImagePreprocessingKeepsTheCropRules() throws {
        // 64 x 48 view: width 518, height 48 * 518 / 64 = 388.5 -> 28 patches -> 392, no crop.
        let pixels: [SIMD3<Float>] = [SIMD3<Float>](repeating: SIMD3<Float>(0.2, 0.5, 0.8), count: 64 * 48)
        let frame = try LingBotPreprocessing.preprocess(rgb: RGBImage(width: 64, height: 48, pixels: pixels))
        #expect(frame.width == 518)
        #expect(frame.height == 392)
        #expect(frame.originalWidth == 64)
        #expect(frame.originalHeight == 48)
    }
}
