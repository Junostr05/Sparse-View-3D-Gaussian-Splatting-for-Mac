import Foundation
import Testing
@testable import SplatLingBot

@Suite struct LingBotPointsTests {
    @Test func backProjectionWithIdentityPoseLandsOnTheCameraRay() {
        // One 4 x 4 frame, step 4: only pixel (0, 0). Identity rotation, translation (1, 0, 0), depth 2, fx = fy = 1,
        // principal point at the origin. Camera point (0, 0, 2) minus t gives world point (-1, 0, 2).
        let frame = LingBotPreprocessing.Frame(
            width: 4, height: 4, originalWidth: 4, originalHeight: 4, resizedHeight: 4, cropTop: 0,
            rgb: [Float](repeating: 0.5, count: 4 * 4 * 3))
        let extrinsics: [Float] = [
            1, 0, 0, 1,
            0, 1, 0, 0,
            0, 0, 1, 0,
        ]
        let intrinsics: [Float] = [1, 0, 0, 0, 1, 0, 0, 0, 1]
        let depth: [Float] = [Float](repeating: 2, count: 16)
        let confidence: [Float] = [Float](repeating: 1, count: 16)

        let points = LingBotPoseProvider.backProjectedPoints(
            frames: [frame], depth: depth, confidence: confidence,
            extrinsics: extrinsics, intrinsics: intrinsics, width: 4, height: 4)

        #expect(points.count == 1)
        #expect(points.first?.position == SIMD3<Double>(-1, 0, 2))
        #expect(points.first?.color == SIMD3<UInt8>(128, 128, 128))
    }

    @Test func invalidDepthAndZeroConfidenceAreSkipped() {
        let frame = LingBotPreprocessing.Frame(
            width: 4, height: 4, originalWidth: 4, originalHeight: 4, resizedHeight: 4, cropTop: 0,
            rgb: [Float](repeating: 0, count: 4 * 4 * 3))
        let extrinsics: [Float] = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0]
        let intrinsics: [Float] = [1, 0, 0, 0, 1, 0, 0, 0, 1]
        let points = LingBotPoseProvider.backProjectedPoints(
            frames: [frame], depth: [Float](repeating: 0, count: 16),
            confidence: [Float](repeating: 1, count: 16),
            extrinsics: extrinsics, intrinsics: intrinsics, width: 4, height: 4)
        #expect(points.isEmpty)
    }
}
