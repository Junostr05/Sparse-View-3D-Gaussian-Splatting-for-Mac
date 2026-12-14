import MLX
import SplatLingBot
import Testing

@Suite struct PoseEncodingTests {
    @Test func poseEncodingToExtriIntriMatchesPython() throws {
        let fixture = try LeafFixtures.load("pose_enc")
        let result = try poseEncodingToExtriIntri(fixture["input.pose_encoding"]!, imageSizeHW: (48, 64))

        let diffExtrinsics = LeafFixtures.maxAbsDiff(result.extrinsics, fixture["output.extrinsics"]!)
        LeafFixtures.report("pose_enc.extrinsics", diffExtrinsics)
        #expect(diffExtrinsics < 1e-4)

        let intrinsics: MLXArray = try #require(result.intrinsics)
        let diffIntrinsics = LeafFixtures.maxAbsDiff(intrinsics, fixture["output.intrinsics"]!)
        LeafFixtures.report("pose_enc.intrinsics", diffIntrinsics)
        #expect(diffIntrinsics < 1e-4)
    }

    @Test func unknownPoseEncodingTypeThrows() throws {
        let fixture = try LeafFixtures.load("pose_enc")
        #expect(throws: PoseEncodingError.unknownType("absT_unknown")) {
            _ = try poseEncodingToExtriIntri(
                fixture["input.pose_encoding"]!, imageSizeHW: (48, 64), poseEncodingType: "absT_unknown")
        }
    }

    /// A camera that sits at (1, 2, 3) and is turned a quarter about y: its world-to-camera pose puts its own
    /// centre at the camera origin.
    @Test func cameraToWorldBecomesWorldToCamera() throws {
        let cameraToWorld: [Float] = [0, 0, 1, 1,
                                      0, 1, 0, 2,
                                      -1, 0, 0, 3]
        let result: MLXArray = worldToCamera(cameraToWorld: MLXArray(cameraToWorld, [1, 1, 3, 4]))
        let values: [Float] = result.asArray(Float.self)
        let expected: [Float] = [0, 0, -1, 3,
                                 0, 1, 0, -2,
                                 1, 0, 0, -1]
        #expect(values == expected)
    }
}
