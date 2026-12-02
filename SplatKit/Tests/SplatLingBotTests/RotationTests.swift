import MLX
import SplatLingBot
import Testing

@Suite struct RotationTests {
    @Test func quatToMatMatchesPython() throws {
        let fixture = try LeafFixtures.load("rotation")
        let mats: MLXArray = quatToMat(fixture["input.quat"]!)
        let diff = LeafFixtures.maxAbsDiff(mats, fixture["output.mat"]!)
        LeafFixtures.report("rotation.quat_to_mat", diff)
        #expect(diff < 1e-4)
    }

    @Test func matToQuatMatchesPython() throws {
        let fixture = try LeafFixtures.load("rotation")
        let quats: MLXArray = matToQuat(fixture["output.mat"]!)
        let diff = LeafFixtures.maxAbsDiff(quats, fixture["output.quat_roundtrip"]!)
        LeafFixtures.report("rotation.mat_to_quat", diff)
        #expect(diff < 1e-4)
    }

    /// quat -> mat -> quat must reproduce the unit quaternion, canonicalized to a non-negative real part (q and -q
    /// are the same rotation, and mat_to_quat returns the non-negative one).
    @Test func quaternionRoundTripOnRandomUnitQuaternions() {
        MLXRandom.seed(42)
        let raw: MLXArray = MLXRandom.normal([512, 4])
        let norm: MLXArray = MLX.sqrt((raw * raw).sum(axis: -1, keepDims: true))
        let unit: MLXArray = raw / norm

        let realPart: MLXArray = unit[.ellipsis, 3 ..< 4]
        let canonical: MLXArray = which(realPart .< 0, -unit, unit)

        let back: MLXArray = matToQuat(quatToMat(unit))
        let diff = LeafFixtures.maxAbsDiff(back, canonical)
        LeafFixtures.report("rotation.round_trip_random_unit", diff)
        #expect(diff < 1e-5)
    }
}
