import MLX
import MLXNN
import SplatLingBot
import Testing

@Suite struct SwiGLUFFNTests {
    @Test func swiGLUFFNMatchesPython() throws {
        let fixture = try LeafFixtures.load("swiglu_ffn")
        let ffn = SwiGLUFFN(inFeatures: 32, hiddenFeatures: 48, outFeatures: 32)
        _ = ffn.update(parameters: LeafFixtures.parameters(from: fixture))

        let out: MLXArray = ffn(fixture["input.x"]!)
        let diff = LeafFixtures.maxAbsDiff(out, fixture["output.y"]!)
        LeafFixtures.report("swiglu_ffn", diff)
        #expect(diff < 1e-4)
    }

    @Test func swiGLUFFNFusedMatchesPython() throws {
        let fixture = try LeafFixtures.load("swiglu_ffn_fused")
        // hidden 64 is rounded to int(64 * 2 / 3) = 42, then up to 48.
        let ffn = SwiGLUFFNFused(inFeatures: 32, hiddenFeatures: 64, outFeatures: 32)
        #expect(ffn.w12.weight.shape == [96, 32])
        _ = ffn.update(parameters: LeafFixtures.parameters(from: fixture))

        let out: MLXArray = ffn(fixture["input.x"]!)
        let diff = LeafFixtures.maxAbsDiff(out, fixture["output.y"]!)
        LeafFixtures.report("swiglu_ffn_fused", diff)
        #expect(diff < 1e-4)
    }
}
