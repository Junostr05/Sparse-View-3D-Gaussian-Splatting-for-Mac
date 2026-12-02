import MLX
import SplatLingBot
import Testing

@Suite struct LayerScaleTests {
    @Test func layerScaleMatchesPython() throws {
        let fixture = try LeafFixtures.load("layer_scale")
        let scale = LayerScale(dim: 32, initValues: 1e-5)
        _ = scale.update(parameters: LeafFixtures.parameters(from: fixture))

        let out: MLXArray = scale(fixture["input.x"]!)
        let diff = LeafFixtures.maxAbsDiff(out, fixture["output.y"]!)
        LeafFixtures.report("layer_scale", diff)
        #expect(diff < 1e-4)
    }
}
