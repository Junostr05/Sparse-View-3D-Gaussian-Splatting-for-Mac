import MLX
import MLXNN
import SplatLingBot
import Testing

@Suite struct MlpTests {
    @Test func mlpMatchesPython() throws {
        let fixture = try LeafFixtures.load("mlp")
        let mlp = Mlp(inFeatures: 32, hiddenFeatures: 64, outFeatures: 32)
        _ = mlp.update(parameters: LeafFixtures.parameters(from: fixture))

        #expect(LeafFixtures.maxAbsDiff(mlp.fc1.weight, fixture["fc1.weight"]!) == 0)

        let out: MLXArray = mlp(fixture["input.x"]!)
        let diff = LeafFixtures.maxAbsDiff(out, fixture["output.y"]!)
        LeafFixtures.report("mlp", diff)
        #expect(diff < 1e-4)
    }
}
