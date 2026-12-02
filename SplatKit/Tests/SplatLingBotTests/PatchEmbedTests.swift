import MLX
import MLXNN
import SplatLingBot
import Testing

@Suite struct PatchEmbedTests {
    @Test func patchEmbedMatchesPython() throws {
        let fixture = try LeafFixtures.load("patch_embed")
        let embed = PatchEmbed(imgSize: (32, 32), patchSize: (8, 8), inChans: 3, embedDim: 32)
        _ = embed.update(parameters: LeafFixtures.parameters(from: fixture))

        #expect(LeafFixtures.maxAbsDiff(embed.proj.weight, fixture["proj.weight"]!) == 0)

        let out: MLXArray = embed(fixture["input.x"]!)
        let diff = LeafFixtures.maxAbsDiff(out, fixture["output.y"]!)
        LeafFixtures.report("patch_embed", diff)
        #expect(diff < 1e-4)
    }
}
