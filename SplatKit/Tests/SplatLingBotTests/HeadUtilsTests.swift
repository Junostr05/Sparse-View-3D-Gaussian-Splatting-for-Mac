import MLX
import SplatLingBot
import Testing

@Suite struct HeadUtilsTests {
    @Test func uvGridMatchesPython() throws {
        let fixture = try LeafFixtures.load("heads_utils")
        let grid: MLXArray = createUVGrid(width: 6, height: 4, aspectRatio: 1.5)
        let diff = LeafFixtures.maxAbsDiff(grid, fixture["output.uv_grid"]!)
        LeafFixtures.report("heads_utils.create_uv_grid", diff)
        #expect(diff < 1e-4)
    }

    @Test func positionGridToEmbedMatchesPython() throws {
        let fixture = try LeafFixtures.load("heads_utils")
        let embed: MLXArray = positionGridToEmbed(fixture["output.uv_grid"]!, embedDim: 32)
        let diff = LeafFixtures.maxAbsDiff(embed, fixture["output.pos_embed"]!)
        LeafFixtures.report("heads_utils.position_grid_to_embed", diff)
        #expect(diff < 1e-4)
    }

    @Test func sincosPosEmbedMatchesPython() throws {
        let fixture = try LeafFixtures.load("heads_utils")
        let embed: MLXArray = makeSincosPosEmbed(16, fixture["input.sincos_pos"]!)
        let diff = LeafFixtures.maxAbsDiff(embed, fixture["output.sincos"]!)
        LeafFixtures.report("heads_utils.make_sincos_pos_embed", diff)
        #expect(diff < 1e-4)
    }
}
