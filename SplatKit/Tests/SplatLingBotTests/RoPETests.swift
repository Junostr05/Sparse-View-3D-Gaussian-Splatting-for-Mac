import MLX
import SplatLingBot
import Testing

@Suite struct RoPETests {
    @Test func rotaryPositionEmbedding2DMatchesPython() throws {
        let fixture = try LeafFixtures.load("rope")
        let rope = RotaryPositionEmbedding2D(frequency: 100.0)
        let out: MLXArray = rope(fixture["input.tokens"]!, fixture["input.positions"]!)
        let diff = LeafFixtures.maxAbsDiff(out, fixture["output.rope2d"]!)
        LeafFixtures.report("rope.rope2d", diff)
        #expect(diff < 1e-4)
    }

    @Test func positionGetterMatchesPython() throws {
        let fixture = try LeafFixtures.load("rope")
        let getter = PositionGetter()
        let out: MLXArray = getter(2, 4, 4)
        let diff = LeafFixtures.maxAbsDiff(out, fixture["output.position_getter"]!)
        LeafFixtures.report("rope.position_getter", diff)
        #expect(diff == 0)
    }

    @Test func oneDimensionalTablesMatchPython() throws {
        let fixture = try LeafFixtures.load("rope")
        let table = getRotaryPosEmbed1D(dim: 8, pos: 10)
        let diffCos = LeafFixtures.maxAbsDiff(table.cos, fixture["output.rope1d_cos"]!)
        let diffSin = LeafFixtures.maxAbsDiff(table.sin, fixture["output.rope1d_sin"]!)
        LeafFixtures.report("rope.rope1d_cos", diffCos)
        LeafFixtures.report("rope.rope1d_sin", diffSin)
        #expect(diffCos < 1e-4)
        #expect(diffSin < 1e-4)
    }

    @Test func applyRotaryEmbMatchesPython() throws {
        let fixture = try LeafFixtures.load("rope")
        let out: MLXArray = applyRotaryEmb(
            fixture["input.apply_x"]!,
            freqs: (fixture["input.apply_cos"]!, fixture["input.apply_sin"]!))
        let diff = LeafFixtures.maxAbsDiff(out, fixture["output.apply"]!)
        LeafFixtures.report("rope.apply_rotary_emb", diff)
        #expect(diff < 1e-4)
    }

    @Test func wanRotaryPosEmbedMatchesPython() throws {
        let fixture = try LeafFixtures.load("rope_wan")
        let wan = WanRotaryPosEmbed(
            attentionHeadDim: 16, patchSize: (1, 2, 2), maxSeqLen: 32, fhwDim: [4, 6, 6])

        let special = wan(2, 3, 4, patchStartIdx: 2)
        let plain = wan(2, 3, 4, patchStartIdx: 0)
        let frameSlice = wan(2, 3, 4, patchStartIdx: 2, fStart: 1, fEnd: 2)

        let diffs: [(String, Float)] = [
            ("rope_wan.special_cos", LeafFixtures.maxAbsDiff(special.0, fixture["output.special_cos"]!)),
            ("rope_wan.special_sin", LeafFixtures.maxAbsDiff(special.1, fixture["output.special_sin"]!)),
            ("rope_wan.plain_cos", LeafFixtures.maxAbsDiff(plain.0, fixture["output.plain_cos"]!)),
            ("rope_wan.plain_sin", LeafFixtures.maxAbsDiff(plain.1, fixture["output.plain_sin"]!)),
            ("rope_wan.frame_slice_cos", LeafFixtures.maxAbsDiff(frameSlice.0, fixture["output.frame_slice_cos"]!)),
            ("rope_wan.frame_slice_sin", LeafFixtures.maxAbsDiff(frameSlice.1, fixture["output.frame_slice_sin"]!)),
        ]
        for (name, diff) in diffs {
            LeafFixtures.report(name, diff)
            #expect(diff < 1e-4)
        }
    }
}
