import MLX
import MLXNN
import SplatLingBot
import Testing

@Suite struct AttentionTests {
    @Test(arguments: ParityStream.allCases)
    func attentionWithRope2DAndRope3DMatchesPython(stream: ParityStream) throws {
        try Device.withDefaultDevice(stream.device) {
            let fixture = try LeafFixtures.load("attention")
            let rope = RotaryPositionEmbedding2D(frequency: 100.0)
            let attn = Attention(dim: 64, numHeads: 4, qkNorm: true, rope: rope)
            try attn.update(parameters: LeafFixtures.parameters(from: fixture), verify: .all)

            let x: MLXArray = fixture["input.x"]!
            let pos: MLXArray = fixture["input.pos"]!
            let cos: MLXArray = fixture["input.pos3d_cos"]!
            let sin: MLXArray = fixture["input.pos3d_sin"]!

            let y2d: MLXArray = attn(x, pos: pos)
            let diff2d: Float = LeafFixtures.maxAbsDiff(y2d, fixture["output.rope2d"]!)
            LeafFixtures.report("\(stream) attention.rope2d", diff2d)
            #expect(diff2d < stream.tolerance)

            let y3d: MLXArray = attn(x, pos3d: (cos, sin), enable3dRope: true)
            let diff3d: Float = LeafFixtures.maxAbsDiff(y3d, fixture["output.rope3d"]!)
            LeafFixtures.report("\(stream) attention.rope3d", diff3d)
            #expect(diff3d < stream.tolerance)
        }
    }
}
