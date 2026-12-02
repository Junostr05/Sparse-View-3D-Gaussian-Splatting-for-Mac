import MLX
import SplatLingBot
import Testing

@Suite struct GeometryTests {
    @Test func inverseSE3MatchesPython() throws {
        let fixture = try LeafFixtures.load("geometry")
        let inverse: MLXArray = closedFormInverseSE3General(fixture["input.se3"]!)
        let diff = LeafFixtures.maxAbsDiff(inverse, fixture["output.inverse"]!)
        LeafFixtures.report("geometry.closed_form_inverse_se3_general", diff)
        #expect(diff < 1e-4)
    }

    @Test func inverseTimesOriginalIsIdentity() throws {
        let fixture = try LeafFixtures.load("geometry")
        let se3: MLXArray = fixture["input.se3"]!
        let inverse: MLXArray = closedFormInverseSE3General(se3)
        // The product runs on the CPU stream: float32 matmul on the default GPU stream showed ~1.3e-3 absolute error
        // on these 4x4 products, while the CPU stream is ~4e-7, so the GPU result would hide the 1e-5 bound.
        let product: MLXArray = matmul(inverse, se3, stream: .cpu)
        let identity: MLXArray = broadcast(MLXArray.eye(4), to: product.shape)
        let diff = LeafFixtures.maxAbsDiff(product, identity)
        LeafFixtures.report("geometry.inverse_times_original", diff)
        #expect(diff < 1e-5)
    }
}
