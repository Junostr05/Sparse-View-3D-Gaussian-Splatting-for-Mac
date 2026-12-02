import MLX
import MLXNN
import SplatLingBot
import Testing

@Suite struct DPTHeadTests {
    /// Module parameters under `prefix`, with the prefix removed. Sub-modules are tested with the weights they have inside
    /// the full head (for example "scratch_refinenet1.resConfUnit1.").
    private static func subtree(_ fixture: [String: MLXArray], prefix: String) -> ModuleParameters {
        var pairs: [(String, MLXArray)] = []
        for (key, value) in fixture where key.hasPrefix(prefix) {
            pairs.append((String(key.dropFirst(prefix.count)), value))
        }
        return ModuleParameters.unflattened(pairs)
    }

    private static func makeHead() -> DPTHead {
        DPTHead(
            dimIn: 32, patchSize: 4, outputDim: 2, activation: "exp", confActivation: "expp1",
            features: 16, outChannels: [8, 16, 16, 32], intermediateLayerIdx: [0, 1, 2, 3],
            posEmbed: true, downRatio: 1)
    }

    @Test(arguments: ParityStream.allCases)
    func depthHeadMatchesPython(stream: ParityStream) throws {
        try Device.withDefaultDevice(stream.device) {
            let fixture = try LeafFixtures.load("dpt_head")
            let head = Self.makeHead()
            try head.update(parameters: LeafFixtures.parameters(from: fixture), verify: .all)

            let tokens: [MLXArray] = (0 ..< 4).map { fixture["input.tokens_\($0)"]! }
            let images: MLXArray = fixture["input.images"]!

            let (depth, depthConf) = try head(tokens, images: images, patchStartIdx: 2)
            let depthDiff: Float = LeafFixtures.maxAbsDiff(depth, fixture["output.depth"]!)
            let confDiff: Float = LeafFixtures.maxAbsDiff(depthConf, fixture["output.depth_conf"]!)
            LeafFixtures.report("\(stream) dpt_head.depth", depthDiff)
            LeafFixtures.report("\(stream) dpt_head.depth_conf", confDiff)
            #expect(depthDiff < stream.tolerance)
            #expect(confDiff < stream.tolerance)

            // frames_chunk_size 2 over 3 frames (chunks of 2 and 1) must give the same result.
            let (chunked, chunkedConf) = try head(
                tokens, images: images, patchStartIdx: 2, framesChunkSize: 2)
            let chunkDiff: Float = LeafFixtures.maxAbsDiff(chunked, fixture["output.depth_chunked"]!)
            let chunkConfDiff: Float = LeafFixtures.maxAbsDiff(chunkedConf, fixture["output.depth_conf_chunked"]!)
            LeafFixtures.report("\(stream) dpt_head.depth_chunked", chunkDiff)
            LeafFixtures.report("\(stream) dpt_head.depth_conf_chunked", chunkConfDiff)
            #expect(chunkDiff < stream.tolerance)
            #expect(chunkConfDiff < stream.tolerance)
        }
    }

    @Test(arguments: ParityStream.allCases)
    func residualConvUnitMatchesPython(stream: ParityStream) throws {
        try Device.withDefaultDevice(stream.device) {
            let fixture = try LeafFixtures.load("dpt_head")
            let unit = ResidualConvUnit(features: 16)
            try unit.update(
                parameters: Self.subtree(fixture, prefix: "scratch_refinenet1.resConfUnit1."), verify: .all)

            let y: MLXArray = unit(fixture["input.rcu_x"]!)
            let diff: Float = LeafFixtures.maxAbsDiff(y, fixture["output.rcu"]!)
            LeafFixtures.report("\(stream) dpt_head.residual_conv_unit", diff)
            #expect(diff < stream.tolerance)
        }
    }

    @Test(arguments: ParityStream.allCases)
    func featureFusionWithResidualMatchesPython(stream: ParityStream) throws {
        try Device.withDefaultDevice(stream.device) {
            let fixture = try LeafFixtures.load("dpt_head")
            let block = FeatureFusionBlock(features: 16)
            try block.update(parameters: Self.subtree(fixture, prefix: "scratch_refinenet1."), verify: .all)

            let y: MLXArray = block(fixture["input.ffb_x0"]!, fixture["input.ffb_x1"]!)
            let diff: Float = LeafFixtures.maxAbsDiff(y, fixture["output.ffb_refinenet1"]!)
            LeafFixtures.report("\(stream) dpt_head.feature_fusion_residual", diff)
            #expect(diff < stream.tolerance)
        }
    }

    /// refinenet4 has no residual unit and resizes 3 x 4 -> 5 x 7, a non-exact float scale on the size path.
    @Test(arguments: ParityStream.allCases)
    func featureFusionWithoutResidualMatchesPython(stream: ParityStream) throws {
        try Device.withDefaultDevice(stream.device) {
            let fixture = try LeafFixtures.load("dpt_head")
            let block = FeatureFusionBlock(features: 16, hasResidual: false)
            try block.update(parameters: Self.subtree(fixture, prefix: "scratch_refinenet4."), verify: .all)

            let y: MLXArray = block(fixture["input.ffb4_x"]!, size: (5, 7))
            let diff: Float = LeafFixtures.maxAbsDiff(y, fixture["output.ffb_refinenet4"]!)
            LeafFixtures.report("\(stream) dpt_head.feature_fusion_no_residual", diff)
            #expect(diff < stream.tolerance)
        }
    }

    @Test(arguments: ParityStream.allCases)
    func customInterpolateMatchesPython(stream: ParityStream) throws {
        try Device.withDefaultDevice(stream.device) {
            let fixture = try LeafFixtures.load("dpt_head")

            // 19 -> 37 and 14x19 -> 28x37 use non-exact float scales, 5x7 is the scale-factor path, and 7 -> 31 is a size
            // where a plain Float32 scale truncates to 30 (the case scaleForOutputSize guards).
            let a: MLXArray = customInterpolate(fixture["input.interp_a"]!, size: (37, 37), alignCorners: true)
            let b: MLXArray = customInterpolate(fixture["input.interp_b"]!, size: (28, 37), alignCorners: true)
            let c: MLXArray = customInterpolate(fixture["input.interp_c"]!, scaleFactor: 2.0, alignCorners: true)
            let d: MLXArray = customInterpolate(fixture["input.interp_d"]!, size: (31, 31), alignCorners: true)
            let diffA: Float = LeafFixtures.maxAbsDiff(a, fixture["output.interp_a"]!)
            let diffB: Float = LeafFixtures.maxAbsDiff(b, fixture["output.interp_b"]!)
            let diffC: Float = LeafFixtures.maxAbsDiff(c, fixture["output.interp_c"]!)
            let diffD: Float = LeafFixtures.maxAbsDiff(d, fixture["output.interp_d"]!)
            LeafFixtures.report("\(stream) dpt_head.interp_19_to_37", diffA)
            LeafFixtures.report("\(stream) dpt_head.interp_14x19_to_28x37", diffB)
            LeafFixtures.report("\(stream) dpt_head.interp_scale2", diffC)
            LeafFixtures.report("\(stream) dpt_head.interp_7_to_31", diffD)
            #expect(diffA < stream.tolerance)
            #expect(diffB < stream.tolerance)
            #expect(diffC < stream.tolerance)
            #expect(diffD < stream.tolerance)
        }
    }
}
