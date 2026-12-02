import MLX
import MLXNN
import SplatLingBot
import Testing

@Suite struct AggregatorStreamTests {
    /// Streaming scenario of the fixture: 2 scale frames, then single-frame steps. With kv_cache_sliding_window 3 and scale
    /// frames 2, the last steps evict frames from the cache, so the special-token and eviction paths run.
    private static let steps: [(frames: Int, perBlock: Int)] = [(2, 2), (1, 1), (1, 1), (1, 1), (1, 1), (1, 1), (1, 1)]

    private func runStreaming(stream: ParityStream) throws {
        let fixture: [String: MLXArray] = try LeafFixtures.load("aggregator_stream")
        // patchEmbedDepth 1 matches the fixture (the Python fixture shallows the DINO to one block).
        let aggregator = AggregatorStream(
            imgSize: 56, patchSize: 14, embedDim: 64, depth: 2, numHeads: 4, numRegisterTokens: 4,
            patchEmbedDepth: 1, numFrameForScale: 2, kvCacheSlidingWindow: 3, kvCacheScaleFrames: 2,
            kvCacheCrossFrameSpecial: true, kvCacheIncludeScaleFrames: true)

        let weights: [String: MLXArray] = fixture.filter { !$0.key.hasPrefix("input.") && !$0.key.hasPrefix("output.") }
        _ = try LingBotWeightLoader.apply(weights, to: aggregator)

        aggregator.cleanKVCache()
        for (step, scenario) in Self.steps.enumerated() {
            let images: MLXArray = fixture["input.images_\(step)"]!
            let result = aggregator(
                images, selectedIdx: [0, 1], numFrameForScale: 2, numFramePerBlock: scenario.perBlock)
            #expect(result.patchStartIdx == 6)
            #expect(result.outputs.count == 2)
            for (index, output) in result.outputs.enumerated() {
                let expected: MLXArray = fixture["output.step\(step)_\(index)"]!
                let diff: Float = LeafFixtures.maxAbsDiff(output, expected)
                LeafFixtures.report("\(stream) aggregator.step\(step).out\(index)", diff)
                #expect(diff < stream.tolerance)
            }
        }
    }

    @Test(arguments: ParityStream.allCases)
    func streamingMatchesPython(stream: ParityStream) throws {
        try Device.withDefaultDevice(stream.device) {
            try runStreaming(stream: stream)
        }
    }

    @Test func sliceExpandAndFlattenUsesFirstTokenForFirstFrames() {
        // token (1, 2, 2, 3): row 0 is the first-frame token, row 1 the rest-frame token.
        let values: [Float] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
        let token: MLXArray = MLXArray(values).reshaped([1, 2, 2, 3])
        let expanded: MLXArray = sliceExpandAndFlatten(token, batch: 1, frames: 3, firstNumFrame: 1)
        #expect(expanded.shape == [3, 2, 3])
        #expect(expanded[0, 0, 0].item(Float.self) == 1)
        #expect(expanded[1, 0, 0].item(Float.self) == 7)
        #expect(expanded[2, 1, 2].item(Float.self) == 12)
    }

    @Test func sliceExpandAndFlattenShortRequestTakesPrefix() {
        let token: MLXArray = MLXArray.zeros([1, 2, 2, 3])
        let expanded: MLXArray = sliceExpandAndFlatten(token, batch: 2, frames: 1, firstNumFrame: 3)
        #expect(expanded.shape == [2, 2, 3])
    }
}
