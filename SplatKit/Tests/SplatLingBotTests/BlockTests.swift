import MLX
import MLXNN
import SplatLingBot
import Testing

@Suite struct BlockTests {
    @Test(arguments: ParityStream.allCases)
    func frameBlockMatchesPython(stream: ParityStream) throws {
        try Device.withDefaultDevice(stream.device) {
            let fixture = try LeafFixtures.load("block")
            let block = Block(
                dim: 64, numHeads: 4, mlpRatio: 4.0, initValues: 0.5, qkNorm: true,
                rope: RotaryPositionEmbedding2D(frequency: 100.0))
            try block.update(parameters: LeafFixtures.parameters(from: fixture), verify: .all)

            let y: MLXArray = block(fixture["input.x"]!, pos: fixture["input.pos"]!)
            let diff: Float = LeafFixtures.maxAbsDiff(y, fixture["output.y"]!)
            LeafFixtures.report("\(stream) block", diff)
            #expect(diff < stream.tolerance)
        }
    }

    @Test(arguments: ParityStream.allCases)
    func sdpaBlockStreamingMatchesPython(stream: ParityStream) throws {
        try Device.withDefaultDevice(stream.device) {
            let fixture = try LeafFixtures.load("sdpa_block")
            let block = SDPABlock(
                dim: 64, numHeads: 4, mlpRatio: 4.0, initValues: 0.5, qkNorm: true,
                rope: RotaryPositionEmbedding2D(frequency: 100.0),
                kvCacheSlidingWindow: 2, kvCacheScaleFrames: 1,
                kvCacheCrossFrameSpecial: true, kvCacheIncludeScaleFrames: true, kvCacheCameraOnly: false)
            try block.update(parameters: LeafFixtures.parameters(from: fixture), verify: .all)

            let cache = KVCache()
            let framesPerStep: [Int] = [2, 1, 1, 1, 1, 1]
            for (step, frames) in framesPerStep.enumerated() {
                let x: MLXArray = fixture["input.x_\(step)"]!
                let cos: MLXArray = fixture["input.cos_\(step)"]!
                let sin: MLXArray = fixture["input.sin_\(step)"]!
                let y: MLXArray = block(
                    x, pos: nil, pos3d: (cos, sin), enable3dRope: true,
                    kvCache: cache, globalIdx: 0, numFramePerBlock: frames, numRegisterTokens: 2)
                let diff: Float = LeafFixtures.maxAbsDiff(y, fixture["output.y_\(step)"]!)
                LeafFixtures.report("\(stream) sdpa_block.step\(step)", diff)
                #expect(diff < stream.tolerance)
            }

            for key in ["k_0", "v_0", "k_0_special", "v_0_special"] {
                let expected: MLXArray = fixture["output.cache_\(key)"]!
                guard let cached = cache.get(key) else {
                    Issue.record("cache \(key) is missing")
                    continue
                }
                let diff: Float = LeafFixtures.maxAbsDiff(cached, expected)
                LeafFixtures.report("\(stream) sdpa_block.cache_\(key)", diff)
                #expect(diff < stream.tolerance)
            }
        }
    }

    @Test(arguments: ParityStream.allCases)
    func cameraBlockStreamingWithSkipAppendMatchesPython(stream: ParityStream) throws {
        try Device.withDefaultDevice(stream.device) {
            let fixture = try LeafFixtures.load("camera_block")
            let block = CameraBlock(
                dim: 64, numHeads: 4, mlpRatio: 4.0, initValues: 0.5, qkNorm: false,
                kvCacheSlidingWindow: 3, kvCacheScaleFrames: 2,
                kvCacheCrossFrameSpecial: true, kvCacheIncludeScaleFrames: true, kvCacheCameraOnly: false)
            try block.update(parameters: LeafFixtures.parameters(from: fixture), verify: .all)

            let cache = KVCache()
            for step in 0 ..< 8 {
                cache.skipAppend = (step == 4)
                let x: MLXArray = fixture["input.x_\(step)"]!
                let cos: MLXArray = fixture["input.cos_\(step)"]!
                let sin: MLXArray = fixture["input.sin_\(step)"]!
                let y: MLXArray = block(
                    x, pos3d: (cos, sin), kvCache: cache, globalIdx: 0, numFramePerBlock: 1, enable3dRope: true)
                let diff: Float = LeafFixtures.maxAbsDiff(y, fixture["output.y_\(step)"]!)
                LeafFixtures.report("\(stream) camera_block.step\(step)", diff)
                #expect(diff < stream.tolerance)
            }
            cache.skipAppend = false

            for key in ["k_0", "v_0", "k_0_special", "v_0_special"] {
                guard let expected = fixture["output.cache_\(key)"] else {
                    #expect(cache.get(key) == nil, "\(key) should be absent")
                    continue
                }
                guard let cached = cache.get(key) else {
                    Issue.record("cache \(key) is missing")
                    continue
                }
                let diff: Float = LeafFixtures.maxAbsDiff(cached, expected)
                LeafFixtures.report("\(stream) camera_block.cache_\(key)", diff)
                #expect(diff < stream.tolerance)
            }
        }
    }
}
