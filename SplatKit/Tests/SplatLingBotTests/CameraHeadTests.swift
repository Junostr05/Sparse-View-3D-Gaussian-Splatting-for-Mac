import MLX
import MLXNN
import SplatLingBot
import Testing

@Suite struct CameraHeadTests {
    /// The streaming scenario GCTStream.inference_streaming drives: a scale step with 2 frames, single-frame steps, and a
    /// skip-append step (step 3). Pose outputs are compared for every iteration of every step.
    private func runStreaming(stream: ParityStream, label: String, enable3dRope: Bool) throws {
        let fixture = try LeafFixtures.load("camera_head")
        let head = CameraCausalHead(
            dimIn: 128, trunkDepth: 1, numHeads: 1, mlpRatio: 1.0, initValues: 0.5,
            transAct: "linear", quatAct: "linear", flAct: "relu", numIterations: 2,
            kvCacheSlidingWindow: 3, kvCacheScaleFrames: 2,
            kvCacheCrossFrameSpecial: true, kvCacheIncludeScaleFrames: true, kvCacheCameraOnly: false,
            enable3dRope: enable3dRope, maxFrameNum: 1024, ropeTheta: 10000.0)
        try head.update(parameters: LeafFixtures.parameters(from: fixture), verify: .all)

        let steps: [Int] = [2, 1, 1, 1, 1]
        let skipSteps: Set<Int> = [3]
        for (step, frames) in steps.enumerated() {
            if skipSteps.contains(step) {
                for cache in head.kv_cache ?? [] {
                    cache.skipAppend = true
                }
            }
            let tokens: MLXArray = fixture["input.tokens_\(step)"]!
            let poses: [MLXArray] = try head(
                [tokens], numIterations: 2, numFramePerBlock: step == 0 ? frames : 1)
            if skipSteps.contains(step) {
                for cache in head.kv_cache ?? [] {
                    cache.skipAppend = false
                }
            }

            for (iteration, pose) in poses.enumerated() {
                let expected: MLXArray = fixture["output.\(label)_pose_\(step)_\(iteration)"]!
                let diff: Float = LeafFixtures.maxAbsDiff(pose, expected)
                LeafFixtures.report("\(stream) camera_head.\(label).step\(step).iter\(iteration)", diff)
                #expect(diff < stream.tolerance)
            }
        }
    }

    @Test(arguments: ParityStream.allCases)
    func streamingWithRope3DMatchesPython(stream: ParityStream) throws {
        try Device.withDefaultDevice(stream.device) {
            try runStreaming(stream: stream, label: "rope", enable3dRope: true)
        }
    }

    @Test(arguments: ParityStream.allCases)
    func streamingWithoutRope3DMatchesPython(stream: ParityStream) throws {
        try Device.withDefaultDevice(stream.device) {
            try runStreaming(stream: stream, label: "norope", enable3dRope: false)
        }
    }
}
