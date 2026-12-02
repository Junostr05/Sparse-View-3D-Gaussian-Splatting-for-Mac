import Foundation
import MLX
import MLXNN
import SplatLingBot
import Testing

/// GCTStream unit parity on small random inputs: 6 frames of 56 x 56 noise, 2 scale frames, the real converted weights,
/// against the Python MLX GCTStream on the CPU stream (make_gct_small_fixture.py).
///
/// Needs `LINGBOT_E2E_DIR` with gct_small.safetensors (input.images, output.pose_enc, output.depth, output.depth_conf)
/// and lingbot-map-long-mlx-fp32.safetensors. Skipped otherwise. A random-weight GCT would need a multi-gigabyte fixture,
/// so the weights come from the environment.
@Suite struct GCTStreamSmallInputTests {
    @Test(arguments: ParityStream.allCases)
    func smallRandomInputsMatchPython(stream: ParityStream) throws {
        guard let directory = GCTStreamEndToEndTests.environmentDirectory() else {
            print("[LingBot small] skipped: set LINGBOT_E2E_DIR to run the GCT small-input comparison")
            return
        }
        let fixture: [String: MLXArray] = try loadArrays(url: directory.appendingPathComponent("gct_small.safetensors"))
        let images: MLXArray = fixture["input.images"]!

        try Device.withDefaultDevice(stream.device) {
            // The checkpoint's DINO positional table is the 518-px one (1370 positions). Python's non-strict load replaces its
            // 56-px table with that one, so the Swift model is built at 518 px too; the 56-px input is interpolated as before.
            let model = GCTStream(
                imgSize: 518, patchSize: 14, embedDim: 1024, enable3dRope: true, maxFrameNum: 1024,
                kvCacheSlidingWindow: 64, kvCacheScaleFrames: 8, kvCacheCrossFrameSpecial: true,
                kvCacheIncludeScaleFrames: true, kvCacheCameraOnly: false, cameraNumIterations: 4)
            let weightsPath: String = directory.appendingPathComponent("lingbot-map-long-mlx-fp32.safetensors").path
            let report = try LingBotWeightLoader.load(into: model, from: weightsPath)
            #expect(report.appliedKeys == 1342)

            let predictions = try model.inferenceStreaming(images: images, numScaleFrames: 2, keyframeInterval: 1)
            let poseDiff: Float = LeafFixtures.maxAbsDiff(predictions.poseEnc, fixture["output.pose_enc"]!)
            let depthDiff: Float = LeafFixtures.maxAbsDiff(predictions.depth, fixture["output.depth"]!)
            let confDiff: Float = LeafFixtures.maxAbsDiff(predictions.depthConf, fixture["output.depth_conf"]!)
            LeafFixtures.report("\(stream) gct_small.pose_enc", poseDiff)
            LeafFixtures.report("\(stream) gct_small.depth", depthDiff)
            LeafFixtures.report("\(stream) gct_small.depth_conf", confDiff)
            #expect(poseDiff < stream.tolerance)
            #expect(depthDiff < stream.tolerance)
            #expect(confDiff < stream.tolerance)
        }
    }
}
