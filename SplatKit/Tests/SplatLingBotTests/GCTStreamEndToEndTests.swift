import Foundation
import MLX
import MLXNN
import SplatLingBot
import Testing

/// End-to-end parity of `GCTStream.inferenceStreaming` on the 8 table photos against the PyTorch CPU reference
/// (out_orig_cpu, 518 x 518, num_scale_frames 4).
///
/// Skipped unless `LINGBOT_E2E_DIR` names a directory with:
/// - inputs518.safetensors: "images" (1, 8, 518, 518, 3) float32 from load_and_preprocess_images
/// - out_orig_cpu.safetensors: "pose_enc" (1, 8, 9) and "depth" (1, 8, 518, 518, 1) from the PyTorch CPU run
/// - lingbot-map-long-mlx-fp32.safetensors: the converted weights (1342 keys)
@Suite struct GCTStreamEndToEndTests {
    /// Outputs of one run on one stream, with the timing and peak memory of that run.
    struct Run {
        let poseEnc: MLXArray
        let depth: MLXArray
        let depthConf: MLXArray
        let applied: Int
        let modelParameters: Int
        let dropped: Int
        let frameIdx: Int
        let seconds: Double
        let peakBytes: Int
    }

    static func environmentDirectory() -> URL? {
        guard let value = ProcessInfo.processInfo.environment["LINGBOT_E2E_DIR"], !value.isEmpty else {
            return nil
        }
        return URL(fileURLWithPath: value, isDirectory: true)
    }

    /// Builds GCTStream with the run_variant.py configuration, loads the weights and streams the 8 frames.
    static func run(_ directory: URL, stream: ParityStream) throws -> Run {
        let model = GCTStream(
            imgSize: 518, patchSize: 14, embedDim: 1024, enable3dRope: true, maxFrameNum: 1024,
            kvCacheSlidingWindow: 64, kvCacheScaleFrames: 8, kvCacheCrossFrameSpecial: true,
            kvCacheIncludeScaleFrames: true, kvCacheCameraOnly: false, cameraNumIterations: 4)
        let weightsPath: String = directory.appendingPathComponent("lingbot-map-long-mlx-fp32.safetensors").path
        let report = try LingBotWeightLoader.load(into: model, from: weightsPath)

        let inputs: [String: MLXArray] = try loadArrays(url: directory.appendingPathComponent("inputs518.safetensors"))
        let images: MLXArray = inputs["images"]!
        eval(images)

        Memory.peakMemory = 0
        let start: Date = Date()
        let predictions = try model.inferenceStreaming(images: images, numScaleFrames: 4, keyframeInterval: 1)
        eval(predictions.poseEnc, predictions.depth, predictions.depthConf)
        let seconds: Double = Date().timeIntervalSince(start)
        let peak: Int = Memory.peakMemory

        return Run(
            poseEnc: predictions.poseEnc,
            depth: predictions.depth,
            depthConf: predictions.depthConf,
            applied: report.appliedKeys,
            modelParameters: report.modelParameterKeys,
            dropped: report.droppedKeys.count,
            frameIdx: model.camera_head?.frame_idx ?? -1,
            seconds: seconds,
            peakBytes: peak)
    }

    @Test func endToEndMatchesPyTorchReference() throws {
        guard let directory = Self.environmentDirectory() else {
            print("[LingBot e2e] skipped: set LINGBOT_E2E_DIR to run the end-to-end comparison")
            return
        }
        let reference: [String: MLXArray] = try loadArrays(
            url: directory.appendingPathComponent("out_orig_cpu.safetensors"))
        let refPose: MLXArray = reference["pose_enc"]!
        let refDepth: MLXArray = reference["depth"]!

        let cpu: Run = try Device.withDefaultDevice(.cpu) { try Self.run(directory, stream: .cpu) }
        Memory.clearCache()
        let gpu: Run = try Device.withDefaultDevice(.gpu) { try Self.run(directory, stream: .gpu) }

        print("[LingBot e2e] weights applied: \(cpu.applied) of \(cpu.modelParameters) model parameters, dropped \(cpu.dropped)")
        print("[LingBot e2e] camera frame_idx after 8 frames: \(cpu.frameIdx) (cpu), \(gpu.frameIdx) (gpu)")
        print("[LingBot e2e] wall time cpu \(cpu.seconds) s, gpu \(gpu.seconds) s")
        print("[LingBot e2e] gpu peak memory \(gpu.peakBytes) bytes (\(Double(gpu.peakBytes) / 1_048_576) MiB)")

        let cpuPoseDiff: Float = LeafFixtures.maxAbsDiff(cpu.poseEnc, refPose)
        let cpuDepthDiff: Float = LeafFixtures.maxAbsDiff(cpu.depth, refDepth)
        let gpuPoseDiff: Float = LeafFixtures.maxAbsDiff(gpu.poseEnc, refPose)
        let gpuDepthDiff: Float = LeafFixtures.maxAbsDiff(gpu.depth, refDepth)
        let gapPoseDiff: Float = LeafFixtures.maxAbsDiff(gpu.poseEnc, cpu.poseEnc)
        let gapDepthDiff: Float = LeafFixtures.maxAbsDiff(gpu.depth, cpu.depth)
        let gapDepthConfDiff: Float = LeafFixtures.maxAbsDiff(gpu.depthConf, cpu.depthConf)
        print("[LingBot e2e] cpu vs pytorch: pose_enc \(cpuPoseDiff), depth \(cpuDepthDiff)")
        print("[LingBot e2e] gpu vs pytorch: pose_enc \(gpuPoseDiff), depth \(gpuDepthDiff)")
        print("[LingBot e2e] gpu vs cpu: pose_enc \(gapPoseDiff), depth \(gapDepthDiff), depth_conf \(gapDepthConfDiff)")

        // Optional: LINGBOT_E2E_OUT names a directory that receives both runs as safetensors, for comparison with Python.
        if let outDirectory = ProcessInfo.processInfo.environment["LINGBOT_E2E_OUT"] {
            for (name, run) in [("cpu", cpu), ("gpu", gpu)] {
                try save(
                    arrays: ["pose_enc": run.poseEnc, "depth": run.depth, "depth_conf": run.depthConf],
                    url: URL(fileURLWithPath: "\(outDirectory)/swift_\(name)_out.safetensors"))
            }
        }

        #expect(cpu.applied == 1342)
        #expect(cpu.dropped == 0)
        #expect(cpuPoseDiff < 1e-3)
        #expect(cpuDepthDiff < 1e-2)
        // The GPU stream runs float32 Metal kernels and does not meet the CPU bound. Measured: pose 1.3e-3, depth 0.167
        // against PyTorch. The Python MLX GPU port measures 1.5e-3 and 0.160 on the same inputs. These are sanity bounds.
        #expect(gpuPoseDiff < 1e-2)
        #expect(gpuDepthDiff < 0.5)
    }
}
