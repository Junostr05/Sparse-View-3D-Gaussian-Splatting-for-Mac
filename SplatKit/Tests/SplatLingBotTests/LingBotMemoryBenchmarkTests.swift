import Foundation
import MLX
import SplatCore
import Testing
@testable import SplatLingBot

/// Manual measurement of one window's memory and depth. Skipped unless `LINGBOT_E2E_WEIGHTS` and `LINGBOT_E2E_IMAGES`
/// are set. `LINGBOT_BENCH_OUT` writes the depth values; `LINGBOT_BENCH_REFERENCE` compares against such a file.
@Suite struct LingBotMemoryBenchmarkTests {
    @Test func oneWindow() throws {
        let environment = ProcessInfo.processInfo.environment
        guard let weights = environment["LINGBOT_E2E_WEIGHTS"], let folder = environment["LINGBOT_E2E_IMAGES"] else {
            return
        }
        let count = Int(environment["LINGBOT_BENCH_FRAMES"] ?? "32") ?? 32
        let names = try FileManager.default.contentsOfDirectory(atPath: folder).filter { $0.hasSuffix(".png") }.sorted()
        let frames = try (0 ..< count).map {
            try LingBotPreprocessing.preprocess(Data(contentsOf: URL(fileURLWithPath: folder).appendingPathComponent(names[$0 * 3])))
        }
        var values: [Float] = []
        for frame in frames { values.append(contentsOf: frame.rgb) }
        let images = MLXArray(values, [1, count, frames[0].height, frames[0].width, 3])

        let start = Date()
        var active = 0
        Memory.peakMemory = 0
        let (depth, pose): ([Float], [Float]) = try LingBotModelCache.shared.withModel(weightsURL: URL(fileURLWithPath: weights)) { model in
            let predictions = try model.inferenceStreaming(images: images, numScaleFrames: 4, keyframeInterval: 1)
            eval(predictions.depth, predictions.poseEnc)
            active = Memory.activeMemory
            return (predictions.depth.asArray(Float.self), predictions.poseEnc.asArray(Float.self))
        }
        let gigabyte = 1_073_741_824.0
        var line = String(format: "[BENCH] frames %d: peak %.2f GB, active at end %.2f GB, %.1f s",
                          count, Double(Memory.peakMemory) / gigabyte, Double(active) / gigabyte,
                          Date().timeIntervalSince(start))
        if let path = environment["LINGBOT_BENCH_REFERENCE"] {
            let data = try Data(contentsOf: URL(fileURLWithPath: path))
            let reference: [Float] = data.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
            let all = depth + pose
            #expect(reference.count == all.count)
            var relative: [Float] = []
            for i in stride(from: 0, to: depth.count, by: 37) {
                relative.append(abs(depth[i] - reference[i]) / max(abs(reference[i]), 1e-6))
            }
            relative.sort()
            var poseMax: Float = 0
            for i in depth.count ..< min(all.count, reference.count) { poseMax = max(poseMax, abs(all[i] - reference[i])) }
            line += String(format: " | depth rel. diff median %.5f, 99th %.5f, pose max abs diff %.5f",
                           relative[relative.count / 2], relative[relative.count * 99 / 100], poseMax)
        }
        if let path = environment["LINGBOT_BENCH_OUT"] {
            let all = depth + pose
            try all.withUnsafeBytes { Data($0) }.write(to: URL(fileURLWithPath: path))
        }
        FileHandle.standardError.write(Data((line + "\n").utf8))
    }
}
