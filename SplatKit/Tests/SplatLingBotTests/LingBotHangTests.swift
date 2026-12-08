import Foundation
import MLX
import SplatCore
import SplatIO
import Testing
@testable import SplatLingBot

/// Manual timing run of the LingBot pose estimation on real photos, to look for the stall seen before. Skipped unless
/// `LINGBOT_HANG_WEIGHTS` names the converted weights and `LINGBOT_HANG_IMAGES` names a folder with JPEGs. Timing lines
/// go to stderr, which is not buffered, so they show even when the run stalls.
@Suite struct LingBotHangTests {
    static func log(_ message: String) {
        FileHandle.standardError.write(Data("[HANG] \(message)\n".utf8))
    }

    @Test func poseRunOnRealPhotosTimes() async throws {
        guard let weights = ProcessInfo.processInfo.environment["LINGBOT_HANG_WEIGHTS"],
              let folder = ProcessInfo.processInfo.environment["LINGBOT_HANG_IMAGES"] else {
            return
        }
        let limit: Int = Int(ProcessInfo.processInfo.environment["LINGBOT_HANG_FRAMES"] ?? "8") ?? 8
        let names: [String] = try FileManager.default.contentsOfDirectory(atPath: folder)
            .filter { $0.lowercased().hasSuffix(".jpg") }
            .sorted()
            .prefix(limit)
            .map { $0 }
        var frames: [CapturedFrame] = []
        for name in names {
            let data: Data = try Data(contentsOf: URL(fileURLWithPath: folder).appendingPathComponent(name))
            frames.append(CapturedFrame(name: name, data: data, sourceName: name, timestamp: nil))
        }
        Self.log("frames: \(frames.count)")

        let start: Date = Date()
        let provider = LingBotPoseProvider(weightsURL: URL(fileURLWithPath: weights)) { status in
            let megabytes: (Int) -> String = { bytes in String(format: "%.0f MB", Double(bytes) / 1_048_576) }
            Self.log("\(String(format: "%.1f", Date().timeIntervalSince(start))) s: \(status) | active \(megabytes(Memory.activeMemory)), cache \(megabytes(Memory.cacheMemory)), peak \(megabytes(Memory.peakMemory))")
        }
        do {
            let result: PoseEstimationResult = try await provider.estimatePoses(for: frames)
            Self.log("done in \(String(format: "%.1f", Date().timeIntervalSince(start))) s, images \(result.images.count), points \(result.points.count)")
            LingBotModelCache.shared.unload()
            #expect(result.images.count == frames.count)
        } catch {
            Self.log("failed after \(String(format: "%.1f", Date().timeIntervalSince(start))) s: \(error)")
            Issue.record("pose run failed: \(error)")
        }
    }
}
