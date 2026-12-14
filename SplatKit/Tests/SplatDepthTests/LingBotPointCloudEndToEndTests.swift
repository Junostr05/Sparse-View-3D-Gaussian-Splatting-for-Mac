import Foundation
import SplatCore
import SplatIO
import SplatLingBot
import Testing
@testable import SplatDepth

/// Manual end-to-end run of the LingBot-Map point cloud on real frames. Skipped unless `LINGBOT_E2E_MODELS` names the
/// model store root (the folder that holds `lingbot-map/`) and `LINGBOT_E2E_IMAGES` a folder with PNG or JPEG frames.
/// `LINGBOT_E2E_FRAMES` limits the frames (default 24). Lines go to stderr.
@Suite struct LingBotPointCloudEndToEndTests {
    static func log(_ message: String) {
        FileHandle.standardError.write(Data("[E2E] \(message)\n".utf8))
    }

    @Test func denseCloudHasFarMorePointsThanThePosesStep() async throws {
        let environment: [String: String] = ProcessInfo.processInfo.environment
        guard let models = environment["LINGBOT_E2E_MODELS"], let folder = environment["LINGBOT_E2E_IMAGES"] else {
            return
        }
        let limit: Int = Int(environment["LINGBOT_E2E_FRAMES"] ?? "24") ?? 24
        let allNames: [String] = try FileManager.default.contentsOfDirectory(atPath: folder)
            .filter { ["png", "jpg", "jpeg"].contains(($0 as NSString).pathExtension.lowercased()) }
            .sorted()
        // Evenly spread over the folder, so the frames cover the whole path.
        var names: [String] = []
        for index in 0 ..< min(limit, allNames.count) {
            names.append(allNames[index * allNames.count / min(limit, allNames.count)])
        }
        var frames: [CapturedFrame] = []
        for name in names {
            let data: Data = try Data(contentsOf: URL(fileURLWithPath: folder).appendingPathComponent(name))
            frames.append(CapturedFrame(name: name, data: data, sourceName: name, timestamp: nil))
        }
        Self.log("frames: \(frames.count)")

        let store: ModelStore = ModelStore(rootDirectory: URL(fileURLWithPath: models))
        let lingBotStore: LingBotModelStore = LingBotModelStore(
            rootDirectory: URL(fileURLWithPath: models).appendingPathComponent("lingbot-map", isDirectory: true))
        let weights: URL = try #require(lingBotStore.installedWeightsURL())

        let start: Date = Date()
        let provider: LingBotPoseProvider = LingBotPoseProvider(weightsURL: weights) { status in
            Self.log("\(Int(Date().timeIntervalSince(start))) s: \(status)")
        }
        let poses: PoseEstimationResult = try await provider.estimatePoses(for: frames)
        Self.log("poses: \(poses.images.count) images, \(poses.points.count) pose points")

        var contents: ProjectContents = ProjectBundle.importEstimatedPoses(
            frames: frames, result: poses, inputKind: .video, method: .lingBot,
            into: ProjectContents(manifest: ProjectManifest(), files: [:]))
        contents.manifest.training.denseInit.source = .lingBot
        // `LINGBOT_E2E_OUTPUT` writes the project with these poses, to open it in the app.
        if let output = environment["LINGBOT_E2E_OUTPUT"] {
            for (path, data) in try ProjectBundle.encode(contents) {
                let target: URL = URL(fileURLWithPath: output).appendingPathComponent(path)
                try FileManager.default.createDirectory(at: target.deletingLastPathComponent(),
                                                        withIntermediateDirectories: true)
                try data.write(to: target)
            }
        }
        contents.manifest.training.denseInit.maxPoints = 1_000_000   // the app's preview limit

        let run: DepthPreparedRun = try await DepthPipeline.prepare(
            contents: contents, store: store, progress: { text in
                Self.log("\(Int(Date().timeIntervalSince(start))) s: \(text)")
            })
        for warning in run.warnings {
            Self.log("warning: \(warning)")
        }
        var aligned: Int = 0
        for (index, row) in run.statuses.enumerated() {
            if case .aligned = row.status {
                aligned += 1
            }
            Self.log("view \(index) \(row.name): \(row.status)")
        }
        Self.log("estimator \(run.estimator.rawValue), \(run.estimatorNote); aligned views: \(aligned) of \(run.statuses.count)")
        #expect(aligned >= run.statuses.count * 9 / 10)
        let cloud: GaussianCloud = await DepthPipeline.previewCloud(run)
        Self.log("dense cloud: \(cloud.count) points (poses step: \(poses.points.count)) in \(Int(Date().timeIntervalSince(start))) s")
        let bounds: Bounds = cloud.robustBounds()
        Self.log("bounds min \(bounds.min) max \(bounds.max)")

        // "Generate Point Cloud" must show clearly more than the pose step did, not the same picture again.
        #expect(cloud.count >= 3 * poses.points.count)
    }
}
