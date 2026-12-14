import Foundation
import SplatCore
import Testing
@testable import SplatIO

@Suite struct LingBotPointSourceTests {
    @Test func lingBotPosesSelectLingBotAsPointCloudSource() {
        let frames: [CapturedFrame] = [CapturedFrame(name: "a.png", data: Data([1]), sourceName: "a.png", timestamp: nil)]
        let pose = EstimatedImagePose(name: "a.png", cameraIndex: 0, rotation: SIMD4<Double>(1, 0, 0, 0),
                                      translation: SIMD3<Double>(0, 0, 0))
        let camera = EstimatedCamera(modelID: 1, width: 4, height: 4, params: [1, 1, 2, 2])
        let result = PoseEstimationResult(cameras: [camera], images: [pose], points: [])
        let empty = ProjectContents(manifest: ProjectManifest(), files: [:])
        let lingBot = ProjectBundle.importEstimatedPoses(frames: frames, result: result, inputKind: .video,
                                                         method: .lingBot, into: empty)
        #expect(lingBot.manifest.training.denseInit.source == .lingBot)
        let apple = ProjectBundle.importEstimatedPoses(frames: frames, result: result, inputKind: .video,
                                                       method: .apple, into: empty)
        #expect(apple.manifest.training.denseInit.source == .depthModel)
    }
}
