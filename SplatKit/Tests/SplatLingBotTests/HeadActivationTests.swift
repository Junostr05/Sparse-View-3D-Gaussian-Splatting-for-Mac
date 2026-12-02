import MLX
import MLXNN
import SplatLingBot
import Testing

@Suite struct HeadActivationTests {
    @Test(arguments: ParityStream.allCases)
    func basePoseActAndActivatePoseMatchPython(stream: ParityStream) throws {
        try Device.withDefaultDevice(stream.device) {
            let fixture = try LeafFixtures.load("head_act")
            let pose: MLXArray = fixture["input.pose"]!

            for actType in ["linear", "inv_log", "exp", "relu"] {
                let out: MLXArray = try basePoseAct(pose, actType: actType)
                let diff: Float = LeafFixtures.maxAbsDiff(out, fixture["output.base_\(actType)"]!)
                LeafFixtures.report("\(stream) base_pose_act.\(actType)", diff)
                #expect(diff < stream.tolerance)
            }

            let poseLinearRelu: MLXArray = try activatePose(pose, transAct: "linear", quatAct: "linear", flAct: "relu")
            let diffLinearRelu: Float = LeafFixtures.maxAbsDiff(poseLinearRelu, fixture["output.pose_linear_linear_relu"]!)
            LeafFixtures.report("\(stream) activate_pose.linear_linear_relu", diffLinearRelu)
            #expect(diffLinearRelu < stream.tolerance)

            let poseLog: MLXArray = try activatePose(pose, transAct: "inv_log", quatAct: "exp", flAct: "inv_log")
            let diffLog: Float = LeafFixtures.maxAbsDiff(poseLog, fixture["output.pose_inv_log_exp_inv_log"]!)
            LeafFixtures.report("\(stream) activate_pose.inv_log_exp_inv_log", diffLog)
            #expect(diffLog < stream.tolerance)
        }
    }

    @Test(arguments: ParityStream.allCases)
    func activateHeadMatchesPython(stream: ParityStream) throws {
        try Device.withDefaultDevice(stream.device) {
            let fixture = try LeafFixtures.load("head_act")
            let fmap: MLXArray = fixture["input.fmap"]!

            let inverse: MLXArray = inverseLogTransform(fmap)
            let diffInverse: Float = LeafFixtures.maxAbsDiff(inverse, fixture["output.inverse_log"]!)
            LeafFixtures.report("\(stream) inverse_log_transform", diffInverse)
            #expect(diffInverse < stream.tolerance)

            let combinations: [(String, String)] = [
                ("norm_exp", "expp1"), ("norm", "expp0"), ("exp", "sigmoid"), ("relu", "expp1"),
                ("inv_log", "expp1"), ("xy_inv_log", "expp1"), ("sigmoid", "expp1"), ("linear", "expp1"),
            ]
            for (activation, confActivation) in combinations {
                let (pts, conf) = try activateHead(fmap, activation: activation, confActivation: confActivation)
                let ptsDiff: Float = LeafFixtures.maxAbsDiff(pts, fixture["output.pts_\(activation)_\(confActivation)"]!)
                let confDiff: Float = LeafFixtures.maxAbsDiff(conf, fixture["output.conf_\(activation)_\(confActivation)"]!)
                LeafFixtures.report("\(stream) activate_head.pts.\(activation)_\(confActivation)", ptsDiff)
                LeafFixtures.report("\(stream) activate_head.conf.\(activation)_\(confActivation)", confDiff)
                #expect(ptsDiff < stream.tolerance)
                #expect(confDiff < stream.tolerance)
            }
        }
    }

    @Test func unknownActivationNamesThrow() {
        let pose = MLXArray.zeros([1, 9])
        #expect(throws: HeadActivationError.unknownActType("bogus")) {
            _ = try basePoseAct(pose, actType: "bogus")
        }
        let fmap = MLXArray.zeros([1, 2, 2, 4])
        #expect(throws: HeadActivationError.unknownActivation("bogus")) {
            _ = try activateHead(fmap, activation: "bogus")
        }
        #expect(throws: HeadActivationError.unknownConfActivation("bogus")) {
            _ = try activateHead(fmap, confActivation: "bogus")
        }
    }
}
