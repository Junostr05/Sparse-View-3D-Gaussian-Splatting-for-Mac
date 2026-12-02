import MLX
import MLXNN
import SplatLingBot
import Testing

@Suite struct WeightLoaderTests {
    @Test func mapsCameraModulationIndexToNamedLayer() {
        #expect(LingBotWeightLoader.mapKey("camera_head.poseLN_modulation.1.weight") == "camera_head.poseLN_modulation_1.weight")
        #expect(LingBotWeightLoader.mapKey("camera_head.poseLN_modulation.0.weight") == nil)
    }

    @Test func mapsScratchToFlatAttributes() {
        #expect(LingBotWeightLoader.mapKey("depth_head.scratch.layer1_rn.weight") == "depth_head.scratch_layer1_rn.weight")
        #expect(LingBotWeightLoader.mapKey("depth_head.scratch.refinenet2.resConfUnit1.conv1.bias")
            == "depth_head.scratch_refinenet2.resConfUnit1.conv1.bias")
        #expect(LingBotWeightLoader.mapKey("depth_head.scratch.output_conv2.0.weight") == "depth_head.scratch_output_conv2_0.weight")
        #expect(LingBotWeightLoader.mapKey("depth_head.scratch.output_conv2.2.bias") == "depth_head.scratch_output_conv2_1.bias")
    }

    @Test func keepsAlreadyMlxKeysAndDropsSkipAdd() {
        #expect(LingBotWeightLoader.mapKey("aggregator.frame_blocks.0.attn.qkv.weight") == "aggregator.frame_blocks.0.attn.qkv.weight")
        #expect(LingBotWeightLoader.mapKey("depth_head.norm.weight") == "depth_head.norm.weight")
        #expect(LingBotWeightLoader.mapKey("depth_head.skip_add.weight") == nil)
    }

    @Test func rejectsNonSafetensorsFiles() {
        let model = Linear(4, 4)
        #expect(throws: LingBotWeightLoader.LoadError.unsupportedFormat("weights.npz")) {
            _ = try LingBotWeightLoader.load(into: model, from: "weights.npz")
        }
    }

    @Test func reportsMissingParametersInsteadOfLoadingPartially() {
        let model = Linear(4, 4)
        let weights: [String: MLXArray] = ["weight": MLXArray.zeros([4, 4])]
        #expect(throws: LingBotWeightLoader.LoadError.self) {
            _ = try LingBotWeightLoader.apply(weights, to: model)
        }
    }
}
