import MLX
import MLXNN

// Port of lingbot_map_mlx/models/gct_base.py (GCTBase). Images are NHWC with a frame axis: (B, S, H, W, 3), values in [0, 1].
//
// Deviations from Python:
// - The point and local-point heads are not built. Their outputs (world_points, cam_points) are not part of the streaming
//   result, and the checkpoint has no point_head keys.
// - The heads are passed in by the subclass (Python builds them in `_build_*` hooks). The camera head is the causal
//   CameraCausalHead, the only one the streaming path reaches.
// - The base `__call__` always runs the causal camera head. Python's `causal_inference=False` path is not ported.

/// One forward pass of the heads: the last camera pose encoding of the pass, depth and depth confidence.
public struct GCTPredictions {
    /// (B, S, 9): activated pose encoding of the last refinement iteration.
    public let poseEnc: MLXArray
    /// (B, S, H, W, 1).
    public let depth: MLXArray
    /// (B, S, H, W).
    public let depthConf: MLXArray
}

/// Python `GCTBase`: the aggregator with the camera and depth heads on top of its features.
open class GCTBase: Module {
    public let img_size: Int
    public let patch_size: Int
    public let embed_dim: Int

    public var aggregator: AggregatorBase
    public var camera_head: CameraCausalHead?
    public var depth_head: DPTHead?

    public init(
        imgSize: Int,
        patchSize: Int,
        embedDim: Int,
        aggregator: AggregatorBase,
        cameraHead: CameraCausalHead,
        depthHead: DPTHead
    ) {
        self.img_size = imgSize
        self.patch_size = patchSize
        self.embed_dim = embedDim
        self.aggregator = aggregator
        self.camera_head = cameraHead
        self.depth_head = depthHead
        super.init()
    }

    /// Python `_aggregate_features`: the aggregator features the heads read. Implemented by the subclass.
    open func aggregateFeatures(
        _ images: MLXArray, numFrameForScale: Int?, numFramePerBlock: Int
    ) -> (features: [MLXArray], patchStartIdx: Int) {
        preconditionFailure("GCTBase subclasses must implement aggregateFeatures")
    }

    /// Python `GCTBase.__call__` for the causal path: aggregate, then the camera and depth heads.
    open func callAsFunction(
        _ images: MLXArray,
        numFrameForScale: Int? = nil,
        numFramePerBlock: Int = 1
    ) throws -> GCTPredictions {
        precondition(images.ndim == 5, "images must be (B, S, H, W, C)")
        let aggregated = aggregateFeatures(
            images, numFrameForScale: numFrameForScale, numFramePerBlock: numFramePerBlock)

        guard let camera_head else {
            preconditionFailure("GCTBase needs a camera head")
        }
        let poseEncList: [MLXArray] = try camera_head(
            aggregated.features, numIterations: nil, numFramePerBlock: numFramePerBlock)
        let poseEnc: MLXArray = poseEncList[poseEncList.count - 1]

        guard let depth_head else {
            preconditionFailure("GCTBase needs a depth head")
        }
        let depthOut = try depth_head(
            aggregated.features, images: images, patchStartIdx: aggregated.patchStartIdx)
        return GCTPredictions(poseEnc: poseEnc, depth: depthOut.0, depthConf: depthOut.1)
    }
}
