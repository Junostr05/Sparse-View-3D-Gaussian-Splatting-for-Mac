import MLX
import MLXNN

// Port of lingbot_map_mlx/heads/camera_head.py: modulate and CameraCausalHead, the streaming camera head that
// GCTStream._build_camera_head always builds. Only the causal (KV-cache) path is ported.
//
// Not ported:
// - CameraHead (the non-causal head with plain Block trunk): no caller reaches it from inference_streaming.
// - The causal_inference=False path (kv_cache None): it needs CausalAttention's block-causal mask branch, which is not ported.
// - sliding_window_size, attend_to_scale_frames, num_random_frames, the video mask, num_frame_for_scale and is_scale_frames:
//   the Python CausalAttention cache branch never reads them (it uses the kv_cache_* values of the head), so they are dropped.
// - elementwise_attn_output_gate, enable_ulysses_cp, attn_class and pose_encoding_type (only absT_quaR_FoV exists).
//
// Python SiLU is MLXNN's SiLU (no parameters), used under the same attribute name poseLN_modulation_0.

/// Python `modulate`: x * (1 + scale) + shift.
public func modulate(_ x: MLXArray, shift: MLXArray, scale: MLXArray) -> MLXArray {
    let scaled: MLXArray = scale + Float(1.0)
    return x * scaled + shift
}

/// Python `CameraCausalHead` (absT_quaR_FoV, 9 pose channels). Each call is one streaming step; the KV cache holds one
/// `KVCache` per refinement iteration, created on the first call (Python `kv_cache`).
open class CameraCausalHead: Module {
    public let trans_act: String
    public let quat_act: String
    public let fl_act: String
    public let trunk_depth: Int
    public let num_iterations: Int
    public let enable_3d_rope: Bool
    public let target_dim: Int = 9

    /// 3D rope over (frame, height, width) positions, built only when `enable3dRope` is set (Python `rope3d`, None otherwise).
    public var rope3d: WanRotaryPosEmbed?
    public var trunk: [CameraBlock]
    public var token_norm: LayerNorm
    public var trunk_norm: LayerNorm
    public var empty_pose_tokens: MLXArray
    public var embed_pose: Linear
    public var poseLN_modulation_0: UnaryLayer
    public var poseLN_modulation_1: Linear
    public var adaln_norm: LayerNorm
    public var pose_branch: Mlp

    /// Python `kv_cache`: one cache per iteration, nil before the first causal call. Not a parameter.
    public var kv_cache: [KVCache]?
    /// Python `frame_idx`: frames seen so far, the frame index of the 3D rope.
    public var frame_idx: Int = 0

    public init(
        dimIn: Int,
        trunkDepth: Int = 4,
        numHeads: Int = 16,
        mlpRatio: Float = 4.0,
        initValues: Float = 0.01,
        transAct: String = "linear",
        quatAct: String = "linear",
        flAct: String = "relu",
        numIterations: Int = 4,
        kvCacheSlidingWindow: Int = 64,
        kvCacheScaleFrames: Int = 8,
        kvCacheCrossFrameSpecial: Bool = true,
        kvCacheIncludeScaleFrames: Bool = true,
        kvCacheCameraOnly: Bool = false,
        enable3dRope: Bool = false,
        maxFrameNum: Int = 1024,
        ropeTheta: Double = 10000.0
    ) {
        self.trans_act = transAct
        self.quat_act = quatAct
        self.fl_act = flAct
        self.trunk_depth = trunkDepth
        self.num_iterations = numIterations
        self.enable_3d_rope = enable3dRope

        if enable3dRope {
            let headDim: Int = dimIn / numHeads
            self.rope3d = WanRotaryPosEmbed(
                attentionHeadDim: headDim, patchSize: (maxFrameNum, 1, 1), theta: ropeTheta,
                fhwDim: [40, 44, 44])
        } else {
            self.rope3d = nil
        }

        var blocks: [CameraBlock] = []
        blocks.reserveCapacity(trunkDepth)
        for _ in 0 ..< trunkDepth {
            blocks.append(CameraBlock(
                dim: dimIn, numHeads: numHeads, mlpRatio: mlpRatio, initValues: initValues,
                kvCacheSlidingWindow: kvCacheSlidingWindow, kvCacheScaleFrames: kvCacheScaleFrames,
                kvCacheCrossFrameSpecial: kvCacheCrossFrameSpecial,
                kvCacheIncludeScaleFrames: kvCacheIncludeScaleFrames, kvCacheCameraOnly: kvCacheCameraOnly))
        }
        self.trunk = blocks

        self.token_norm = LayerNorm(dimensions: dimIn)
        self.trunk_norm = LayerNorm(dimensions: dimIn)

        self.empty_pose_tokens = MLXArray.zeros([1, 1, 9])
        self.embed_pose = Linear(9, dimIn)

        self.poseLN_modulation_0 = SiLU()
        self.poseLN_modulation_1 = Linear(dimIn, 3 * dimIn, bias: true)

        self.adaln_norm = LayerNorm(dimensions: dimIn, eps: 1e-6, affine: false)
        self.pose_branch = Mlp(inFeatures: dimIn, hiddenFeatures: dimIn / 2, outFeatures: 9, drop: 0.0)

        self.kv_cache = nil
        super.init()
    }

    /// Python `clean_kv_cache`: drops the cache and resets the frame index.
    public func cleanKVCache() {
        kv_cache = nil
        frame_idx = 0
    }

    /// Python `CameraCausalHead.__call__` with causal_inference=True (the streaming path of GCTStream.inference_streaming).
    /// `aggregatedTokensList` is used through its last entry; token 0 of each frame is the pose token.
    /// Returns one activated pose encoding (B, S, 9) per iteration.
    public func callAsFunction(
        _ aggregatedTokensList: [MLXArray],
        numIterations: Int? = nil,
        numFramePerBlock: Int = 1
    ) throws -> [MLXArray] {
        let iterations: Int = numIterations ?? num_iterations

        let tokens: MLXArray = aggregatedTokensList[aggregatedTokensList.count - 1]
        let poseTokens: MLXArray = token_norm(tokens[0..., 0..., 0])

        if kv_cache == nil {
            var caches: [KVCache] = []
            for _ in 0 ..< iterations {
                caches.append(KVCache())
            }
            kv_cache = caches
        }

        let out: [MLXArray] = try trunkFn(poseTokens, numIterations: iterations, numFramePerBlock: numFramePerBlock)

        // Python advances frame_idx here as well as in trunk_fn (skipped when the first cache has skip-append set).
        // Both increments are kept: the rope positions of later calls depend on this total.
        let skipAppend: Bool = kv_cache?.first?.skipAppend ?? false
        if !skipAppend {
            frame_idx += poseTokens.dim(1)
        }
        return out
    }

    /// Python `trunk_fn`: the iterative pose refinement over the causal camera trunk.
    func trunkFn(_ poseTokens: MLXArray, numIterations: Int, numFramePerBlock: Int) throws -> [MLXArray] {
        let batch: Int = poseTokens.dim(0)
        let frames: Int = poseTokens.dim(1)
        guard let caches = kv_cache else {
            preconditionFailure("trunkFn needs the KV cache (causal path only)")
        }

        var pos3d: (MLXArray, MLXArray)? = nil
        if let rope3d {
            pos3d = rope3d(frames, 1, 1, patchStartIdx: 0, fStart: frame_idx, fEnd: frame_idx + frames)
        }

        var predPoseEnc: MLXArray? = nil
        var predPoseEncList: [MLXArray] = []

        for i in 0 ..< numIterations {
            let moduleInput: MLXArray
            if let previous = predPoseEnc {
                moduleInput = embed_pose(stopGradient(previous))
            } else {
                moduleInput = embed_pose(broadcast(empty_pose_tokens, to: [batch, frames, target_dim]))
            }

            let modOut: MLXArray = poseLN_modulation_1(poseLN_modulation_0(moduleInput))
            let parts: [MLXArray] = modOut.split(parts: 3, axis: -1)
            let shiftMsa: MLXArray = parts[0]
            let scaleMsa: MLXArray = parts[1]
            let gateMsa: MLXArray = parts[2]

            var poseTokensModulated: MLXArray = gateMsa * modulate(adaln_norm(poseTokens), shift: shiftMsa, scale: scaleMsa)
            poseTokensModulated = poseTokensModulated + poseTokens

            for idx in 0 ..< trunk_depth {
                poseTokensModulated = trunk[idx](
                    poseTokensModulated, pos3d: pos3d, kvCache: caches[i], globalIdx: idx,
                    numFramePerBlock: numFramePerBlock, enable3dRope: enable_3d_rope)
            }

            let poseDelta: MLXArray = pose_branch(trunk_norm(poseTokensModulated))
            let predNext: MLXArray
            if let previous = predPoseEnc {
                predNext = previous + poseDelta
            } else {
                predNext = poseDelta
            }
            predPoseEnc = predNext

            let activated: MLXArray = try activatePose(
                predNext, transAct: trans_act, quatAct: quat_act, flAct: fl_act)
            predPoseEncList.append(activated)
        }

        if kv_cache != nil {
            frame_idx += frames
        }
        return predPoseEncList
    }
}
