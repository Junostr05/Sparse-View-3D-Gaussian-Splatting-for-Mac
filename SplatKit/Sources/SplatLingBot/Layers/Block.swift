import MLX
import MLXNN

// Port of lingbot_map_mlx/layers/block.py: Block (frame and DINO blocks), SDPABlock (streaming global blocks) and
// CameraBlock (streaming causal camera trunk). FlashInferBlock is CUDA-only and skipped.
//
// Not ported: DropPath (every block GCTStream builds has drop_path 0, which Python maps to nn.Identity), the attn_class and
// ffn_layer arguments (the reachable configuration is Attention and Mlp; SwiGLU is ported separately), and the unused
// CameraBlock arguments (sliding_window_size, attend_to_scale_frames, num_random_frames).

/// LayerScale when `initValues` is truthy (non-zero), otherwise Identity (Python `LayerScale(...) if init_values else nn.Identity()`).
func makeLayerScale(_ dim: Int, _ initValues: Float?) -> UnaryLayer {
    if let initValues, initValues != 0 {
        return LayerScale(dim: dim, initValues: initValues)
    }
    return Identity()
}

/// Python `Block`: pre-norm attention and MLP with optional LayerScale. Frame attention uses 2D rope on the positions.
open class Block: Module {
    public var norm1: LayerNorm
    public var attn: Attention
    public var ls1: UnaryLayer
    public var norm2: LayerNorm
    public var mlp: Mlp
    public var ls2: UnaryLayer

    /// `normEps` is the eps of norm1 and norm2 (Python `norm_layer`): 1e-6 for the DINO blocks, 1e-5 (nn.LayerNorm) otherwise.
    public init(
        dim: Int,
        numHeads: Int,
        mlpRatio: Float = 4.0,
        qkvBias: Bool = true,
        projBias: Bool = true,
        ffnBias: Bool = true,
        drop: Float = 0.0,
        attnDrop: Float = 0.0,
        initValues: Float? = nil,
        normEps: Float = 1e-5,
        qkNorm: Bool = false,
        rope: RotaryPositionEmbedding2D? = nil
    ) {
        self.norm1 = LayerNorm(dimensions: dim, eps: normEps)
        self.attn = Attention(
            dim: dim, numHeads: numHeads, qkvBias: qkvBias, projBias: projBias,
            attnDrop: attnDrop, projDrop: drop, qkNorm: qkNorm, rope: rope)
        self.ls1 = makeLayerScale(dim, initValues)
        self.norm2 = LayerNorm(dimensions: dim, eps: normEps)
        let hiddenDim: Int = Int(Float(dim) * mlpRatio)
        self.mlp = Mlp(inFeatures: dim, hiddenFeatures: hiddenDim, drop: drop, bias: ffnBias)
        self.ls2 = makeLayerScale(dim, initValues)
        super.init()
    }

    open func callAsFunction(
        _ x: MLXArray,
        pos: MLXArray? = nil,
        pos3d: (MLXArray, MLXArray)? = nil,
        enable3dRope: Bool = false
    ) -> MLXArray {
        let attnOut: MLXArray = attn(norm1(x), pos: pos, pos3d: pos3d, enable3dRope: enable3dRope)
        var y: MLXArray = x + ls1(attnOut)
        y = y + ls2(mlp(norm2(y)))
        return y
    }
}

/// Python `SDPABlock`: global attention block with the streaming KV cache (SDPAAttention).
open class SDPABlock: Module {
    public var norm1: LayerNorm
    public var attn: SDPAAttention
    public var ls1: UnaryLayer
    public var norm2: LayerNorm
    public var mlp: Mlp
    public var ls2: UnaryLayer

    public init(
        dim: Int,
        numHeads: Int,
        mlpRatio: Float = 4.0,
        qkvBias: Bool = true,
        projBias: Bool = true,
        ffnBias: Bool = true,
        drop: Float = 0.0,
        attnDrop: Float = 0.0,
        initValues: Float? = nil,
        normEps: Float = 1e-5,
        qkNorm: Bool = false,
        rope: RotaryPositionEmbedding2D? = nil,
        kvCacheSlidingWindow: Int = 64,
        kvCacheScaleFrames: Int = 8,
        kvCacheCrossFrameSpecial: Bool = true,
        kvCacheIncludeScaleFrames: Bool = true,
        kvCacheCameraOnly: Bool = false
    ) {
        self.norm1 = LayerNorm(dimensions: dim, eps: normEps)
        self.attn = SDPAAttention(
            dim: dim, numHeads: numHeads, qkvBias: qkvBias, projBias: projBias,
            attnDrop: attnDrop, projDrop: drop, qkNorm: qkNorm, rope: rope,
            kvCacheSlidingWindow: kvCacheSlidingWindow, kvCacheScaleFrames: kvCacheScaleFrames,
            kvCacheCrossFrameSpecial: kvCacheCrossFrameSpecial,
            kvCacheIncludeScaleFrames: kvCacheIncludeScaleFrames, kvCacheCameraOnly: kvCacheCameraOnly)
        self.ls1 = makeLayerScale(dim, initValues)
        self.norm2 = LayerNorm(dimensions: dim, eps: normEps)
        let hiddenDim: Int = Int(Float(dim) * mlpRatio)
        self.mlp = Mlp(inFeatures: dim, hiddenFeatures: hiddenDim, drop: drop, bias: ffnBias)
        self.ls2 = makeLayerScale(dim, initValues)
        super.init()
    }

    open func callAsFunction(
        _ x: MLXArray,
        pos: MLXArray? = nil,
        pos3d: (MLXArray, MLXArray)? = nil,
        enable3dRope: Bool = false,
        kvCache: KVCache,
        globalIdx: Int,
        numFramePerBlock: Int = 1,
        numRegisterTokens: Int = 4
    ) -> MLXArray {
        let attnOut: MLXArray = attn(
            norm1(x), pos: pos, pos3d: pos3d, enable3dRope: enable3dRope,
            kvCache: kvCache, globalIdx: globalIdx,
            numFramePerBlock: numFramePerBlock, numRegisterTokens: numRegisterTokens)
        var y: MLXArray = x + ls1(attnOut)
        y = y + ls2(mlp(norm2(y)))
        return y
    }
}

/// Python `CameraBlock`: causal camera trunk block with the streaming KV cache (CausalAttention). The camera trunk has no
/// 2D rope, so the rope positions arrive as the 3D (cos, sin) pair.
open class CameraBlock: Module {
    public var norm1: LayerNorm
    public var attn: CausalAttention
    public var ls1: UnaryLayer
    public var norm2: LayerNorm
    public var mlp: Mlp
    public var ls2: UnaryLayer

    public init(
        dim: Int,
        numHeads: Int,
        mlpRatio: Float = 4.0,
        qkvBias: Bool = true,
        projBias: Bool = true,
        ffnBias: Bool = true,
        drop: Float = 0.0,
        attnDrop: Float = 0.0,
        initValues: Float? = nil,
        normEps: Float = 1e-5,
        qkNorm: Bool = false,
        kvCacheSlidingWindow: Int = 64,
        kvCacheScaleFrames: Int = 8,
        kvCacheCrossFrameSpecial: Bool = true,
        kvCacheIncludeScaleFrames: Bool = true,
        kvCacheCameraOnly: Bool = false
    ) {
        self.norm1 = LayerNorm(dimensions: dim, eps: normEps)
        self.attn = CausalAttention(
            dim: dim, numHeads: numHeads, qkvBias: qkvBias, projBias: projBias,
            attnDrop: attnDrop, projDrop: drop, qkNorm: qkNorm, rope: nil,
            kvCacheSlidingWindow: kvCacheSlidingWindow, kvCacheScaleFrames: kvCacheScaleFrames,
            kvCacheCrossFrameSpecial: kvCacheCrossFrameSpecial,
            kvCacheIncludeScaleFrames: kvCacheIncludeScaleFrames, kvCacheCameraOnly: kvCacheCameraOnly)
        self.ls1 = makeLayerScale(dim, initValues)
        self.norm2 = LayerNorm(dimensions: dim, eps: normEps)
        let hiddenDim: Int = Int(Float(dim) * mlpRatio)
        self.mlp = Mlp(inFeatures: dim, hiddenFeatures: hiddenDim, drop: drop, bias: ffnBias)
        self.ls2 = makeLayerScale(dim, initValues)
        super.init()
    }

    open func callAsFunction(
        _ x: MLXArray,
        pos3d: (MLXArray, MLXArray)? = nil,
        kvCache: KVCache,
        globalIdx: Int,
        numFramePerBlock: Int = 1,
        enable3dRope: Bool = false
    ) -> MLXArray {
        let attnOut: MLXArray = attn(
            norm1(x), pos: nil, pos3d: pos3d, enable3dRope: enable3dRope,
            kvCache: kvCache, globalIdx: globalIdx, numFramePerBlock: numFramePerBlock)
        var y: MLXArray = x + ls1(attnOut)
        y = y + ls2(mlp(norm2(y)))
        return y
    }
}
