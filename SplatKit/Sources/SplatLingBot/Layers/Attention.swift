import MLX
import MLXNN

// Port of lingbot_map_mlx/layers/attention.py: Attention, SDPAAttention (streaming path), CausalAttention (streaming path).
//
// Ported paths are the ones GCTStream.inference_streaming reaches:
// - Attention: batch attention with 2D rope (frame blocks, DINO blocks) or 3D rope (enable_3d_rope).
// - SDPAAttention: only the KV-cache branch is ported. The aggregator always passes its cache, so the Python batch branch
//   is unreachable and not ported. Calling SDPAAttention without a cache uses the inherited Attention call, which has
//   Attention semantics (it rotates 3D whenever enable3dRope and pos3d are given, not only when rope is set). Nothing in
//   GCTStream makes that call.
// - CausalAttention: only the KV-cache branch. The camera head always runs with causal_inference=True.
//
// Not ported (no caller reaches them from GCTStream): CausalAttention's elementwise output gate (gate_proj, never enabled),
// its block-causal mask branch (kv_cache None), FlashInferAttention (CUDA only).
//
// Python parity notes:
// - Python `pos` is a (cos, sin) tuple when enable_3d_rope is on. Here 2D positions go in `pos` and the 3D tuple in `pos3d`.
// - Python's dict KV cache is `KVCache`, a reference type shared by the blocks of one pass. It is not a Module, so its arrays
//   are never treated as parameters.
// - SDPAAttention and CausalAttention both honour `_skip_append`, as the Python code does (attention.py SDPA and causal branches).

/// Python `kv_cache` dict: keys `k_{i}`, `v_{i}`, `k_{i}_special`, `v_{i}_special` and the `_skip_append` flag.
/// A missing key is Python `None`.
public final class KVCache {
    /// Precision the cached keys and values are stored in. Float32 matches the Python reference (the parity tests);
    /// real runs use Float16 (`LingBotModelCache.withModel`), which halves the largest block of memory of a window.
    @TaskLocal public static var storageType: DType = .float32

    public var arrays: [String: MLXArray] = [:]
    /// Python `kv_cache["_skip_append"]`.
    public var skipAppend: Bool = false

    public init() {}

    public func get(_ key: String) -> MLXArray? {
        arrays[key]
    }

    /// Assigning nil removes the key (Python `kv_cache[key] = None`).
    public func set(_ key: String, _ value: MLXArray?) {
        arrays[key] = value
    }
}

/// Python `x[..., start:stop, ...]` along `axis` with Python slice clamping. Built from `split` so every rank works.
func sliceAlong(_ x: MLXArray, axis: Int, start: Int, stop: Int) -> MLXArray {
    let normalizedAxis: Int = axis < 0 ? axis + x.ndim : axis
    let length: Int = x.shape[normalizedAxis]
    let lower: Int = min(max(start, 0), length)
    let upper: Int = min(max(stop, lower), length)
    let parts: [MLXArray] = split(x, indices: [lower, upper], axis: normalizedAxis)
    return parts[1]
}

/// Python `nn.LayerNorm(head_dim) if qk_norm else nn.Identity()`. Block does not forward its norm_layer to the attention,
/// so the q/k norms always use nn.LayerNorm's default eps (1e-5).
func makeQKNorm(_ enabled: Bool, dim: Int) -> UnaryLayer {
    if enabled {
        return LayerNorm(dimensions: dim, eps: 1e-5)
    }
    return Identity()
}

/// Python `qkv(x).reshape(B, N, 3, H, D).transpose(2, 0, 3, 1, 4)`, then q/k LayerNorm. Returns (q, k, v), each (B, H, N, D).
func projectQKV(
    _ x: MLXArray, qkv: Linear, qNorm: UnaryLayer, kNorm: UnaryLayer, numHeads: Int, headDim: Int
) -> (MLXArray, MLXArray, MLXArray) {
    let batch: Int = x.dim(0)
    let tokens: Int = x.dim(1)
    let projected: MLXArray = qkv(x).reshaped([batch, tokens, 3, numHeads, headDim]).transposed(2, 0, 3, 1, 4)
    let q: MLXArray = qNorm(projected[0])
    let k: MLXArray = kNorm(projected[1])
    let v: MLXArray = projected[2]
    return (q, k, v)
}

/// The rope block shared by the attention classes.
/// 2D rope applies when `rope` is set and 3D rope is off. 3D rope applies when `enable3dRope` is on and a (cos, sin) pair is given.
/// `threeDNeedsRope` is SDPAAttention's condition (`self.rope is not None and enable_3d_rope`), which the others do not have.
func applyRope(
    _ q: MLXArray, _ k: MLXArray,
    rope: RotaryPositionEmbedding2D?, pos: MLXArray?, pos3d: (MLXArray, MLXArray)?,
    enable3dRope: Bool, threeDNeedsRope: Bool
) -> (MLXArray, MLXArray) {
    if let rope, !enable3dRope {
        guard let positions = pos else {
            preconditionFailure("2D rope needs positions")
        }
        let rotatedQ: MLXArray = rope(q, positions)
        let rotatedK: MLXArray = rope(k, positions)
        return (rotatedQ, rotatedK)
    }
    if enable3dRope, rope != nil || !threeDNeedsRope {
        guard let freqs = pos3d else {
            if threeDNeedsRope {
                preconditionFailure("3D rope needs the (cos, sin) pair")
            }
            return (q, k)
        }
        let rotatedQ: MLXArray = applyRotaryEmb(q, freqs: freqs)
        let rotatedK: MLXArray = applyRotaryEmb(k, freqs: freqs)
        return (rotatedQ, rotatedK)
    }
    return (q, k)
}

/// Python `k.reshape(B, H, F, T, D)` (the cache layout (B, H, frames, tokens per frame, D)). Unlike Python, the cached
/// keys and values are stored as `KVCache.storageType`. On real frames Float16 changes the depth by 0.01 % (median)
/// while the peak drops by 4 GB for 32 frames. Queries stay Float32.
func frameLayout(_ x: MLXArray, batch: Int, numHeads: Int, frames: Int, tokensPerFrame: Int, headDim: Int) -> MLXArray {
    x.reshaped([batch, numHeads, frames, tokensPerFrame, headDim]).asType(KVCache.storageType)
}

/// Python `cache.reshape(a, b, c * d, e)` for a 5D cache tensor (B, H, F, T, D) -> (B, H, F*T, D).
func flattenFrames(_ x: MLXArray) -> MLXArray {
    let shape: [Int] = x.shape
    return x.reshaped([shape[0], shape[1], shape[2] * shape[3], shape[4]])
}

/// Python `kv_cache[key] = concat([kv_cache[key], value], axis=2)`, or set the key when it is missing.
func appendToCache(_ kvCache: KVCache, _ key: String, _ value: MLXArray) {
    if let existing = kvCache.get(key) {
        kvCache.set(key, concatenated([existing, value], axis: 2))
    } else {
        kvCache.set(key, value)
    }
}

/// Python `_apply_kv_cache_eviction` (SDPAAttention and CausalAttention share it). The CausalAttention single-token case
/// (`t_dim == 1`) slices to the same result as the general case, so one implementation serves both.
/// Once the cache exceeds window + scale frames, the frames between the scale frames and the window move into the
/// `_special` cache (camera and scale tokens, or the camera token only), and the cache keeps the scale frames plus the window.
func evictKVCache(
    _ kvCache: KVCache, globalIdx: Int, cameraTokenIdx: Int, scaleTokenIdx: Int,
    slidingWindowFrames: Int, scaleFrames: Int,
    crossFrameSpecial: Bool, includeScaleFrames: Bool, cameraOnly: Bool
) {
    let kKey: String = "k_\(globalIdx)"
    let vKey: String = "v_\(globalIdx)"
    guard let kAll = kvCache.get(kKey), let vAll = kvCache.get(vKey) else {
        return
    }
    let numCached: Int = kAll.dim(2)
    guard numCached > slidingWindowFrames + scaleFrames else {
        return
    }
    let evictStart: Int = scaleFrames
    let evictEnd: Int = numCached - slidingWindowFrames
    guard evictEnd > evictStart else {
        return
    }

    let evictedK: MLXArray = sliceAlong(kAll, axis: 2, start: evictStart, stop: evictEnd)
    let evictedV: MLXArray = sliceAlong(vAll, axis: 2, start: evictStart, stop: evictEnd)

    if crossFrameSpecial {
        let specialStop: Int = cameraOnly ? cameraTokenIdx + 1 : scaleTokenIdx + 1
        let newSpecialK: MLXArray = sliceAlong(evictedK, axis: 3, start: cameraTokenIdx, stop: specialStop)
        let newSpecialV: MLXArray = sliceAlong(evictedV, axis: 3, start: cameraTokenIdx, stop: specialStop)
        appendToCache(kvCache, "k_\(globalIdx)_special", newSpecialK)
        appendToCache(kvCache, "v_\(globalIdx)_special", newSpecialV)
    }

    if includeScaleFrames {
        let keptK: MLXArray = concatenated([
            sliceAlong(kAll, axis: 2, start: 0, stop: scaleFrames),
            sliceAlong(kAll, axis: 2, start: numCached - slidingWindowFrames, stop: numCached),
        ], axis: 2)
        let keptV: MLXArray = concatenated([
            sliceAlong(vAll, axis: 2, start: 0, stop: scaleFrames),
            sliceAlong(vAll, axis: 2, start: numCached - slidingWindowFrames, stop: numCached),
        ], axis: 2)
        kvCache.set(kKey, keptK)
        kvCache.set(vKey, keptV)
    } else {
        kvCache.set(kKey, sliceAlong(kAll, axis: 2, start: numCached - slidingWindowFrames, stop: numCached))
        kvCache.set(vKey, sliceAlong(vAll, axis: 2, start: numCached - slidingWindowFrames, stop: numCached))
    }
}

/// Port of Python `Attention`: fused qkv, optional q/k LayerNorm, optional 2D or 3D rope, plain scaled dot-product attention.
open class Attention: Module {
    public let num_heads: Int
    public let head_dim: Int
    public let scale: Float
    public var qkv: Linear
    public var q_norm: UnaryLayer
    public var k_norm: UnaryLayer
    public var attn_drop: Dropout
    public var proj: Linear
    public var proj_drop: Dropout
    public var rope: RotaryPositionEmbedding2D?

    public init(
        dim: Int,
        numHeads: Int = 8,
        qkvBias: Bool = true,
        projBias: Bool = true,
        attnDrop: Float = 0.0,
        projDrop: Float = 0.0,
        qkNorm: Bool = false,
        rope: RotaryPositionEmbedding2D? = nil
    ) {
        precondition(dim % numHeads == 0, "dim must be divisible by numHeads")
        let headDim: Int = dim / numHeads
        self.num_heads = numHeads
        self.head_dim = headDim
        self.scale = 1.0 / Float(headDim).squareRoot()
        self.qkv = Linear(dim, dim * 3, bias: qkvBias)
        self.q_norm = makeQKNorm(qkNorm, dim: headDim)
        self.k_norm = makeQKNorm(qkNorm, dim: headDim)
        self.attn_drop = Dropout(p: attnDrop)
        self.proj = Linear(dim, dim, bias: projBias)
        self.proj_drop = Dropout(p: projDrop)
        self.rope = rope
        super.init()
    }

    open func callAsFunction(
        _ x: MLXArray,
        pos: MLXArray? = nil,
        pos3d: (MLXArray, MLXArray)? = nil,
        enable3dRope: Bool = false
    ) -> MLXArray {
        let batch: Int = x.dim(0)
        let tokens: Int = x.dim(1)
        let (rawQ, rawK, v) = projectQKV(x, qkv: qkv, qNorm: q_norm, kNorm: k_norm, numHeads: num_heads, headDim: head_dim)
        let (q, k) = applyRope(
            rawQ, rawK, rope: rope, pos: pos, pos3d: pos3d, enable3dRope: enable3dRope, threeDNeedsRope: false)

        var out: MLXArray = MLXFast.scaledDotProductAttention(
            queries: q, keys: k, values: v, scale: scale, mask: MLXFast.ScaledDotProductAttentionMaskMode.none)
        out = out.transposed(0, 2, 1, 3).reshaped([batch, tokens, num_heads * head_dim])
        out = proj(out)
        return proj_drop(out)
    }
}

/// Port of Python `SDPAAttention` (streaming global attention). The aggregator always passes a KV cache, so only that
/// branch is ported. Without a cache the inherited `Attention` call is the batch path.
open class SDPAAttention: Attention {
    public let kv_cache_sliding_window: Int
    public let kv_cache_scale_frames: Int
    public let kv_cache_cross_frame_special: Bool
    public let kv_cache_include_scale_frames: Bool
    public let kv_cache_camera_only: Bool

    public init(
        dim: Int,
        numHeads: Int = 8,
        qkvBias: Bool = true,
        projBias: Bool = true,
        attnDrop: Float = 0.0,
        projDrop: Float = 0.0,
        qkNorm: Bool = false,
        rope: RotaryPositionEmbedding2D? = nil,
        kvCacheSlidingWindow: Int = 64,
        kvCacheScaleFrames: Int = 8,
        kvCacheCrossFrameSpecial: Bool = true,
        kvCacheIncludeScaleFrames: Bool = true,
        kvCacheCameraOnly: Bool = false
    ) {
        self.kv_cache_sliding_window = kvCacheSlidingWindow
        self.kv_cache_scale_frames = kvCacheScaleFrames
        self.kv_cache_cross_frame_special = kvCacheCrossFrameSpecial
        self.kv_cache_include_scale_frames = kvCacheIncludeScaleFrames
        self.kv_cache_camera_only = kvCacheCameraOnly
        super.init(
            dim: dim, numHeads: numHeads, qkvBias: qkvBias, projBias: projBias,
            attnDrop: attnDrop, projDrop: projDrop, qkNorm: qkNorm, rope: rope)
    }

    /// Streaming call. Appends this call's frames to the cache, evicts, and attends over the cached (and special) tokens.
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
        let batch: Int = x.dim(0)
        let tokens: Int = x.dim(1)
        let (rawQ, rawK, v) = projectQKV(x, qkv: qkv, qNorm: q_norm, kNorm: k_norm, numHeads: num_heads, headDim: head_dim)
        // SDPA: 3D rope needs rope to be set (Python `elif self.rope is not None and enable_3d_rope`).
        let (q, k) = applyRope(
            rawQ, rawK, rope: rope, pos: pos, pos3d: pos3d, enable3dRope: enable3dRope, threeDNeedsRope: true)

        let cameraTokenIdx: Int = 0
        let scaleTokenIdx: Int = cameraTokenIdx + numRegisterTokens + 1
        let tokensPerFrame: Int = tokens / numFramePerBlock
        let kKey: String = "k_\(globalIdx)"
        let vKey: String = "v_\(globalIdx)"

        // Python: when a cache exists, its tokens per frame set the frame count of this call; otherwise the block's own.
        let cachedTokensPerFrame: Int? = kvCache.get(kKey)?.dim(3)
        let framesThisCall: Int = cachedTokensPerFrame.map { tokens / $0 } ?? numFramePerBlock
        let tokensPerFrameUse: Int = cachedTokensPerFrame ?? tokensPerFrame
        let kNew: MLXArray = frameLayout(
            k, batch: batch, numHeads: num_heads, frames: framesThisCall,
            tokensPerFrame: tokensPerFrameUse, headDim: head_dim)
        let vNew: MLXArray = frameLayout(
            v, batch: batch, numHeads: num_heads, frames: framesThisCall,
            tokensPerFrame: tokensPerFrameUse, headDim: head_dim)

        var kUse: MLXArray
        var vUse: MLXArray
        if !kvCache.skipAppend {
            // Keyframe: store in the cache, then evict.
            if let cachedK = kvCache.get(kKey), let cachedV = kvCache.get(vKey) {
                kvCache.set(kKey, concatenated([cachedK, kNew], axis: 2))
                kvCache.set(vKey, concatenated([cachedV, vNew], axis: 2))
            } else {
                kvCache.set(kKey, kNew)
                kvCache.set(vKey, vNew)
            }
            evictKVCache(
                kvCache, globalIdx: globalIdx, cameraTokenIdx: cameraTokenIdx, scaleTokenIdx: scaleTokenIdx,
                slidingWindowFrames: kv_cache_sliding_window, scaleFrames: kv_cache_scale_frames,
                crossFrameSpecial: kv_cache_cross_frame_special, includeScaleFrames: kv_cache_include_scale_frames,
                cameraOnly: kv_cache_camera_only)
            guard let kCached = kvCache.get(kKey), let vCached = kvCache.get(vKey) else {
                preconditionFailure("KV cache missing \(kKey) after the append")
            }
            kUse = kCached
            vUse = vCached
        } else {
            // Python `_skip_append`: attend over the cache plus this call's frames, store nothing and evict nothing.
            if let cachedK = kvCache.get(kKey), let cachedV = kvCache.get(vKey) {
                kUse = concatenated([cachedK, kNew], axis: 2)
                vUse = concatenated([cachedV, vNew], axis: 2)
            } else {
                kUse = kNew
                vUse = vNew
            }
        }
        var kFull: MLXArray = flattenFrames(kUse)
        var vFull: MLXArray = flattenFrames(vUse)
        if let specialK = kvCache.get("k_\(globalIdx)_special"), let specialV = kvCache.get("v_\(globalIdx)_special") {
            kFull = concatenated([flattenFrames(specialK), kFull], axis: 2)
            vFull = concatenated([flattenFrames(specialV), vFull], axis: 2)
        }

        let qSeqLen: Int = q.dim(2)
        var out: MLXArray = MLXFast.scaledDotProductAttention(
            queries: q, keys: kFull, values: vFull, scale: scale, mask: MLXFast.ScaledDotProductAttentionMaskMode.none)
        out = out.transposed(0, 2, 1, 3).reshaped([batch, qSeqLen, num_heads * head_dim])
        out = proj(out)
        return proj_drop(out)
    }
}

/// Port of Python `CausalAttention` (streaming camera trunk). Only the KV-cache branch is ported. Not a subclass of
/// Attention in Python either.
open class CausalAttention: Module {
    public let num_heads: Int
    public let head_dim: Int
    public let scale: Float
    public var qkv: Linear
    public var q_norm: UnaryLayer
    public var k_norm: UnaryLayer
    public var attn_drop: Dropout
    public var proj: Linear
    public var proj_drop: Dropout
    public var rope: RotaryPositionEmbedding2D?

    public let kv_cache_sliding_window: Int
    public let kv_cache_scale_frames: Int
    public let kv_cache_cross_frame_special: Bool
    public let kv_cache_include_scale_frames: Bool
    public let kv_cache_camera_only: Bool

    public init(
        dim: Int,
        numHeads: Int = 8,
        qkvBias: Bool = true,
        projBias: Bool = true,
        attnDrop: Float = 0.0,
        projDrop: Float = 0.0,
        qkNorm: Bool = false,
        rope: RotaryPositionEmbedding2D? = nil,
        kvCacheSlidingWindow: Int = 64,
        kvCacheScaleFrames: Int = 8,
        kvCacheCrossFrameSpecial: Bool = true,
        kvCacheIncludeScaleFrames: Bool = true,
        kvCacheCameraOnly: Bool = false
    ) {
        precondition(dim % numHeads == 0, "dim must be divisible by numHeads")
        let headDim: Int = dim / numHeads
        self.num_heads = numHeads
        self.head_dim = headDim
        self.scale = 1.0 / Float(headDim).squareRoot()
        self.qkv = Linear(dim, dim * 3, bias: qkvBias)
        self.q_norm = makeQKNorm(qkNorm, dim: headDim)
        self.k_norm = makeQKNorm(qkNorm, dim: headDim)
        self.attn_drop = Dropout(p: attnDrop)
        self.proj = Linear(dim, dim, bias: projBias)
        self.proj_drop = Dropout(p: projDrop)
        self.rope = rope
        self.kv_cache_sliding_window = kvCacheSlidingWindow
        self.kv_cache_scale_frames = kvCacheScaleFrames
        self.kv_cache_cross_frame_special = kvCacheCrossFrameSpecial
        self.kv_cache_include_scale_frames = kvCacheIncludeScaleFrames
        self.kv_cache_camera_only = kvCacheCameraOnly
        super.init()
    }

    /// Streaming call with the block-causal cache. `numRegisterTokens` only fixes the scale token index (Python default 4).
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
        let batch: Int = x.dim(0)
        let tokens: Int = x.dim(1)
        let (rawQ, rawK, v) = projectQKV(x, qkv: qkv, qNorm: q_norm, kNorm: k_norm, numHeads: num_heads, headDim: head_dim)
        // Causal: 3D rope does not need rope to be set (Python `elif enable_3d_rope and pos is not None`).
        let (q, k) = applyRope(
            rawQ, rawK, rope: rope, pos: pos, pos3d: pos3d, enable3dRope: enable3dRope, threeDNeedsRope: false)

        let cameraTokenIdx: Int = 0
        let scaleTokenIdx: Int = cameraTokenIdx + numRegisterTokens + 1
        let tokensPerFrame: Int = tokens / numFramePerBlock
        let kKey: String = "k_\(globalIdx)"
        let vKey: String = "v_\(globalIdx)"
        let specialKey: String = "k_\(globalIdx)_special"
        let specialVKey: String = "v_\(globalIdx)_special"

        let kFrames: MLXArray = frameLayout(
            k, batch: batch, numHeads: num_heads, frames: numFramePerBlock, tokensPerFrame: tokensPerFrame, headDim: head_dim)
        let vFrames: MLXArray = frameLayout(
            v, batch: batch, numHeads: num_heads, frames: numFramePerBlock, tokensPerFrame: tokensPerFrame, headDim: head_dim)

        var kUse: MLXArray
        var vUse: MLXArray
        if !kvCache.skipAppend {
            if let cachedK = kvCache.get(kKey), let cachedV = kvCache.get(vKey) {
                let cachedTokensPerFrame: Int = cachedK.dim(3)
                let framesThisCall: Int = tokens / cachedTokensPerFrame
                let kNew: MLXArray = frameLayout(
                    k, batch: batch, numHeads: num_heads, frames: framesThisCall,
                    tokensPerFrame: cachedTokensPerFrame, headDim: head_dim)
                let vNew: MLXArray = frameLayout(
                    v, batch: batch, numHeads: num_heads, frames: framesThisCall,
                    tokensPerFrame: cachedTokensPerFrame, headDim: head_dim)
                kvCache.set(kKey, concatenated([cachedK, kNew], axis: 2))
                kvCache.set(vKey, concatenated([cachedV, vNew], axis: 2))
            } else {
                kvCache.set(kKey, kFrames)
                kvCache.set(vKey, vFrames)
            }
            evictKVCache(
                kvCache, globalIdx: globalIdx, cameraTokenIdx: cameraTokenIdx, scaleTokenIdx: scaleTokenIdx,
                slidingWindowFrames: kv_cache_sliding_window, scaleFrames: kv_cache_scale_frames,
                crossFrameSpecial: kv_cache_cross_frame_special, includeScaleFrames: kv_cache_include_scale_frames,
                cameraOnly: kv_cache_camera_only)
            guard let kCached = kvCache.get(kKey), let vCached = kvCache.get(vKey) else {
                preconditionFailure("KV cache missing \(kKey) after the append")
            }
            kUse = kCached
            vUse = vCached
        } else {
            // Skip-append: attend over the cache plus this call's frames without storing them.
            if let cachedK = kvCache.get(kKey), let cachedV = kvCache.get(vKey) {
                kUse = concatenated([cachedK, kFrames], axis: 2)
                vUse = concatenated([cachedV, vFrames], axis: 2)
            } else {
                kUse = kFrames
                vUse = vFrames
            }
        }

        var kFlat: MLXArray = flattenFrames(kUse)
        var vFlat: MLXArray = flattenFrames(vUse)
        if let specialK = kvCache.get(specialKey), let specialV = kvCache.get(specialVKey) {
            kFlat = concatenated([flattenFrames(specialK), kFlat], axis: 2)
            vFlat = concatenated([flattenFrames(specialV), vFlat], axis: 2)
        }

        var out: MLXArray = MLXFast.scaledDotProductAttention(
            queries: q, keys: kFlat, values: vFlat, scale: scale, mask: MLXFast.ScaledDotProductAttentionMaskMode.none)
        out = out.transposed(0, 2, 1, 3).reshaped([batch, -1, num_heads * head_dim])
        out = proj(out)
        return proj_drop(out)
    }
}
