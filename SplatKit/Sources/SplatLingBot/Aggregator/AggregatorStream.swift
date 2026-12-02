import MLX
import MLXNN

// Port of lingbot_map_mlx/aggregator/stream.py (AggregatorStream), SDPA streaming path only. Global attention runs with
// the KV cache (SDPABlock), and the frames of the scale token and the cache eviction follow the Python code.
//
// Deviations from Python:
// - Only the SDPA path (no FlashInfer). Only the streaming call, the one GCTStream reaches.
// - Special tokens start as zeros (checkpoint loading replaces them).
// - `num_frame_for_scale` is not passed to SDPABlock: the Python SDPA path does not use it either (eviction uses
//   kv_cache_scale_frames).

/// Python `AggregatorStream`: global attention blocks with the streaming KV cache and the 3D rope of the frame axis.
open class AggregatorStream: AggregatorBase {
    /// Python `camera_token`, (1, 2, 1, C).
    public var camera_token: MLXArray
    /// Python `register_token`, (1, 2, R, C).
    public var register_token: MLXArray
    /// Python `scale_token`, (1, 2, 1, C).
    public var scale_token: MLXArray
    public var global_blocks: [SDPABlock]

    public let sliding_window_size: Int
    public let num_frame_for_scale: Int
    public let enable_3d_rope: Bool
    public let max_frame_num: Int
    public let kv_cache_sliding_window: Int
    public let kv_cache_scale_frames: Int
    public let kv_cache_cross_frame_special: Bool
    public let kv_cache_include_scale_frames: Bool
    public let kv_cache_camera_only: Bool

    /// Python `rope3d`: built only when `enable_3d_rope` is set.
    public var rope3d: WanRotaryPosEmbed?
    /// Python `kv_cache` dictionary of the global blocks.
    public var kv_cache: KVCache
    /// Python `total_frames_processed`: the frame offset of the 3D rope.
    public var total_frames_processed: Int = 0
    /// Python `_cached_pos3d`: the (cos, sin) pair of the first block group, reused by the later groups of the same call.
    var cachedPos3d: (MLXArray, MLXArray)? = nil

    public init(
        imgSize: Int = 518,
        patchSize: Int = 14,
        embedDim: Int = 1024,
        depth: Int = 24,
        numHeads: Int = 16,
        mlpRatio: Float = 4.0,
        numRegisterTokens: Int = 4,
        patchEmbedDepth: Int = 24,
        initValues: Float = 0.01,
        qkNorm: Bool = true,
        ropeFreq: Float = 100,
        aaOrder: [String] = ["frame", "global"],
        aaBlockSize: Int = 1,
        disableGlobalRope: Bool = false,
        numFrameForScale: Int = 1,
        slidingWindowSize: Int = -1,
        enable3dRope: Bool = false,
        maxFrameNum: Int = 1024,
        kvCacheSlidingWindow: Int = 64,
        kvCacheScaleFrames: Int = 8,
        kvCacheCrossFrameSpecial: Bool = true,
        kvCacheIncludeScaleFrames: Bool = true,
        kvCacheCameraOnly: Bool = false
    ) {
        let rope: RotaryPositionEmbedding2D? = AggregatorBase.makeRope(ropeFreq: ropeFreq)

        var globals: [SDPABlock] = []
        globals.reserveCapacity(depth)
        for _ in 0 ..< depth {
            globals.append(SDPABlock(
                dim: embedDim, numHeads: numHeads, mlpRatio: mlpRatio,
                qkvBias: true, projBias: true, ffnBias: true,
                initValues: initValues, normEps: 1e-5, qkNorm: qkNorm,
                rope: disableGlobalRope ? nil : rope,
                kvCacheSlidingWindow: kvCacheSlidingWindow, kvCacheScaleFrames: kvCacheScaleFrames,
                kvCacheCrossFrameSpecial: kvCacheCrossFrameSpecial,
                kvCacheIncludeScaleFrames: kvCacheIncludeScaleFrames, kvCacheCameraOnly: kvCacheCameraOnly))
        }
        self.global_blocks = globals

        self.camera_token = MLXArray.zeros([1, 2, 1, embedDim])
        self.register_token = MLXArray.zeros([1, 2, numRegisterTokens, embedDim])
        self.scale_token = MLXArray.zeros([1, 2, 1, embedDim])

        self.sliding_window_size = slidingWindowSize
        self.num_frame_for_scale = numFrameForScale
        self.enable_3d_rope = enable3dRope
        self.max_frame_num = maxFrameNum
        self.kv_cache_sliding_window = kvCacheSlidingWindow
        self.kv_cache_scale_frames = kvCacheScaleFrames
        self.kv_cache_cross_frame_special = kvCacheCrossFrameSpecial
        self.kv_cache_include_scale_frames = kvCacheIncludeScaleFrames
        self.kv_cache_camera_only = kvCacheCameraOnly

        // Python _init_3d_rope: head_dim = embed_dim // 16 with the default (20, 22, 22) frame/height/width split.
        if enable3dRope {
            self.rope3d = WanRotaryPosEmbed(
                attentionHeadDim: embedDim / 16, patchSize: (1, patchSize, patchSize), maxSeqLen: maxFrameNum)
        } else {
            self.rope3d = nil
        }
        self.kv_cache = KVCache()

        super.init(
            imgSize: imgSize, patchSize: patchSize, embedDim: embedDim, depth: depth, numHeads: numHeads,
            mlpRatio: mlpRatio, numRegisterTokens: numRegisterTokens, patchEmbedDepth: patchEmbedDepth,
            initValues: initValues, qkNorm: qkNorm, aaOrder: aaOrder, aaBlockSize: aaBlockSize,
            rope: rope, disableGlobalRope: disableGlobalRope)
    }

    /// Python `clean_kv_cache`: empties the cache and resets the frame counters.
    public func cleanKVCache() {
        kv_cache = KVCache()
        total_frames_processed = 0
        cachedPos3d = nil
    }

    /// Python `_prepare_special_tokens`. With a cache, the tokens of this call are the last `framesGlobal` frames of the
    /// cached-plus-new sequence. The scale token marks the first `numFrameForScale` frames of that sequence.
    open override func prepareSpecialTokens(
        _ batch: Int, _ framesGlobal: Int, _ channels: Int, numFrameForScale: Int?
    ) -> MLXArray {
        let scaleFrames: Int = numFrameForScale ?? num_frame_for_scale
        let cachedK: MLXArray? = kv_cache.get("k_0")
        let hasCache: Bool = cachedK != nil
        var framesTrue: Int = framesGlobal
        if let cachedK {
            framesTrue = cachedK.dim(2) + framesGlobal
        }

        var cam: MLXArray
        var reg: MLXArray
        var scale: MLXArray
        if hasCache && framesTrue > framesGlobal {
            let effectiveScale: Int = min(scaleFrames, framesTrue)
            let camFull: MLXArray = sliceExpandAndFlatten(camera_token, batch: batch, frames: framesTrue)
            cam = tailRows(camFull, framesGlobal)
            let regFull: MLXArray = sliceExpandAndFlatten(register_token, batch: batch, frames: framesTrue)
            reg = tailRows(regFull, framesGlobal)
            let scaleFull: MLXArray = sliceExpandAndFlatten(
                scale_token, batch: batch, frames: framesTrue, firstNumFrame: effectiveScale)
            scale = tailRows(scaleFull, framesGlobal)
        } else {
            let effectiveScale: Int = min(scaleFrames, framesGlobal)
            cam = sliceExpandAndFlatten(camera_token, batch: batch, frames: framesGlobal)
            reg = sliceExpandAndFlatten(register_token, batch: batch, frames: framesGlobal)
            scale = sliceExpandAndFlatten(
                scale_token, batch: batch, frames: framesGlobal, firstNumFrame: effectiveScale)
        }
        return concatenated([cam, reg, scale], axis: 1)
    }

    /// Python `[-n:]` along axis 0 of a (B * S, ...) array.
    private func tailRows(_ x: MLXArray, _ count: Int) -> MLXArray {
        let total: Int = x.dim(0)
        return sliceAlong(x, axis: 0, start: total - count, stop: total)
    }

    /// Python `_get_3d_positions_streaming`: the (cos, sin) pair of frames [fStart, fEnd).
    private func positions3d(frames: Int, height: Int, width: Int, fStart: Int, fEnd: Int) -> (MLXArray, MLXArray)? {
        guard let rope3d else {
            return nil
        }
        return rope3d(
            frames, height / patch_size, width / patch_size,
            patchStartIdx: num_special_tokens, fStart: fStart, fEnd: fEnd)
    }

    /// Python `_process_global_attention` (SDPA, streaming). The 3D rope is used when `enable_3d_rope` is set, with the
    /// positions of the first block group of each call; the 2D positions are used otherwise.
    open override func processGlobalAttention(
        _ tokens: MLXArray, batch: Int, frames: Int, tokenCount: Int, channels: Int,
        globalIdx: Int, pos: MLXArray?, numFrameForScale: Int?, numFramePerBlock: Int,
        imageHeight: Int, imageWidth: Int
    ) -> (tokens: MLXArray, globalIdx: Int, intermediates: [MLXArray]) {
        let isFirstBlockGroup: Bool = globalIdx < aa_block_size

        var current: MLXArray = tokens.reshaped([batch, frames * tokenCount, channels])
        var pos2d: MLXArray? = nil
        var pos3d: (MLXArray, MLXArray)? = nil
        if enable_3d_rope && rope3d != nil {
            if isFirstBlockGroup {
                let fStart: Int = total_frames_processed
                let fEnd: Int = total_frames_processed + frames
                cachedPos3d = positions3d(
                    frames: frames, height: imageHeight, width: imageWidth, fStart: fStart, fEnd: fEnd)
            }
            pos3d = cachedPos3d
        } else if let pos {
            pos2d = pos.reshaped([batch, frames * tokenCount, 2])
        }

        var intermediates: [MLXArray] = []
        var nextGlobalIdx: Int = globalIdx
        for _ in 0 ..< aa_block_size {
            current = global_blocks[nextGlobalIdx](
                current, pos: pos2d, pos3d: pos3d, enable3dRope: enable_3d_rope,
                kvCache: kv_cache, globalIdx: nextGlobalIdx,
                numFramePerBlock: numFramePerBlock, numRegisterTokens: num_register_tokens)
            nextGlobalIdx += 1
            intermediates.append(current.reshaped([batch, frames, tokenCount, channels]))
        }

        if isFirstBlockGroup && !kv_cache.skipAppend {
            total_frames_processed += frames
        }
        return (current, nextGlobalIdx, intermediates)
    }
}
