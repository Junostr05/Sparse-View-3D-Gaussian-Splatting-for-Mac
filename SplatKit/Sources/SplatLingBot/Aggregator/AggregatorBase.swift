import MLX
import MLXNN

// Port of lingbot_map_mlx/aggregator/base.py (AggregatorBase and slice_expand_and_flatten), streaming path only.
//
// Shared here: the DINOv2 patch embedding, the 2D rope, the frame attention blocks and the token layout. Global attention,
// the special tokens and the KV cache are the Python subclass hooks, implemented in AggregatorStream.
//
// Deviations from Python:
// - `patchEmbedDepth` (default 24, as Python hard-codes it) lets the unit fixtures use a shallow DINO. Production keeps 24.
// - `sliding_window_size` is not a parameter: the streaming global path never reads it.
// - Initial values of the special tokens are zeros, not random normals. Checkpoint loading replaces them.

/// Python `slice_expand_and_flatten`: expands a token of shape (1, 2, N, C) to (batch * frames, N, C). The first
/// `firstNumFrame` frames use token[:, 0], the rest use token[:, 1].
public func sliceExpandAndFlatten(
    _ token: MLXArray, batch: Int, frames: Int, firstNumFrame: Int = 1
) -> MLXArray {
    let firstCount: Int = max(1, firstNumFrame)
    let tokenCount: Int = token.dim(2)
    let channels: Int = token.dim(3)
    let tokenFirst: MLXArray = broadcast(
        sliceAlong(token, axis: 1, start: 0, stop: 1), to: [batch, firstCount, tokenCount, channels])
    var expanded: MLXArray
    if frames > firstCount {
        let tokenRest: MLXArray = broadcast(
            sliceAlong(token, axis: 1, start: 1, stop: token.dim(1)),
            to: [batch, frames - firstCount, tokenCount, channels])
        expanded = concatenated([tokenFirst, tokenRest], axis: 1)
    } else {
        expanded = sliceAlong(tokenFirst, axis: 1, start: 0, stop: frames)
    }
    return expanded.reshaped([batch * frames, -1, channels])
}

/// Python `AggregatorBase`. Images are NHWC with a frame axis: (B, S, H, W, 3), values in [0, 1].
open class AggregatorBase: Module {
    public let img_size: Int
    public let patch_size: Int
    public let embed_dim: Int
    public let depth: Int
    public let num_heads: Int
    public let mlp_ratio: Float
    public let num_register_tokens: Int
    public let aa_order: [String]
    public let aa_block_size: Int
    public let aa_block_num: Int
    public let disable_global_rope: Bool
    /// Python `patch_start_idx`: camera token, register tokens and scale token come before the patch tokens.
    public let patch_start_idx: Int
    public let num_special_tokens: Int

    /// Python `patch_embed`: a DINOv2 ViT whose patch tokens are the image features.
    public var patch_embed: DinoVisionTransformer
    /// Python `rope`, shared by the frame and global blocks. Nil when rope_freq is 0.
    public var rope: RotaryPositionEmbedding2D?
    /// Python `position_getter`, present exactly when `rope` is.
    public let position_getter: PositionGetter?
    public var frame_blocks: [Block]

    /// Python `rope_freq > 0 ? RotaryPositionEmbedding2D(frequency=rope_freq) : None`.
    public static func makeRope(ropeFreq: Float) -> RotaryPositionEmbedding2D? {
        if ropeFreq > 0 {
            return RotaryPositionEmbedding2D(frequency: ropeFreq)
        }
        return nil
    }

    /// `rope` is built by the caller with `makeRope`, because the subclass needs the same instance for its own blocks.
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
        aaOrder: [String] = ["frame", "global"],
        aaBlockSize: Int = 1,
        rope: RotaryPositionEmbedding2D?,
        disableGlobalRope: Bool = false
    ) {
        self.img_size = imgSize
        self.patch_size = patchSize
        self.embed_dim = embedDim
        self.depth = depth
        self.num_heads = numHeads
        self.mlp_ratio = mlpRatio
        self.num_register_tokens = numRegisterTokens
        self.aa_order = aaOrder
        self.aa_block_size = aaBlockSize
        self.aa_block_num = depth / aaBlockSize
        self.disable_global_rope = disableGlobalRope
        self.patch_start_idx = 1 + numRegisterTokens + 1
        self.num_special_tokens = 1 + numRegisterTokens + 1

        // Python: DinoVisionTransformer(..., depth=24, num_heads=16, qk_norm=False, ffn_layer="mlp", init_values=1.0).
        self.patch_embed = DinoVisionTransformer(
            imgSize: imgSize, patchSize: patchSize, inChans: 3, embedDim: embedDim,
            depth: patchEmbedDepth, numHeads: 16, mlpRatio: 4.0,
            initValues: 1.0, numRegisterTokens: numRegisterTokens, qkNorm: false)

        self.rope = rope
        self.position_getter = rope != nil ? PositionGetter() : nil

        var frames: [Block] = []
        frames.reserveCapacity(depth)
        for _ in 0 ..< depth {
            frames.append(Block(
                dim: embedDim, numHeads: numHeads, mlpRatio: mlpRatio,
                qkvBias: true, projBias: true, ffnBias: true,
                initValues: initValues, normEps: 1e-5, qkNorm: qkNorm, rope: rope))
        }
        self.frame_blocks = frames
        super.init()
    }

    /// Python `_prepare_special_tokens`: (B * S, numSpecialTokens, C). Implemented by the streaming subclass.
    open func prepareSpecialTokens(
        _ batch: Int, _ framesGlobal: Int, _ channels: Int, numFrameForScale: Int?
    ) -> MLXArray {
        preconditionFailure("AggregatorBase subclasses must implement prepareSpecialTokens")
    }

    /// Python `_process_global_attention`. Implemented by the streaming subclass.
    /// Returns the tokens, the next global block index and one (B, S, P, C) intermediate per block of the group.
    open func processGlobalAttention(
        _ tokens: MLXArray, batch: Int, frames: Int, tokenCount: Int, channels: Int,
        globalIdx: Int, pos: MLXArray?, numFrameForScale: Int?, numFramePerBlock: Int,
        imageHeight: Int, imageWidth: Int
    ) -> (tokens: MLXArray, globalIdx: Int, intermediates: [MLXArray]) {
        preconditionFailure("AggregatorBase subclasses must implement processGlobalAttention")
    }

    /// Python `_embed_images`: normalized DINO patch tokens with the special tokens in front.
    /// Returns (B * S, P, C) tokens, P and C.
    func embedImages(
        _ images: MLXArray, numFrameForScale: Int?
    ) -> (tokens: MLXArray, tokenCount: Int, channels: Int) {
        let batch: Int = images.dim(0)
        let frames: Int = images.dim(1)
        let height: Int = images.dim(2)
        let width: Int = images.dim(3)
        let channelsIn: Int = images.dim(4)

        // ImageNet mean and std, shaped (1, 1, 1, 1, 3) like Python _RESNET_MEAN / _RESNET_STD.
        let resnetMean: MLXArray = MLXArray([0.485, 0.456, 0.406] as [Float]).reshaped([1, 1, 1, 1, 3])
        let resnetStd: MLXArray = MLXArray([0.229, 0.224, 0.225] as [Float]).reshaped([1, 1, 1, 1, 3])
        let normalized: MLXArray = (images - resnetMean) / resnetStd
        let flat: MLXArray = normalized.reshaped([batch * frames, height, width, channelsIn])

        let features: DinoFeatures = patch_embed(flat)
        let patchTokens: MLXArray = features.xNormPatchtokens
        let channels: Int = patchTokens.dim(2)

        let special: MLXArray = prepareSpecialTokens(
            batch, frames, channels, numFrameForScale: numFrameForScale)
        let tokens: MLXArray = concatenated([special, patchTokens], axis: 1)
        return (tokens, tokens.dim(1), channels)
    }

    /// Python `_get_positions`: (B * S, P, 2) int32 rope positions, zeros for the special tokens. Nil without rope.
    func positions(batch: Int, frames: Int, height: Int, width: Int) -> MLXArray? {
        guard let getter = position_getter else {
            return nil
        }
        var pos: MLXArray = getter(batch * frames, height / patch_size, width / patch_size)
        if patch_start_idx > 0 {
            pos = pos + Int32(1)
            let special: MLXArray = MLXArray.zeros([batch * frames, patch_start_idx, 2], dtype: .int32)
            pos = concatenated([special, pos], axis: 1)
        }
        return pos
    }

    /// Python `_process_frame_attention`: runs `aa_block_size` frame blocks from `frameIdx`.
    func processFrameAttention(
        _ tokens: MLXArray, batch: Int, frames: Int, tokenCount: Int, channels: Int,
        frameIdx: Int, pos: MLXArray?
    ) -> (tokens: MLXArray, frameIdx: Int, intermediates: [MLXArray]) {
        var current: MLXArray = tokens.reshaped([batch * frames, tokenCount, channels])
        var index: Int = frameIdx
        var intermediates: [MLXArray] = []
        for _ in 0 ..< aa_block_size {
            current = frame_blocks[index](current, pos: pos)
            index += 1
            intermediates.append(current.reshaped([batch, frames, tokenCount, channels]))
        }
        return (current, index, intermediates)
    }

    /// Python `AggregatorBase.__call__` (streaming). Returns one (B, S, P, 2C) output per selected block group, and
    /// patch_start_idx. `selectedIdx` nil keeps every group.
    open func callAsFunction(
        _ images: MLXArray,
        selectedIdx: [Int]? = nil,
        numFrameForScale: Int? = nil,
        numFramePerBlock: Int = 1
    ) -> (outputs: [MLXArray], patchStartIdx: Int) {
        let batch: Int = images.dim(0)
        let frames: Int = images.dim(1)
        let height: Int = images.dim(2)
        let width: Int = images.dim(3)

        let embedded = embedImages(images, numFrameForScale: numFrameForScale)
        var tokens: MLXArray = embedded.tokens
        let tokenCount: Int = embedded.tokenCount
        let channels: Int = embedded.channels

        let posLocal: MLXArray? = positions(batch: batch, frames: frames, height: height, width: width)
        let posGlobal: MLXArray? = positions(batch: batch, frames: frames, height: height, width: width)

        var frameIdx: Int = 0
        var globalIdx: Int = 0
        var outputList: [MLXArray] = []
        var frameIntermediates: [MLXArray] = []
        var globalIntermediates: [MLXArray] = []

        for blockGroupIdx in 0 ..< aa_block_num {
            for attnType in aa_order {
                if attnType == "frame" {
                    let result = processFrameAttention(
                        tokens, batch: batch, frames: frames, tokenCount: tokenCount, channels: channels,
                        frameIdx: frameIdx, pos: posLocal)
                    tokens = result.tokens
                    frameIdx = result.frameIdx
                    frameIntermediates = result.intermediates
                } else if attnType == "global" {
                    let result = processGlobalAttention(
                        tokens, batch: batch, frames: frames, tokenCount: tokenCount, channels: channels,
                        globalIdx: globalIdx, pos: posGlobal, numFrameForScale: numFrameForScale,
                        numFramePerBlock: numFramePerBlock, imageHeight: height, imageWidth: width)
                    tokens = result.tokens
                    globalIdx = result.globalIdx
                    globalIntermediates = result.intermediates
                }
            }

            let selected: Bool = selectedIdx.map { $0.contains(blockGroupIdx) } ?? true
            if selected {
                for i in 0 ..< frameIntermediates.count {
                    outputList.append(concatenated([frameIntermediates[i], globalIntermediates[i]], axis: -1))
                }
            }
        }
        return (outputList, patch_start_idx)
    }
}
