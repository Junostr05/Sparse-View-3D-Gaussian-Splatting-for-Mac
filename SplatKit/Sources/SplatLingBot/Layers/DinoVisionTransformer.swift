import MLX
import MLXNN

// Port of lingbot_map_mlx/layers/vision_transformer.py: DinoVisionTransformer (inference only) and the vit_large factory.
//
// Not ported (no caller in the inference path): drop_cls_token, the masks argument (mask_token is kept as a parameter so its
// checkpoint key loads), stochastic depth (drop_path rate is 0 on every reachable path), block_chunks, the swiglu and identity
// FFN variants (GCTStream uses "mlp"), interpolate_antialias and interpolate_offset (stored but unused in Python), and the
// nn.Identity head (no parameters).

/// Python `forward_features` result: the keys the aggregator and tests read.
public struct DinoFeatures {
    /// `x_norm_patchtokens`: (B, N_patches, D).
    public let xNormPatchtokens: MLXArray
    /// `x_prenorm`: (B, 1 + num_register_tokens + N_patches, D), before the final norm.
    public let xPrenorm: MLXArray
    /// `x_norm_clstoken`: (B, D).
    public let xNormClstoken: MLXArray
    /// `x_norm_regtokens`: (B, num_register_tokens, D); nil when there are no register tokens.
    public let xNormRegtokens: MLXArray?
}

/// DINOv2 ViT with register tokens and interpolated positional embeddings. Input is NHWC (B, H, W, C).
open class DinoVisionTransformer: Module {
    public let embed_dim: Int
    public let n_blocks: Int
    public let num_heads: Int
    public let patch_size: Int
    public let num_register_tokens: Int

    public var patch_embed: PatchEmbed
    /// Python `cls_token`, shape (1, 1, D).
    public var cls_token: MLXArray
    /// Python `pos_embed`, shape (1, 1 + num_patches, D).
    public var pos_embed: MLXArray
    /// Python `register_tokens`, shape (1, num_register_tokens, D); absent (nil) when num_register_tokens is 0.
    public var register_tokens: MLXArray?
    /// Python `mask_token`, shape (1, D). Unused in inference, kept so the checkpoint key loads.
    public var mask_token: MLXArray
    public var blocks: [Block]
    public var norm: LayerNorm

    public init(
        imgSize: Int = 224,
        patchSize: Int = 16,
        inChans: Int = 3,
        embedDim: Int = 768,
        depth: Int = 12,
        numHeads: Int = 12,
        mlpRatio: Float = 4.0,
        qkvBias: Bool = true,
        ffnBias: Bool = true,
        projBias: Bool = true,
        initValues: Float? = nil,
        numRegisterTokens: Int = 0,
        qkNorm: Bool = false
    ) {
        self.embed_dim = embedDim
        self.n_blocks = depth
        self.num_heads = numHeads
        self.patch_size = patchSize
        self.num_register_tokens = numRegisterTokens

        self.patch_embed = PatchEmbed(
            imgSize: (imgSize, imgSize), patchSize: (patchSize, patchSize),
            inChans: inChans, embedDim: embedDim)
        let numPatches: Int = patch_embed.num_patches

        self.cls_token = MLXArray.zeros([1, 1, embedDim])
        self.pos_embed = MLXArray.zeros([1, numPatches + 1, embedDim])
        if numRegisterTokens > 0 {
            self.register_tokens = MLXArray.zeros([1, numRegisterTokens, embedDim])
        } else {
            self.register_tokens = nil
        }
        self.mask_token = MLXArray.zeros([1, embedDim])

        var builtBlocks: [Block] = []
        for _ in 0 ..< depth {
            builtBlocks.append(Block(
                dim: embedDim, numHeads: numHeads, mlpRatio: mlpRatio,
                qkvBias: qkvBias, projBias: projBias, ffnBias: ffnBias,
                initValues: initValues, normEps: 1e-6, qkNorm: qkNorm))
        }
        self.blocks = builtBlocks
        self.norm = LayerNorm(dimensions: embedDim, eps: 1e-6)
        super.init()
    }

    /// Python `interpolate_pos_encoding`: returns the positional table for a W x H image. The patch grid is resized
    /// with linear interpolation (align_corners false) when the patch grid differs from the stored square grid.
    func interpolatePosEncoding(_ x: MLXArray, w: Int, h: Int) -> MLXArray {
        let npatch: Int = x.dim(1) - 1
        let n: Int = pos_embed.dim(1) - 1
        if npatch == n && w == h {
            return pos_embed
        }

        let classPosEmbed: MLXArray = sliceAlong(pos_embed, axis: 1, start: 0, stop: 1)
        let patchPosEmbed: MLXArray = sliceAlong(pos_embed, axis: 1, start: 1, stop: pos_embed.dim(1))
        let dim: Int = x.dim(-1)
        let w0: Int = w / patch_size
        let h0: Int = h / patch_size
        let m: Int = Int(Double(n).squareRoot())
        precondition(n == m * m, "positional grid must be square")

        var grid: MLXArray = patchPosEmbed.reshaped([1, m, m, dim])
        if w0 != m || h0 != m {
            let scaleH: Float = Float(h0) / Float(m)
            let scaleW: Float = Float(w0) / Float(m)
            let upsample = Upsample(scaleFactor: .array([scaleH, scaleW]), mode: .linear(alignCorners: false))
            grid = upsample(grid)
        }
        let patchFlat: MLXArray = grid.reshaped([1, -1, dim])
        return concatenated([classPosEmbed, patchFlat], axis: 1)
    }

    /// Python `prepare_tokens_with_masks` without masks: patch embed, prepend cls, add positions, insert registers after cls.
    func prepareTokens(_ x: MLXArray) -> MLXArray {
        let batch: Int = x.dim(0)
        let height: Int = x.dim(1)
        let width: Int = x.dim(2)

        var tokens: MLXArray = patch_embed(x)
        let clsTokens: MLXArray = broadcast(cls_token, to: [batch, 1, embed_dim])
        tokens = concatenated([clsTokens, tokens], axis: 1)
        tokens = tokens + interpolatePosEncoding(tokens, w: width, h: height)

        if num_register_tokens > 0, let registers = register_tokens {
            let regTokens: MLXArray = broadcast(registers, to: [batch, num_register_tokens, embed_dim])
            let tokenCount: Int = tokens.dim(1)
            tokens = concatenated([
                sliceAlong(tokens, axis: 1, start: 0, stop: 1),
                regTokens,
                sliceAlong(tokens, axis: 1, start: 1, stop: tokenCount),
            ], axis: 1)
        }
        return tokens
    }

    /// Python `forward_features` (masks=None) and `__call__`.
    open func callAsFunction(_ x: MLXArray) -> DinoFeatures {
        var tokens: MLXArray = prepareTokens(x)
        for block in blocks {
            tokens = block(tokens)
        }
        let normed: MLXArray = norm(tokens)
        let tokenCount: Int = normed.dim(1)
        let patchStart: Int = num_register_tokens + 1
        let patchTokens: MLXArray = sliceAlong(normed, axis: 1, start: patchStart, stop: tokenCount)
        let clsToken: MLXArray = sliceAlong(normed, axis: 1, start: 0, stop: 1).squeezed(axis: 1)
        var regTokens: MLXArray? = nil
        if num_register_tokens > 0 {
            regTokens = sliceAlong(normed, axis: 1, start: 1, stop: 1 + num_register_tokens)
        }
        return DinoFeatures(
            xNormPatchtokens: patchTokens,
            xPrenorm: tokens,
            xNormClstoken: clsToken,
            xNormRegtokens: regTokens)
    }
}

/// Python `vit_large`: DinoVisionTransformer with embed 1024, depth 24, 16 heads, MLP ratio 4 and the default Block/Attention.
public func vitLarge(
    patchSize: Int = 16,
    numRegisterTokens: Int = 0,
    imgSize: Int = 224,
    initValues: Float? = nil,
    qkNorm: Bool = false
) -> DinoVisionTransformer {
    DinoVisionTransformer(
        imgSize: imgSize,
        patchSize: patchSize,
        embedDim: 1024,
        depth: 24,
        numHeads: 16,
        mlpRatio: 4.0,
        initValues: initValues,
        numRegisterTokens: numRegisterTokens,
        qkNorm: qkNorm)
}
