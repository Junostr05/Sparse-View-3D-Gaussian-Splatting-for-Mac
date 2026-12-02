import MLX
import MLXNN

// Port of lingbot_map_mlx/heads/dpt_head.py: custom_interpolate, ResidualConvUnit, FeatureFusionBlock and DPTHead (the depth
// output path that GCTStream uses). NHWC throughout.
//
// Not ported:
// - feature_only (the track head's feature output): GCTStream builds the depth head with feature_only off.
// - The point and local-point heads: disabled in GCTStream (enable_point / enable_local_point), so not built here.
// - bn and groups arguments: ignored by the Python code too. FeatureFusionBlock expand: always False in every caller.
// - The mx.eval calls inside _scratch_forward: they only force evaluation and do not change results.
//
// custom_interpolate only supports mode "linear" (the only mode the Python head passes).

/// Python `custom_interpolate` (bilinear, align_corners by default) for NHWC input. `size` gives the target (H, W), or
/// `scaleFactor` multiplies both spatial dims.
public func customInterpolate(
    _ x: MLXArray,
    size: (Int, Int)? = nil,
    scaleFactor: Float? = nil,
    alignCorners: Bool = true
) -> MLXArray {
    let scaleH: Float
    let scaleW: Float
    if let size {
        scaleH = scaleForOutputSize(target: size.0, source: x.dim(1))
        scaleW = scaleForOutputSize(target: size.1, source: x.dim(2))
    } else if let scaleFactor {
        scaleH = scaleFactor
        scaleW = scaleFactor
    } else {
        preconditionFailure("Either size or scaleFactor must be provided")
    }
    let upsample = Upsample(scaleFactor: .array([scaleH, scaleW]), mode: .linear(alignCorners: alignCorners))
    return upsample(x)
}

/// A Float scale whose output size Upsample computes as Int(scale * Float(source)) equals `target`. target / source alone
/// can truncate one short in Float32 (for example 5 / 3 * 3 gives 4.9999995), which would break the residual add in the
/// fusion blocks. The loop only nudges the scale up by a few ulps.
func scaleForOutputSize(target: Int, source: Int) -> Float {
    var scale: Float = Float(target) / Float(source)
    var attempts: Int = 0
    while Int(scale * Float(source)) < target && attempts < 8 {
        scale = scale.nextUp
        attempts += 1
    }
    return scale
}

/// Python `ResidualConvUnit`: relu, conv3x3, relu, conv3x3, plus the input after its relu.
open class ResidualConvUnit: Module, UnaryLayer {
    public var conv1: Conv2d
    public var conv2: Conv2d

    public init(features: Int) {
        self.conv1 = Conv2d(
            inputChannels: features, outputChannels: features, kernelSize: 3, stride: 1, padding: 1, bias: true)
        self.conv2 = Conv2d(
            inputChannels: features, outputChannels: features, kernelSize: 3, stride: 1, padding: 1, bias: true)
        super.init()
    }

    open func callAsFunction(_ x: MLXArray) -> MLXArray {
        let activated: MLXArray = MLXNN.relu(x)
        var out: MLXArray = conv1(activated)
        out = MLXNN.relu(out)
        out = conv2(out)
        return out + activated
    }
}

/// Python `FeatureFusionBlock` (expand off): optional residual unit on the second input, a refinement unit, an
/// interpolation to the target size (or 2x), then a 1x1 output conv.
open class FeatureFusionBlock: Module {
    public let align_corners: Bool
    public let has_residual: Bool
    /// Python `self.size`: the default target size. Always None in the DPT depth head, kept for parity.
    public let size: (Int, Int)?
    public var out_conv: Conv2d
    /// Python `resConfUnit1`: only built when has_residual is set (nil for scratch_refinenet4).
    public var resConfUnit1: ResidualConvUnit?
    public var resConfUnit2: ResidualConvUnit

    public init(
        features: Int,
        alignCorners: Bool = true,
        size: (Int, Int)? = nil,
        hasResidual: Bool = true
    ) {
        self.align_corners = alignCorners
        self.has_residual = hasResidual
        self.size = size
        self.out_conv = Conv2d(
            inputChannels: features, outputChannels: features, kernelSize: 1, stride: 1, padding: 0, bias: true)
        if hasResidual {
            self.resConfUnit1 = ResidualConvUnit(features: features)
        } else {
            self.resConfUnit1 = nil
        }
        self.resConfUnit2 = ResidualConvUnit(features: features)
        super.init()
    }

    /// `x1` is the skip input (Python `xs[1]`); it is only used when the block has a residual unit.
    public func callAsFunction(_ x0: MLXArray, _ x1: MLXArray? = nil, size: (Int, Int)? = nil) -> MLXArray {
        var output: MLXArray = x0
        if let resConfUnit1, let x1 {
            output = output + resConfUnit1(x1)
        }
        output = resConfUnit2(output)

        let target: (Int, Int)? = size ?? self.size
        if let target {
            output = customInterpolate(output, size: target, alignCorners: align_corners)
        } else {
            output = customInterpolate(output, scaleFactor: 2.0, alignCorners: align_corners)
        }
        return out_conv(output)
    }
}

/// Python `DPTHead` (depth output path). Projects four intermediate token maps to NHWC feature maps, resizes them to
/// four scales, fuses them coarse to fine, and predicts (points, confidence) with `activateHead`.
open class DPTHead: Module {
    public let patch_size: Int
    public let activation: String
    public let conf_activation: String
    public let pos_embed: Bool
    public let down_ratio: Int
    public let intermediate_layer_idx: [Int]

    public var norm: LayerNorm
    public var projects: [Conv2d]
    /// ConvTranspose 4x, ConvTranspose 2x, Identity, strided Conv (Python `resize_layers`).
    public var resize_layers: [UnaryLayer]
    public var scratch_layer1_rn: Conv2d
    public var scratch_layer2_rn: Conv2d
    public var scratch_layer3_rn: Conv2d
    public var scratch_layer4_rn: Conv2d
    public var scratch_refinenet1: FeatureFusionBlock
    public var scratch_refinenet2: FeatureFusionBlock
    public var scratch_refinenet3: FeatureFusionBlock
    public var scratch_refinenet4: FeatureFusionBlock
    public var scratch_output_conv1: Conv2d
    public var scratch_output_conv2_0: Conv2d
    public var scratch_output_conv2_1: Conv2d

    public init(
        dimIn: Int,
        patchSize: Int = 14,
        outputDim: Int = 4,
        activation: String = "inv_log",
        confActivation: String = "expp1",
        features: Int = 256,
        outChannels: [Int] = [256, 512, 1024, 1024],
        intermediateLayerIdx: [Int] = [0, 1, 2, 3],
        posEmbed: Bool = true,
        downRatio: Int = 1
    ) {
        self.patch_size = patchSize
        self.activation = activation
        self.conf_activation = confActivation
        self.pos_embed = posEmbed
        self.down_ratio = downRatio
        self.intermediate_layer_idx = intermediateLayerIdx

        self.norm = LayerNorm(dimensions: dimIn)

        var projectList: [Conv2d] = []
        for channels in outChannels {
            projectList.append(Conv2d(
                inputChannels: dimIn, outputChannels: channels, kernelSize: 1, stride: 1, padding: 0, bias: true))
        }
        self.projects = projectList

        self.resize_layers = [
            ConvTransposed2d(
                inputChannels: outChannels[0], outputChannels: outChannels[0], kernelSize: 4, stride: 4, padding: 0,
                bias: true),
            ConvTransposed2d(
                inputChannels: outChannels[1], outputChannels: outChannels[1], kernelSize: 2, stride: 2, padding: 0,
                bias: true),
            Identity(),
            Conv2d(
                inputChannels: outChannels[3], outputChannels: outChannels[3], kernelSize: 3, stride: 2, padding: 1,
                bias: true),
        ]

        self.scratch_layer1_rn = Conv2d(
            inputChannels: outChannels[0], outputChannels: features, kernelSize: 3, stride: 1, padding: 1, bias: false)
        self.scratch_layer2_rn = Conv2d(
            inputChannels: outChannels[1], outputChannels: features, kernelSize: 3, stride: 1, padding: 1, bias: false)
        self.scratch_layer3_rn = Conv2d(
            inputChannels: outChannels[2], outputChannels: features, kernelSize: 3, stride: 1, padding: 1, bias: false)
        self.scratch_layer4_rn = Conv2d(
            inputChannels: outChannels[3], outputChannels: features, kernelSize: 3, stride: 1, padding: 1, bias: false)

        self.scratch_refinenet1 = FeatureFusionBlock(features: features)
        self.scratch_refinenet2 = FeatureFusionBlock(features: features)
        self.scratch_refinenet3 = FeatureFusionBlock(features: features)
        self.scratch_refinenet4 = FeatureFusionBlock(features: features, hasResidual: false)

        let headFeatures1: Int = features
        let headFeatures2: Int = 32
        self.scratch_output_conv1 = Conv2d(
            inputChannels: headFeatures1, outputChannels: headFeatures1 / 2, kernelSize: 3, stride: 1, padding: 1,
            bias: true)
        self.scratch_output_conv2_0 = Conv2d(
            inputChannels: headFeatures1 / 2, outputChannels: headFeatures2, kernelSize: 3, stride: 1, padding: 1,
            bias: true)
        self.scratch_output_conv2_1 = Conv2d(
            inputChannels: headFeatures2, outputChannels: outputDim, kernelSize: 1, stride: 1, padding: 0, bias: true)
        super.init()
    }

    /// Python `DPTHead.__call__`. `aggregatedTokensList[i]` is (B, S, N, C) with the patch tokens after `patchStartIdx`;
    /// `images` is (B, S, H, W, C) and only its H and W are read. Returns (points (B, S, H, W, C_out - 1), confidence
    /// (B, S, H, W)). With `framesChunkSize` below S the frames are processed in chunks and concatenated.
    public func callAsFunction(
        _ aggregatedTokensList: [MLXArray],
        images: MLXArray,
        patchStartIdx: Int,
        framesChunkSize: Int? = 8
    ) throws -> (MLXArray, MLXArray) {
        let frames: Int = aggregatedTokensList[0].dim(1)
        guard let chunk = framesChunkSize, chunk < frames else {
            return try forwardImpl(aggregatedTokensList, images: images, patchStartIdx: patchStartIdx, frames: nil)
        }

        var predList: [MLXArray] = []
        var confList: [MLXArray] = []
        var start: Int = 0
        while start < frames {
            let end: Int = min(start + chunk, frames)
            let (preds, conf) = try forwardImpl(
                aggregatedTokensList, images: images, patchStartIdx: patchStartIdx, frames: start ..< end)
            predList.append(preds)
            confList.append(conf)
            start = end
        }
        return (concatenated(predList, axis: 1), concatenated(confList, axis: 1))
    }

    /// Python `_forward_impl`: `frames` selects a frame range of the tokens (the chunked path).
    func forwardImpl(
        _ aggregatedTokensList: [MLXArray],
        images: MLXArray,
        patchStartIdx: Int,
        frames: Range<Int>?
    ) throws -> (MLXArray, MLXArray) {
        let height: Int = images.dim(2)
        let width: Int = images.dim(3)
        let patchH: Int = height / patch_size
        let patchW: Int = width / patch_size

        var levels: [MLXArray] = []
        var batchCur: Int = 0
        var seqCur: Int = 0
        for (dptIdx, layerIdx) in intermediate_layer_idx.enumerated() {
            let layer: MLXArray = aggregatedTokensList[layerIdx]
            var x: MLXArray = sliceAlong(layer, axis: 2, start: patchStartIdx, stop: layer.dim(2))
            if let frames {
                x = sliceAlong(x, axis: 1, start: frames.lowerBound, stop: frames.upperBound)
            }

            batchCur = x.dim(0)
            seqCur = x.dim(1)
            let channels: Int = x.dim(3)
            x = x.reshaped([batchCur * seqCur, -1, channels])
            x = norm(x)
            x = x.reshaped([batchCur * seqCur, patchH, patchW, channels])

            x = projects[dptIdx](x)
            if pos_embed {
                x = applyPosEmbed(x, width: width, height: height)
            }
            x = resize_layers[dptIdx](x)
            levels.append(x)
        }

        var out: MLXArray = scratchForward(levels)

        let targetH: Int = Int(Double(patchH * patch_size) / Double(down_ratio))
        let targetW: Int = Int(Double(patchW * patch_size) / Double(down_ratio))
        out = customInterpolate(out, size: (targetH, targetW), alignCorners: true)

        if pos_embed {
            out = applyPosEmbed(out, width: width, height: height)
        }

        out = MLXNN.relu(scratch_output_conv2_0(out))
        out = scratch_output_conv2_1(out)

        let (preds, conf) = try activateHead(out, activation: activation, confActivation: conf_activation)
        let predsShape: [Int] = [batchCur, seqCur] + Array(preds.shape.dropFirst())
        let confShape: [Int] = [batchCur, seqCur] + Array(conf.shape.dropFirst())
        return (preds.reshaped(predsShape), conf.reshaped(confShape))
    }

    /// Python `_apply_pos_embed`: adds the scaled sinusoidal UV embedding to an NHWC map (BS, pH, pW, C).
    func applyPosEmbed(_ x: MLXArray, width: Int, height: Int, ratio: Float = 0.1) -> MLXArray {
        let patchH: Int = x.dim(1)
        let patchW: Int = x.dim(2)
        let channels: Int = x.dim(3)
        let uv: MLXArray = createUVGrid(
            width: patchW, height: patchH, aspectRatio: Double(width) / Double(height))
        let embed: MLXArray = positionGridToEmbed(uv, embedDim: channels) * ratio
        return x + embed.expandedDimensions(axis: 0)
    }

    /// Python `_scratch_forward`: coarse-to-fine fusion of the four projected levels, then the first output conv.
    func scratchForward(_ levels: [MLXArray]) -> MLXArray {
        let layer1Rn: MLXArray = scratch_layer1_rn(levels[0])
        let layer2Rn: MLXArray = scratch_layer2_rn(levels[1])
        let layer3Rn: MLXArray = scratch_layer3_rn(levels[2])
        let layer4Rn: MLXArray = scratch_layer4_rn(levels[3])

        var out: MLXArray = scratch_refinenet4(layer4Rn, size: (layer3Rn.dim(1), layer3Rn.dim(2)))
        out = scratch_refinenet3(out, layer3Rn, size: (layer2Rn.dim(1), layer2Rn.dim(2)))
        out = scratch_refinenet2(out, layer2Rn, size: (layer1Rn.dim(1), layer1Rn.dim(2)))
        out = scratch_refinenet1(out, layer1Rn)
        return scratch_output_conv1(out)
    }
}
