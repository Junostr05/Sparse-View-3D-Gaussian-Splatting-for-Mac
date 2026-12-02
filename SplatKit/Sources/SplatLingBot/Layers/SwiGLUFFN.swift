import MLX
import MLXNN

// Port of lingbot_map_mlx/layers/swiglu_ffn.py. The Python act_layer and drop arguments are accepted there but unused,
// so they are not ported.

/// Python `silu`: x * sigmoid(x). Internal so that callers importing MLXNN do not see an ambiguous `silu`.
func silu(_ x: MLXArray) -> MLXArray {
    x * MLX.sigmoid(x)
}

/// SwiGLU feed-forward block: w12 projects to 2 * hidden, the halves gate each other, w3 projects back.
open class SwiGLUFFN: Module, UnaryLayer {
    public var w12: Linear
    public var w3: Linear

    public init(
        inFeatures: Int,
        hiddenFeatures: Int? = nil,
        outFeatures: Int? = nil,
        bias: Bool = true
    ) {
        let outDim: Int = outFeatures ?? inFeatures
        let hiddenDim: Int = hiddenFeatures ?? inFeatures
        self.w12 = Linear(inFeatures, 2 * hiddenDim, bias: bias)
        self.w3 = Linear(hiddenDim, outDim, bias: bias)
        super.init()
    }

    open func callAsFunction(_ x: MLXArray) -> MLXArray {
        let x12: MLXArray = w12(x)
        let halves: [MLXArray] = split(x12, parts: 2, axis: -1)
        let hidden: MLXArray = silu(halves[0]) * halves[1]
        return w3(hidden)
    }
}

/// SwiGLU variant whose hidden width is rounded: int(hidden * 2 / 3) rounded up to a multiple of 8.
open class SwiGLUFFNFused: SwiGLUFFN {
    public override init(
        inFeatures: Int,
        hiddenFeatures: Int? = nil,
        outFeatures: Int? = nil,
        bias: Bool = true
    ) {
        let outDim: Int = outFeatures ?? inFeatures
        let hiddenRaw: Int = hiddenFeatures ?? inFeatures
        let scaled: Int = Int(Double(hiddenRaw) * 2.0 / 3.0)
        let hiddenDim: Int = (scaled + 7) / 8 * 8
        super.init(inFeatures: inFeatures, hiddenFeatures: hiddenDim, outFeatures: outDim, bias: bias)
    }
}
