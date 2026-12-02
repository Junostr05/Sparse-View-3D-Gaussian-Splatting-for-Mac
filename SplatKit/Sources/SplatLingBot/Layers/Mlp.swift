import MLX
import MLXNN

// Port of lingbot_map_mlx/layers/mlp.py. The Python act_layer argument is not ported: the only call site uses the
// default nn.GELU (exact erf form), so the activation is fixed to GELU(approximation: .none).

/// Two-layer MLP: fc1 -> GELU -> drop -> fc2 -> drop.
public class Mlp: Module, UnaryLayer {
    public var fc1: Linear
    public var act: GELU
    public var fc2: Linear
    public var drop: Dropout

    public init(
        inFeatures: Int,
        hiddenFeatures: Int? = nil,
        outFeatures: Int? = nil,
        drop: Float = 0.0,
        bias: Bool = true
    ) {
        let outDim: Int = outFeatures ?? inFeatures
        let hiddenDim: Int = hiddenFeatures ?? inFeatures
        self.fc1 = Linear(inFeatures, hiddenDim, bias: bias)
        self.act = GELU()
        self.fc2 = Linear(hiddenDim, outDim, bias: bias)
        self.drop = Dropout(p: drop)
        super.init()
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        var y: MLXArray = fc1(x)
        y = act(y)
        y = drop(y)
        y = fc2(y)
        y = drop(y)
        return y
    }
}
