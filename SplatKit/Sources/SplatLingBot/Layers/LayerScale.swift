import MLX
import MLXNN

// Port of lingbot_map_mlx/layers/layer_scale.py.

/// Learnable per-channel scale: x * gamma.
open class LayerScale: Module, UnaryLayer {
    public var gamma: MLXArray

    public init(dim: Int, initValues: Float = 1e-5) {
        self.gamma = MLXArray.ones([dim]) * initValues
        super.init()
    }

    open func callAsFunction(_ x: MLXArray) -> MLXArray {
        x * gamma
    }
}
