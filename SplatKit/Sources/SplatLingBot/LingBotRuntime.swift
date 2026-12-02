import Foundation
import MLX

/// Entry point of the LingBot-Map runtime (MLX). Placeholder until the model is ported; the smoke check only
/// proves that mlx-swift resolves, builds and executes on this machine.
public enum LingBotRuntime {
    /// Sum of squares of [1, 2, 3], evaluated by MLX on the default device. Expected 14.
    public static func smokeSumOfSquares() -> Float {
        let values: MLXArray = MLXArray([1, 2, 3] as [Float])
        let squared: MLXArray = values * values
        return squared.sum().item(Float.self)
    }
}
