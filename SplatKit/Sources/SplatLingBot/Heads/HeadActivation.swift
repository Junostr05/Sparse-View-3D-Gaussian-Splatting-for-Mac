import MLX
import MLXNN

// Port of lingbot_map_mlx/heads/head_act.py. Every branch of the Python string switches is kept, since the activation
// names come from config (the DPT head and camera head pass them through).

public enum HeadActivationError: Error, Equatable {
    case unknownActType(String)
    case unknownActivation(String)
    case unknownConfActivation(String)
}

/// Python `inverse_log_transform`: sign(y) * expm1(|y|).
public func inverseLogTransform(_ y: MLXArray) -> MLXArray {
    let signs: MLXArray = MLX.sign(y)
    let magnitude: MLXArray = MLX.expm1(MLX.abs(y))
    return signs * magnitude
}

/// Python `base_pose_act`: linear (identity), inv_log, exp, or relu.
public func basePoseAct(_ poseEnc: MLXArray, actType: String = "linear") throws -> MLXArray {
    switch actType {
    case "linear":
        return poseEnc
    case "inv_log":
        return inverseLogTransform(poseEnc)
    case "exp":
        return MLX.exp(poseEnc)
    case "relu":
        return MLXNN.relu(poseEnc)
    default:
        throw HeadActivationError.unknownActType(actType)
    }
}

/// Python `activate_pose`: splits (..., 9) into translation [0, 3), quaternion [3, 7) and focal part [7, end), activates each.
public func activatePose(
    _ predPoseEnc: MLXArray,
    transAct: String = "linear",
    quatAct: String = "linear",
    flAct: String = "linear"
) throws -> MLXArray {
    let channels: Int = predPoseEnc.dim(-1)
    let translation: MLXArray = sliceAlong(predPoseEnc, axis: -1, start: 0, stop: 3)
    let quat: MLXArray = sliceAlong(predPoseEnc, axis: -1, start: 3, stop: 7)
    let focal: MLXArray = sliceAlong(predPoseEnc, axis: -1, start: 7, stop: channels)

    let activatedT: MLXArray = try basePoseAct(translation, actType: transAct)
    let activatedQuat: MLXArray = try basePoseAct(quat, actType: quatAct)
    let activatedFocal: MLXArray = try basePoseAct(focal, actType: flAct)
    return concatenated([activatedT, activatedQuat, activatedFocal], axis: -1)
}

/// Python `activate_head`: turns a head output (B, H, W, C) (NHWC) into 3D points (the first C - 1 channels) and a
/// confidence map (the last channel). Returns (pts3d, confidence).
public func activateHead(
    _ out: MLXArray,
    activation: String = "norm_exp",
    confActivation: String = "expp1"
) throws -> (MLXArray, MLXArray) {
    let channels: Int = out.dim(-1)
    let xyz: MLXArray = sliceAlong(out, axis: -1, start: 0, stop: channels - 1)
    let confRaw: MLXArray = sliceAlong(out, axis: -1, start: channels - 1, stop: channels).squeezed(axis: -1)

    var pts3d: MLXArray
    switch activation {
    case "norm_exp":
        let squared: MLXArray = xyz * xyz
        let norm: MLXArray = MLX.sqrt(squared.sum(axis: -1, keepDims: true))
        let clamped: MLXArray = MLX.maximum(norm, MLXArray(Float(1e-8)))
        let xyzNormed: MLXArray = xyz / clamped
        pts3d = xyzNormed * MLX.expm1(clamped)
    case "norm":
        let squared: MLXArray = xyz * xyz
        let norm: MLXArray = MLX.sqrt(squared.sum(axis: -1, keepDims: true))
        pts3d = xyz / norm
    case "exp":
        pts3d = MLX.exp(xyz)
    case "relu":
        pts3d = MLXNN.relu(xyz)
    case "inv_log":
        pts3d = inverseLogTransform(xyz)
    case "xy_inv_log":
        let xy: MLXArray = sliceAlong(xyz, axis: -1, start: 0, stop: 2)
        let zRaw: MLXArray = sliceAlong(xyz, axis: -1, start: 2, stop: xyz.dim(-1))
        let z: MLXArray = inverseLogTransform(zRaw)
        pts3d = concatenated([xy * z, z], axis: -1)
    case "sigmoid":
        pts3d = MLX.sigmoid(xyz)
    case "linear":
        pts3d = xyz
    default:
        throw HeadActivationError.unknownActivation(activation)
    }

    let confOut: MLXArray
    switch confActivation {
    case "expp1":
        confOut = MLXArray(Float(1.0)) + MLX.exp(confRaw)
    case "expp0":
        confOut = MLX.exp(confRaw)
    case "sigmoid":
        confOut = MLX.sigmoid(confRaw)
    default:
        throw HeadActivationError.unknownConfActivation(confActivation)
    }
    return (pts3d, confOut)
}
