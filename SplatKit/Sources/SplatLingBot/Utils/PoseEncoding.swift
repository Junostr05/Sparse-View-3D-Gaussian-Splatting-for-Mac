import MLX

// Port of lingbot_map_mlx/utils/pose_enc.py.

public enum PoseEncodingError: Error, Equatable {
    case unknownType(String)
}

/// Pose encoding (B, S, 9) to extrinsics (B, S, 3, 4) and, for "absT_quaR_FoV", intrinsics (B, S, 3, 3).
/// Layout of the encoding: T (3), quaternion XYZW (4), fov_h (1), fov_w (1).
public func poseEncodingToExtriIntri(
    _ poseEncoding: MLXArray,
    imageSizeHW: (Int, Int)? = nil,
    poseEncodingType: String = "absT_quaR_FoV",
    buildIntrinsics: Bool = true
) throws -> (extrinsics: MLXArray, intrinsics: MLXArray?) {
    if poseEncodingType == "absT_quaR_FoV" {
        let translation: MLXArray = poseEncoding[.ellipsis, 0 ..< 3]
        let quat: MLXArray = poseEncoding[.ellipsis, 3 ..< 7]
        let fovH: MLXArray = poseEncoding[.ellipsis, 7]
        let fovW: MLXArray = poseEncoding[.ellipsis, 8]

        let rotation: MLXArray = quatToMat(quat)
        let extrinsics: MLXArray = concatenated([rotation, translation.expandedDimensions(axis: -1)], axis: -1)

        guard buildIntrinsics, let imageSizeHW else {
            return (extrinsics, nil)
        }
        let height: Float = Float(imageSizeHW.0)
        let width: Float = Float(imageSizeHW.1)
        let fy: MLXArray = (height / 2.0) / MLX.tan(fovH / 2.0)
        let fx: MLXArray = (width / 2.0) / MLX.tan(fovW / 2.0)

        let batchShape: [Int] = Array(poseEncoding.shape.prefix(2))
        let zeros: MLXArray = MLXArray.zeros(batchShape)
        let ones: MLXArray = MLXArray.ones(batchShape)
        let cx: MLXArray = MLXArray.full(batchShape, values: MLXArray(width / 2.0))
        let cy: MLXArray = MLXArray.full(batchShape, values: MLXArray(height / 2.0))

        let row0: MLXArray = stacked([fx, zeros, cx], axis: -1)
        let row1: MLXArray = stacked([zeros, fy, cy], axis: -1)
        let row2: MLXArray = stacked([zeros, zeros, ones], axis: -1)
        let intrinsics: MLXArray = stacked([row0, row1, row2], axis: -2)
        return (extrinsics, intrinsics)
    }

    if poseEncodingType == "absT_quaR" {
        let translation: MLXArray = poseEncoding[.ellipsis, 0 ..< 3]
        let quat: MLXArray = poseEncoding[.ellipsis, 3 ..< 7]
        let rotation: MLXArray = quatToMat(quat)
        let extrinsics: MLXArray = concatenated([rotation, translation.expandedDimensions(axis: -1)], axis: -1)
        return (extrinsics, nil)
    }

    throw PoseEncodingError.unknownType(poseEncodingType)
}

/// LingBot-Map's pose encoding is camera-to-world. COLMAP, the point back-projection and everything after it use
/// world-to-camera, so the predicted [R | t] (..., 3, 4) is inverted here: [Rᵀ | −Rᵀ t].
public func worldToCamera(cameraToWorld: MLXArray) -> MLXArray {
    closedFormInverseSE3General(cameraToWorld)[.ellipsis, 0 ..< 3, 0 ..< 4]
}
