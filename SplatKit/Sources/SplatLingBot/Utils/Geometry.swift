import MLX

// Port of lingbot_map_mlx/utils/geometry.py: closed_form_inverse_se3_general only. The numpy depth unprojection
// helpers are post-processing and are not ported.

/// Inverts SE(3) matrices with arbitrary batch dimensions. se3: (..., 4, 4). Returns [R^T, -R^T t; 0, 1].
public func closedFormInverseSE3General(_ se3: MLXArray, R: MLXArray? = nil, T: MLXArray? = nil) -> MLXArray {
    let batchShape: [Int] = Array(se3.shape.dropLast(2))
    let rotation: MLXArray = R ?? se3[.ellipsis, 0 ..< 3, 0 ..< 3]
    let translation: MLXArray = T ?? se3[.ellipsis, 0 ..< 3, 3 ..< 4]

    let rotationT: MLXArray = rotation.swappedAxes(-2, -1)
    let topRight: MLXArray = -matmul(rotationT, translation)

    let top: MLXArray = concatenated([rotationT, topRight], axis: -1)
    let bottomRow: MLXArray = MLXArray.zeros(batchShape + [1, 3])
    let bottomOne: MLXArray = MLXArray.ones(batchShape + [1, 1])
    let bottom: MLXArray = concatenated([bottomRow, bottomOne], axis: -1)
    return concatenated([top, bottom], axis: -2)
}
