import MLX

// Port of lingbot_map_mlx/utils/rotation.py. Quaternions are XYZW (scalar last).

/// Quaternions (..., 4) to rotation matrices (..., 3, 3).
public func quatToMat(_ quaternions: MLXArray) -> MLXArray {
    let i: MLXArray = quaternions[.ellipsis, 0]
    let j: MLXArray = quaternions[.ellipsis, 1]
    let k: MLXArray = quaternions[.ellipsis, 2]
    let r: MLXArray = quaternions[.ellipsis, 3]

    let squaredNorm: MLXArray = (quaternions * quaternions).sum(axis: -1)
    let twoS: MLXArray = 2.0 / squaredNorm

    let m00: MLXArray = 1 - twoS * (j * j + k * k)
    let m01: MLXArray = twoS * (i * j - k * r)
    let m02: MLXArray = twoS * (i * k + j * r)
    let m10: MLXArray = twoS * (i * j + k * r)
    let m11: MLXArray = 1 - twoS * (i * i + k * k)
    let m12: MLXArray = twoS * (j * k - i * r)
    let m20: MLXArray = twoS * (i * k - j * r)
    let m21: MLXArray = twoS * (j * k + i * r)
    let m22: MLXArray = 1 - twoS * (i * i + j * j)

    let o: MLXArray = stacked([m00, m01, m02, m10, m11, m12, m20, m21, m22], axis: -1)
    let batchShape: [Int] = Array(quaternions.shape.dropLast())
    return o.reshaped(batchShape + [3, 3])
}

/// Rotation matrices (..., 3, 3) to quaternions (..., 4), XYZW with non-negative real part.
public func matToQuat(_ matrix: MLXArray) -> MLXArray {
    let batchShape: [Int] = Array(matrix.shape.dropLast(2))
    let m: MLXArray = matrix.reshaped(batchShape + [9])

    let m00: MLXArray = m[.ellipsis, 0]
    let m01: MLXArray = m[.ellipsis, 1]
    let m02: MLXArray = m[.ellipsis, 2]
    let m10: MLXArray = m[.ellipsis, 3]
    let m11: MLXArray = m[.ellipsis, 4]
    let m12: MLXArray = m[.ellipsis, 5]
    let m20: MLXArray = m[.ellipsis, 6]
    let m21: MLXArray = m[.ellipsis, 7]
    let m22: MLXArray = m[.ellipsis, 8]

    let diagonalCandidates: MLXArray = stacked([
        1.0 + m00 + m11 + m22,
        1.0 + m00 - m11 - m22,
        1.0 - m00 + m11 - m22,
        1.0 - m00 - m11 + m22,
    ], axis: -1)
    let qAbs: MLXArray = sqrtPositivePart(diagonalCandidates)

    let qA0: MLXArray = qAbs[.ellipsis, 0]
    let qA1: MLXArray = qAbs[.ellipsis, 1]
    let qA2: MLXArray = qAbs[.ellipsis, 2]
    let qA3: MLXArray = qAbs[.ellipsis, 3]

    // quatByRijk[..., row, col]: row is the candidate, columns are (r, i, j, k).
    let row0: MLXArray = stacked([qA0 * qA0, m21 - m12, m02 - m20, m10 - m01], axis: -1)
    let row1: MLXArray = stacked([m21 - m12, qA1 * qA1, m10 + m01, m02 + m20], axis: -1)
    let row2: MLXArray = stacked([m02 - m20, m10 + m01, qA2 * qA2, m12 + m21], axis: -1)
    let row3: MLXArray = stacked([m10 - m01, m20 + m02, m21 + m12, qA3 * qA3], axis: -1)
    let quatByRijk: MLXArray = stacked([row0, row1, row2, row3], axis: -2)

    let floor: MLXArray = MLXArray(Float(0.1))
    let denominator: MLXArray = 2.0 * maximum(qAbs.expandedDimensions(axis: -1), floor)
    let quatCandidates: MLXArray = quatByRijk / denominator

    // Pick the best-conditioned candidate (largest q_abs) with a one-hot selection over the candidate axis.
    let bestIdx: MLXArray = argMax(qAbs, axis: -1)
    let oneHot: MLXArray = take(MLXArray.eye(4), bestIdx, axis: 0)
    let selected: MLXArray = (quatCandidates * oneHot.expandedDimensions(axis: -1)).sum(axis: -2)

    // rijk -> ijkr
    let ijkr: MLXArray = stacked([
        selected[.ellipsis, 1],
        selected[.ellipsis, 2],
        selected[.ellipsis, 3],
        selected[.ellipsis, 0],
    ], axis: -1)

    // Standardize: non-negative real part.
    let realPart: MLXArray = ijkr[.ellipsis, 3...3]
    return which(realPart .< 0, -ijkr, ijkr)
}

/// Python `_sqrt_positive_part`: sqrt(max(x, 0)).
func sqrtPositivePart(_ x: MLXArray) -> MLXArray {
    MLX.sqrt(maximum(x, MLXArray(Float(0.0))))
}
