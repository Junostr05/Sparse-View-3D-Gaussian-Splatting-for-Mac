import MLX

// Port of lingbot_map_mlx/heads/utils.py.

/// 2D position grid (H, W, 2) to sinusoidal embeddings (H, W, embedDim). Python `position_grid_to_embed`.
public func positionGridToEmbed(_ posGrid: MLXArray, embedDim: Int, omega0: Float = 100) -> MLXArray {
    let height: Int = posGrid.dim(0)
    let width: Int = posGrid.dim(1)
    let gridDim: Int = posGrid.dim(2)
    precondition(gridDim == 2)
    let posFlat: MLXArray = posGrid.reshaped([height * width, gridDim])

    let embX: MLXArray = makeSincosPosEmbed(embedDim / 2, posFlat[.ellipsis, 0], omega0: omega0)
    let embY: MLXArray = makeSincosPosEmbed(embedDim / 2, posFlat[.ellipsis, 1], omega0: omega0)

    let emb: MLXArray = concatenated([embX, embY], axis: -1)  // (H*W, embedDim)
    return emb.reshaped([height, width, embedDim])
}

/// 1D sinusoidal positional embedding: pos (M,) to (M, embedDim) with [sin, cos] halves. Python `make_sincos_pos_embed`.
public func makeSincosPosEmbed(_ embedDim: Int, _ pos: MLXArray, omega0: Float = 100) -> MLXArray {
    precondition(embedDim % 2 == 0)
    let halfCount: Int = embedDim / 2
    var indices: [Float] = []
    indices.reserveCapacity(halfCount)
    for i in 0 ..< halfCount {
        indices.append(Float(i))
    }
    var omega: MLXArray = MLXArray(indices) / Float(Double(embedDim) / 2.0)
    omega = 1.0 / MLX.pow(MLXArray(omega0), omega)  // (D/2,)

    let flatPos: MLXArray = pos.reshaped([-1]).asType(.float32)  // (M,)
    let out: MLXArray = flatPos.expandedDimensions(axis: 1) * omega.expandedDimensions(axis: 0)  // (M, D/2)

    let embSin: MLXArray = MLX.sin(out)
    let embCos: MLXArray = MLX.cos(out)
    return concatenated([embSin, embCos], axis: 1)  // (M, D)
}

/// Normalized UV grid of shape (height, width, 2), xy meshgrid convention. Python `create_uv_grid`.
public func createUVGrid(
    width: Int,
    height: Int,
    aspectRatio: Double? = nil,
    dtype: DType = .float32
) -> MLXArray {
    let aspect: Double = aspectRatio ?? Double(width) / Double(height)

    let diagFactor: Double = (aspect * aspect + 1.0).squareRoot()
    let spanX: Double = aspect / diagFactor
    let spanY: Double = 1.0 / diagFactor

    let leftX: Double = -spanX * Double(width - 1) / Double(width)
    let rightX: Double = spanX * Double(width - 1) / Double(width)
    let topY: Double = -spanY * Double(height - 1) / Double(height)
    let bottomY: Double = spanY * Double(height - 1) / Double(height)

    let xCoords: MLXArray = linspace(Float(leftX), Float(rightX), count: width).asType(dtype)
    let yCoords: MLXArray = linspace(Float(topY), Float(bottomY), count: height).asType(dtype)

    // meshgrid(x, y, indexing="xy"): uu[i, j] = x[j], vv[i, j] = y[i], both (height, width).
    let uu: MLXArray = broadcast(xCoords.reshaped([1, width]), to: [height, width])
    let vv: MLXArray = broadcast(yCoords.reshaped([height, 1]), to: [height, width])
    return stacked([uu, vv], axis: -1)
}
