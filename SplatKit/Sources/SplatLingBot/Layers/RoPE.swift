import Foundation
import MLX
import MLXNN

// Port of lingbot_map_mlx/layers/rope.py. Complex-number RoPE is written as real-valued cos/sin rotations.

/// Key of a cached (height, width) patch grid.
public struct PositionGridKey: Hashable, Sendable {
    public let height: Int
    public let width: Int

    public init(height: Int, width: Int) {
        self.height = height
        self.width = width
    }
}

/// Key of a cached frequency table.
public struct FrequencyCacheKey: Hashable, Sendable {
    public let dim: Int
    public let seqLen: Int
    public let dtype: DType

    public init(dim: Int, seqLen: Int, dtype: DType) {
        self.dim = dim
        self.seqLen = seqLen
        self.dtype = dtype
    }
}

/// Holds the frequency cache outside the Module tree. Module reflection never sees its arrays as parameters.
public final class FrequencyCache {
    public var entries: [FrequencyCacheKey: (MLXArray, MLXArray)] = [:]

    public init() {}
}

/// Holds the precomputed 1D tables of WanRotaryPosEmbed outside the Module tree (the Python `_freqs_*` lists).
public final class RotaryTables {
    public let cos: [MLXArray]
    public let sin: [MLXArray]

    public init(cos: [MLXArray], sin: [MLXArray]) {
        self.cos = cos
        self.sin = sin
    }
}

/// Generates and caches 2D spatial positions for patches in a grid.
public final class PositionGetter {
    public var position_cache: [PositionGridKey: MLXArray] = [:]

    public init() {}

    /// Returns (batchSize, H*W, 2) int32 positions with (y, x) coordinates, row-major.
    public func callAsFunction(_ batchSize: Int, _ height: Int, _ width: Int) -> MLXArray {
        let key = PositionGridKey(height: height, width: width)
        if position_cache[key] == nil {
            var coords: [Int32] = []
            coords.reserveCapacity(height * width * 2)
            for y in 0 ..< height {
                for x in 0 ..< width {
                    coords.append(Int32(y))
                    coords.append(Int32(x))
                }
            }
            position_cache[key] = MLXArray(coords, [height * width, 2])
        }
        let cached: MLXArray = position_cache[key]!
        let count: Int = cached.dim(0)
        let expanded: MLXArray = cached.expandedDimensions(axis: 0)
        return broadcast(expanded, to: [batchSize, count, 2])
    }
}

/// 2D rotary position embedding with real-valued cos/sin.
public class RotaryPositionEmbedding2D: Module {
    public let base_frequency: Float
    public let scaling_factor: Float
    public let frequency_cache: FrequencyCache

    public init(frequency: Float = 100.0, scalingFactor: Float = 1.0) {
        self.base_frequency = frequency
        self.scaling_factor = scalingFactor
        self.frequency_cache = FrequencyCache()
        super.init()
    }

    /// cos/sin tables of shape (seqLen, dim). Python `_compute_frequency_components`.
    public func computeFrequencyComponents(dim: Int, seqLen: Int, dtype: DType = .float32) -> (MLXArray, MLXArray) {
        let key = FrequencyCacheKey(dim: dim, seqLen: seqLen, dtype: dtype)
        if let hit = frequency_cache.entries[key] {
            return hit
        }

        // arange(0, dim, 2) has ceil(dim / 2) entries.
        let invCount: Int = (dim + 1) / 2
        var exponentValues: [Float] = []
        exponentValues.reserveCapacity(invCount)
        for i in 0 ..< invCount {
            exponentValues.append(Float(2 * i))
        }
        let exponents: MLXArray = MLXArray(exponentValues) / Float(dim)
        let invFreq: MLXArray = 1.0 / MLX.pow(MLXArray(base_frequency), exponents)

        var positionValues: [Float] = []
        positionValues.reserveCapacity(seqLen)
        for p in 0 ..< seqLen {
            positionValues.append(Float(p))
        }
        let positions: MLXArray = MLXArray(positionValues)

        // angles: (seqLen, invCount), then concatenated with itself on the last axis.
        let angles: MLXArray = positions.expandedDimensions(axis: 1) * invFreq.expandedDimensions(axis: 0)
        let doubled: MLXArray = concatenated([angles, angles], axis: -1)
        let cosComp: MLXArray = MLX.cos(doubled).asType(dtype)
        let sinComp: MLXArray = MLX.sin(doubled).asType(dtype)

        frequency_cache.entries[key] = (cosComp, sinComp)
        return (cosComp, sinComp)
    }

    /// Python `_rotate_features`: [-x2, x1] over the two halves of the last axis.
    public static func rotateFeatures(_ x: MLXArray) -> MLXArray {
        let d: Int = x.dim(-1)
        let halves: [MLXArray] = split(x, parts: 2, axis: -1)
        let x1: MLXArray = halves[0]
        let x2: MLXArray = halves[1]
        precondition(x1.dim(-1) == d / 2)
        return concatenated([-x2, x1], axis: -1)
    }

    /// Python `_apply_1d_rope`. tokens: (B, H, N, D/2), positions: (B, N) integer indices.
    func applyOneDRope(
        _ tokens: MLXArray, _ positions: MLXArray, _ cosComp: MLXArray, _ sinComp: MLXArray
    ) -> MLXArray {
        let idx: MLXArray = positions.asType(.int32)
        // (B, N, dim) -> (B, 1, N, dim)
        let cos: MLXArray = take(cosComp, idx, axis: 0).expandedDimensions(axis: 1)
        let sin: MLXArray = take(sinComp, idx, axis: 0).expandedDimensions(axis: 1)
        return tokens * cos + RotaryPositionEmbedding2D.rotateFeatures(tokens) * sin
    }

    /// tokens: (B, H, N, D) with D divisible by 2 (D/2 divisible by 2 for the tables), positions: (B, N, 2) as (y, x).
    public func callAsFunction(_ tokens: MLXArray, _ positions: MLXArray) -> MLXArray {
        precondition(tokens.dim(-1) % 2 == 0)
        precondition(positions.ndim == 3 && positions.dim(-1) == 2)

        let featureDim: Int = tokens.dim(-1) / 2
        let maxPosition: Int = Int(positions.max().item(Int32.self)) + 1
        let (cosComp, sinComp) = computeFrequencyComponents(dim: featureDim, seqLen: maxPosition, dtype: tokens.dtype)

        let halves: [MLXArray] = split(tokens, parts: 2, axis: -1)
        let vert: MLXArray = applyOneDRope(halves[0], positions[.ellipsis, 0], cosComp, sinComp)
        let horiz: MLXArray = applyOneDRope(halves[1], positions[.ellipsis, 1], cosComp, sinComp)
        return concatenated([vert, horiz], axis: -1)
    }
}

/// Python `get_1d_rotary_pos_embed` for an integer position count (positions 0 ..< pos).
/// Returns interleaved (repeat_interleave_real=True) cos/sin tables of shape (pos, dim).
public func getRotaryPosEmbed1D(
    dim: Int,
    pos: Int,
    theta: Double = 10000.0,
    linearFactor: Double = 1.0,
    ntkFactor: Double = 1.0,
    repeatInterleaveReal: Bool = true
) -> (cos: MLXArray, sin: MLXArray) {
    var positions: [Double] = []
    positions.reserveCapacity(pos)
    for p in 0 ..< pos {
        positions.append(Double(p))
    }
    return getRotaryPosEmbed1D(
        dim: dim, positions: positions, theta: theta, linearFactor: linearFactor,
        ntkFactor: ntkFactor, repeatInterleaveReal: repeatInterleaveReal)
}

/// Python `get_1d_rotary_pos_embed` for explicit real positions. Angles are computed in Double, like numpy.
public func getRotaryPosEmbed1D(
    dim: Int,
    positions: [Double],
    theta: Double = 10000.0,
    linearFactor: Double = 1.0,
    ntkFactor: Double = 1.0,
    repeatInterleaveReal: Bool = true
) -> (cos: MLXArray, sin: MLXArray) {
    precondition(dim % 2 == 0)
    let scaledTheta: Double = theta * ntkFactor
    let halfDim: Int = dim / 2

    var freqs: [Double] = []
    freqs.reserveCapacity(halfDim)
    for i in 0 ..< halfDim {
        let exponent: Double = Double(2 * i) / Double(dim)
        freqs.append(1.0 / pow(scaledTheta, exponent) / linearFactor)
    }

    var cosValues: [Float] = []
    var sinValues: [Float] = []
    cosValues.reserveCapacity(positions.count * dim)
    sinValues.reserveCapacity(positions.count * dim)

    for p in positions {
        var cosRow: [Float] = []
        var sinRow: [Float] = []
        cosRow.reserveCapacity(halfDim)
        sinRow.reserveCapacity(halfDim)
        for i in 0 ..< halfDim {
            let angle: Double = p * freqs[i]
            cosRow.append(Float(cos(angle)))
            sinRow.append(Float(sin(angle)))
        }
        if repeatInterleaveReal {
            // [cos_0, cos_0, cos_1, cos_1, ...]
            for i in 0 ..< halfDim {
                cosValues.append(cosRow[i])
                cosValues.append(cosRow[i])
                sinValues.append(sinRow[i])
                sinValues.append(sinRow[i])
            }
        } else {
            // [cos_0, ..., cos_{h-1}, cos_0, ..., cos_{h-1}]
            cosValues.append(contentsOf: cosRow)
            cosValues.append(contentsOf: cosRow)
            sinValues.append(contentsOf: sinRow)
            sinValues.append(contentsOf: sinRow)
        }
    }

    let shape: [Int] = [positions.count, dim]
    return (MLXArray(cosValues, shape), MLXArray(sinValues, shape))
}

/// 3D rotary position embedding (frame, height, width) with real-valued cos/sin. Python `WanRotaryPosEmbed`.
public class WanRotaryPosEmbed: Module {
    public let attention_head_dim: Int
    public let patch_size: (Int, Int, Int)
    public let max_seq_len: Int
    public let fhw_dim: (Int, Int, Int)
    let tables: RotaryTables

    public init(
        attentionHeadDim: Int,
        patchSize: (Int, Int, Int),
        maxSeqLen: Int = 1024,
        theta: Double = 10000.0,
        fhwDim: [Int]? = [20, 22, 22]
    ) {
        self.attention_head_dim = attentionHeadDim
        self.patch_size = patchSize
        self.max_seq_len = maxSeqLen

        let tDim: Int
        let hDim: Int
        let wDim: Int
        if let fhwDim {
            precondition(attentionHeadDim == fhwDim.reduce(0, +))
            tDim = fhwDim[0]
            hDim = fhwDim[1]
            wDim = fhwDim[2]
        } else {
            hDim = 2 * (attentionHeadDim / 6)
            wDim = hDim
            tDim = attentionHeadDim - hDim - wDim
        }
        self.fhw_dim = (tDim, hDim, wDim)

        var cosList: [MLXArray] = []
        var sinList: [MLXArray] = []
        for dim in [tDim, hDim, wDim] {
            let table = getRotaryPosEmbed1D(dim: dim, pos: maxSeqLen, theta: theta)
            cosList.append(table.cos)
            sinList.append(table.sin)
        }
        self.tables = RotaryTables(cos: cosList, sin: sinList)
        super.init()
    }

    /// Returns (cos, sin), each of shape (1, 1, totalTokens, headDim).
    ///
    /// Python builds the same values with broadcasts. Here each token gathers its row from the three 1D tables:
    /// frame index fStart + f, height index (patchStartIdx + h) or the special-token index s, and width index
    /// likewise. Token order matches Python: per frame, the special tokens first, then the patches row-major.
    public func callAsFunction(
        _ ppf: Int, _ pph: Int, _ ppw: Int, patchStartIdx: Int, fStart: Int = 0, fEnd: Int? = nil
    ) -> (MLXArray, MLXArray) {
        let frames: Int
        let frameStart: Int
        if let fEnd {
            frames = fEnd - fStart
            frameStart = fStart
        } else {
            frames = ppf
            frameStart = 0
        }

        let tokensPerFrame: Int = patchStartIdx + pph * ppw
        var tIdx: [Int32] = []
        var hIdx: [Int32] = []
        var wIdx: [Int32] = []
        tIdx.reserveCapacity(frames * tokensPerFrame)
        hIdx.reserveCapacity(frames * tokensPerFrame)
        wIdx.reserveCapacity(frames * tokensPerFrame)

        for f in 0 ..< frames {
            let frameIndex: Int32 = Int32(frameStart + f)
            // Special tokens sit on the diagonal (f, s, s).
            for s in 0 ..< patchStartIdx {
                tIdx.append(frameIndex)
                hIdx.append(Int32(s))
                wIdx.append(Int32(s))
            }
            // Patches sit at (f, patchStartIdx + h, patchStartIdx + w).
            for h in 0 ..< pph {
                for w in 0 ..< ppw {
                    tIdx.append(frameIndex)
                    hIdx.append(Int32(patchStartIdx + h))
                    wIdx.append(Int32(patchStartIdx + w))
                }
            }
        }

        let total: Int = frames * tokensPerFrame
        let tIndices: MLXArray = MLXArray(tIdx)
        let hIndices: MLXArray = MLXArray(hIdx)
        let wIndices: MLXArray = MLXArray(wIdx)

        let cosParts: [MLXArray] = [
            take(tables.cos[0], tIndices, axis: 0),
            take(tables.cos[1], hIndices, axis: 0),
            take(tables.cos[2], wIndices, axis: 0),
        ]
        let sinParts: [MLXArray] = [
            take(tables.sin[0], tIndices, axis: 0),
            take(tables.sin[1], hIndices, axis: 0),
            take(tables.sin[2], wIndices, axis: 0),
        ]
        let allCos: MLXArray = concatenated(cosParts, axis: -1).reshaped([1, 1, total, -1])
        let allSin: MLXArray = concatenated(sinParts, axis: -1).reshaped([1, 1, total, -1])
        return (allCos, allSin)
    }
}

/// Python `apply_rotary_emb`: rotates interleaved pairs [even, odd] of x (B, H, N, D) by (cos, sin) of (1, 1, N, D).
public func applyRotaryEmb(_ x: MLXArray, freqs: (MLXArray, MLXArray)) -> MLXArray {
    var cos: MLXArray = freqs.0
    var sin: MLXArray = freqs.1
    let dtype: DType = x.dtype
    if cos.dtype != dtype {
        cos = cos.asType(dtype)
        sin = sin.asType(dtype)
    }

    // Interleaved pairs: (..., D) -> (..., D/2, 2); index 0 is the even feature, index 1 the odd feature.
    let shape: [Int] = x.shape
    let pairShape: [Int] = Array(shape.dropLast()) + [shape[shape.count - 1] / 2, 2]
    let pairs: MLXArray = x.reshaped(pairShape)
    let x1: MLXArray = pairs[.ellipsis, 0]
    let x2: MLXArray = pairs[.ellipsis, 1]

    let cosPairs: MLXArray = cos.reshaped(Array(cos.shape.dropLast()) + [cos.shape[cos.shape.count - 1] / 2, 2])
    let sinPairs: MLXArray = sin.reshaped(Array(sin.shape.dropLast()) + [sin.shape[sin.shape.count - 1] / 2, 2])
    let cosHalf: MLXArray = cosPairs[.ellipsis, 0]
    let sinHalf: MLXArray = sinPairs[.ellipsis, 0]

    let out1: MLXArray = x1 * cosHalf - x2 * sinHalf
    let out2: MLXArray = x1 * sinHalf + x2 * cosHalf

    return stacked([out1, out2], axis: -1).reshaped(shape)
}
