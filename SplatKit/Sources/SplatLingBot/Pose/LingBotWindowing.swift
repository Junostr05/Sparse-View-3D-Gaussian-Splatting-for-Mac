import Foundation
import MLX
import SplatIO

// Long videos are split into overlapping windows. Each window is one streaming run with its own coordinate frame.
// Consecutive windows share frames; the shared frames give a similarity transform (scale, rotation, translation) that
// brings a window into the frame of the windows before it. Camera centres of the shared frames are the correspondences.

public enum LingBotWindowing {
    /// The frame ranges of the windows over `count` frames. Consecutive windows overlap by `overlap` frames, and the
    /// last window ends at the last frame.
    public static func windows(count: Int, size: Int, overlap: Int) -> [Range<Int>] {
        guard count > 0 else {
            return []
        }
        guard count > size else {
            return [0 ..< count]
        }
        let step: Int = max(1, size - overlap)
        var ranges: [Range<Int>] = []
        var start: Int = 0
        while true {
            let end: Int = min(start + size, count)
            ranges.append(start ..< end)
            if end == count {
                break
            }
            start += step
        }
        return ranges
    }

    // MARK: - Similarity transform

    /// Scale `s`, rotation `r` (row-major 3 x 3) and translation `t` so that `dst ≈ s r src + t` (Umeyama, 1991).
    /// Needs at least three correspondences that are not all on one line.
    public static func similarity(from source: [SIMD3<Double>], to destination: [SIMD3<Double>])
        -> (scale: Double, rotation: [Double], translation: SIMD3<Double>)? {
        let count: Int = source.count
        guard count >= 3, destination.count == count else {
            return nil
        }
        let meanSource: SIMD3<Double> = source.reduce(.zero, +) / Double(count)
        let meanDestination: SIMD3<Double> = destination.reduce(.zero, +) / Double(count)

        var covariance: [Float] = [Float](repeating: 0, count: 9)
        var sourceVariance: Double = 0
        for index in 0 ..< count {
            let a: SIMD3<Double> = source[index] - meanSource
            let b: SIMD3<Double> = destination[index] - meanDestination
            sourceVariance += (a * a).sum()
            for row in 0 ..< 3 {
                for column in 0 ..< 3 {
                    covariance[row * 3 + column] += Float(b[row] * a[column])
                }
            }
        }
        guard sourceVariance > 1e-12 else {
            return nil
        }

        let h: MLXArray = MLXArray(covariance, [3, 3])
        let (u, singular, vt) = MLXLinalg.svd(h, stream: .cpu)
        eval(u, singular, vt)
        let uValues: [Float] = u.asArray(Float.self)
        let vtValues: [Float] = vt.asArray(Float.self)
        let singularValues: [Float] = singular.asArray(Float.self)

        // R = U D Vᵀ with D = diag(1, 1, det(U) det(V)) so that R is a rotation, not a reflection.
        let determinantU: Double = det3(uValues.map { Double($0) })
        let determinantV: Double = det3(transpose3(vtValues.map { Double($0) }))
        let sign: Double = determinantU * determinantV < 0 ? -1 : 1
        let correction: [Double] = [1, 0, 0, 0, 1, 0, 0, 0, sign]
        let uCorrected: [Double] = mul3(uValues.map { Double($0) }, correction)
        let rotation: [Double] = mul3(uCorrected, vtValues.map { Double($0) })
        let trace: Double = Double(singularValues[0]) + Double(singularValues[1]) + sign * Double(singularValues[2])
        let scale: Double = trace / sourceVariance
        let rotated: SIMD3<Double> = apply(rotation, to: meanSource)
        let translation: SIMD3<Double> = meanDestination - scale * rotated
        return (scale, rotation, translation)
    }

    // MARK: - Merging windows

    /// Adds the poses and points of `part` to `base`. The frames both results share give the transform: the part's
    /// camera centres are mapped onto the base's. Shared frames keep the base's poses. `nil` when fewer than three frames
    /// are shared or the fit fails.
    public static func merge(_ base: PoseEstimationResult, _ part: PoseEstimationResult) -> PoseEstimationResult? {
        var baseCentres: [String: SIMD3<Double>] = [:]
        for image in base.images {
            baseCentres[image.name] = cameraCentre(rotation: image.rotation, translation: image.translation)
        }
        var source: [SIMD3<Double>] = []
        var destination: [SIMD3<Double>] = []
        for image in part.images {
            guard let centre = baseCentres[image.name] else {
                continue
            }
            source.append(cameraCentre(rotation: image.rotation, translation: image.translation))
            destination.append(centre)
        }
        guard let fit = similarity(from: source, to: destination) else {
            return nil
        }

        let cameraOffset: Int = base.cameras.count
        var images: [EstimatedImagePose] = base.images
        let known: Set<String> = Set(base.images.map(\.name))
        for image in part.images where !known.contains(image.name) {
            let moved = transform(rotation: image.rotation, translation: image.translation,
                                  scale: fit.scale, rotationMatrix: fit.rotation,
                                  translationOffset: fit.translation)
            images.append(EstimatedImagePose(name: image.name, cameraIndex: image.cameraIndex + cameraOffset,
                                             rotation: moved.rotation, translation: moved.translation))
        }
        var points: [EstimatedPoint] = base.points
        for point in part.points {
            let moved: SIMD3<Double> = fit.scale * apply(fit.rotation, to: point.position) + fit.translation
            points.append(EstimatedPoint(position: moved, color: point.color, error: point.error))
        }
        return PoseEstimationResult(cameras: base.cameras + part.cameras, images: images, points: points)
    }

    /// At most `maximum` points, evenly spread over the list (every n-th point), in the original order.
    public static func thinned(_ points: [EstimatedPoint], maximum: Int) -> [EstimatedPoint] {
        guard maximum > 0, points.count > maximum else {
            return maximum > 0 ? points : []
        }
        var result: [EstimatedPoint] = []
        result.reserveCapacity(maximum)
        let ratio: Double = Double(points.count) / Double(maximum)
        for index in 0 ..< maximum {
            result.append(points[Int(Double(index) * ratio)])
        }
        return result
    }

    // MARK: - Poses

    /// Camera centre of a world-to-camera pose: C = -Rᵀ t.
    public static func cameraCentre(rotation: SIMD4<Double>, translation: SIMD3<Double>) -> SIMD3<Double> {
        let r: [Double] = rotationMatrix(rotation)
        let transposed: [Double] = transpose3(r)
        return -apply(transposed, to: translation)
    }

    /// Applies a similarity to a world-to-camera pose. The camera orientation (camera to world) turns with the
    /// rotation, the centre is scaled and moved, and the result is returned as world-to-camera again.
    public static func transform(rotation: SIMD4<Double>, translation: SIMD3<Double>,
                                 scale: Double, rotationMatrix similarityRotation: [Double],
                                 translationOffset: SIMD3<Double>)
        -> (rotation: SIMD4<Double>, translation: SIMD3<Double>) {
        let worldToCamera: [Double] = rotationMatrix(rotation)
        let cameraToWorld: [Double] = transpose3(worldToCamera)
        let newCameraToWorld: [Double] = mul3(similarityRotation, cameraToWorld)
        let newWorldToCamera: [Double] = transpose3(newCameraToWorld)
        let centre: SIMD3<Double> = -apply(cameraToWorld, to: translation)
        let newCentre: SIMD3<Double> = scale * apply(similarityRotation, to: centre) + translationOffset
        return (quaternion(from: newWorldToCamera), -apply(newWorldToCamera, to: newCentre))
    }

    // MARK: - Small matrix helpers (row-major 3 x 3)

    static func rotationMatrix(_ q: SIMD4<Double>) -> [Double] {
        let n: Double = max(1e-12, (q * q).sum().squareRoot())
        let w: Double = q.x / n, x: Double = q.y / n, y: Double = q.z / n, z: Double = q.w / n
        return [
            1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
            2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
            2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y),
        ]
    }

    /// Quaternion (w, x, y, z) of a rotation matrix, with a non-negative w.
    static func quaternion(from m: [Double]) -> SIMD4<Double> {
        let trace: Double = m[0] + m[4] + m[8]
        var w: Double, x: Double, y: Double, z: Double
        if trace > 0 {
            let s: Double = (trace + 1).squareRoot() * 2
            w = 0.25 * s
            x = (m[7] - m[5]) / s
            y = (m[2] - m[6]) / s
            z = (m[3] - m[1]) / s
        } else if m[0] > m[4], m[0] > m[8] {
            let s: Double = (1 + m[0] - m[4] - m[8]).squareRoot() * 2
            w = (m[7] - m[5]) / s
            x = 0.25 * s
            y = (m[1] + m[3]) / s
            z = (m[2] + m[6]) / s
        } else if m[4] > m[8] {
            let s: Double = (1 + m[4] - m[0] - m[8]).squareRoot() * 2
            w = (m[2] - m[6]) / s
            x = (m[1] + m[3]) / s
            y = 0.25 * s
            z = (m[5] + m[7]) / s
        } else {
            let s: Double = (1 + m[8] - m[0] - m[4]).squareRoot() * 2
            w = (m[3] - m[1]) / s
            x = (m[2] + m[6]) / s
            y = (m[5] + m[7]) / s
            z = 0.25 * s
        }
        let q: SIMD4<Double> = SIMD4<Double>(w, x, y, z)
        return w < 0 ? -q : q
    }

    static func apply(_ m: [Double], to v: SIMD3<Double>) -> SIMD3<Double> {
        SIMD3<Double>(m[0] * v.x + m[1] * v.y + m[2] * v.z,
                      m[3] * v.x + m[4] * v.y + m[5] * v.z,
                      m[6] * v.x + m[7] * v.y + m[8] * v.z)
    }

    static func transpose3(_ m: [Double]) -> [Double] {
        [m[0], m[3], m[6], m[1], m[4], m[7], m[2], m[5], m[8]]
    }

    static func transpose3(_ m: [Float]) -> [Float] {
        [m[0], m[3], m[6], m[1], m[4], m[7], m[2], m[5], m[8]]
    }

    static func mul3(_ a: [Double], _ b: [Double]) -> [Double] {
        var out: [Double] = [Double](repeating: 0, count: 9)
        for row in 0 ..< 3 {
            for column in 0 ..< 3 {
                var sum: Double = 0
                for k in 0 ..< 3 {
                    sum += a[row * 3 + k] * b[k * 3 + column]
                }
                out[row * 3 + column] = sum
            }
        }
        return out
    }

    static func det3(_ m: [Double]) -> Double {
        m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6]) + m[2] * (m[3] * m[7] - m[4] * m[6])
    }
}
