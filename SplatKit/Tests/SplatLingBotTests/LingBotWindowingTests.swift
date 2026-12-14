import Foundation
import SplatIO
import Testing
@testable import SplatLingBot

@Suite struct LingBotWindowingTests {
    /// Rotation matrix about an axis by an angle (row-major).
    static func axisRotation(axis: SIMD3<Double>, angle: Double) -> [Double] {
        let a: SIMD3<Double> = axis / (axis * axis).sum().squareRoot()
        let c: Double = cos(angle), s: Double = sin(angle), t: Double = 1 - c
        return [
            t * a.x * a.x + c, t * a.x * a.y - s * a.z, t * a.x * a.z + s * a.y,
            t * a.x * a.y + s * a.z, t * a.y * a.y + c, t * a.y * a.z - s * a.x,
            t * a.x * a.z - s * a.y, t * a.y * a.z + s * a.x, t * a.z * a.z + c,
        ]
    }

    static let sourcePoints: [SIMD3<Double>] = [
        SIMD3<Double>(0, 0, 0), SIMD3<Double>(1, 0, 0), SIMD3<Double>(0, 2, 0), SIMD3<Double>(0, 0, 3),
        SIMD3<Double>(1, 1, 1), SIMD3<Double>(-2, 1, 0.5), SIMD3<Double>(0.3, -1, 2),
    ]

    @Test func windowsOverlapByTheRequestedFrames() {
        let ranges = LingBotWindowing.windows(count: 60, size: 32, overlap: 8)
        #expect(ranges == [0 ..< 32, 24 ..< 56, 48 ..< 60])
        #expect(LingBotWindowing.windows(count: 10, size: 32, overlap: 8) == [0 ..< 10])
        #expect(LingBotWindowing.windows(count: 0, size: 32, overlap: 8).isEmpty)
    }

    @Test func similarityRecoversAKnownTransform() throws {
        let rotation: [Double] = Self.axisRotation(axis: SIMD3<Double>(1, 2, 0.5), angle: 0.7)
        let scale: Double = 2.5
        let translation: SIMD3<Double> = SIMD3<Double>(4, -1, 0.5)
        let destination: [SIMD3<Double>] = Self.sourcePoints.map { point in
            scale * LingBotWindowing.apply(rotation, to: point) + translation
        }
        let fit = try #require(LingBotWindowing.similarity(from: Self.sourcePoints, to: destination))
        #expect(abs(fit.scale - scale) < 1e-3)
        for index in 0 ..< 9 {
            #expect(abs(fit.rotation[index] - rotation[index]) < 1e-3)
        }
        #expect(abs(fit.translation.x - translation.x) < 1e-3)
        #expect(abs(fit.translation.y - translation.y) < 1e-3)
        #expect(abs(fit.translation.z - translation.z) < 1e-3)
    }

    @Test func mergeAlignsASecondWindowThroughItsSharedFrames() throws {
        // Twelve cameras on a path in one global frame. The base window holds frames 0..<8 in that frame. The second
        // window holds frames 4..<12 in another frame, related by a similarity (scale 0.6, rotation, translation).
        let names: [String] = (0 ..< 12).map { (index: Int) -> String in "f\(index)" }
        var globalRotations: [SIMD4<Double>] = []
        var globalTranslations: [SIMD3<Double>] = []
        for index in 0 ..< 12 {
            let angle: Double = 0.05 * Double(index)
            globalRotations.append(LingBotWindowing.quaternion(from: Self.axisRotation(axis: SIMD3<Double>(0, 1, 0.3), angle: angle)))
            globalTranslations.append(SIMD3<Double>(0.3 * Double(index), 0.1 * sin(Double(index)), 2 + 0.2 * Double(index)))
        }
        let camera = EstimatedCamera(modelID: 1, width: 10, height: 10, params: [1, 1, 5, 5])

        let base = PoseEstimationResult(
            cameras: [camera],
            images: (0 ..< 8).map { index in
                EstimatedImagePose(name: names[index], cameraIndex: 0,
                                   rotation: globalRotations[index], translation: globalTranslations[index])
            },
            points: [])

        // Part frame q = (1/s) Rᵀ (p − t) for global points p, so the part's poses are the global ones moved by that map.
        let scale: Double = 0.6
        let similarityRotation: [Double] = Self.axisRotation(axis: SIMD3<Double>(1, 0.2, 0.5), angle: 0.9)
        let inverseRotation: [Double] = LingBotWindowing.transpose3(similarityRotation)
        let translation: SIMD3<Double> = SIMD3<Double>(-1, 2, 0.5)
        let offset: SIMD3<Double> = -(1 / scale) * LingBotWindowing.apply(inverseRotation, to: translation)
        let part = PoseEstimationResult(
            cameras: [camera],
            images: (4 ..< 12).map { index in
                let moved = LingBotWindowing.transform(
                    rotation: globalRotations[index], translation: globalTranslations[index],
                    scale: 1 / scale, rotationMatrix: inverseRotation, translationOffset: offset)
                return EstimatedImagePose(name: names[index], cameraIndex: 0,
                                          rotation: moved.rotation, translation: moved.translation)
            },
            points: [])

        let merged = try #require(LingBotWindowing.merge(base, part))
        #expect(merged.images.count == 12)
        for index in 8 ..< 12 {
            let image = try #require(merged.images.first { $0.name == names[index] })
            let centre: SIMD3<Double> = LingBotWindowing.cameraCentre(rotation: image.rotation, translation: image.translation)
            let expected: SIMD3<Double> = LingBotWindowing.cameraCentre(
                rotation: globalRotations[index], translation: globalTranslations[index])
            #expect(abs(centre.x - expected.x) < 1e-3)
            #expect(abs(centre.y - expected.y) < 1e-3)
            #expect(abs(centre.z - expected.z) < 1e-3)
        }
    }

    @Test func transformedPoseSeesThePointAtTheScaledCameraCoordinates() {
        // A world point seen by a camera with pose (R, t). After the similarity, the same physical point is at
        // p' = s R_s p + t_s, and the camera's coordinates of it must be the old coordinates scaled by s.
        let rotation: SIMD4<Double> = SIMD4<Double>(0.9, 0.2, -0.3, 0.1)
        let normalised: SIMD4<Double> = rotation / (rotation * rotation).sum().squareRoot()
        let translation: SIMD3<Double> = SIMD3<Double>(0.5, -0.2, 3)
        let similarityRotation: [Double] = Self.axisRotation(axis: SIMD3<Double>(0, 1, 1), angle: 0.4)
        let scale: Double = 1.7
        let offset: SIMD3<Double> = SIMD3<Double>(-2, 0.4, 1)

        let point: SIMD3<Double> = SIMD3<Double>(0.8, 0.3, -0.6)
        let oldCamera: SIMD3<Double> = LingBotWindowing.apply(LingBotWindowing.rotationMatrix(normalised), to: point) + translation
        let moved: SIMD3<Double> = scale * LingBotWindowing.apply(similarityRotation, to: point) + offset

        let pose = LingBotWindowing.transform(rotation: normalised, translation: translation, scale: scale,
                                              rotationMatrix: similarityRotation, translationOffset: offset)
        let newCamera: SIMD3<Double> = LingBotWindowing.apply(LingBotWindowing.rotationMatrix(pose.rotation), to: moved)
            + pose.translation
        #expect(abs(newCamera.x - scale * oldCamera.x) < 1e-6)
        #expect(abs(newCamera.y - scale * oldCamera.y) < 1e-6)
        #expect(abs(newCamera.z - scale * oldCamera.z) < 1e-6)
    }

    @Test func thinningKeepsAnEvenSubsetInOrder() {
        let points: [EstimatedPoint] = (0 ..< 1000).map {
            EstimatedPoint(position: SIMD3<Double>(Double($0), 0, 0), color: SIMD3<UInt8>(0, 0, 0), error: 0)
        }
        let kept = LingBotWindowing.thinned(points, maximum: 100)
        #expect(kept.count == 100)
        #expect(kept.first?.position.x == 0)
        #expect(kept.last?.position.x == 990)
        #expect(zip(kept, kept.dropFirst()).allSatisfy { $0.position.x < $1.position.x })
        #expect(LingBotWindowing.thinned(points, maximum: 5000).count == 1000)
        #expect(LingBotWindowing.thinned(points, maximum: 0).isEmpty)
    }
}
