import Foundation
import MLX
import SplatCore
import SplatIO

/// Pose provider backed by LingBot-Map (MLX). Runs the streaming model over the frames and returns one pinhole camera
/// per frame with its world-to-camera pose. No sparse points. Video only: all frames must have the same size.
///
/// The weights are the converted MLX safetensors file (see `LingBotModelStore`). The model is built and loaded for every
/// call and released afterwards. Images are decoded and resized by `LingBotPreprocessing`.
public struct LingBotPoseProvider: PoseProvider {
    /// Name shown in progress and error messages, and used to recognise the provider in results.
    public static let providerName: String = "LingBot-Map"
    public var name: String { Self.providerName }
    /// The converted weights file.
    public let weightsURL: URL

    public init(weightsURL: URL) {
        self.weightsURL = weightsURL
    }

    @concurrent
    public func estimatePoses(for frames: [CapturedFrame]) async throws(PoseEstimationFailure) -> PoseEstimationResult {
        guard frames.count >= PoseEstimationPolicy.minimumFrames else {
            throw .tooFewFrames(have: frames.count, need: PoseEstimationPolicy.minimumFrames)
        }
        guard FileManager.default.fileExists(atPath: weightsURL.path) else {
            throw .unavailable(reason: "the LingBot-Map weights are not installed")
        }

        let prepared: [LingBotPreprocessing.Frame]
        do {
            var list: [LingBotPreprocessing.Frame] = []
            for frame in frames {
                list.append(try LingBotPreprocessing.preprocess(frame.data))
            }
            prepared = list
        } catch {
            throw .failed(reason: "a frame could not be decoded for LingBot-Map: \(error)")
        }
        guard let first = prepared.first else {
            throw .tooFewFrames(have: 0, need: PoseEstimationPolicy.minimumFrames)
        }
        for frame in prepared where frame.originalWidth != first.originalWidth
            || frame.originalHeight != first.originalHeight {
            throw .failed(reason: "LingBot-Map needs frames of one size, but the selected frames differ")
        }

        var values: [Float] = []
        values.reserveCapacity(prepared.count * first.width * first.height * 3)
        for frame in prepared {
            values.append(contentsOf: frame.rgb)
        }
        let inputImages: MLXArray = MLXArray(values, [1, prepared.count, first.height, first.width, 3])

        let model: GCTStream = Self.makeModel()
        let poseEncoding: MLXArray
        do {
            _ = try LingBotWeightLoader.load(into: model, from: weightsURL.path)
            let predictions: GCTStreamPredictions = try model.inferenceStreaming(
                images: inputImages, numScaleFrames: min(4, prepared.count), keyframeInterval: 1)
            poseEncoding = predictions.poseEnc
            eval(poseEncoding)
        } catch {
            throw .failed(reason: "LingBot-Map inference failed: \(error)")
        }

        let converted: (extrinsics: MLXArray, intrinsics: MLXArray?)
        do {
            converted = try poseEncodingToExtriIntri(
                poseEncoding, imageSizeHW: (first.height, first.width))
        } catch {
            throw .failed(reason: "LingBot-Map returned an unknown pose encoding: \(error)")
        }
        guard let intrinsicsArray = converted.intrinsics else {
            throw .failed(reason: "LingBot-Map returned no intrinsics")
        }
        let rotations: MLXArray = matToQuat(converted.extrinsics[.ellipsis, 0 ..< 3, 0 ..< 3])
        let translations: MLXArray = converted.extrinsics[.ellipsis, 0 ..< 3, 3]
        eval(rotations, translations, intrinsicsArray)

        let quaternionValues: [Float] = rotations.asArray(Float.self)
        let translationValues: [Float] = translations.asArray(Float.self)
        let intrinsicValues: [Float] = intrinsicsArray.asArray(Float.self)

        // Intrinsics refer to the model input. Scale them back to the upright frame size, and move the principal point
        // by the crop, as the resize and crop were applied to the frame.
        let scaleX: Double = Double(first.width) / Double(first.originalWidth)
        let scaleY: Double = Double(first.resizedHeight) / Double(first.originalHeight)
        let cropTop: Double = Double(first.cropTop)

        var cameras: [EstimatedCamera] = []
        var images: [EstimatedImagePose] = []
        for index in 0 ..< prepared.count {
            let k: Int = index * 9
            let fx: Double = Double(intrinsicValues[k]) / scaleX
            let fy: Double = Double(intrinsicValues[k + 4]) / scaleY
            let cx: Double = Double(intrinsicValues[k + 2]) / scaleX
            let cy: Double = (Double(intrinsicValues[k + 5]) + cropTop) / scaleY
            cameras.append(EstimatedCamera(
                modelID: 1,
                width: first.originalWidth,
                height: first.originalHeight,
                params: [fx, fy, cx, cy]))

            // matToQuat returns XYZW; COLMAP stores WXYZ.
            let q: Int = index * 4
            let rotation: SIMD4<Double> = SIMD4<Double>(
                Double(quaternionValues[q + 3]),
                Double(quaternionValues[q]),
                Double(quaternionValues[q + 1]),
                Double(quaternionValues[q + 2]))
            let t: Int = index * 3
            let translation: SIMD3<Double> = SIMD3<Double>(
                Double(translationValues[t]),
                Double(translationValues[t + 1]),
                Double(translationValues[t + 2]))
            images.append(EstimatedImagePose(
                name: frames[index].name,
                cameraIndex: index,
                rotation: rotation,
                translation: translation))
        }

        return PoseEstimationResult(cameras: cameras, images: images, points: [])
    }

    /// The model with the configuration of the PyTorch reference run (`run_variant.py`).
    static func makeModel() -> GCTStream {
        GCTStream(
            imgSize: LingBotPreprocessing.imageSize, patchSize: LingBotPreprocessing.patchSize, embedDim: 1024,
            enable3dRope: true, maxFrameNum: 1024,
            kvCacheSlidingWindow: 64, kvCacheScaleFrames: 8, kvCacheCrossFrameSpecial: true,
            kvCacheIncludeScaleFrames: true, kvCacheCameraOnly: false, cameraNumIterations: 4)
    }
}
