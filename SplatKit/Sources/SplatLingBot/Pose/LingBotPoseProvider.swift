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
    /// Receives short status lines while the run goes on ("frame 12 of 60"). Called off the main actor.
    public let progress: (@Sendable (String) -> Void)?

    public init(weightsURL: URL, progress: (@Sendable (String) -> Void)? = nil) {
        self.weightsURL = weightsURL
        self.progress = progress
    }

    /// Frames per window and frames shared by consecutive windows. A window is one streaming run (about 130 MB of cache
    /// per frame on top of the 4.6 GB model), so a long video is cut into windows of this size and aligned through the
    /// shared frames.
    public static let windowFrames: Int = 32
    public static let overlapFrames: Int = 8

    /// Poses of `frames`. Short sequences run as one window; longer ones run as overlapping windows, each aligned to
    /// the windows before it (LingBotWindowing).
    @concurrent
    public func estimatePoses(for frames: [CapturedFrame]) async throws(PoseEstimationFailure) -> PoseEstimationResult {
        guard frames.count >= PoseEstimationPolicy.minimumFrames else {
            throw .tooFewFrames(have: frames.count, need: PoseEstimationPolicy.minimumFrames)
        }
        let ranges: [Range<Int>] = LingBotWindowing.windows(
            count: frames.count, size: Self.windowFrames, overlap: Self.overlapFrames)
        // Overlapping frames run once per window, so the work is the sum of the window sizes.
        let workTotal: Int = ranges.reduce(0) { $0 + $1.count }
        let start: Date = Date()
        let report: @Sendable (String) -> Void = progress ?? { _ in }
        var workBefore: Int = 0
        var merged: PoseEstimationResult?
        for (index, range) in ranges.enumerated() {
            if Task.isCancelled {
                throw .cancelled
            }
            let offset: Int = workBefore
            let windowNumber: Int = index + 1
            let windowCount: Int = ranges.count
            let part: PoseEstimationResult = try await estimateWindow(Array(frames[range])) { done in
                report(Self.statusLine(done: offset + done, total: workTotal, window: windowNumber,
                                       windows: windowCount, elapsed: Date().timeIntervalSince(start)))
            }
            workBefore += range.count
            if let base = merged {
                guard let joined = LingBotWindowing.merge(base, part) else {
                    throw .failed(reason: "the LingBot-Map windows could not be aligned: too few shared frames")
                }
                merged = joined
            } else {
                merged = part
            }
        }
        guard var result = merged else {
            throw .tooFewFrames(have: 0, need: PoseEstimationPolicy.minimumFrames)
        }
        // Millions of back-projected points would only slow down every later step; an even subset is enough as the
        // reference for depth alignment and as the pose preview. The dense cloud comes from the depth maps.
        result.points = LingBotWindowing.thinned(result.points, maximum: Self.maximumStoredPoints)
        return result
    }

    /// Most points kept from the poses step.
    public static let maximumStoredPoints: Int = 100_000

    /// Status line for the whole run: frames processed over all windows, the window, and the remaining time estimated
    /// from the pace so far (left out until a few frames are done).
    static func statusLine(done: Int, total: Int, window: Int, windows: Int, elapsed: TimeInterval) -> String {
        var line: String = "LingBot-Map: \(done) of \(total) frames"
        if windows > 1 {
            line += ", window \(window) of \(windows)"
        }
        if done >= 4, done < total, elapsed > 0 {
            let remaining: Double = elapsed / Double(done) * Double(total - done)
            if remaining < 60 {
                line += ", under a minute left"
            } else {
                line += ", about \(Int((remaining / 60).rounded(.up))) min left"
            }
        }
        return line
    }

    /// One streaming run over `frames`, in the coordinate frame of that run. `onFrame` gets the frames done in it.
    @concurrent
    func estimateWindow(_ frames: [CapturedFrame],
                        onFrame: @escaping @Sendable (Int) -> Void = { _ in }) async throws(PoseEstimationFailure) -> PoseEstimationResult {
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

        let report: @Sendable (String) -> Void = progress ?? { _ in }
        let frameTotal: Int = prepared.count
        let poseEncoding: MLXArray
        let depthValues: [Float]
        let confidenceValues: [Float]
        do {
            report("Loading LingBot-Map\u{2026}")
            // The model stays loaded between runs (LingBotModelCache), so only the first run pays for the weights.
            let predictions: GCTStreamPredictions = try LingBotModelCache.shared.withModel(weightsURL: weightsURL) { model in
                try model.inferenceStreaming(
                    images: inputImages, numScaleFrames: min(4, frameTotal), keyframeInterval: 1
                ) { done, _ in
                    onFrame(done)
                }
            }
            poseEncoding = predictions.poseEnc
            eval(poseEncoding, predictions.depth, predictions.depthConf)
            depthValues = predictions.depth.asArray(Float.self)
            confidenceValues = predictions.depthConf.asArray(Float.self)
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
        // The model predicts camera-to-world poses; everything from here on is world-to-camera.
        let extrinsicsArray: MLXArray = worldToCamera(cameraToWorld: converted.extrinsics)
        let rotations: MLXArray = matToQuat(extrinsicsArray[.ellipsis, 0 ..< 3, 0 ..< 3])
        let translations: MLXArray = extrinsicsArray[.ellipsis, 0 ..< 3, 3]
        eval(rotations, translations, intrinsicsArray, extrinsicsArray)

        let quaternionValues: [Float] = rotations.asArray(Float.self)
        let translationValues: [Float] = translations.asArray(Float.self)
        let intrinsicValues: [Float] = intrinsicsArray.asArray(Float.self)
        let extrinsicValues: [Float] = extrinsicsArray.asArray(Float.self)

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

        // The model's own depth and poses give points in the scale of its depth. Dense initialization needs such points
        // to make the relative depth metric; without them every view falls back to random points in a box.
        let points: [EstimatedPoint] = Self.backProjectedPoints(
            frames: prepared, depth: depthValues, confidence: confidenceValues,
            extrinsics: extrinsicValues, intrinsics: intrinsicValues,
            width: first.width, height: first.height)

        return PoseEstimationResult(cameras: cameras, images: images, points: points)
    }

    /// Points back-projected from the model's depth with its own intrinsics and extrinsics, every fourth pixel of
    /// every frame, colored from the frame. Positions are world points: x_world = Rᵀ (x_camera − t).
    static func backProjectedPoints(frames: [LingBotPreprocessing.Frame], depth: [Float], confidence: [Float],
                                    extrinsics: [Float], intrinsics: [Float],
                                    width: Int, height: Int) -> [EstimatedPoint] {
        let step: Int = 4
        let planeCount: Int = width * height
        var points: [EstimatedPoint] = []
        for (index, frame) in frames.enumerated() {
            let e: Int = index * 12
            let k: Int = index * 9
            let fx: Double = Double(intrinsics[k])
            let fy: Double = Double(intrinsics[k + 4])
            let cx: Double = Double(intrinsics[k + 2])
            let cy: Double = Double(intrinsics[k + 5])
            // Extrinsics rows are [R | t]: R[j][i] = e[j * 4 + i], t[j] = e[j * 4 + 3].
            let t: [Double] = [Double(extrinsics[e + 3]), Double(extrinsics[e + 7]), Double(extrinsics[e + 11])]
            for v in stride(from: 0, to: height, by: step) {
                for u in stride(from: 0, to: width, by: step) {
                    let pixel: Int = v * width + u
                    let d: Double = Double(depth[index * planeCount + pixel])
                    let c: Float = confidence[index * planeCount + pixel]
                    guard d.isFinite, d > 0, c.isFinite, c > 0 else {
                        continue
                    }
                    let camera: [Double] = [(Double(u) - cx) / fx * d, (Double(v) - cy) / fy * d, d]
                    let q: [Double] = [camera[0] - t[0], camera[1] - t[1], camera[2] - t[2]]
                    var world: [Double] = [0, 0, 0]
                    for i in 0 ..< 3 {
                        for j in 0 ..< 3 {
                            world[i] += Double(extrinsics[e + j * 4 + i]) * q[j]
                        }
                    }
                    let rgb: [Float] = frame.rgb
                    let color: SIMD3<UInt8> = SIMD3<UInt8>(
                        UInt8(max(0, min(255, (rgb[pixel * 3] * 255).rounded()))),
                        UInt8(max(0, min(255, (rgb[pixel * 3 + 1] * 255).rounded()))),
                        UInt8(max(0, min(255, (rgb[pixel * 3 + 2] * 255).rounded()))))
                    points.append(EstimatedPoint(position: SIMD3<Double>(world[0], world[1], world[2]),
                                                 color: color, error: 0))
                }
            }
        }
        return points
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
