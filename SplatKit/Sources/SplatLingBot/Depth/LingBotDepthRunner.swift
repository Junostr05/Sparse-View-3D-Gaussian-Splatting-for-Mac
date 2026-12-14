import Foundation
import MLX
import SplatCore

/// Depth and confidence of one frame at model resolution, with the crop and resize that produced them, so a caller
/// can map them back to the original frame.
public struct LingBotDepthOutput: Sendable {
    /// Model input width (the preprocessing width).
    public let width: Int
    /// Model height after the centre crop.
    public let height: Int
    /// Camera-space depth, row-major `height` x `width`. Non-positive values are invalid.
    public let depth: [Float]
    /// Model confidence, same layout as `depth`.
    public let confidence: [Float]
    public let originalWidth: Int
    public let originalHeight: Int
    /// Height of the resized frame before the crop.
    public let resizedHeight: Int
    /// Rows removed from the top of the resized frame.
    public let cropTop: Int

    public init(width: Int, height: Int, depth: [Float], confidence: [Float],
                originalWidth: Int, originalHeight: Int, resizedHeight: Int, cropTop: Int) {
        self.width = width
        self.height = height
        self.depth = depth
        self.confidence = confidence
        self.originalWidth = originalWidth
        self.originalHeight = originalHeight
        self.resizedHeight = resizedHeight
        self.cropTop = cropTop
    }
}

/// Runs LingBot-Map's depth head over a sequence of frames of one size. The frames form one streaming sequence,
/// so the depth of the frames is consistent up to one shared scale (the same kind of output as Depth Anything 3).
public enum LingBotDepthRunner {
    public enum RunError: Error, Equatable, LocalizedError {
        case noFrames
        case sizeMismatch
        case unavailable(String)
        case failed(String)

        public var errorDescription: String? {
            switch self {
            case .noFrames:
                return "LingBot-Map needs at least one frame."
            case .sizeMismatch:
                return "LingBot-Map needs frames of one size."
            case let .unavailable(reason):
                return "LingBot-Map is not available: \(reason)"
            case let .failed(reason):
                return "LingBot-Map depth failed: \(reason)"
            }
        }
    }

    /// Depth and confidence of every frame, in order.
    /// `progress` gets the frames done and the total after each window.
    public static func run(images: [RGBImage], weightsURL: URL,
                           progress: ((Int, Int) -> Void)? = nil) throws -> [LingBotDepthOutput] {
        guard let first = images.first else {
            throw RunError.noFrames
        }
        guard FileManager.default.fileExists(atPath: weightsURL.path) else {
            throw RunError.unavailable("the weights are not imported")
        }

        var frames: [LingBotPreprocessing.Frame] = []
        frames.reserveCapacity(images.count)
        for image in images {
            guard image.width == first.width, image.height == first.height else {
                throw RunError.sizeMismatch
            }
            do {
                frames.append(try LingBotPreprocessing.preprocess(rgb: image))
            } catch {
                throw RunError.failed("a frame could not be prepared: \(error.localizedDescription)")
            }
        }
        let modelWidth: Int = frames[0].width
        let modelHeight: Int = frames[0].height
        let planeCount: Int = modelWidth * modelHeight

        // Long sequences run in overlapping windows like the pose run: one sequence of every frame would hold the cache
        // of all of them at once (about 260 MB per frame). A frame shared by two windows keeps its first depth; every map
        // is aligned (scale only) to the sparse points of its own view later, so the scale of each window does not matter.
        var depthByFrame: [[Float]?] = [[Float]?](repeating: nil, count: frames.count)
        var confidenceByFrame: [[Float]?] = [[Float]?](repeating: nil, count: frames.count)
        let ranges: [Range<Int>] = LingBotWindowing.windows(
            count: frames.count, size: LingBotPoseProvider.windowFrames, overlap: LingBotPoseProvider.overlapFrames)
        for range in ranges {
            try Task.checkCancellation()
            var values: [Float] = []
            values.reserveCapacity(range.count * planeCount * 3)
            for index in range {
                values.append(contentsOf: frames[index].rgb)
            }
            let input: MLXArray = MLXArray(values, [1, range.count, modelHeight, modelWidth, 3])
            let depthValues: [Float]
            let confidenceValues: [Float]
            do {
                let predictions: GCTStreamPredictions = try LingBotModelCache.shared.withModel(weightsURL: weightsURL) { model in
                    try model.inferenceStreaming(images: input, numScaleFrames: min(4, range.count), keyframeInterval: 1)
                }
                eval(predictions.depth, predictions.depthConf)
                depthValues = predictions.depth.asArray(Float.self)
                confidenceValues = predictions.depthConf.asArray(Float.self)
            } catch {
                throw RunError.failed(error.localizedDescription)
            }
            guard depthValues.count == range.count * planeCount, confidenceValues.count == range.count * planeCount else {
                throw RunError.failed("the model returned depth of an unexpected size")
            }
            for (offset, index) in range.enumerated() where depthByFrame[index] == nil {
                let start: Int = offset * planeCount
                depthByFrame[index] = Array(depthValues[start ..< start + planeCount])
                confidenceByFrame[index] = Array(confidenceValues[start ..< start + planeCount])
            }
            progress?(range.upperBound, frames.count)
        }

        var outputs: [LingBotDepthOutput] = []
        outputs.reserveCapacity(frames.count)
        for (index, frame) in frames.enumerated() {
            outputs.append(LingBotDepthOutput(
                width: modelWidth,
                height: modelHeight,
                depth: depthByFrame[index] ?? [],
                confidence: confidenceByFrame[index] ?? [],
                originalWidth: frame.originalWidth,
                originalHeight: frame.originalHeight,
                resizedHeight: frame.resizedHeight,
                cropTop: frame.cropTop))
        }
        return outputs
    }
}
