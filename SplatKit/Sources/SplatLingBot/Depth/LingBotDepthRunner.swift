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
    public static func run(images: [RGBImage], weightsURL: URL) throws -> [LingBotDepthOutput] {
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
        var values: [Float] = []
        values.reserveCapacity(frames.count * modelWidth * modelHeight * 3)
        for frame in frames {
            values.append(contentsOf: frame.rgb)
        }
        let input: MLXArray = MLXArray(values, [1, frames.count, modelHeight, modelWidth, 3])

        let model: GCTStream = LingBotPoseProvider.makeModel()
        let depthValues: [Float]
        let confidenceValues: [Float]
        do {
            _ = try LingBotWeightLoader.load(into: model, from: weightsURL.path)
            let predictions: GCTStreamPredictions = try model.inferenceStreaming(
                images: input, numScaleFrames: min(4, frames.count), keyframeInterval: 1)
            eval(predictions.depth, predictions.depthConf)
            depthValues = predictions.depth.asArray(Float.self)
            confidenceValues = predictions.depthConf.asArray(Float.self)
        } catch {
            throw RunError.failed(error.localizedDescription)
        }

        let planeCount: Int = modelWidth * modelHeight
        guard depthValues.count == frames.count * planeCount, confidenceValues.count == frames.count * planeCount else {
            throw RunError.failed("the model returned depth of an unexpected size")
        }
        var outputs: [LingBotDepthOutput] = []
        outputs.reserveCapacity(frames.count)
        for (index, frame) in frames.enumerated() {
            let start: Int = index * planeCount
            outputs.append(LingBotDepthOutput(
                width: modelWidth,
                height: modelHeight,
                depth: Array(depthValues[start ..< start + planeCount]),
                confidence: Array(confidenceValues[start ..< start + planeCount]),
                originalWidth: frame.originalWidth,
                originalHeight: frame.originalHeight,
                resizedHeight: frame.resizedHeight,
                cropTop: frame.cropTop))
        }
        return outputs
    }
}
