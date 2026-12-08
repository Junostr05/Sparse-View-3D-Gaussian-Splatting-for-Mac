import Foundation
import Synchronization
import SplatCore
import SplatIO
import SplatLingBot

/// Multi-view depth from LingBot-Map (`DepthEstimatorKind.lingBot`).
///
/// Like Depth Anything 3, the estimator is created for a fixed set of training views and runs the model once over
/// them; the first `depthMap(for:)` call computes every map and later calls return the kept map. Views of one size
/// form one streaming sequence, so their depth is consistent up to one shared scale. Maps are `.relativeDepth` at
/// the view size, with the model's confidence as their weights. Depth alignment fits the scale to the SfM points of
/// each view later, as for the other estimators.
public final class LingBotDepthEstimator: DepthProvider, Sendable {
    /// The converted LingBot-Map weights.
    public let weightsURL: URL
    private let views: [TrainingView]
    /// Maps by view name once the run has finished, or the failure of that run.
    private let state: Mutex<Result<[String: DepthMap], MonocularDepthError>?> = Mutex(nil)

    public init(weightsURL: URL, views: [TrainingView]) {
        self.weightsURL = weightsURL
        self.views = views
    }

    /// The estimator when the converted weights are in the store (`<models>/lingbot-map`), else nil.
    public static func installed(in store: ModelStore, views: [TrainingView]) -> LingBotDepthEstimator? {
        let lingBotStore: LingBotModelStore = LingBotModelStore(
            rootDirectory: store.rootDirectory.appendingPathComponent("lingbot-map", isDirectory: true))
        guard let url = lingBotStore.installedWeightsURL() else {
            return nil
        }
        return LingBotDepthEstimator(weightsURL: url, views: views)
    }

    /// Catalogue entry of the LingBot-Map checkpoint. It has no download source: the weights are imported or converted
    /// in the app, so the depth model list never offers it for download.
    public static let checkpointDescriptor: ModelDescriptor = ModelDescriptor(
        id: "lingbot-map",
        displayName: "LingBot-Map",
        version: "long",
        license: "Apache-2.0",
        baseURL: nil,
        packageName: LingBotModelStore.fileName,
        files: [])

    public func depthMap(for view: TrainingView) throws -> DepthMap? {
        let outcome: Result<[String: DepthMap], MonocularDepthError> = state.withLock { stored in
            if let stored {
                return stored
            }
            let computed: Result<[String: DepthMap], MonocularDepthError>
            do throws(MonocularDepthError) {
                computed = .success(try runAll())
            } catch {
                computed = .failure(error)
            }
            stored = computed
            return computed
        }
        return try outcome.get()[view.name]
    }

    // MARK: - Inference

    private func runAll() throws(MonocularDepthError) -> [String: DepthMap] {
        // The model is released once every view has its depth, not after each group.
        defer {
            LingBotModelCache.shared.unload()
        }
        // One sequence per image size, in the order the sizes first appear.
        var order: [String] = []
        var groups: [String: [TrainingView]] = [:]
        for view in views {
            let key: String = "\(view.image.width)x\(view.image.height)"
            if groups[key] == nil {
                order.append(key)
                groups[key] = []
            }
            groups[key, default: []].append(view)
        }

        var maps: [String: DepthMap] = [:]
        for key in order {
            let members: [TrainingView] = groups[key] ?? []
            let outputs: [LingBotDepthOutput]
            do {
                outputs = try LingBotDepthRunner.run(images: members.map(\.image), weightsURL: weightsURL)
            } catch {
                throw .predictionFailed(error.localizedDescription)
            }
            for (view, output) in zip(members, outputs) {
                maps[view.name] = Self.map(output, width: view.image.width, height: view.image.height)
            }
        }
        return maps
    }

    // MARK: - Conversion (internal for tests)

    /// The model's depth at the view size. Each view pixel takes the model pixel that covers it: the frame is scaled to
    /// the model width and height, then the crop offset is taken away. Pixels outside the model frame, and invalid
    /// depth, stay 0.
    static func map(_ output: LingBotDepthOutput, width: Int, height: Int) -> DepthMap {
        let count: Int = width * height
        var values: [Float] = [Float](repeating: 0, count: count)
        var weights: [Float] = [Float](repeating: 0, count: count)
        let scaleX: Double = Double(output.width) / Double(output.originalWidth)
        let scaleY: Double = Double(output.resizedHeight) / Double(output.originalHeight)
        for y in 0 ..< height {
            let resizedRow: Int = Int((Double(y) + 0.5) * scaleY)
            let row: Int = resizedRow - output.cropTop
            guard row >= 0, row < output.height else {
                continue
            }
            for x in 0 ..< width {
                let column: Int = Int((Double(x) + 0.5) * scaleX)
                guard column >= 0, column < output.width else {
                    continue
                }
                let source: Int = row * output.width + column
                let depth: Float = output.depth[source]
                guard depth.isFinite, depth > 0 else {
                    continue
                }
                let confidence: Float = output.confidence[source]
                values[y * width + x] = depth
                weights[y * width + x] = (confidence.isFinite && confidence > 0) ? confidence : 0
            }
        }
        return DepthMap(width: width, height: height, kind: .relativeDepth, values: values,
                        confidence: nil, isEstimated: true, weights: weights)
    }
}
