import Foundation
import MLX
import MLXNN

// Port of lingbot_map_mlx/load_weights.py: loads converted MLX weights into the GCTStream module tree.
//
// Deviations from Python:
// - Safetensors only (mlx-swift `loadArrays` reads safetensors). Convert npz files to safetensors first.
// - The quantized-weight suffix rewrites (`.weight.weight`, `.weight.scales`, `.weight.biases`) and the nn.quantize branch
//   are not ported: the converted fp32 checkpoint has no quantized layers.
// - The load is strict: every model parameter must be present and no weight may be left over, otherwise it throws.

public enum LingBotWeightLoader {
    public enum LoadError: Error, Equatable {
        case unsupportedFormat(String)
        case missingParameters(count: Int, examples: [String])
    }

    /// Result of a load: how many weights were applied and which were dropped by the key mapping.
    public struct Report: Equatable, Sendable {
        /// Weights of the file after the key mapping (each one applied to a model parameter).
        public let appliedKeys: Int
        /// Model parameters in the module tree.
        public let modelParameterKeys: Int
        /// Keys dropped by the mapping (Python `_map_key` returns None: SiLU and skip_add have no weights).
        public let droppedKeys: [String]
    }

    /// Python `_map_key`: maps one checkpoint key to the MLX module attribute path, or nil for keys that have no module.
    public static func mapKey(_ ptKey: String) -> String? {
        var k: String = ptKey

        // camera_head.poseLN_modulation.1 -> poseLN_modulation_1; index 0 is SiLU and has no weights.
        k = k.replacingOccurrences(of: "poseLN_modulation.1.", with: "poseLN_modulation_1.")
        if k.contains("poseLN_modulation.0.") {
            return nil
        }

        // depth_head.scratch.layer1_rn -> depth_head.scratch_layer1_rn (the scratch sub-module is flat in MLX).
        k = k.replacingOccurrences(of: "depth_head.scratch.", with: "depth_head.scratch_")

        // output_conv2 is a Sequential in PyTorch: .0 is Conv, .1 is ReLU, .2 is Conv.
        k = k.replacingOccurrences(of: "scratch_output_conv2.0.", with: "scratch_output_conv2_0.")
        k = k.replacingOccurrences(of: "scratch_output_conv2.2.", with: "scratch_output_conv2_1.")

        // skip_add (FloatFunctional) has no weights.
        if k.contains("skip_add") {
            return nil
        }
        return k
    }

    /// Loads a safetensors file into `model` (Python `load_weights`). Throws when a parameter is missing or a weight does
    /// not fit a parameter.
    public static func load(into model: Module, from path: String) throws -> Report {
        guard path.hasSuffix(".safetensors") else {
            throw LoadError.unsupportedFormat(path)
        }
        let arrays: [String: MLXArray] = try loadArrays(url: URL(fileURLWithPath: path))
        return try apply(arrays, to: model)
    }

    /// Maps the checkpoint keys and updates `model`. Exposed so tests can load in-memory weights.
    public static func apply(_ weights: [String: MLXArray], to model: Module) throws -> Report {
        var mapped: [(String, MLXArray)] = []
        var dropped: [String] = []
        for key in weights.keys.sorted() {
            if let moduleKey = mapKey(key), let value = weights[key] {
                mapped.append((moduleKey, value))
            } else {
                dropped.append(key)
            }
        }

        let modelKeys: Set<String> = Set(model.parameters().flattened().map { $0.0 })
        let loadedKeys: Set<String> = Set(mapped.map { $0.0 })
        let missing: [String] = modelKeys.subtracting(loadedKeys).sorted()
        if !missing.isEmpty {
            throw LoadError.missingParameters(count: missing.count, examples: Array(missing.prefix(10)))
        }

        try model.update(parameters: ModuleParameters.unflattened(mapped), verify: .all)
        return Report(
            appliedKeys: mapped.count,
            modelParameterKeys: modelKeys.count,
            droppedKeys: dropped)
    }
}
