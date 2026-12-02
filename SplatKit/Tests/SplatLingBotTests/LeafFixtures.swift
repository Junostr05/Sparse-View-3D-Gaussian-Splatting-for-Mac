import Foundation
import MLX
import MLXNN

/// Loads the Python-generated parity fixtures (Fixtures/<module>.safetensors) and compares arrays.
enum LeafFixtures {
    enum FixtureError: Error {
        case missing(String)
    }

    static func load(_ name: String) throws -> [String: MLXArray] {
        guard let url = Bundle.module.url(
            forResource: name, withExtension: "safetensors", subdirectory: "Fixtures")
        else {
            throw FixtureError.missing(name)
        }
        return try loadArrays(url: url)
    }

    /// Module weights: every key that is neither an input nor an expected output, nested by "." (fc1.weight -> fc1 / weight).
    static func parameters(from fixture: [String: MLXArray]) -> ModuleParameters {
        var pairs: [(String, MLXArray)] = []
        for (key, value) in fixture where !key.hasPrefix("input.") && !key.hasPrefix("output.") {
            pairs.append((key, value))
        }
        return ModuleParameters.unflattened(pairs)
    }

    /// Maximum absolute difference after casting both sides to float32. Shape mismatch returns infinity.
    static func maxAbsDiff(_ a: MLXArray, _ b: MLXArray) -> Float {
        guard a.shape == b.shape else {
            return Float.infinity
        }
        let difference: MLXArray = abs(a.asType(.float32) - b.asType(.float32))
        return difference.max().item(Float.self)
    }

    static func report(_ name: String, _ diff: Float) {
        print("[LingBot parity] \(name): max abs diff = \(diff)")
    }
}
