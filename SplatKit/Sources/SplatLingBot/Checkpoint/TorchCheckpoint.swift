import Foundation

// Reads the tensors of a PyTorch checkpoint (`torch.save`, zip format, stored entries). The state dict is found at
// the top level or under "model" / "state_dict". Only float32 and float16 storages are supported.

public struct TorchTensorInfo: Sendable {
    /// Key of the tensor in the state dict.
    public let name: String
    public let shape: [Int]
    let descriptor: TensorDescriptor
}

public enum TorchCheckpointError: Error, Equatable, LocalizedError {
    case noStateDict
    case unsupportedStorage(String)
    case unsupportedLayout(String)

    public var errorDescription: String? {
        switch self {
        case .noStateDict:
            return "The checkpoint has no state dict with tensors."
        case let .unsupportedStorage(type):
            return "The checkpoint stores \(type). Only float32 and float16 weights are supported."
        case let .unsupportedLayout(name):
            return "The tensor \(name) is not stored contiguously. The converter does not handle that layout."
        }
    }
}

public final class TorchCheckpoint {
    private let archive: ZipArchive
    /// Folder inside the archive that holds `data.pkl` and `data/`, empty when they are at the top.
    private let root: String
    /// Tensors of the state dict, in the order the checkpoint lists them.
    public let tensors: [TorchTensorInfo]

    public init(url: URL) throws {
        archive = try ZipArchive(url: url)
        guard let pickleName = archive.order.first(where: { $0 == "data.pkl" || $0.hasSuffix("/data.pkl") }) else {
            throw ZipArchiveError.missingEntry("data.pkl")
        }
        root = pickleName == "data.pkl" ? "" : String(pickleName.dropLast("/data.pkl".count))
        let pickle: Data = try archive.data(of: pickleName)
        var reader = PickleReader(bytes: [UInt8](pickle))
        let top: PickleValue = try reader.read()
        let entries: [PickleDictEntry] = try Self.stateDictEntries(from: top)

        var found: [TorchTensorInfo] = []
        for entry in entries {
            guard case let .string(name) = entry.key, case let .tensor(descriptor) = entry.value else {
                continue
            }
            found.append(TorchTensorInfo(name: name, shape: descriptor.shape, descriptor: descriptor))
        }
        guard !found.isEmpty else {
            throw TorchCheckpointError.noStateDict
        }
        tensors = found
    }

    /// The values of one tensor as float32, row-major.
    public func values(of tensor: TorchTensorInfo) throws -> [Float] {
        let descriptor: TensorDescriptor = tensor.descriptor
        guard Self.isContiguous(shape: descriptor.shape, stride: descriptor.stride) else {
            throw TorchCheckpointError.unsupportedLayout(tensor.name)
        }
        let count: Int = descriptor.shape.reduce(1, *)
        let entryName: String = root.isEmpty ? "data/\(descriptor.storageKey)" : "\(root)/data/\(descriptor.storageKey)"
        switch descriptor.storageType {
        case "FloatStorage":
            let raw: Data = try archive.read(entryName, start: UInt64(descriptor.offset * 4), count: count * 4)
            var result: [Float] = [Float](repeating: 0, count: count)
            result.withUnsafeMutableBytes { target in
                target.copyBytes(from: raw)
            }
            return result
        case "HalfStorage":
            let raw: Data = try archive.read(entryName, start: UInt64(descriptor.offset * 2), count: count * 2)
            var half: [Float16] = [Float16](repeating: 0, count: count)
            half.withUnsafeMutableBytes { target in
                target.copyBytes(from: raw)
            }
            return half.map { Float($0) }
        default:
            throw TorchCheckpointError.unsupportedStorage(descriptor.storageType)
        }
    }

    // MARK: - Helpers

    /// The state dict entries: the top-level dict, or the dict under "model" / "state_dict" when there is one.
    static func stateDictEntries(from top: PickleValue) throws -> [PickleDictEntry] {
        guard case let .dict(entries) = top else {
            throw TorchCheckpointError.noStateDict
        }
        for wrapper in ["model", "state_dict"] {
            for entry in entries {
                guard case let .string(key) = entry.key, key == wrapper, case let .dict(nested) = entry.value else {
                    continue
                }
                return nested
            }
        }
        return entries
    }

    /// `true` when the strides are the row-major strides of the shape. Dimensions of size 1 do not matter.
    static func isContiguous(shape: [Int], stride: [Int]) -> Bool {
        guard shape.count == stride.count else {
            return false
        }
        var expected: Int = 1
        var index: Int = shape.count - 1
        while index >= 0 {
            if shape[index] != 1, stride[index] != expected {
                return false
            }
            expected *= shape[index]
            index -= 1
        }
        return true
    }
}
