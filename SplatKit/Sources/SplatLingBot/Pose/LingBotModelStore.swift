import Foundation

/// Stores the converted LingBot-Map checkpoint: one MLX safetensors file under `rootDirectory`.
///
/// The checkpoint is not bundled and not downloaded: the user converts the original weights with `Tools/lingbot` and
/// imports the result. Import checks only the safetensors header, so a wrong file is rejected without reading 4.6 GB.
public struct LingBotModelStore: Sendable {
    /// File name of the converted weights inside the store.
    public static let fileName: String = "lingbot-map-long-mlx-fp32.safetensors"

    /// Largest header accepted. Real headers of the checkpoint are a few megabytes.
    static let maximumHeaderBytes: UInt64 = 64 << 20

    public let rootDirectory: URL

    public init(rootDirectory: URL) {
        self.rootDirectory = rootDirectory
    }

    /// Where the converted weights are stored, whether or not they exist.
    public var weightsURL: URL {
        rootDirectory.appendingPathComponent(Self.fileName, isDirectory: false)
    }

    /// The stored weights, or `nil` when none are imported.
    public func installedWeightsURL() -> URL? {
        FileManager.default.fileExists(atPath: weightsURL.path) ? weightsURL : nil
    }

    public enum ImportError: Error, Equatable, LocalizedError {
        case notSafetensors
        case unreadableHeader(String)
        case notLingBotWeights
        case io(String)

        public var errorDescription: String? {
            switch self {
            case .notSafetensors:
                return "The file must be a converted LingBot-Map weights file (.safetensors)."
            case let .unreadableHeader(reason):
                return "The file could not be read as safetensors: \(reason)"
            case .notLingBotWeights:
                return "The file is a safetensors file, but not a converted LingBot-Map checkpoint: the camera and depth head tensors are missing."
            case let .io(message):
                return "The weights could not be stored: \(message)"
            }
        }
    }

    /// Checks `source` and copies it into the store, replacing an earlier import. The copy goes to a temporary name
    /// first, so a failed import keeps the old file.
    public func importWeights(from source: URL) throws(ImportError) {
        guard source.pathExtension.lowercased() == "safetensors" else {
            throw .notSafetensors
        }
        let names: [String]
        do {
            names = try Self.tensorNames(of: source)
        } catch let error as ImportError {
            throw error
        } catch {
            throw .unreadableHeader(error.localizedDescription)
        }
        guard names.contains(where: { $0.hasPrefix("camera_head.") }),
              names.contains(where: { $0.hasPrefix("depth_head.") }) else {
            throw .notLingBotWeights
        }

        let fileManager: FileManager = FileManager.default
        let temporary: URL = rootDirectory.appendingPathComponent(".import-\(UUID().uuidString).safetensors")
        do {
            try fileManager.createDirectory(at: rootDirectory, withIntermediateDirectories: true)
            try fileManager.copyItem(at: source, to: temporary)
            if fileManager.fileExists(atPath: weightsURL.path) {
                _ = try fileManager.replaceItemAt(weightsURL, withItemAt: temporary)
            } else {
                try fileManager.moveItem(at: temporary, to: weightsURL)
            }
        } catch {
            try? fileManager.removeItem(at: temporary)
            throw .io(error.localizedDescription)
        }
    }

    /// Deletes the stored weights. Does nothing when none are stored.
    public func removeWeights() throws {
        let fileManager: FileManager = FileManager.default
        guard fileManager.fileExists(atPath: weightsURL.path) else {
            return
        }
        try fileManager.removeItem(at: weightsURL)
    }

    /// Tensor names from a safetensors header: an 8-byte little-endian length, then that many bytes of JSON.
    static func tensorNames(of url: URL) throws -> [String] {
        let handle: FileHandle = try FileHandle(forReadingFrom: url)
        defer {
            try? handle.close()
        }
        guard let lengthBytes = try handle.read(upToCount: 8), lengthBytes.count == 8 else {
            throw ImportError.unreadableHeader("the file is shorter than its header length")
        }
        let length: UInt64 = lengthBytes.withUnsafeBytes { raw in
            raw.loadUnaligned(as: UInt64.self)
        }
        guard length > 0, length <= maximumHeaderBytes else {
            throw ImportError.unreadableHeader("the header length is out of range")
        }
        guard let headerData = try handle.read(upToCount: Int(length)), headerData.count == Int(length) else {
            throw ImportError.unreadableHeader("the header is truncated")
        }
        guard let object = try JSONSerialization.jsonObject(with: headerData) as? [String: Any] else {
            throw ImportError.unreadableHeader("the header is not a JSON object")
        }
        return object.keys.filter { $0 != "__metadata__" }.sorted()
    }
}
