import Foundation

// Swift counterpart of Tools/lingbot/convert_weights.py: reads the PyTorch checkpoint, re-lays out the convolution
// weights to MLX (OHWI), and writes float32 safetensors. Tensors are converted one at a time, so memory stays at one
// tensor plus the output buffer, not the whole 4.6 GB checkpoint.

public enum LingBotCheckpointConverter {
    /// Tensors of the long checkpoint, as the Swift loader applies them. A different count is reported, not an error.
    public static let expectedTensorCount: Int = 1342

    public struct Report: Equatable, Sendable {
        public let tensorCount: Int
        public let convolutionCount: Int
        public let transposedConvolutionCount: Int
        public let keptCount: Int
    }

    public enum ConversionError: Error, Equatable, LocalizedError {
        case noTensors
        case writeFailed(String)

        public var errorDescription: String? {
            switch self {
            case .noTensors:
                return "The checkpoint has no tensors to convert."
            case let .writeFailed(reason):
                return "The converted weights could not be written: \(reason)"
            }
        }
    }

    /// How a tensor is re-laid out.
    enum Layout: Equatable {
        case keep
        /// PyTorch ConvTranspose2d stores IOHW; MLX wants OHWI.
        case transposedConvolution
        /// PyTorch Conv2d stores OIHW; MLX wants OHWI.
        case convolution

        var axes: [Int]? {
            switch self {
            case .keep: nil
            case .transposedConvolution: [1, 2, 3, 0]
            case .convolution: [0, 2, 3, 1]
            }
        }
    }

    /// Converts `source` into `destination` (float32 safetensors). `progress` receives the fraction of tensors done.
    @discardableResult
    public static func convert(
        source: URL,
        destination: URL,
        progress: @Sendable (Double) -> Void = { _ in }
    ) throws -> Report {
        let checkpoint: TorchCheckpoint = try TorchCheckpoint(url: source)
        let tensors: [TorchTensorInfo] = checkpoint.tensors
        guard !tensors.isEmpty else {
            throw ConversionError.noTensors
        }

        var plan: [(tensor: TorchTensorInfo, layout: Layout, shape: [Int])] = []
        var convolutions: Int = 0
        var transposed: Int = 0
        for tensor in tensors {
            let layout: Layout = layoutFor(name: tensor.name, shape: tensor.shape)
            switch layout {
            case .keep: break
            case .convolution: convolutions += 1
            case .transposedConvolution:
                convolutions += 1
                transposed += 1
            }
            let shape: [Int] = layout.axes.map { axes in axes.map { tensor.shape[$0] } } ?? tensor.shape
            plan.append((tensor, layout, shape))
        }

        try write(plan: plan, checkpoint: checkpoint, to: destination, progress: progress)

        return Report(
            tensorCount: tensors.count,
            convolutionCount: convolutions,
            transposedConvolutionCount: transposed,
            keptCount: tensors.count - convolutions)
    }

    // MARK: - Layout

    /// The layout of one tensor: only 4-D weights are re-laid out, the rest are kept.
    static func layoutFor(name: String, shape: [Int]) -> Layout {
        guard shape.count == 4, name.hasSuffix(".weight") || name == "weight" else {
            return .keep
        }
        return isResizeTransposed(name) ? .transposedConvolution : .convolution
    }

    /// `resize_layers.0.weight` and `resize_layers.1.weight` are the transposed convolutions of the depth head.
    static func isResizeTransposed(_ name: String) -> Bool {
        for index in ["0", "1"] {
            let pattern: String = "resize_layers.\(index).weight"
            if name == pattern || name.hasSuffix("." + pattern) {
                return true
            }
        }
        return false
    }

    // MARK: - Writing

    private static func write(
        plan: [(tensor: TorchTensorInfo, layout: Layout, shape: [Int])],
        checkpoint: TorchCheckpoint,
        to destination: URL,
        progress: @Sendable (Double) -> Void
    ) throws {
        // Header: tensor name -> dtype, shape and byte range in the data section (float32 = 4 bytes per value).
        var header: [String: Any] = [:]
        var offset: Int = 0
        for item in plan {
            let count: Int = item.shape.reduce(1, *)
            header[item.tensor.name] = [
                "dtype": "F32",
                "shape": item.shape,
                "data_offsets": [offset, offset + count * 4],
            ] as [String: Any]
            offset += count * 4
        }
        header["__metadata__"] = ["format": "mlx", "converted_by": "SparseSplat LingBotCheckpointConverter"]

        var headerData: Data = try JSONSerialization.data(withJSONObject: header, options: [.sortedKeys])
        // Safetensors pads the header with spaces to an 8-byte boundary.
        let padding: Int = (8 - headerData.count % 8) % 8
        headerData.append(Data(repeating: 0x20, count: padding))

        let fileManager: FileManager = FileManager.default
        let temporary: URL = destination.deletingLastPathComponent()
            .appendingPathComponent(".convert-\(UUID().uuidString).tmp")
        guard fileManager.createFile(atPath: temporary.path, contents: nil) else {
            throw ConversionError.writeFailed("the output file could not be created")
        }
        do {
            let handle: FileHandle = try FileHandle(forWritingTo: temporary)
            defer {
                try? handle.close()
            }
            var length: UInt64 = UInt64(headerData.count)
            try handle.write(contentsOf: Data(bytes: &length, count: 8))
            try handle.write(contentsOf: headerData)

            for (index, item) in plan.enumerated() {
                var values: [Float] = try checkpoint.values(of: item.tensor)
                if let axes = item.layout.axes {
                    values = permute(values, shape: item.tensor.shape, axes: axes)
                }
                let bytes: Data = values.withUnsafeBufferPointer { Data(buffer: $0) }
                try handle.write(contentsOf: bytes)
                progress(Double(index + 1) / Double(plan.count))
            }
        } catch {
            try? fileManager.removeItem(at: temporary)
            if let conversion = error as? ConversionError {
                throw conversion
            }
            throw ConversionError.writeFailed(error.localizedDescription)
        }
        do {
            if fileManager.fileExists(atPath: destination.path) {
                _ = try fileManager.replaceItemAt(destination, withItemAt: temporary)
            } else {
                try fileManager.moveItem(at: temporary, to: destination)
            }
        } catch {
            try? fileManager.removeItem(at: temporary)
            throw ConversionError.writeFailed(error.localizedDescription)
        }
    }

    /// Reorders a row-major array: output axis `i` is input axis `axes[i]`.
    static func permute(_ source: [Float], shape: [Int], axes: [Int]) -> [Float] {
        let outputShape: [Int] = axes.map { shape[$0] }
        var sourceStride: [Int] = [Int](repeating: 1, count: shape.count)
        var axis: Int = shape.count - 2
        while axis >= 0 {
            sourceStride[axis] = sourceStride[axis + 1] * shape[axis + 1]
            axis -= 1
        }
        var output: [Float] = [Float](repeating: 0, count: source.count)
        var index: [Int] = [Int](repeating: 0, count: shape.count)
        for linear in 0 ..< output.count {
            var offset: Int = 0
            for dimension in 0 ..< shape.count {
                offset += index[dimension] * sourceStride[axes[dimension]]
            }
            output[linear] = source[offset]
            var dimension: Int = shape.count - 1
            while dimension >= 0 {
                index[dimension] += 1
                if index[dimension] < outputShape[dimension] {
                    break
                }
                index[dimension] = 0
                dimension -= 1
            }
        }
        return output
    }
}
