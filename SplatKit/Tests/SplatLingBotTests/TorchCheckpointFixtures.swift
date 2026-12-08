import Foundation

/// Writes a small PyTorch-format checkpoint (zip with stored entries and a protocol-2 pickle), without torch.
/// Mirrors what `torch.save` writes for a state dict of tensors. Tests use it to check the reader and the converter.
enum TorchCheckpointFixtures {
    struct Tensor {
        let name: String
        let shape: [Int]
        let storageType: String   // "FloatStorage" or "HalfStorage"
        let values: [Float]       // row-major, stored as float32 or float16 by storageType
    }

    static func write(_ tensors: [Tensor], to url: URL) throws {
        var files: [(name: String, data: [UInt8])] = []
        var pickle: [UInt8] = [0x80, 0x02]
        // OrderedDict()
        pickle += global("collections", "OrderedDict")
        pickle += [0x29, 0x52]          // EMPTY_TUPLE, REDUCE
        pickle += [0x28]                // MARK for SETITEMS
        for (index, tensor) in tensors.enumerated() {
            let key: String = String(index)
            pickle += shortString(tensor.name)
            pickle += rebuildTensor(tensor, key: key)
            files.append(("archive/data/\(key)", bytes(for: tensor)))
        }
        pickle += [0x75, 0x2E]          // SETITEMS, STOP
        files.insert(("archive/data.pkl", pickle), at: 0)
        files.insert(("archive/version", Array("3\n".utf8)), at: 1)
        try zip(files, to: url)
    }

    // MARK: - Pickle

    static func shortString(_ text: String) -> [UInt8] {
        let utf8: [UInt8] = Array(text.utf8)
        return [0x8C, UInt8(utf8.count)] + utf8
    }

    static func global(_ module: String, _ name: String) -> [UInt8] {
        [0x63] + Array((module + "\n" + name + "\n").utf8)
    }

    static func smallInt(_ value: Int) -> [UInt8] {
        [0x4B, UInt8(value)]
    }

    static func intTuple(_ values: [Int]) -> [UInt8] {
        var out: [UInt8] = [0x28]
        for value in values {
            out += smallInt(value)
        }
        return out + [0x74]
    }

    /// torch._utils._rebuild_tensor_v2(storage, offset, size, stride, False, OrderedDict())
    static func rebuildTensor(_ tensor: Tensor, key: String) -> [UInt8] {
        let storageTypeName: String = tensor.storageType
        var out: [UInt8] = global("torch._utils", "_rebuild_tensor_v2")
        out += [0x28]                                    // MARK for the argument tuple
        // persistent id ('storage', torch.FloatStorage, key, 'cpu', numel) -> BINPERSID
        out += [0x28]
        out += shortString("storage")
        out += global("torch", storageTypeName)
        out += shortString(key)
        out += shortString("cpu")
        out += smallInt(tensor.values.count)
        out += [0x74, 0x51]
        out += smallInt(0)                               // storage offset
        out += intTuple(tensor.shape)
        out += intTuple(rowMajorStride(tensor.shape))
        out += [0x89]                                    // requires_grad = False
        out += [0x7D]                                    // backward_hooks = {}
        out += [0x74]                                    // TUPLE of the arguments
        out += [0x52]                                    // REDUCE
        return out
    }

    static func rowMajorStride(_ shape: [Int]) -> [Int] {
        var stride: [Int] = [Int](repeating: 1, count: shape.count)
        var index: Int = shape.count - 2
        while index >= 0 {
            stride[index] = stride[index + 1] * shape[index + 1]
            index -= 1
        }
        return stride
    }

    static func bytes(for tensor: Tensor) -> [UInt8] {
        if tensor.storageType == "HalfStorage" {
            var out: [UInt8] = []
            for value in tensor.values {
                let half: UInt16 = Float16(value).bitPattern
                out.append(UInt8(half & 0xFF))
                out.append(UInt8(half >> 8))
            }
            return out
        }
        var out: [UInt8] = []
        for value in tensor.values {
            let bits: UInt32 = value.bitPattern
            out.append(UInt8(bits & 0xFF))
            out.append(UInt8((bits >> 8) & 0xFF))
            out.append(UInt8((bits >> 16) & 0xFF))
            out.append(UInt8(bits >> 24))
        }
        return out
    }

    // MARK: - Zip (stored entries)

    static func zip(_ files: [(name: String, data: [UInt8])], to url: URL) throws {
        var archive: [UInt8] = []
        var central: [UInt8] = []
        var offsets: [UInt32] = []
        for file in files {
            offsets.append(UInt32(archive.count))
            let name: [UInt8] = Array(file.name.utf8)
            archive += le32(0x0403_4b50) + le16(20) + le16(0) + le16(0) + le16(0) + le16(0)
            archive += le32(0) + le32(UInt32(file.data.count)) + le32(UInt32(file.data.count))
            archive += le16(UInt16(name.count)) + le16(0) + name + file.data
        }
        for (index, file) in files.enumerated() {
            let name: [UInt8] = Array(file.name.utf8)
            central += le32(0x0201_4b50) + le16(20) + le16(20) + le16(0) + le16(0) + le16(0) + le16(0)
            central += le32(0) + le32(UInt32(file.data.count)) + le32(UInt32(file.data.count))
            central += le16(UInt16(name.count)) + le16(0) + le16(0) + le16(0) + le16(0) + le32(0)
            central += le32(offsets[index]) + name
        }
        let centralOffset: UInt32 = UInt32(archive.count)
        archive += central
        archive += le32(0x0605_4b50) + le16(0) + le16(0) + le16(UInt16(files.count)) + le16(UInt16(files.count))
        archive += le32(UInt32(central.count)) + le32(centralOffset) + le16(0)
        try Data(archive).write(to: url)
    }

    static func le16(_ value: UInt16) -> [UInt8] {
        [UInt8(value & 0xFF), UInt8(value >> 8)]
    }

    static func le32(_ value: UInt32) -> [UInt8] {
        [UInt8(value & 0xFF), UInt8((value >> 8) & 0xFF), UInt8((value >> 16) & 0xFF), UInt8(value >> 24)]
    }
}
