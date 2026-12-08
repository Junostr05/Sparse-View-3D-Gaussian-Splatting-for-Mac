import Foundation

// Minimal ZIP reader for PyTorch checkpoints. `torch.save` writes uncompressed (stored) entries, so only method 0 is
// read. Entries are read one at a time from the file, so a 4.6 GB checkpoint is never held in memory. ZIP64 is
// supported because the checkpoint is larger than 4 GB.

public enum ZipArchiveError: Error, Equatable, LocalizedError {
    case notAZipFile
    case truncated
    case unsupportedMethod(UInt16, String)
    case missingEntry(String)

    public var errorDescription: String? {
        switch self {
        case .notAZipFile:
            return "The file is not a ZIP archive, so it is not a PyTorch checkpoint."
        case .truncated:
            return "The checkpoint file is truncated."
        case let .unsupportedMethod(method, name):
            return "The entry \(name) is compressed (method \(method)). Only stored PyTorch checkpoints are supported."
        case let .missingEntry(name):
            return "The checkpoint has no entry \(name)."
        }
    }
}

struct ZipEntry: Sendable {
    let name: String
    let method: UInt16
    let compressedSize: UInt64
    let localHeaderOffset: UInt64
}

final class ZipArchive {
    let url: URL
    private let handle: FileHandle
    private(set) var entries: [String: ZipEntry] = [:]
    private(set) var order: [String] = []

    init(url: URL) throws {
        self.url = url
        self.handle = try FileHandle(forReadingFrom: url)
        try readDirectory()
    }

    deinit {
        try? handle.close()
    }

    /// The full contents of one entry. Stored entries only.
    func data(of name: String) throws -> Data {
        guard let entry = entries[name] else {
            throw ZipArchiveError.missingEntry(name)
        }
        guard entry.method == 0 else {
            throw ZipArchiveError.unsupportedMethod(entry.method, name)
        }
        try handle.seek(toOffset: entry.localHeaderOffset)
        guard let header = try handle.read(upToCount: 30), header.count == 30 else {
            throw ZipArchiveError.truncated
        }
        guard le32(header, 0) == 0x0403_4b50 else {
            throw ZipArchiveError.notAZipFile
        }
        let nameLength: UInt64 = UInt64(le16(header, 26))
        let extraLength: UInt64 = UInt64(le16(header, 28))
        try handle.seek(toOffset: entry.localHeaderOffset + 30 + nameLength + extraLength)
        guard let content = try handle.read(upToCount: Int(entry.compressedSize)),
              UInt64(content.count) == entry.compressedSize else {
            throw ZipArchiveError.truncated
        }
        return content
    }

    /// Byte offset and length of a stored entry's data in the file, for streaming reads.
    func dataRange(of name: String) throws -> (offset: UInt64, length: UInt64) {
        guard let entry = entries[name] else {
            throw ZipArchiveError.missingEntry(name)
        }
        guard entry.method == 0 else {
            throw ZipArchiveError.unsupportedMethod(entry.method, name)
        }
        try handle.seek(toOffset: entry.localHeaderOffset)
        guard let header = try handle.read(upToCount: 30), header.count == 30 else {
            throw ZipArchiveError.truncated
        }
        let nameLength: UInt64 = UInt64(le16(header, 26))
        let extraLength: UInt64 = UInt64(le16(header, 28))
        return (entry.localHeaderOffset + 30 + nameLength + extraLength, entry.compressedSize)
    }

    /// Reads `count` bytes of entry `name` starting at `start` (relative to the entry's data).
    func read(_ name: String, start: UInt64, count: Int) throws -> Data {
        let range = try dataRange(of: name)
        try handle.seek(toOffset: range.offset + start)
        guard let data = try handle.read(upToCount: count), data.count == count else {
            throw ZipArchiveError.truncated
        }
        return data
    }

    // MARK: - Directory

    private func readDirectory() throws {
        let size: UInt64 = try fileSize()
        guard size >= 22 else {
            throw ZipArchiveError.notAZipFile
        }
        // The end-of-central-directory record is within the last 22 + 65535 bytes (the comment can be that long).
        let searchStart: UInt64 = size > 65_557 ? size - 65_557 : 0
        try handle.seek(toOffset: searchStart)
        let tail: Data = try handle.readToEnd() ?? Data()
        var eocd: Int? = nil
        var index: Int = tail.count - 22
        while index >= 0 {
            if le32(tail, index) == 0x0605_4b50 {
                eocd = index
                break
            }
            index -= 1
        }
        guard let record = eocd else {
            throw ZipArchiveError.notAZipFile
        }
        var entryCount: UInt64 = UInt64(le16(tail, record + 10))
        var directorySize: UInt64 = UInt64(le32(tail, record + 12))
        var directoryOffset: UInt64 = UInt64(le32(tail, record + 16))

        let needsZip64: Bool = entryCount == 0xFFFF || directorySize == 0xFFFF_FFFF || directoryOffset == 0xFFFF_FFFF
        if needsZip64 {
            // The ZIP64 locator sits right before the end record and points at the ZIP64 end record.
            let locatorOffset: UInt64 = searchStart + UInt64(record) - 20
            try handle.seek(toOffset: locatorOffset)
            guard let locator = try handle.read(upToCount: 20), locator.count == 20,
                  le32(locator, 0) == 0x0706_4b50 else {
                throw ZipArchiveError.notAZipFile
            }
            let zip64Offset: UInt64 = le64(locator, 8)
            try handle.seek(toOffset: zip64Offset)
            guard let zip64 = try handle.read(upToCount: 56), zip64.count == 56,
                  le32(zip64, 0) == 0x0606_4b50 else {
                throw ZipArchiveError.notAZipFile
            }
            entryCount = le64(zip64, 32)
            directorySize = le64(zip64, 40)
            directoryOffset = le64(zip64, 48)
        }

        try handle.seek(toOffset: directoryOffset)
        guard let directory = try handle.read(upToCount: Int(directorySize)),
              UInt64(directory.count) == directorySize else {
            throw ZipArchiveError.truncated
        }
        var position: Int = 0
        for _ in 0 ..< entryCount {
            guard position + 46 <= directory.count, le32(directory, position) == 0x0201_4b50 else {
                throw ZipArchiveError.notAZipFile
            }
            let method: UInt16 = le16(directory, position + 10)
            var compressedSize: UInt64 = UInt64(le32(directory, position + 20))
            var uncompressedSize: UInt64 = UInt64(le32(directory, position + 24))
            let nameLength: Int = Int(le16(directory, position + 28))
            let extraLength: Int = Int(le16(directory, position + 30))
            let commentLength: Int = Int(le16(directory, position + 32))
            var localOffset: UInt64 = UInt64(le32(directory, position + 42))
            let nameStart: Int = position + 46
            guard nameStart + nameLength + extraLength + commentLength <= directory.count else {
                throw ZipArchiveError.truncated
            }
            let name: String = String(decoding: directory[nameStart ..< nameStart + nameLength], as: UTF8.self)

            // ZIP64 extra field (id 1): the 64-bit values follow in the order sizes, offset, for fields that are 0xFFFFFFFF.
            let extraStart: Int = nameStart + nameLength
            var extraPosition: Int = extraStart
            while extraPosition + 4 <= extraStart + extraLength {
                let headerID: UInt16 = le16(directory, extraPosition)
                let fieldSize: Int = Int(le16(directory, extraPosition + 2))
                if headerID == 0x0001 {
                    var fieldPosition: Int = extraPosition + 4
                    if uncompressedSize == 0xFFFF_FFFF {
                        uncompressedSize = le64(directory, fieldPosition)
                        fieldPosition += 8
                    }
                    if compressedSize == 0xFFFF_FFFF {
                        compressedSize = le64(directory, fieldPosition)
                        fieldPosition += 8
                    }
                    if localOffset == 0xFFFF_FFFF {
                        localOffset = le64(directory, fieldPosition)
                    }
                }
                extraPosition += 4 + fieldSize
            }
            _ = uncompressedSize

            entries[name] = ZipEntry(name: name, method: method, compressedSize: compressedSize,
                                     localHeaderOffset: localOffset)
            order.append(name)
            position = nameStart + nameLength + extraLength + commentLength
        }
    }

    private func fileSize() throws -> UInt64 {
        try handle.seekToEnd()
    }
}

// MARK: - Little-endian readers

@inline(__always)
func le16(_ data: Data, _ offset: Int) -> UInt16 {
    let base: Data.Index = data.startIndex + offset
    return UInt16(data[base]) | UInt16(data[base + 1]) << 8
}

@inline(__always)
func le32(_ data: Data, _ offset: Int) -> UInt32 {
    let base: Data.Index = data.startIndex + offset
    return UInt32(data[base]) | UInt32(data[base + 1]) << 8 | UInt32(data[base + 2]) << 16 | UInt32(data[base + 3]) << 24
}

@inline(__always)
func le64(_ data: Data, _ offset: Int) -> UInt64 {
    UInt64(le32(data, offset)) | UInt64(le32(data, offset + 4)) << 32
}
