import Foundation

// Reader for the pickle subset that `torch.save` writes (protocol 2). It rebuilds the state dict as values; tensors
// become descriptors that point at storages in the ZIP archive. Opcodes outside this subset are rejected.

/// A value rebuilt from the pickle stream.
indirect enum PickleValue: Sendable {
    case none
    case bool(Bool)
    case int(Int)
    case float(Double)
    case string(String)
    case bytes([UInt8])
    case tuple([PickleValue])
    case list([PickleValue])
    case dict([PickleDictEntry])
    case global(module: String, name: String)
    /// A persistent id from `BINPERSID`: a storage in `data/<key>`.
    case storage(key: String, type: String, count: Int)
    /// A tensor rebuilt by `torch._utils._rebuild_tensor_v2`.
    case tensor(TensorDescriptor)
    /// Any other callable or object: kept so the stream still parses, not used.
    case opaque(String)
    /// Stack marker for `MARK`.
    case mark
}

struct PickleDictEntry: Sendable {
    let key: PickleValue
    let value: PickleValue
}

/// Where a tensor's values live. `offset` and `stride` are in elements of the storage.
struct TensorDescriptor: Sendable {
    let storageKey: String
    let storageType: String
    let offset: Int
    let shape: [Int]
    let stride: [Int]
}

enum PickleError: Error, Equatable, LocalizedError {
    case unsupportedOpcode(UInt8, Int)
    case stackUnderflow(Int)
    case malformed(String)

    var errorDescription: String? {
        switch self {
        case let .unsupportedOpcode(code, position):
            return "The checkpoint uses a pickle opcode this reader does not support (0x\(String(code, radix: 16)) at byte \(position))."
        case let .stackUnderflow(position):
            return "The checkpoint pickle is malformed (stack underflow at byte \(position))."
        case let .malformed(reason):
            return "The checkpoint pickle is malformed: \(reason)."
        }
    }
}

struct PickleReader {
    private let bytes: [UInt8]
    private var position: Int = 0
    private var stack: [PickleValue] = []
    private var memo: [Int: PickleValue] = [:]

    init(bytes: [UInt8]) {
        self.bytes = bytes
    }

    /// Runs the stream and returns the value it pushes at STOP.
    mutating func read() throws -> PickleValue {
        while position < bytes.count {
            let opcode: UInt8 = bytes[position]
            position += 1
            switch opcode {
            case 0x80: // PROTO
                position += 1
            case 0x95: // FRAME
                position += 8
            case 0x2E: // STOP
                guard let top = stack.last else {
                    throw PickleError.stackUnderflow(position)
                }
                return top
            case 0x28: // MARK
                stack.append(.mark)
            case 0x4E: // NONE
                stack.append(.none)
            case 0x88: // NEWTRUE
                stack.append(.bool(true))
            case 0x89: // NEWFALSE
                stack.append(.bool(false))
            case 0x4B: // BININT1
                stack.append(.int(Int(try takeByte())))
            case 0x4D: // BININT2
                stack.append(.int(Int(try takeUInt(2))))
            case 0x4A: // BININT (signed 32-bit)
                stack.append(.int(Int(Int32(bitPattern: UInt32(try takeUInt(4))))))
            case 0x8A: // LONG1
                let count: Int = Int(try takeByte())
                stack.append(.int(try takeSignedLittleEndian(count)))
            case 0x47: // BINFLOAT (big-endian double)
                let raw: UInt64 = try takeUInt(8)
                stack.append(.float(Double(bitPattern: raw.byteSwapped)))
            case 0x8C: // SHORT_BINUNICODE
                let count: Int = Int(try takeByte())
                stack.append(.string(try takeString(count)))
            case 0x58: // BINUNICODE
                let count: Int = Int(try takeUInt(4))
                stack.append(.string(try takeString(count)))
            case 0x43: // SHORT_BINBYTES
                let count: Int = Int(try takeByte())
                stack.append(.bytes(try takeBytes(count)))
            case 0x42: // BINBYTES
                let count: Int = Int(try takeUInt(4))
                stack.append(.bytes(try takeBytes(count)))
            case 0x63: // GLOBAL: two newline-terminated names
                let module: String = try takeLine()
                let name: String = try takeLine()
                stack.append(.global(module: module, name: name))
            case 0x93: // STACK_GLOBAL
                let name: String = try popString()
                let module: String = try popString()
                stack.append(.global(module: module, name: name))
            case 0x29: // EMPTY_TUPLE
                stack.append(.tuple([]))
            case 0x85: // TUPLE1
                stack.append(.tuple([try pop()]))
            case 0x86: // TUPLE2
                let second: PickleValue = try pop()
                let first: PickleValue = try pop()
                stack.append(.tuple([first, second]))
            case 0x87: // TUPLE3
                let third: PickleValue = try pop()
                let second: PickleValue = try pop()
                let first: PickleValue = try pop()
                stack.append(.tuple([first, second, third]))
            case 0x74: // TUPLE (after MARK)
                stack.append(.tuple(try popMarkItems()))
            case 0x7D: // EMPTY_DICT
                stack.append(.dict([]))
            case 0x5D: // EMPTY_LIST
                stack.append(.list([]))
            case 0x73: // SETITEM
                let value: PickleValue = try pop()
                let key: PickleValue = try pop()
                try appendToDict(PickleDictEntry(key: key, value: value))
            case 0x75: // SETITEMS
                let items: [PickleValue] = try popMarkItems()
                try appendPairs(items)
            case 0x61: // APPEND
                let value: PickleValue = try pop()
                try appendToList(value)
            case 0x65: // APPENDS
                let items: [PickleValue] = try popMarkItems()
                try appendAllToList(items)
            case 0x51: // BINPERSID
                let persistent: PickleValue = try pop()
                stack.append(try storage(from: persistent))
            case 0x52: // REDUCE
                let arguments: PickleValue = try pop()
                let callable: PickleValue = try pop()
                stack.append(try reduce(callable: callable, arguments: arguments))
            case 0x81: // NEWOBJ
                _ = try pop()
                _ = try pop()
                stack.append(.opaque("NEWOBJ"))
            case 0x62: // BUILD: sets state on an object. The tensors need none; the state is dropped.
                _ = try pop()
            case 0x94: // MEMOIZE
                guard let top = stack.last else {
                    throw PickleError.stackUnderflow(position)
                }
                memo[memo.count] = top
            case 0x71: // BINPUT
                try memoPut(Int(try takeByte()))
            case 0x72: // LONG_BINPUT
                try memoPut(Int(try takeUInt(4)))
            case 0x68: // BINGET
                stack.append(try memoGet(Int(try takeByte())))
            case 0x6A: // LONG_BINGET
                stack.append(try memoGet(Int(try takeUInt(4))))
            case 0x30: // POP
                _ = try pop()
            case 0x32: // DUP
                guard let top = stack.last else {
                    throw PickleError.stackUnderflow(position)
                }
                stack.append(top)
            default:
                throw PickleError.unsupportedOpcode(opcode, position - 1)
            }
        }
        throw PickleError.malformed("the stream ends without STOP")
    }

    // MARK: - Byte access

    private mutating func takeByte() throws -> UInt8 {
        guard position < bytes.count else {
            throw PickleError.malformed("unexpected end of stream")
        }
        let value: UInt8 = bytes[position]
        position += 1
        return value
    }

    private mutating func takeUInt(_ count: Int) throws -> UInt64 {
        guard position + count <= bytes.count else {
            throw PickleError.malformed("unexpected end of stream")
        }
        var value: UInt64 = 0
        for index in 0 ..< count {
            value |= UInt64(bytes[position + index]) << (8 * UInt64(index))
        }
        position += count
        return value
    }

    private mutating func takeSignedLittleEndian(_ count: Int) throws -> Int {
        guard count <= 8, position + count <= bytes.count else {
            throw PickleError.malformed("integer too large")
        }
        var value: UInt64 = 0
        for index in 0 ..< count {
            value |= UInt64(bytes[position + index]) << (8 * UInt64(index))
        }
        position += count
        if count > 0, count < 8, (bytes[position - 1] & 0x80) != 0 {
            value |= ~UInt64(0) << (8 * UInt64(count))
        }
        return Int(Int64(bitPattern: value))
    }

    private mutating func takeBytes(_ count: Int) throws -> [UInt8] {
        guard position + count <= bytes.count else {
            throw PickleError.malformed("unexpected end of stream")
        }
        let slice: [UInt8] = Array(bytes[position ..< position + count])
        position += count
        return slice
    }

    private mutating func takeString(_ count: Int) throws -> String {
        let slice: [UInt8] = try takeBytes(count)
        return String(decoding: slice, as: UTF8.self)
    }

    private mutating func takeLine() throws -> String {
        var end: Int = position
        while end < bytes.count, bytes[end] != 0x0A {
            end += 1
        }
        guard end < bytes.count else {
            throw PickleError.malformed("unterminated GLOBAL name")
        }
        let line: String = String(decoding: bytes[position ..< end], as: UTF8.self)
        position = end + 1
        return line
    }

    // MARK: - Stack

    private mutating func pop() throws -> PickleValue {
        guard let value = stack.popLast() else {
            throw PickleError.stackUnderflow(position)
        }
        return value
    }

    private mutating func popString() throws -> String {
        guard case let .string(value) = try pop() else {
            throw PickleError.malformed("expected a string")
        }
        return value
    }

    /// Pops everything above the most recent MARK, in push order, and removes the MARK.
    private mutating func popMarkItems() throws -> [PickleValue] {
        guard let markIndex = stack.lastIndex(where: { value in
            if case .mark = value { return true }
            return false
        }) else {
            throw PickleError.malformed("no MARK before a collection")
        }
        let items: [PickleValue] = Array(stack[(markIndex + 1)...])
        stack.removeSubrange(markIndex...)
        return items
    }

    private mutating func appendToDict(_ entry: PickleDictEntry) throws {
        guard case var .dict(entries) = try pop() else {
            throw PickleError.malformed("SETITEM on a value that is not a dict")
        }
        entries.append(entry)
        stack.append(.dict(entries))
    }

    private mutating func appendPairs(_ items: [PickleValue]) throws {
        guard items.count % 2 == 0 else {
            throw PickleError.malformed("SETITEMS with an odd number of items")
        }
        guard case var .dict(entries) = try pop() else {
            throw PickleError.malformed("SETITEMS on a value that is not a dict")
        }
        var index: Int = 0
        while index < items.count {
            entries.append(PickleDictEntry(key: items[index], value: items[index + 1]))
            index += 2
        }
        stack.append(.dict(entries))
    }

    private mutating func appendToList(_ value: PickleValue) throws {
        guard case var .list(items) = try pop() else {
            throw PickleError.malformed("APPEND on a value that is not a list")
        }
        items.append(value)
        stack.append(.list(items))
    }

    private mutating func appendAllToList(_ values: [PickleValue]) throws {
        guard case var .list(items) = try pop() else {
            throw PickleError.malformed("APPENDS on a value that is not a list")
        }
        items.append(contentsOf: values)
        stack.append(.list(items))
    }

    private mutating func memoPut(_ index: Int) throws {
        guard let top = stack.last else {
            throw PickleError.stackUnderflow(position)
        }
        memo[index] = top
    }

    private mutating func memoGet(_ index: Int) throws -> PickleValue {
        guard let value = memo[index] else {
            throw PickleError.malformed("GET of unknown memo entry \(index)")
        }
        return value
    }

    // MARK: - Callables

    private func storage(from persistent: PickleValue) throws -> PickleValue {
        // torch.save persistent id: ('storage', <type global>, key, location, element count)
        guard case let .tuple(parts) = persistent, parts.count >= 5,
              case let .string(tag) = parts[0], tag == "storage",
              case let .global(_, type) = parts[1],
              case let .string(key) = parts[2],
              case let .int(count) = parts[4] else {
            throw PickleError.malformed("unexpected persistent id")
        }
        return .storage(key: key, type: type, count: count)
    }

    private func reduce(callable: PickleValue, arguments: PickleValue) throws -> PickleValue {
        guard case let .global(module, name) = callable else {
            return .opaque("REDUCE")
        }
        switch (module, name) {
        case ("collections", "OrderedDict"):
            return .dict([])
        case ("torch._utils", "_rebuild_tensor_v2"):
            return try tensor(from: arguments)
        case ("torch._utils", "_rebuild_parameter"):
            guard case let .tuple(parts) = arguments, let first = parts.first else {
                throw PickleError.malformed("_rebuild_parameter without data")
            }
            return first
        default:
            return .opaque("\(module).\(name)")
        }
    }

    private func tensor(from arguments: PickleValue) throws -> PickleValue {
        // (storage, storage_offset, size, stride, requires_grad, backward_hooks)
        guard case let .tuple(parts) = arguments, parts.count >= 4,
              case let .storage(key, type, _) = parts[0],
              case let .int(offset) = parts[1],
              let shape = ints(parts[2]),
              let stride = ints(parts[3]) else {
            throw PickleError.malformed("unexpected tensor arguments")
        }
        return .tensor(TensorDescriptor(storageKey: key, storageType: type, offset: offset, shape: shape, stride: stride))
    }

    private func ints(_ value: PickleValue) -> [Int]? {
        guard case let .tuple(items) = value else {
            return nil
        }
        var result: [Int] = []
        for item in items {
            guard case let .int(number) = item else {
                return nil
            }
            result.append(number)
        }
        return result
    }
}
