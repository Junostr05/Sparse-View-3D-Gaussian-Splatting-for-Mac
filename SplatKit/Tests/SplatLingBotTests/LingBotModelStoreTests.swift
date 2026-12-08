import Foundation
import MLX
import SplatLingBot
import Testing

@Suite struct LingBotModelStoreTests {
    /// A fresh temporary directory for one test.
    static func makeDirectory() throws -> URL {
        let url: URL = FileManager.default.temporaryDirectory
            .appendingPathComponent("lingbot-store-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }

    /// Writes a small safetensors file with the given tensor names.
    static func writeSafetensors(names: [String], to url: URL) throws {
        var arrays: [String: MLXArray] = [:]
        for name in names {
            arrays[name] = MLXArray([Float(1), 2, 3])
        }
        try save(arrays: arrays, url: url)
    }

    @Test func importsAConvertedCheckpoint() throws {
        let directory: URL = try Self.makeDirectory()
        let source: URL = directory.appendingPathComponent("converted.safetensors")
        try Self.writeSafetensors(names: ["camera_head.trunk.0.weight", "depth_head.scratch.layer1_rn.weight"], to: source)

        let storeRoot: URL = directory.appendingPathComponent("store", isDirectory: true)
        let store = LingBotModelStore(rootDirectory: storeRoot)
        #expect(store.installedWeightsURL() == nil)

        try store.importWeights(from: source)
        #expect(store.installedWeightsURL() == store.weightsURL)

        try store.removeWeights()
        #expect(store.installedWeightsURL() == nil)
    }

    @Test func rejectsAFileWithoutTheHeadTensors() throws {
        let directory: URL = try Self.makeDirectory()
        let source: URL = directory.appendingPathComponent("other.safetensors")
        try Self.writeSafetensors(names: ["encoder.layer.weight"], to: source)

        let store = LingBotModelStore(rootDirectory: directory.appendingPathComponent("store", isDirectory: true))
        #expect(throws: LingBotModelStore.ImportError.notLingBotWeights) {
            try store.importWeights(from: source)
        }
        #expect(store.installedWeightsURL() == nil)
    }

    @Test func rejectsANonSafetensorsFile() throws {
        let directory: URL = try Self.makeDirectory()
        let source: URL = directory.appendingPathComponent("weights.pt")
        try Data("not a checkpoint".utf8).write(to: source)

        let store = LingBotModelStore(rootDirectory: directory.appendingPathComponent("store", isDirectory: true))
        #expect(throws: LingBotModelStore.ImportError.notSafetensors) {
            try store.importWeights(from: source)
        }
    }

    @Test func rejectsAFileWithATruncatedHeader() throws {
        let directory: URL = try Self.makeDirectory()
        let source: URL = directory.appendingPathComponent("broken.safetensors")
        try Data([0x10, 0, 0, 0, 0, 0, 0, 0, 0x7B]).write(to: source)

        let store = LingBotModelStore(rootDirectory: directory.appendingPathComponent("store", isDirectory: true))
        var failed = false
        do {
            try store.importWeights(from: source)
        } catch {
            if case .unreadableHeader = error {
                failed = true
            }
        }
        #expect(failed)
    }
}
