import Foundation
import MLX
import SplatLingBot
import Testing

@Suite struct TorchCheckpointTests {
    static func makeDirectory() throws -> URL {
        let url: URL = FileManager.default.temporaryDirectory
            .appendingPathComponent("torch-checkpoint-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }

    /// The values a weight should have after the converter: dst[o, h, w, i] = src[o, i, h, w] for OIHW.
    static func convolutionExpected(_ src: [Float], shape: [Int]) -> [Float] {
        // src shape [O, I, H, W]; dst shape [O, H, W, I]
        let (o, i, h, w) = (shape[0], shape[1], shape[2], shape[3])
        var dst: [Float] = [Float](repeating: 0, count: src.count)
        for oo in 0 ..< o {
            for ii in 0 ..< i {
                for hh in 0 ..< h {
                    for ww in 0 ..< w {
                        dst[((oo * h + hh) * w + ww) * i + ii] = src[((oo * i + ii) * h + hh) * w + ww]
                    }
                }
            }
        }
        return dst
    }

    /// The values of a transposed convolution after the converter: dst[o, h, w, i] = src[i, o, h, w] for IOHW.
    static func transposedExpected(_ src: [Float], shape: [Int]) -> [Float] {
        // src shape [I, O, H, W]; dst shape [O, H, W, I]
        let (ci, co, h, w) = (shape[0], shape[1], shape[2], shape[3])
        var dst: [Float] = [Float](repeating: 0, count: src.count)
        for ii in 0 ..< ci {
            for oo in 0 ..< co {
                for hh in 0 ..< h {
                    for ww in 0 ..< w {
                        dst[((oo * h + hh) * w + ww) * ci + ii] = src[((ii * co + oo) * h + hh) * w + ww]
                    }
                }
            }
        }
        return dst
    }

    static func sequence(_ count: Int) -> [Float] {
        (0 ..< count).map { Float($0) * 0.5 - 3 }
    }

    @Test func readsFloatAndHalfTensors() throws {
        let directory: URL = try Self.makeDirectory()
        let url: URL = directory.appendingPathComponent("checkpoint.pt")
        try TorchCheckpointFixtures.write([
            .init(name: "plain.weight", shape: [2, 3], storageType: "FloatStorage", values: Self.sequence(6)),
            .init(name: "half.weight", shape: [2, 2], storageType: "HalfStorage", values: [0.5, 1.5, -2, 3]),
        ], to: url)

        let checkpoint: TorchCheckpoint = try TorchCheckpoint(url: url)
        #expect(checkpoint.tensors.map(\.name) == ["plain.weight", "half.weight"])
        #expect(checkpoint.tensors[0].shape == [2, 3])
        #expect(try checkpoint.values(of: checkpoint.tensors[0]) == Self.sequence(6))
        #expect(try checkpoint.values(of: checkpoint.tensors[1]) == [0.5, 1.5, -2, 3])
    }

    @Test func convertsConvolutionsToMLXLayout() throws {
        let directory: URL = try Self.makeDirectory()
        let source: URL = directory.appendingPathComponent("checkpoint.pt")
        let destination: URL = directory.appendingPathComponent("converted.safetensors")
        let conv: [Float] = Self.sequence(2 * 3 * 2 * 2)
        let resize: [Float] = Self.sequence(2 * 3 * 1 * 1)
        let camera: [Float] = Self.sequence(6)
        try TorchCheckpointFixtures.write([
            .init(name: "camera_head.trunk.weight", shape: [2, 3], storageType: "FloatStorage", values: camera),
            .init(name: "depth_head.conv.weight", shape: [2, 3, 2, 2], storageType: "FloatStorage", values: conv),
            .init(name: "depth_head.resize_layers.0.weight", shape: [2, 3, 1, 1], storageType: "FloatStorage", values: resize),
        ], to: source)

        let report = try LingBotCheckpointConverter.convert(source: source, destination: destination)
        #expect(report.tensorCount == 3)
        #expect(report.convolutionCount == 2)
        #expect(report.transposedConvolutionCount == 1)

        let arrays: [String: MLXArray] = try loadArrays(url: destination)
        #expect(arrays["camera_head.trunk.weight"]!.shape == [2, 3])
        #expect(arrays["depth_head.conv.weight"]!.shape == [2, 2, 2, 3])
        #expect(arrays["depth_head.resize_layers.0.weight"]!.shape == [3, 1, 1, 2])
        #expect(arrays["depth_head.conv.weight"]!.asArray(Float.self) == Self.convolutionExpected(conv, shape: [2, 3, 2, 2]))
        #expect(arrays["depth_head.resize_layers.0.weight"]!.asArray(Float.self)
            == Self.transposedExpected(resize, shape: [2, 3, 1, 1]))
        #expect(arrays["camera_head.trunk.weight"]!.asArray(Float.self) == camera)
    }

    @Test func convertedFileIsAcceptedByTheStore() throws {
        let directory: URL = try Self.makeDirectory()
        let source: URL = directory.appendingPathComponent("checkpoint.pt")
        let converted: URL = directory.appendingPathComponent("converted.safetensors")
        try TorchCheckpointFixtures.write([
            .init(name: "camera_head.trunk.weight", shape: [2, 2], storageType: "FloatStorage", values: Self.sequence(4)),
            .init(name: "depth_head.scratch.weight", shape: [1, 1, 1, 1], storageType: "FloatStorage", values: [1]),
        ], to: source)
        try LingBotCheckpointConverter.convert(source: source, destination: converted)

        let store = LingBotModelStore(rootDirectory: directory.appendingPathComponent("store", isDirectory: true))
        try store.importWeights(from: converted)
        #expect(store.installedWeightsURL() == store.weightsURL)
    }

    @Test func rejectsAZipWithoutAPickle() throws {
        let directory: URL = try Self.makeDirectory()
        let url: URL = directory.appendingPathComponent("not-torch.pt")
        try TorchCheckpointFixtures.zip([("readme.txt", Array("hello".utf8))], to: url)
        #expect(throws: ZipArchiveError.missingEntry("data.pkl")) {
            try TorchCheckpoint(url: url)
        }
    }
}
