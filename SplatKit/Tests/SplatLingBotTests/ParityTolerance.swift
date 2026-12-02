import MLX
import Testing

/// Stream and tolerance for the attention, block, DINO ViT and head-activation parity tests.
///
/// The fixtures are Python's CPU-stream outputs (mlx 0.32.5). Correctness is verified on the CPU stream at
/// `lingBotCPUTolerance` (measured worst 1.7e-6), which is the strict check. The GPU stream is the production path and is
/// checked at `lingBotGPUTolerance`. That bound covers cross-build GPU noise: the tests run mlx-swift 0.33.0, whose GPU
/// kernels differ from the mlx 0.32.5 reference, and the error accumulates over the deep DINO stack.
/// Measured GPU maxima per module: DINO 6.0e-3, camera cache 2.3e-3, attention 2.0e-3, block 1.7e-3,
/// SDPA stream 1.7e-3, head activations 1.5e-4.
let lingBotCPUTolerance: Float = 1e-4
let lingBotGPUTolerance: Float = 1e-2

/// The two streams every parity test runs on. The test name shows the stream.
enum ParityStream: String, CaseIterable, Sendable, CustomTestStringConvertible {
    case cpu
    case gpu

    var device: Device {
        switch self {
        case .cpu: return Device.cpu
        case .gpu: return Device.gpu
        }
    }

    var tolerance: Float {
        switch self {
        case .cpu: return lingBotCPUTolerance
        case .gpu: return lingBotGPUTolerance
        }
    }

    var testDescription: String { rawValue }
}
