import CryptoKit
import Foundation

// Downloads the original LingBot-Map checkpoint from Hugging Face, checks its size and SHA-256, converts it into the
// store, and removes the downloaded original. Runs only when the user presses the app's button.

public enum LingBotInstaller {
    /// The long checkpoint of robbyant/lingbot-map (Apache-2.0 per the repository).
    public static let checkpointURL: URL = URL(string: "https://huggingface.co/robbyant/lingbot-map/resolve/main/lingbot-map-long.pt")!
    public static let expectedBytes: Int64 = 4_632_303_465
    public static let expectedSHA256: String = "832bc82cbae0bc9bbe946ef5ee1f7226abd8c0e183ccf8beddbb3d133576f409"

    public enum Phase: Equatable, Sendable {
        case downloading(Double)
        case verifying
        case converting(Double)
    }

    public enum InstallError: Error, Equatable, LocalizedError {
        case http(Int)
        case sizeMismatch(Int64)
        case checksumMismatch(String)
        case io(String)
        case conversion(String)

        public var errorDescription: String? {
            switch self {
            case let .http(status):
                return "The download failed with HTTP status \(status)."
            case let .sizeMismatch(bytes):
                return "The downloaded file has \(bytes) bytes, expected \(LingBotInstaller.expectedBytes). It was removed."
            case let .checksumMismatch(actual):
                return "The downloaded file does not match its checksum (got \(actual)). It was removed."
            case let .io(message):
                return "The checkpoint could not be stored: \(message)"
            case let .conversion(message):
                return "The checkpoint could not be converted: \(message)"
            }
        }
    }

    /// Downloads, verifies and converts the checkpoint into `store`. The original is deleted after a successful
    /// conversion. On failure the partial download is removed and any converted file already in the store is kept.
    public static func install(into store: LingBotModelStore,
                               progress: @escaping @Sendable (Phase) -> Void) async throws {
        let workDirectory: URL = store.rootDirectory.appendingPathComponent(".download", isDirectory: true)
        let original: URL = workDirectory.appendingPathComponent("lingbot-map-long.pt")
        let fileManager: FileManager = FileManager.default
        try? fileManager.removeItem(at: workDirectory)
        try fileManager.createDirectory(at: workDirectory, withIntermediateDirectories: true)
        defer {
            try? fileManager.removeItem(at: workDirectory)
        }

        do {
            try await download(to: original) { fraction in
                progress(.downloading(fraction))
            }
            progress(.verifying)
            try verify(original)
        } catch {
            try? fileManager.removeItem(at: original)
            throw error
        }

        do {
            try LingBotCheckpointConverter.convert(source: original, destination: store.weightsURL) { fraction in
                progress(.converting(fraction))
            }
        } catch {
            throw InstallError.conversion(error.localizedDescription)
        }
    }

    // MARK: - Download

    /// Holds the task and its progress observation for cancellation and progress reporting.
    private final class TransferState: @unchecked Sendable {
        var task: URLSessionDownloadTask?
        var observation: NSKeyValueObservation?
    }

    static func download(to destination: URL, progress: @escaping @Sendable (Double) -> Void) async throws {
        let state: TransferState = TransferState()
        let session: URLSession = URLSession(configuration: .ephemeral)
        defer {
            session.finishTasksAndInvalidate()
        }
        try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, Error>) in
                let task: URLSessionDownloadTask = session.downloadTask(with: checkpointURL) { temporaryURL, response, error in
                    if let error {
                        continuation.resume(throwing: InstallError.io(error.localizedDescription))
                        return
                    }
                    let status: Int = (response as? HTTPURLResponse)?.statusCode ?? 0
                    guard (200 ..< 300).contains(status), let temporaryURL else {
                        continuation.resume(throwing: InstallError.http(status))
                        return
                    }
                    do {
                        // The system deletes `temporaryURL` after this closure returns, so it is moved here.
                        try? FileManager.default.removeItem(at: destination)
                        try FileManager.default.moveItem(at: temporaryURL, to: destination)
                        continuation.resume()
                    } catch {
                        continuation.resume(throwing: InstallError.io(error.localizedDescription))
                    }
                }
                state.task = task
                state.observation = task.progress.observe(\.fractionCompleted) { reporter, _ in
                    progress(reporter.fractionCompleted)
                }
                task.resume()
            }
        } onCancel: {
            state.task?.cancel()
        }
    }

    // MARK: - Verification

    /// Size and SHA-256 must match the values published with the checkpoint. The file is removed on mismatch.
    static func verify(_ file: URL) throws {
        let size: Int64 = (try? FileManager.default.attributesOfItem(atPath: file.path)[.size] as? Int64) ?? -1
        guard size == expectedBytes else {
            try? FileManager.default.removeItem(at: file)
            throw InstallError.sizeMismatch(size)
        }
        let digest: String = try sha256(of: file)
        guard digest == expectedSHA256 else {
            try? FileManager.default.removeItem(at: file)
            throw InstallError.checksumMismatch(digest)
        }
    }

    /// Streams the file through SHA-256 in 8 MiB chunks and returns the lower-case hex digest.
    static func sha256(of url: URL) throws -> String {
        let handle: FileHandle = try FileHandle(forReadingFrom: url)
        defer {
            try? handle.close()
        }
        var hasher: SHA256 = SHA256()
        while true {
            let chunk: Data? = try handle.read(upToCount: 8 << 20)
            guard let chunk, !chunk.isEmpty else {
                break
            }
            hasher.update(data: chunk)
        }
        return hasher.finalize().map { String(format: "%02x", $0) }.joined()
    }
}
