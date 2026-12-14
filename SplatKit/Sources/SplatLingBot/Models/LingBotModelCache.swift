import Foundation
import MLX

// Keeps one LingBot-Map model in memory between runs, so the 4.6 GB checkpoint is read once and not for every pose or
// depth run. The model is replaced when the weights file changes, and dropped by `unload()`. Runs are serialized: the
// model keeps streaming state (the KV cache), so two runs must not share it at the same time.

public final class LingBotModelCache: @unchecked Sendable {
    /// The cache the app and the provider share.
    public static let shared: LingBotModelCache = LingBotModelCache()

    static let bufferCacheLimit: Int = 1 << 30

    private let lock: NSLock = NSLock()
    private var loaded: (key: String, model: GCTStream)?

    public init() {}

    /// Runs `body` with the model loaded from `weightsURL`. Loads the weights on the first call and when the file has
    /// changed since. The lock is held for the whole call, so runs do not overlap.
    public func withModel<Result>(weightsURL: URL, _ body: (GCTStream) throws -> Result) throws -> Result {
        lock.lock()
        defer {
            lock.unlock()
        }
        // Buffers MLX holds back for reuse; unbounded they grow to several gigabytes on top of the model.
        Memory.cacheLimit = Self.bufferCacheLimit
        let key: String = Self.key(for: weightsURL)
        if loaded?.key != key {
            loaded = nil
            Memory.clearCache()
            let model: GCTStream = LingBotPoseProvider.makeModel()
            _ = try LingBotWeightLoader.load(into: model, from: weightsURL.path)
            loaded = (key, model)
        }
        guard let current = loaded else {
            throw LingBotWeightLoader.LoadError.unsupportedFormat(weightsURL.path)
        }
        // A run leaves about 260 MB of cache per frame on the model, and MLX keeps freed buffers. Both are released
        // after every run (every window); otherwise the next window comes on top and a 24 GB Mac starts swapping.
        // The predictions returned by `body` must already be evaluated or not depend on the model's cache.
        defer {
            current.model.cleanKVCache()
            Memory.clearCache()
        }
        return try KVCache.$storageType.withValue(.float16) {
            try body(current.model)
        }
    }

    /// Drops the model and its cached memory. The next run loads the weights again.
    public func unload() {
        lock.lock()
        defer {
            lock.unlock()
        }
        loaded = nil
        Memory.clearCache()
    }

    /// True while a model is held in memory.
    public var isLoaded: Bool {
        lock.lock()
        defer {
            lock.unlock()
        }
        return loaded != nil
    }

    /// Path and modification date: a new file at the same path loads again.
    static func key(for url: URL) -> String {
        let date: Date? = (try? FileManager.default.attributesOfItem(atPath: url.path)[.modificationDate]) as? Date
        return url.path + "|" + String(date?.timeIntervalSince1970 ?? 0)
    }
}
