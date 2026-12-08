import MLX
import MLXNN

// Port of lingbot_map_mlx/models/gct_stream.py (GCTStream): the streaming inference with the KV cache. Only
// inference_streaming is ported; the windowed path (inference_windowed, the Sim3 stitching) and the training code are not.
//
// Deviations from Python:
// - Public API is `inferenceStreaming(images:numScaleFrames:keyframeInterval:)` (Python `inference_streaming`). It returns
//   pose_enc, depth and depth_conf. world_points and the point heads are not built (see GCTBase).
// - No progress bar and no step callback.

/// Output of `inferenceStreaming`, concatenated over all frames.
public struct GCTStreamPredictions {
    /// (B, S, 9).
    public let poseEnc: MLXArray
    /// (B, S, H, W, 1).
    public let depth: MLXArray
    /// (B, S, H, W).
    public let depthConf: MLXArray
}

/// Python `GCTStream`. The aggregator is an `AggregatorStream`; `streamAggregator` reads it with that type.
open class GCTStream: GCTBase {
    public let sliding_window_size: Int
    public let num_frame_for_scale: Int
    public let enable_3d_rope: Bool
    public let max_frame_num: Int
    public let camera_num_iterations: Int

    /// Python `aggregator`, typed as the streaming aggregator that owns the KV cache.
    private var streamAggregator: AggregatorStream {
        aggregator as! AggregatorStream
    }

    /// Mirrors Python `GCTStream.__init__`. The released configuration of `run_variant.py` is `enable3dRope: true`
    /// (aggregator 3D rope), with the camera 3D rope off, 4 camera iterations and the KV cache defaults. The default here
    /// for `enable3dRope` is false, so callers pass true for the checkpoint.
    public init(
        imgSize: Int = 518,
        patchSize: Int = 14,
        embedDim: Int = 1024,
        patchEmbedDepth: Int = 24,
        disableGlobalRope: Bool = false,
        slidingWindowSize: Int = -1,
        numFrameForScale: Int = 1,
        enable3dRope: Bool = false,
        maxFrameNum: Int = 1024,
        enableCamera3dRope: Bool = false,
        cameraRopeTheta: Double = 10000.0,
        kvCacheSlidingWindow: Int = 64,
        kvCacheScaleFrames: Int = 8,
        kvCacheCrossFrameSpecial: Bool = true,
        kvCacheIncludeScaleFrames: Bool = true,
        kvCacheCameraOnly: Bool = false,
        cameraNumIterations: Int = 4
    ) {
        self.sliding_window_size = slidingWindowSize
        self.num_frame_for_scale = numFrameForScale
        self.enable_3d_rope = enable3dRope
        self.max_frame_num = maxFrameNum
        self.camera_num_iterations = cameraNumIterations

        let aggregator: AggregatorStream = AggregatorStream(
            imgSize: imgSize, patchSize: patchSize, embedDim: embedDim, depth: 24,
            numHeads: 16, mlpRatio: 4.0, numRegisterTokens: 4, patchEmbedDepth: patchEmbedDepth,
            initValues: 0.01, qkNorm: true, ropeFreq: 100, aaOrder: ["frame", "global"], aaBlockSize: 1,
            disableGlobalRope: disableGlobalRope, numFrameForScale: numFrameForScale,
            slidingWindowSize: slidingWindowSize, enable3dRope: enable3dRope, maxFrameNum: maxFrameNum,
            kvCacheSlidingWindow: kvCacheSlidingWindow, kvCacheScaleFrames: kvCacheScaleFrames,
            kvCacheCrossFrameSpecial: kvCacheCrossFrameSpecial,
            kvCacheIncludeScaleFrames: kvCacheIncludeScaleFrames, kvCacheCameraOnly: kvCacheCameraOnly)

        let cameraHead: CameraCausalHead = CameraCausalHead(
            dimIn: 2 * embedDim,
            numIterations: cameraNumIterations,
            kvCacheSlidingWindow: kvCacheSlidingWindow, kvCacheScaleFrames: kvCacheScaleFrames,
            kvCacheCrossFrameSpecial: kvCacheCrossFrameSpecial,
            kvCacheIncludeScaleFrames: kvCacheIncludeScaleFrames, kvCacheCameraOnly: kvCacheCameraOnly,
            enable3dRope: enableCamera3dRope, maxFrameNum: maxFrameNum, ropeTheta: cameraRopeTheta)

        let depthHead: DPTHead = DPTHead(
            dimIn: 2 * embedDim, patchSize: patchSize, outputDim: 2,
            activation: "exp", confActivation: "expp1")

        super.init(
            imgSize: imgSize, patchSize: patchSize, embedDim: embedDim,
            aggregator: aggregator, cameraHead: cameraHead, depthHead: depthHead)
    }

    /// Python `_aggregate_features`: the features of the four blocks the heads read (selected_idx [4, 11, 17, 23]).
    open override func aggregateFeatures(
        _ images: MLXArray, numFrameForScale: Int?, numFramePerBlock: Int
    ) -> (features: [MLXArray], patchStartIdx: Int) {
        let result = aggregator(
            images, selectedIdx: [4, 11, 17, 23],
            numFrameForScale: numFrameForScale, numFramePerBlock: numFramePerBlock)
        return (result.outputs, result.patchStartIdx)
    }

    /// Python `clean_kv_cache`: empties the aggregator and camera head caches.
    public func cleanKVCache() {
        streamAggregator.cleanKVCache()
        camera_head?.cleanKVCache()
    }

    /// Python `_set_skip_append`: sets the skip flag on the aggregator cache and every camera cache.
    func setSkipAppend(_ skip: Bool) {
        streamAggregator.kv_cache.skipAppend = skip
        if let caches = camera_head?.kv_cache {
            for cache in caches {
                cache.skipAppend = skip
            }
        }
    }

    /// Evaluates the head outputs and the KV caches, so each streamed frame is computed before the next one starts.
    private func evaluateStep(_ output: GCTPredictions) {
        var arrays: [MLXArray] = [output.poseEnc, output.depth, output.depthConf]
        arrays.append(contentsOf: streamAggregator.kv_cache.arrays.values)
        for cache in camera_head?.kv_cache ?? [] {
            arrays.append(contentsOf: cache.arrays.values)
        }
        eval(arrays)
    }

    /// Python `inference_streaming`. The first `numScaleFrames` frames run together with bidirectional attention through
    /// the scale token. Each later frame runs alone against the KV cache. With `keyframeInterval` above 1, the frames that
    /// are not keyframes attend to the cache without storing their own keys and values.
    ///
    /// `images` is (B, S, H, W, 3) or (S, H, W, 3), values in [0, 1].
    public func inferenceStreaming(
        images inputImages: MLXArray,
        numScaleFrames: Int? = nil,
        keyframeInterval: Int = 1,
        progress: ((Int, Int) -> Void)? = nil
    ) throws -> GCTStreamPredictions {
        let images: MLXArray = inputImages.ndim == 4 ? inputImages.expandedDimensions(axis: 0) : inputImages
        let frameCount: Int = images.dim(1)
        let scaleFrames: Int = min(numScaleFrames ?? num_frame_for_scale, frameCount)

        cleanKVCache()

        let scaleImages: MLXArray = sliceAlong(images, axis: 1, start: 0, stop: scaleFrames)
        let scaleOutput: GCTPredictions = try callAsFunction(
            scaleImages, numFrameForScale: scaleFrames, numFramePerBlock: scaleFrames)
        evaluateStep(scaleOutput)
        progress?(scaleFrames, frameCount)

        var poseList: [MLXArray] = [scaleOutput.poseEnc]
        var depthList: [MLXArray] = [scaleOutput.depth]
        var depthConfList: [MLXArray] = [scaleOutput.depthConf]

        if scaleFrames < frameCount {
            for i in scaleFrames ..< frameCount {
                let frameImage: MLXArray = sliceAlong(images, axis: 1, start: i, stop: i + 1)
                let isKeyframe: Bool = keyframeInterval <= 1 || (i - scaleFrames) % keyframeInterval == 0

                if !isKeyframe {
                    setSkipAppend(true)
                }
                let frameOutput: GCTPredictions = try callAsFunction(
                    frameImage, numFrameForScale: scaleFrames, numFramePerBlock: 1)
                if !isKeyframe {
                    setSkipAppend(false)
                }
                evaluateStep(frameOutput)

                poseList.append(frameOutput.poseEnc)
                depthList.append(frameOutput.depth)
                depthConfList.append(frameOutput.depthConf)
                progress?(i + 1, frameCount)
            }
        }

        return GCTStreamPredictions(
            poseEnc: concatenated(poseList, axis: 1),
            depth: concatenated(depthList, axis: 1),
            depthConf: concatenated(depthConfList, axis: 1))
    }
}
