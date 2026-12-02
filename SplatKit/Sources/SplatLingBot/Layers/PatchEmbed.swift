import MLX
import MLXNN

// Port of lingbot_map_mlx/layers/patch_embed.py. Layout is NHWC (channels last), as in MLX.

/// Image to patch embedding: (B, H, W, C) -> (B, N, D) when flattenEmbedding is true.
open class PatchEmbed: Module, UnaryLayer {
    public let img_size: (Int, Int)
    public let patch_size: (Int, Int)
    public let patches_resolution: (Int, Int)
    public let num_patches: Int
    public let in_chans: Int
    public let embed_dim: Int
    public let flatten_embedding: Bool
    public var proj: Conv2d
    public var norm: UnaryLayer

    /// `imgSize` and `patchSize` are (height, width) pairs, as in the Python tuple form; pass (n, n) for the int form.
    /// `normLayer` is applied to the flattened tokens (Python `norm_layer(embed_dim)`).
    public init(
        imgSize: (Int, Int) = (224, 224),
        patchSize: (Int, Int) = (16, 16),
        inChans: Int = 3,
        embedDim: Int = 768,
        normLayer: ((Int) -> UnaryLayer)? = nil,
        flattenEmbedding: Bool = true
    ) {
        let imageHW: (Int, Int) = imgSize
        let patchHW: (Int, Int) = patchSize
        let gridH: Int = imageHW.0 / patchHW.0
        let gridW: Int = imageHW.1 / patchHW.1

        self.img_size = imageHW
        self.patch_size = patchHW
        self.patches_resolution = (gridH, gridW)
        self.num_patches = gridH * gridW
        self.in_chans = inChans
        self.embed_dim = embedDim
        self.flatten_embedding = flattenEmbedding

        self.proj = Conv2d(
            inputChannels: inChans,
            outputChannels: embedDim,
            kernelSize: IntOrPair(patchHW),
            stride: IntOrPair(patchHW)
        )
        if let normLayer {
            self.norm = normLayer(embedDim)
        } else {
            self.norm = Identity()
        }
        super.init()
    }

    open func callAsFunction(_ x: MLXArray) -> MLXArray {
        // x: (B, H, W, C)
        let batch: Int = x.dim(0)
        let height: Int = x.dim(1)
        let width: Int = x.dim(2)
        precondition(height % patch_size.0 == 0, "Input height \(height) not divisible by patch height \(patch_size.0)")
        precondition(width % patch_size.1 == 0, "Input width \(width) not divisible by patch width \(patch_size.1)")

        var y: MLXArray = proj(x)  // (B, H', W', embed_dim)
        let pH: Int = y.dim(1)
        let pW: Int = y.dim(2)

        if flatten_embedding {
            y = y.reshaped([batch, pH * pW, embed_dim])
        }
        y = norm(y)
        if !flatten_embedding && y.ndim == 3 {
            y = y.reshaped([batch, pH, pW, embed_dim])
        }
        return y
    }
}
