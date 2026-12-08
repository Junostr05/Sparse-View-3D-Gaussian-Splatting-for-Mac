# LingBot-Map weights

SparseSplat estimates camera poses from video with LingBot-Map (MLX). The app does not bundle or download the
weights. You convert the original checkpoint once and import the result.

## Steps

1. **Get the original checkpoint.** LingBot-Map v1, long checkpoint (PyTorch, about 4.6 GB in float32). Source: the
   LingBot-Map project. The licence of the weights is not cleared for redistribution yet. Use it for your own work
   only until the licence review is done.
2. **Install the converter's dependencies** in a Python environment:

   ```bash
   python3 -m pip install torch safetensors numpy
   ```

3. **Convert:**

   ```bash
   python3 Tools/lingbot/convert_weights.py /path/to/lingbot-map-long.pt /path/to/lingbot-map-long-mlx-fp32.safetensors
   ```

   The script prints the tensor count (1342 expected) and how many convolution weights it re-laid out.
4. **Import** the `.safetensors` file in the app: Capture tab, LingBot-Map section, *Import Converted File*.

## What the conversion does

- Keeps every tensor under its PyTorch name. The Swift loader renames them to the MLX module paths.
- Converts 4-D convolution weights to MLX layout: transposed convolutions of the resize layers from IOHW with
  `(1, 2, 3, 0)`, all other convolutions from OIHW with `(0, 2, 3, 1)`.
- Stores everything as float32. The app does not run float16 weights.

## Status

- The conversion rules come from the Python MLX port, which matched the PyTorch CPU reference on the test photos.
- This script has not yet been run against the released checkpoint. Check the printed tensor count and report any
  difference before relying on the result.
- The app needs about 16 GB of memory for a run. On less memory it shows a warning and still starts.
