#!/usr/bin/env python3
"""Convert the original LingBot-Map checkpoint (PyTorch) into the MLX safetensors file that SparseSplat imports.

Usage:
    python3 Tools/lingbot/convert_weights.py <checkpoint.pt|.bin|.safetensors> <output.safetensors>

What it does:
- Loads the state dict on the CPU (weights_only, so no arbitrary code runs from the checkpoint).
- Keeps every tensor under its PyTorch key name. The Swift loader (SplatKit, LingBotWeightLoader.mapKey) does the
  renaming to MLX module paths, so the keys here must stay as they are in the checkpoint.
- Converts the 4-D convolution weights to MLX layout (OHWI):
    - ConvTranspose2d of the resize layers (resize_layers.0 and .1): PyTorch stores IOHW, transposed with (1, 2, 3, 0).
    - every other Conv2d: PyTorch stores OIHW, transposed with (0, 2, 3, 1).
- Stores all tensors as float32 (the fp32 checkpoint the app uses; fp16 is not supported by the app).

The result is about 4.6 GB. The app checks the header only (it needs `camera_head.*` and `depth_head.*` tensors).

Status: written from the conversion rules of the Python MLX port, which were verified against the PyTorch CPU
reference on the 8-photo test set. This script itself has not been run against the released checkpoint yet.
"""

import re
import sys
from pathlib import Path

import numpy as np

EXPECTED_TENSORS = 1342          # tensors of the long checkpoint, as the Swift loader applies them
RESIZE_TRANSPOSED = re.compile(r"(^|\.)resize_layers\.(0|1)\.weight$")


def load_state_dict(path: Path) -> dict:
    """Return {name: numpy float32 array} from a .safetensors, .pt or .bin checkpoint."""
    if path.suffix == ".safetensors":
        from safetensors.numpy import load_file

        return load_file(str(path))

    import torch

    checkpoint = torch.load(str(path), map_location="cpu", weights_only=True)
    if isinstance(checkpoint, dict):
        for key in ("model", "state_dict"):
            if key in checkpoint and isinstance(checkpoint[key], dict):
                checkpoint = checkpoint[key]
                break
    if not isinstance(checkpoint, dict):
        raise SystemExit(f"{path}: no state dict found")
    return {name: tensor.detach().cpu().float().numpy() for name, tensor in checkpoint.items()
            if hasattr(tensor, "detach")}


def to_mlx_layout(name: str, array: np.ndarray) -> tuple[np.ndarray, str]:
    """Return the array in MLX layout and a label for the report."""
    if array.ndim != 4 or not name.endswith(".weight"):
        return array, "kept"
    if RESIZE_TRANSPOSED.search(name):
        return np.transpose(array, (1, 2, 3, 0)), "conv_transpose"
    return np.transpose(array, (0, 2, 3, 1)), "conv"


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print(__doc__)
        return 2
    source = Path(argv[1])
    target = Path(argv[2])
    if target.suffix != ".safetensors":
        raise SystemExit("the output must end in .safetensors")

    state = load_state_dict(source)
    converted: dict[str, np.ndarray] = {}
    counts = {"conv": 0, "conv_transpose": 0, "kept": 0}
    for name, array in state.items():
        layout, label = to_mlx_layout(name, np.asarray(array, dtype=np.float32))
        converted[name] = np.ascontiguousarray(layout, dtype=np.float32)
        counts[label] += 1

    print(f"tensors: {len(converted)} (expected {EXPECTED_TENSORS})")
    print(f"conv weights: {counts['conv']}, transposed conv weights: {counts['conv_transpose']}, kept: {counts['kept']}")
    if len(converted) != EXPECTED_TENSORS:
        print("warning: the tensor count differs from the long checkpoint; check that this is the right file")

    from safetensors.numpy import save_file

    target.parent.mkdir(parents=True, exist_ok=True)
    save_file(converted, str(target), metadata={"format": "mlx", "converted_by": "Tools/lingbot/convert_weights.py"})
    print(f"wrote {target}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
