#!/usr/bin/env python3
"""Convert an ultralytics YOLO11 .pt checkpoint to MLX .npz weights.

Usage:
    python -m yolo11_mlx.convert model.pt --out converted.npz

Requires: torch (one-time only, not needed at inference).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


# ---------------------------------------------------------------------------
# Layer index → MLX module path mapping for YOLO11m
# ---------------------------------------------------------------------------
# Backbone layers 0-10, skip 11/12/14/15/18/21 (upsample/concat)
# Neck layers 13,16,17,19,20,22
# Head layer 23

LAYER_MAP = {
    # Backbone
    "model.0":  "backbone_0",
    "model.1":  "backbone_1",
    "model.2":  "backbone_2",
    "model.3":  "backbone_3",
    "model.4":  "backbone_4",
    "model.5":  "backbone_5",
    "model.6":  "backbone_6",
    "model.7":  "backbone_7",
    "model.8":  "backbone_8",
    "model.9":  "backbone_9",
    "model.10": "backbone_10",
    # Neck
    "model.13": "neck_13",
    "model.16": "neck_16",
    "model.17": "neck_17",
    "model.19": "neck_19",
    "model.20": "neck_20",
    "model.22": "neck_22",
    # Head
    "model.23": "head",
}


def map_key(ul_key: str) -> str | None:
    """Map ultralytics state_dict key to MLX model key."""
    if "num_batches_tracked" in ul_key:
        return None

    for ul_prefix, our_prefix in sorted(LAYER_MAP.items(), key=lambda x: -len(x[0])):
        if ul_key.startswith(ul_prefix + "."):
            rest = ul_key[len(ul_prefix) + 1:]
            return f"{our_prefix}.{rest}"

    return None


def convert_weight(key: str, tensor) -> np.ndarray:
    """Convert PyTorch tensor to numpy with conv transposition.

    PyTorch conv: (out, in/g, kH, kW) — OIHW
    MLX conv:     (out, kH, kW, in/g) — OHWI
    """
    arr = tensor.detach().float().numpy()
    if arr.ndim == 4:
        arr = arr.transpose(0, 2, 3, 1)  # OIHW → OHWI
    return arr


def convert(pt_path: str, out_path: str, verbose: bool = True):
    """Convert ultralytics .pt → MLX .npz."""
    import torch

    ckpt = torch.load(pt_path, map_location="cpu", weights_only=False)
    model = ckpt["model"] if "model" in ckpt else ckpt
    if hasattr(model, "float"):
        model = model.float()
    sd = model.state_dict() if hasattr(model, "state_dict") else model

    # Extract metadata
    meta = {}
    if hasattr(model, "names"):
        names = model.names
        meta["names"] = dict(names) if isinstance(names, dict) else {i: n for i, n in enumerate(names)}
    if hasattr(model, "nc"):
        meta["nc"] = int(model.nc)
    if "nc" not in meta and meta.get("names"):
        meta["nc"] = len(meta["names"])
    if hasattr(model, "yaml") and isinstance(model.yaml, dict):
        meta["scale"] = model.yaml.get("scale", "m")

    if verbose:
        print(f"Loaded: nc={meta.get('nc', '?')}, {len(sd)} tensors")
        if meta.get("names"):
            print(f"  classes: {list(meta['names'].values())[:5]}")

    mlx_weights = {}
    mapped = []
    skipped = []

    for ul_key, tensor in sd.items():
        mlx_key = map_key(ul_key)
        if mlx_key is None:
            skipped.append(ul_key)
            continue
        arr = convert_weight(mlx_key, tensor)
        mlx_weights[mlx_key] = arr
        mapped.append((ul_key, mlx_key, arr.shape))

    if verbose:
        print(f"\nMapped {len(mapped)}, skipped {len(skipped)}")
        for ul, ml, shape in mapped[:8]:
            print(f"  {ul:55s} → {ml:55s} {shape}")
        if len(mapped) > 8:
            print(f"  ... and {len(mapped) - 8} more")

    np.savez(out_path, **mlx_weights)

    meta_path = Path(out_path).with_suffix(".json")
    meta_out = {
        "nc": meta.get("nc", 1),
        "scale": meta.get("scale", "m"),
        "names": meta.get("names", {}),
        "source": str(pt_path),
    }
    meta_path.write_text(json.dumps(meta_out, indent=2))

    if verbose:
        sz = Path(out_path).stat().st_size / 1e6
        print(f"\nSaved: {out_path} ({sz:.1f} MB)")
        print(f"Meta:  {meta_path}")

    return meta_out


def main():
    parser = argparse.ArgumentParser(description="Convert ultralytics YOLO11 .pt → MLX .npz")
    parser.add_argument("pt_path", help="Path to .pt checkpoint")
    parser.add_argument("--out", "-o", default="yolov8_converted.npz", help="Output .npz path")
    args = parser.parse_args()
    convert(args.pt_path, args.out)


if __name__ == "__main__":
    main()
