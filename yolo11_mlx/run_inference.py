#!/usr/bin/env python3
"""Run MLX YOLO11 inference from the package directory or project root."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from yolo11_mlx import YOLO11


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run MLX YOLO11 inference on a single image.",
    )
    parser.add_argument("weights", help="Path to MLX weights (.npz or .safetensors)")
    parser.add_argument("image", help="Path to the input image")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--iou", type=float, default=0.5, help="NMS IoU threshold")
    parser.add_argument(
        "--topk",
        type=int,
        default=20,
        help="Maximum number of detections to print",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print detections as JSON instead of human-readable lines",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    model = YOLO11(args.weights)
    results = model.predict(args.image, conf=args.conf, iou=args.iou, verbose=False)
    detections = []
    for det in results[0]:
        detections.append(
            {
                "class_id": int(det.cls),
                "class_name": model.names.get(int(det.cls), str(int(det.cls))),
                "confidence": float(det.conf),
                "xyxy": [float(v) for v in det.xyxy],
            }
        )

    detections = sorted(detections, key=lambda det: det["confidence"], reverse=True)
    shown = detections[: args.topk]

    if args.json:
        print(json.dumps(shown, indent=2))
        return 0

    print(f"weights={args.weights}")
    print(f"image={args.image}")
    print(f"detections={len(detections)}")
    for idx, det in enumerate(shown, start=1):
        x1, y1, x2, y2 = det["xyxy"]
        print(
            f"{idx:02d}. class={det['class_name']} "
            f"conf={det['confidence']:.4f} "
            f"box=({x1:.1f},{y1:.1f},{x2:.1f},{y2:.1f})"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
