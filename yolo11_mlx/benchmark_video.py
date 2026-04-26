#!/usr/bin/env python3
"""End-to-end video benchmark for yolo11-mlx."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

if __package__ in {None, ""}:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from yolo11_mlx import YOLO11


DEFAULT_VIDEO = Path("/Users/mxchip5538/Documents/BuddyChick/sample/video/hall1-01.MP4")
DEFAULT_OUTPUT = Path("/Users/mxchip5538/Documents/BuddyChick/MLX-yolo11/outputs/mlx_video_benchmark.json")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark MLX YOLO11 video inference.")
    parser.add_argument("weights", type=Path, help="Path to converted MLX weights (.npz)")
    parser.add_argument("--video", type=Path, default=DEFAULT_VIDEO, help="Input video path")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold")
    parser.add_argument("--max-det", type=int, default=300, help="Maximum detections after NMS")
    parser.add_argument("--pre-nms-topk", type=int, default=1000, help="Top-K candidates before NMS")
    parser.add_argument("--warmup-frames", type=int, default=30, help="Warmup frames excluded from metrics")
    parser.add_argument("--max-frames", type=int, default=400, help="Measured frame count")
    parser.add_argument("--output-json", type=Path, default=DEFAULT_OUTPUT, help="Output JSON path")
    parser.add_argument("--progress-every", type=int, default=100, help="Progress interval")
    return parser.parse_args()


def stats(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std()),
        "min": float(arr.min()),
        "p50": float(np.percentile(arr, 50)),
        "p90": float(np.percentile(arr, 90)),
        "p95": float(np.percentile(arr, 95)),
        "max": float(arr.max()),
    }


def main() -> int:
    args = parse_args()
    if not args.weights.exists():
        raise FileNotFoundError(args.weights)
    if not args.video.exists():
        raise FileNotFoundError(args.video)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("MLX YOLO11 Video Benchmark")
    print("=" * 72)
    print(f"weights: {args.weights}")
    print(f"video:   {args.video}")
    print(f"frames:  warmup={args.warmup_frames}, measured={args.max_frames}")
    print(f"thr:     conf={args.conf}, iou={args.iou}")

    model_load_start = time.perf_counter()
    model = YOLO11(str(args.weights))
    model_load_s = time.perf_counter() - model_load_start

    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {args.video}")

    source_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0)
    total_source_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    decode_ms: list[float] = []
    infer_total_ms: list[float] = []
    total_ms: list[float] = []
    counts: list[int] = []

    seen = 0
    measured = 0
    target = args.warmup_frames + args.max_frames
    wall_start = time.perf_counter()

    try:
        while seen < target:
            t_total0 = time.perf_counter()

            t0 = time.perf_counter()
            ok, frame = cap.read()
            t1 = time.perf_counter()
            if not ok:
                break
            seen += 1

            # OpenCV yields BGR. The MLX API converts numpy arrays through PIL,
            # so pass RGB to avoid channel swap.
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            t2 = time.perf_counter()
            result = model.predict(
                rgb,
                conf=args.conf,
                iou=args.iou,
                verbose=False,
                max_det=args.max_det,
                pre_nms_topk=args.pre_nms_topk,
            )[0]
            t3 = time.perf_counter()

            if seen > args.warmup_frames:
                measured += 1
                decode_ms.append((t1 - t0) * 1000.0)
                infer_total_ms.append((t3 - t2) * 1000.0)
                total_ms.append((t3 - t_total0) * 1000.0)
                counts.append(len(result.boxes.xyxy))

                if args.progress_every > 0 and measured % args.progress_every == 0:
                    print(f"  measured {measured}/{args.max_frames} frames")

                if measured >= args.max_frames:
                    break
    finally:
        cap.release()

    if measured == 0:
        raise RuntimeError("No frames measured")

    wall_s = time.perf_counter() - wall_start
    total_stats = stats(total_ms)
    summary = {
        "backend": "mlx-metal-gpu",
        "weights": str(args.weights),
        "video": str(args.video),
        "source_video_meta": {
            "frame_count": total_source_frames,
            "fps": source_fps,
        },
        "conf": args.conf,
        "iou": args.iou,
        "max_det": args.max_det,
        "pre_nms_topk": args.pre_nms_topk,
        "model_load_s": model_load_s,
        "warmup_frames": args.warmup_frames,
        "measured_frames": measured,
        "stage_latency": {
            "decode_ms": stats(decode_ms),
            "predict_total_ms": stats(infer_total_ms),
            "total_ms": total_stats,
        },
        "fps_from_total_mean": float(1000.0 / total_stats["mean"]),
        "throughput_fps_wall": float(measured / wall_s),
        "avg_detection_count": float(np.mean(np.asarray(counts))),
    }

    args.output_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"done: total mean={total_stats['mean']:.2f}ms p95={total_stats['p95']:.2f}ms "
        f"fps={summary['fps_from_total_mean']:.2f}"
    )
    print(f"saved: {args.output_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
