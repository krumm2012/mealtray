#!/usr/bin/env python3
"""Profile MLX YOLO11 post-processing stages on video frames."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import mlx.core as mx
import numpy as np

if __package__ in {None, ""}:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from yolo11_mlx import YOLO11
from yolo11_mlx.nms import nms
from yolo11_mlx.predict import Boxes, Result, letterbox, scale_boxes


DEFAULT_VIDEO = Path("/Users/mxchip5538/Documents/BuddyChick/sample/video/hall1-01.MP4")
DEFAULT_OUTPUT = Path("/Users/mxchip5538/Documents/BuddyChick/MLX-yolo11/outputs/mlx_postprocess_profile.json")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Profile MLX YOLO11 postprocess stages.")
    parser.add_argument("weights", type=Path)
    parser.add_argument("--video", type=Path, default=DEFAULT_VIDEO)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--max-det", type=int, default=300)
    parser.add_argument("--pre-nms-topk", type=int, default=1000)
    parser.add_argument("--warmup-frames", type=int, default=10)
    parser.add_argument("--max-frames", type=int, default=80)
    parser.add_argument("--output-json", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def stats(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(arr.mean()),
        "p50": float(np.percentile(arr, 50)),
        "p95": float(np.percentile(arr, 95)),
        "max": float(arr.max()),
    }


def main() -> int:
    args = parse_args()
    args.output_json.parent.mkdir(parents=True, exist_ok=True)

    model = YOLO11(str(args.weights))
    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {args.video}")

    timings: dict[str, list[float]] = {
        "preprocess_ms": [],
        "forward_ms": [],
        "to_numpy_ms": [],
        "filter_ms": [],
        "nms_ms": [],
        "scale_ms": [],
        "total_ms": [],
    }
    counts: dict[str, list[int]] = {
        "candidate_count": [],
        "kept_count": [],
    }

    seen = 0
    measured = 0
    target = args.warmup_frames + args.max_frames

    while seen < target:
        ok, frame = cap.read()
        if not ok:
            break
        seen += 1

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        t_total0 = time.perf_counter()

        t0 = time.perf_counter()
        img = model._load_image(rgb)
        orig_size = img.size
        img_arr, scale, pad = letterbox(img, model.imgsz)
        x = mx.array(img_arr)[None]
        t1 = time.perf_counter()

        preds = model.model(x)
        mx.eval(preds)
        t2 = time.perf_counter()

        preds_np = np.array(preds[0])
        t3 = time.perf_counter()

        boxes_raw = preds_np[:, :4]
        scores_all = preds_np[:, 4:]
        max_scores = scores_all.max(axis=1)
        class_ids = scores_all.argmax(axis=1)
        mask = max_scores >= args.conf
        boxes_filt = boxes_raw[mask]
        scores_filt = max_scores[mask]
        classes_filt = class_ids[mask]
        t4 = time.perf_counter()

        keep = (
            nms(
                boxes_filt,
                scores_filt,
                iou_threshold=args.iou,
                max_det=args.max_det,
                pre_nms_topk=args.pre_nms_topk,
            )
            if len(boxes_filt)
            else []
        )
        t5 = time.perf_counter()

        if keep:
            boxes_kept = boxes_filt[keep]
            scores_kept = scores_filt[keep]
            classes_kept = classes_filt[keep]
            boxes_orig = scale_boxes(boxes_kept, scale, pad, orig_size)
            _ = Result(Boxes(boxes_orig, scores_kept, classes_kept.astype(np.float32)))
        t6 = time.perf_counter()

        if seen > args.warmup_frames:
            measured += 1
            timings["preprocess_ms"].append((t1 - t0) * 1000)
            timings["forward_ms"].append((t2 - t1) * 1000)
            timings["to_numpy_ms"].append((t3 - t2) * 1000)
            timings["filter_ms"].append((t4 - t3) * 1000)
            timings["nms_ms"].append((t5 - t4) * 1000)
            timings["scale_ms"].append((t6 - t5) * 1000)
            timings["total_ms"].append((t6 - t_total0) * 1000)
            counts["candidate_count"].append(int(len(boxes_filt)))
            counts["kept_count"].append(int(len(keep)))

            if measured >= args.max_frames:
                break

    cap.release()

    summary = {
        "weights": str(args.weights),
        "video": str(args.video),
        "conf": args.conf,
        "iou": args.iou,
        "max_det": args.max_det,
        "pre_nms_topk": args.pre_nms_topk,
        "measured_frames": measured,
        "timings": {k: stats(v) for k, v in timings.items()},
        "counts": {
            k: {
                "mean": float(np.mean(v)),
                "p50": float(np.percentile(v, 50)),
                "p95": float(np.percentile(v, 95)),
                "max": int(np.max(v)),
            }
            for k, v in counts.items()
        },
    }
    args.output_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
