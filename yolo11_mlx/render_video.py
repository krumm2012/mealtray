#!/usr/bin/env python3
"""Render an annotated video using the MLX YOLO11 backend."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np

if __package__ in {None, ""}:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from yolo11_mlx import YOLO11


PROJECT_DIR = Path("/Users/mxchip5538/Documents/BuddyChick/MLX-yolo11")
DEFAULT_WEIGHTS = PROJECT_DIR / "outputs" / "yolo11m_mlx.npz"
DEFAULT_VIDEO = Path("/Users/mxchip5538/Documents/BuddyChick/sample/video/hall1-01.MP4")
DEFAULT_OUTPUT = PROJECT_DIR / "outputs" / "annotated_mlx_yolo11m.mp4"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render MLX YOLO11 annotated video.")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS, help="Path to MLX .npz weights")
    parser.add_argument("--video", type=Path, default=DEFAULT_VIDEO, help="Input video path")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Output MP4 path")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold")
    parser.add_argument("--pre-nms-topk", type=int, default=1000, help="Top-K candidates before NMS")
    parser.add_argument("--max-det", type=int, default=300, help="Maximum detections returned after NMS")
    parser.add_argument("--draw-topk", type=int, default=50, help="Maximum boxes to draw per frame")
    parser.add_argument("--max-frames", type=int, default=0, help="0 means render full video")
    return parser.parse_args()


def color_for_class(cls_id: int) -> tuple[int, int, int]:
    if cls_id == 0:
        return (255, 80, 80)  # person
    palette = [
        (0, 255, 0),
        (255, 220, 0),
        (0, 191, 255),
        (220, 90, 80),
        (180, 120, 255),
        (80, 220, 160),
    ]
    return palette[cls_id % len(palette)]


def draw_box(frame: np.ndarray, xyxy: np.ndarray, color: tuple[int, int, int], text: str) -> None:
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in xyxy]
    x1 = max(0, min(w - 1, x1))
    x2 = max(0, min(w - 1, x2))
    y1 = max(0, min(h - 1, y1))
    y2 = max(0, min(h - 1, y2))
    if x2 <= x1 or y2 <= y1:
        return

    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
    ty = max(0, y1 - th - 8)
    cv2.rectangle(frame, (x1, ty), (min(w - 1, x1 + tw + 8), y1), color, -1)
    cv2.putText(frame, text, (x1 + 4, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (25, 25, 25), 2, cv2.LINE_AA)


def main() -> int:
    args = parse_args()
    if not args.weights.exists():
        raise FileNotFoundError(args.weights)
    if not args.video.exists():
        raise FileNotFoundError(args.video)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    model = YOLO11(str(args.weights))
    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {args.video}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    writer = cv2.VideoWriter(str(args.output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

    print("=" * 72)
    print("MLX YOLO11 Video Rendering")
    print("=" * 72)
    print(f"weights: {args.weights}")
    print(f"video:   {args.video}")
    print(f"output:  {args.output}")
    print(f"meta:    {width}x{height} @ {fps:.2f}fps, frames={total_frames}")
    print(
        f"params:  conf={args.conf}, iou={args.iou}, "
        f"pre_nms_topk={args.pre_nms_topk}, max_det={args.max_det}, draw_topk={args.draw_topk}"
    )

    frame_idx = 0
    start = time.perf_counter()
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_idx += 1

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = model.predict(
                rgb,
                conf=args.conf,
                iou=args.iou,
                verbose=False,
                max_det=args.max_det,
                pre_nms_topk=args.pre_nms_topk,
            )[0]

            boxes = result.boxes.xyxy.numpy()
            confs = result.boxes.conf.numpy()
            classes = result.boxes.cls.numpy().astype(int)

            order = np.argsort(confs)[::-1]
            if args.draw_topk > 0:
                order = order[: args.draw_topk]

            counts: dict[str, int] = {}
            for idx in order:
                cls_id = int(classes[idx])
                name = model.names.get(cls_id, str(cls_id))
                counts[name] = counts.get(name, 0) + 1
                color = color_for_class(cls_id)
                draw_box(frame, boxes[idx], color, f"{name} {float(confs[idx]):.2f}")

            elapsed = time.perf_counter() - start
            person_count = counts.get("person", 0)
            cv2.putText(
                frame,
                f"MLX frame={frame_idx} drawn={len(order)} person={person_count} elapsed={elapsed:.1f}s",
                (10, 26),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            writer.write(frame)

            if frame_idx % 100 == 0:
                print(f"  rendered {frame_idx} frames")
            if args.max_frames > 0 and frame_idx >= args.max_frames:
                break
    finally:
        cap.release()
        writer.release()

    elapsed = time.perf_counter() - start
    print(f"done: {frame_idx} frames in {elapsed:.2f}s, pipeline fps={frame_idx / elapsed:.2f}")
    print(f"saved: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
