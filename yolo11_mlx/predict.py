"""Inference pipeline: preprocess → forward → NMS → results.

Provides an ultralytics-compatible result interface so serve.py can swap in
with a one-line change.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Sequence

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from PIL import Image

from .model import YOLO11mModel
from .nms import nms


# ---------------------------------------------------------------------------
# Result objects (match ultralytics .boxes.xyxy / .conf / .cls interface)
# ---------------------------------------------------------------------------

class _NumpyTensor:
    """Thin wrapper around a numpy array that supports .cpu().numpy().tolist()
    and [idx].item() so existing serve.py / webui.py code works unchanged."""

    def __init__(self, data: np.ndarray):
        self._data = data

    # ultralytics compat: boxes.xyxy.cpu().numpy().tolist()
    def cpu(self) -> "_NumpyTensor":
        return self

    def numpy(self) -> np.ndarray:
        return self._data

    def tolist(self) -> list:
        return self._data.tolist()

    def __getitem__(self, idx):
        return _NumpyTensor(self._data[idx])

    def item(self):
        return self._data.item()

    def __len__(self):
        return len(self._data)

    @property
    def shape(self):
        return self._data.shape


class Boxes:
    """Mimics ultralytics Results.boxes."""

    def __init__(self, xyxy: np.ndarray, conf: np.ndarray, cls: np.ndarray):
        self.xyxy = _NumpyTensor(xyxy)
        self.conf = _NumpyTensor(conf)
        self.cls = _NumpyTensor(cls)


@dataclass
class Detection:
    """Single detection for the simple iteration API."""
    cls: int
    conf: float
    xyxy: tuple  # (x1, y1, x2, y2)


class Result:
    """Single-image result, compatible with ultralytics Results[0]."""

    def __init__(self, boxes: Boxes):
        self.boxes = boxes

    def __iter__(self):
        """Iterate over detections."""
        n = len(self.boxes.xyxy)
        for i in range(n):
            yield Detection(
                cls=int(self.boxes.cls[i].item()),
                conf=float(self.boxes.conf[i].item()),
                xyxy=tuple(self.boxes.xyxy[i].tolist()),
            )


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------

def letterbox(img: Image.Image, new_shape: int = 640) -> tuple[np.ndarray, float, tuple[int, int]]:
    """Resize + pad image to square, preserving aspect ratio.

    Returns:
        (img_array_HWC_float32, scale, (pad_w, pad_h))
    """
    w, h = img.size
    scale = new_shape / max(w, h)
    new_w, new_h = int(w * scale), int(h * scale)
    img = img.resize((new_w, new_h), Image.BILINEAR)

    # Pad to new_shape × new_shape
    pad_w = (new_shape - new_w) // 2
    pad_h = (new_shape - new_h) // 2

    padded = np.full((new_shape, new_shape, 3), 114, dtype=np.uint8)
    padded[pad_h:pad_h + new_h, pad_w:pad_w + new_w] = np.array(img)

    return padded.astype(np.float32) / 255.0, scale, (pad_w, pad_h)


def scale_boxes(boxes: np.ndarray, scale: float, pad: tuple[int, int], orig_size: tuple[int, int]) -> np.ndarray:
    """Map boxes from letterboxed coords back to original image coords."""
    boxes = boxes.copy()
    pad_w, pad_h = pad
    boxes[:, [0, 2]] -= pad_w
    boxes[:, [1, 3]] -= pad_h
    boxes /= scale
    # Clip to image bounds
    w, h = orig_size
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h)
    return boxes


# ---------------------------------------------------------------------------
# YOLOv8 high-level interface
# ---------------------------------------------------------------------------

class YOLOv8:
    """Drop-in replacement for ultralytics.YOLO (inference only).

    Despite the class name, this loads YOLO11m architecture (what OmniParser uses).
    Kept as YOLOv8 for API compatibility with the integration prompt.

    Usage:
        model = YOLOv8("converted.npz")
        results = model.predict(image, conf=0.05, iou=0.5)
        boxes = results[0].boxes
    """

    def __init__(self, weights_path: str, nc: int | None = None,
                 names: dict | None = None):
        self.weights_path = weights_path
        self.device = "mlx"
        self.imgsz = 640

        # Load metadata from sidecar .json if available
        meta_path = Path(weights_path).with_suffix(".json")
        meta = {}
        if meta_path.exists():
            import json
            meta = json.loads(meta_path.read_text())

        self.nc = nc or meta.get("nc", 1)
        self.names = names or meta.get("names", {i: str(i) for i in range(self.nc)})
        # Ensure names keys are ints
        self.names = {int(k): v for k, v in self.names.items()}

        self.model = YOLO11mModel(nc=self.nc)
        self._load_weights(weights_path)
        self.model.eval()  # Use running BN stats, not batch stats
        mx.eval(self.model.parameters())

    def _load_weights(self, path: str):
        weights = mx.load(path)
        self.model.load_weights(list(weights.items()))

    def predict(self, source, conf: float = 0.25, iou: float = 0.5,
                verbose: bool = True, max_det: int = 300,
                pre_nms_topk: int = 1000, **kwargs) -> List[Result]:
        """Run inference on an image.

        Args:
            source: PIL.Image, path string, or numpy array
            conf: confidence threshold
            iou: NMS IoU threshold

        Returns:
            List with one Result per image.
        """
        img = self._load_image(source)
        orig_size = img.size  # (W, H)

        # Preprocess
        img_arr, scale, pad = letterbox(img, self.imgsz)
        x = mx.array(img_arr)[None]  # (1, 640, 640, 3)

        # Forward
        preds = self.model(x)  # (1, 8400, 4+nc)
        mx.eval(preds)

        # Post-process
        preds_np = np.array(preds[0])  # (8400, 4+nc)
        boxes_raw = preds_np[:, :4]
        scores_all = preds_np[:, 4:]

        # Per-class max score
        max_scores = scores_all.max(axis=1)
        class_ids = scores_all.argmax(axis=1)

        # Filter by confidence
        mask = max_scores >= conf
        if not mask.any():
            return [Result(Boxes(
                np.zeros((0, 4), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
            ))]

        boxes_filt = boxes_raw[mask]
        scores_filt = max_scores[mask]
        classes_filt = class_ids[mask]

        # NMS
        keep = nms(
            boxes_filt,
            scores_filt,
            iou_threshold=iou,
            max_det=max_det,
            pre_nms_topk=pre_nms_topk,
        )
        if not keep:
            return [Result(Boxes(
                np.zeros((0, 4), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
            ))]

        boxes_kept = boxes_filt[keep]
        scores_kept = scores_filt[keep]
        classes_kept = classes_filt[keep]

        # Scale boxes back to original image coordinates
        boxes_orig = scale_boxes(boxes_kept, scale, pad, orig_size)

        return [Result(Boxes(boxes_orig, scores_kept, classes_kept.astype(np.float32)))]

    def set_classes(self, class_list: List[str]):
        """Compatibility stub — fixed-class model ignores this."""
        self.names = {i: name for i, name in enumerate(class_list)}

    @staticmethod
    def _load_image(source) -> Image.Image:
        if isinstance(source, Image.Image):
            return source.convert("RGB")
        if isinstance(source, (str, Path)):
            return Image.open(source).convert("RGB")
        if isinstance(source, np.ndarray):
            return Image.fromarray(source).convert("RGB")
        raise TypeError(f"Unsupported image source type: {type(source)}")
