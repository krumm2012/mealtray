"""Non-maximum suppression in MLX."""

import mlx.core as mx
import numpy as np


def nms(boxes: mx.array, scores: mx.array, iou_threshold: float = 0.5) -> list[int]:
    """Greedy NMS on CPU (numpy) — fast enough for <10K boxes post-filtering.

    Args:
        boxes: (N, 4) in xyxy format
        scores: (N,) confidence scores
        iou_threshold: IoU threshold for suppression

    Returns:
        List of kept indices.
    """
    if boxes.shape[0] == 0:
        return []

    b = np.array(boxes)
    s = np.array(scores)

    x1, y1, x2, y2 = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    order = s.argsort()[::-1]

    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(int(i))
        if order.size == 1:
            break

        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])

        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-7)

        mask = iou <= iou_threshold
        order = order[1:][mask]

    return keep
