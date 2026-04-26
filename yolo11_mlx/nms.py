"""Non-maximum suppression in MLX."""

import mlx.core as mx
import numpy as np


def nms(
    boxes,
    scores,
    iou_threshold: float = 0.5,
    max_det: int = 300,
    pre_nms_topk: int = 1000,
) -> list[int]:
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

    b = np.asarray(boxes)
    s = np.asarray(scores)

    if pre_nms_topk > 0 and s.shape[0] > pre_nms_topk:
        top_idx = np.argpartition(s, -pre_nms_topk)[-pre_nms_topk:]
        b = b[top_idx]
        s = s[top_idx]
    else:
        top_idx = None

    x1, y1, x2, y2 = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    order = s.argsort()[::-1]

    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(int(i))
        if max_det > 0 and len(keep) >= max_det:
            break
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

    if top_idx is not None:
        return [int(top_idx[i]) for i in keep]
    return keep
