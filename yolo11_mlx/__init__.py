"""yolo11-mlx: Pure Apple MLX inference engine for YOLO11 detection models.

Drop-in replacement for ultralytics YOLO (inference only).

Usage:
    from yolo11_mlx import YOLO11

    model = YOLO11("omniparser_mlx.npz")
    results = model.predict("screenshot.png", conf=0.05)

    # ultralytics-compatible interface:
    boxes = results[0].boxes
    for x1, y1, x2, y2 in boxes.xyxy.cpu().numpy().tolist():
        ...

    # or iterate directly:
    for det in results[0]:
        print(det.cls, det.conf, det.xyxy)
"""

from .predict import YOLOv8 as YOLO11

__all__ = ["YOLO11"]
