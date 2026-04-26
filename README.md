# yolo11-mlx

Pure Apple MLX inference engine for YOLO11 detection models. Runs YOLO11 (nano through medium) on Apple Silicon GPU via Metal — no PyTorch, no ultralytics at runtime.

Built to run [OmniParser](https://huggingface.co/microsoft/OmniParser-v2.0) (Microsoft's UI element detector) natively on MLX. Drop-in replacement for `ultralytics.YOLO` — same `.predict()` API, same result format.

## Performance

| Backend | Device | Inference (1280x720) |
|---------|--------|---------------------|
| ultralytics | CPU (M4) | ~400ms |
| **yolo11-mlx** | **Metal GPU (M4)** | **~110ms** |

## Quick Start

```bash
pip install mlx numpy pillow
```

For a local editable install that keeps imports working from any directory:

```bash
pip install -e .
```

### Convert weights (one-time, requires torch)

```bash
pip install torch ultralytics  # only needed for conversion
python -m yolo11_mlx.convert model.pt -o model.npz
```

### Run inference

```python
from yolo11_mlx import YOLO11

model = YOLO11("model.npz")
results = model.predict("screenshot.png", conf=0.05, iou=0.5)

# ultralytics-compatible API
boxes = results[0].boxes
for x1, y1, x2, y2 in boxes.xyxy.cpu().numpy().tolist():
    cls = int(boxes.cls[0].item())
    conf = float(boxes.conf[0].item())
    print(f"class={cls} conf={conf:.2f} box=({x1:.0f},{y1:.0f},{x2:.0f},{y2:.0f})")
```

### Run directly from `yolo11_mlx/`

If you're already inside the package directory, use the bundled script:

```bash
cd yolo11_mlx
python run_inference.py ../model.npz ../screenshot.png --conf 0.05 --iou 0.5
```

This is handy for local smoke tests without switching back to the repo root.

### Pre-converted OmniParser weights

```python
from huggingface_hub import hf_hub_download

weights = hf_hub_download("waltgrace/yolo11-mlx", "omniparser_mlx.npz")
meta = hf_hub_download("waltgrace/yolo11-mlx", "omniparser_mlx.json")

from yolo11_mlx import YOLO11
model = YOLO11(weights)
```

## Architecture

YOLO11m implementation in pure MLX:

- **Backbone**: CSPDarknet with C3k2 blocks (C3k bottlenecks, not C2f)
- **Attention**: C2PSA (Position-Sensitive Attention) after SPPF
- **Neck**: PAN-FPN with C3k2 fusion
- **Head**: Anchor-free Detect with DFL (reg_max=16) and depthwise-separable classification branch
- **Post-processing**: Letterbox preprocessing, Distribution Focal Loss decoding, greedy NMS

## What this is NOT

- Not a training framework (inference only)
- Not a port of [yolo-mlx](https://github.com/thewebAI/yolo-mlx) (that's YOLO26, completely different architecture)
- Not a general YOLO toolkit — focused on YOLO11 weight loading and fast inference

## Package Structure

```
yolo11_mlx/
  __init__.py    # YOLO11 class export
  model.py       # Full YOLO11m architecture (C3k2, C2PSA, SPPF, Detect+DFL)
  predict.py     # Preprocess -> forward -> NMS -> ultralytics-compatible results
  nms.py         # Greedy non-maximum suppression
  convert.py     # ultralytics .pt -> MLX .npz weight converter
  benchmark_video.py      # End-to-end video benchmark
  profile_postprocess.py  # Post-processing profiler
  render_video.py         # Annotated video renderer
```

## Swapping into an existing ultralytics pipeline

```python
# Before:
from ultralytics import YOLO
model = YOLO("model.pt")

# After:
from yolo11_mlx import YOLO11
model = YOLO11("model.npz")

# Everything else stays the same:
results = model.predict(image, conf=0.05, iou=0.5)
boxes = results[0].boxes
```

The result objects implement `.boxes.xyxy.cpu().numpy().tolist()`, `.boxes.cls[i].item()`, and `.boxes.conf[i].item()` — matching the ultralytics interface exactly.

## License

MIT
