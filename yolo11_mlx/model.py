"""YOLO11 architecture in pure MLX — inference only.

The OmniParser checkpoint is actually YOLO11m (not YOLOv8n as originally documented).
Architecture: CSPDarknet backbone with C3k2 blocks + C2PSA attention + PAN-FPN neck
              + anchor-free Detect head with DFL and DW-sep classification branch.

Weight key naming matches ultralytics exactly so conversion is a simple prefix swap.
"""

from __future__ import annotations

import math
from typing import List, Tuple

import mlx.core as mx
import mlx.nn as nn


# ---------------------------------------------------------------------------
# Primitives
# ---------------------------------------------------------------------------

class Conv(nn.Module):
    """Conv2d + BatchNorm + SiLU (standard YOLO conv block)."""

    def __init__(self, c1: int, c2: int, k: int = 1, s: int = 1,
                 p: int | None = None, g: int = 1, act: bool = True):
        super().__init__()
        if p is None:
            p = k // 2
        self.conv = nn.Conv2d(c1, c2, kernel_size=k, stride=s, padding=p, groups=g, bias=False)
        self.bn = nn.BatchNorm(c2, momentum=0.1, eps=1e-5)
        self.act = act

    def __call__(self, x: mx.array) -> mx.array:
        x = self.bn(self.conv(x))
        return nn.silu(x) if self.act else x


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------

class Bottleneck(nn.Module):
    """Standard bottleneck with optional residual."""

    def __init__(self, c1: int, c2: int, shortcut: bool = True,
                 k: tuple[int, int] = (3, 3), e: float = 0.5):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, c_, k[0], 1)
        self.cv2 = Conv(c_, c2, k[1], 1)
        self.add = shortcut and c1 == c2

    def __call__(self, x: mx.array) -> mx.array:
        out = self.cv2(self.cv1(x))
        return x + out if self.add else out


class C3k(nn.Module):
    """CSP Bottleneck with 3 convolutions and custom kernel size.

    Structure: cv1(c1→c_) + cv2(c1→c_) paths, cv1 path goes through
    n bottlenecks, concat both, cv3 fuses.
    """

    def __init__(self, c1: int, c2: int, n: int = 2, shortcut: bool = True,
                 e: float = 0.5, k: int = 3):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c1, c_, 1, 1)
        self.cv3 = Conv(2 * c_, c2, 1)
        self.m = [Bottleneck(c_, c_, shortcut, k=(k, k), e=1.0) for _ in range(n)]

    def __call__(self, x: mx.array) -> mx.array:
        branch1 = self.cv1(x)
        for m in self.m:
            branch1 = m(branch1)
        branch2 = self.cv2(x)
        return self.cv3(mx.concatenate([branch1, branch2], axis=-1))


class C3k2(nn.Module):
    """C2f variant using C3k blocks as bottlenecks.

    Split → n C3k blocks → concat all → fuse.
    """

    def __init__(self, c1: int, c2: int, n: int = 1, e: float = 0.5,
                 shortcut: bool = False):
        super().__init__()
        self.c = int(c2 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)
        self.m = [C3k(self.c, self.c, n=2, shortcut=shortcut, e=0.5, k=3)
                  for _ in range(n)]

    def __call__(self, x: mx.array) -> mx.array:
        y = self.cv1(x)
        a, b = y[..., :self.c], y[..., self.c:]
        chunks = [a, b]
        for m in self.m:
            b = m(b)
            chunks.append(b)
        return self.cv2(mx.concatenate(chunks, axis=-1))


class SPPF(nn.Module):
    """Spatial Pyramid Pooling – Fast."""

    def __init__(self, c1: int, c2: int, k: int = 5):
        super().__init__()
        c_ = c1 // 2
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c_ * 4, c2, 1, 1)
        self.m = nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2)

    def __call__(self, x: mx.array) -> mx.array:
        x = self.cv1(x)
        y1 = self.m(x)
        y2 = self.m(y1)
        y3 = self.m(y2)
        return self.cv2(mx.concatenate([x, y1, y2, y3], axis=-1))


# ---------------------------------------------------------------------------
# Attention (for C2PSA)
# ---------------------------------------------------------------------------

class Attention(nn.Module):
    """Multi-head self-attention with depthwise positional encoding."""

    def __init__(self, dim: int, num_heads: int = 4, attn_ratio: float = 0.5):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.key_dim = int(self.head_dim * attn_ratio)
        self.scale = self.key_dim ** -0.5
        nh_kd = self.key_dim * num_heads
        h = dim + nh_kd * 2  # v_dim + q_dim + k_dim
        self.qkv = Conv(dim, h, 1)
        self.proj = Conv(dim, dim, 1)
        self.pe = Conv(dim, dim, 3, 1, g=dim, act=False)

    def __call__(self, x: mx.array) -> mx.array:
        B, H, W, _ = x.shape
        N = H * W

        qkv = self.qkv(x)  # (B, H, W, h)
        qkv = qkv.reshape(B, N, -1)

        nh_kd = self.key_dim * self.num_heads
        q = qkv[..., :nh_kd]
        k = qkv[..., nh_kd:2 * nh_kd]
        v = qkv[..., 2 * nh_kd:]

        # Reshape for multi-head attention
        q = q.reshape(B, N, self.num_heads, self.key_dim).transpose(0, 2, 1, 3)
        k = k.reshape(B, N, self.num_heads, self.key_dim).transpose(0, 2, 1, 3)
        v = v.reshape(B, N, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)

        # Scaled dot-product attention
        attn = (q @ k.transpose(0, 1, 3, 2)) * self.scale
        attn = mx.softmax(attn, axis=-1)
        out = attn @ v  # (B, heads, N, head_dim)

        out = out.transpose(0, 2, 1, 3).reshape(B, H, W, -1)

        # Add positional encoding to value
        v_pe = v.transpose(0, 2, 1, 3).reshape(B, H, W, -1)
        out = out + self.pe(v_pe)

        return self.proj(out)


class PSABlock(nn.Module):
    """Position-Sensitive Attention Block: Attention + FFN with residuals."""

    def __init__(self, c: int, attn_ratio: float = 0.5, num_heads: int = 4):
        super().__init__()
        self.attn = Attention(c, num_heads, attn_ratio)
        self.ffn = [Conv(c, c * 2, 1), Conv(c * 2, c, 1)]

    def __call__(self, x: mx.array) -> mx.array:
        x = x + self.attn(x)
        h = x
        for layer in self.ffn:
            h = layer(h)
        return x + h


class C2PSA(nn.Module):
    """C2PSA: Convolutional block with Position-Sensitive Attention."""

    def __init__(self, c1: int, c2: int, n: int = 1, e: float = 0.5):
        super().__init__()
        self.c = int(c1 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv(2 * self.c, c2, 1)
        num_heads = max(self.c // 64, 1)
        self.m = [PSABlock(self.c, attn_ratio=0.5, num_heads=num_heads) for _ in range(n)]

    def __call__(self, x: mx.array) -> mx.array:
        y = self.cv1(x)
        a, b = mx.split(y, 2, axis=-1)
        for m in self.m:
            b = m(b)
        return self.cv2(mx.concatenate([a, b], axis=-1))


# ---------------------------------------------------------------------------
# Detect head
# ---------------------------------------------------------------------------

class DFL(nn.Module):
    """Distribution Focal Loss — converts 16-bin distribution to scalar offset."""

    def __init__(self, c1: int = 16):
        super().__init__()
        self.c1 = c1
        self.conv = nn.Conv2d(c1, 1, kernel_size=1, bias=False)
        # Weight initialized to [0..c1-1] — will be overwritten by checkpoint
        self.conv.weight = mx.arange(c1, dtype=mx.float32).reshape(1, 1, 1, c1)

    def __call__(self, x: mx.array) -> mx.array:
        """x: (B, anchors, 4*reg_max) → (B, anchors, 4)"""
        B, A, _ = x.shape
        x = x.reshape(B * A, 4, self.c1)
        x = mx.softmax(x, axis=-1)
        weights = mx.arange(self.c1, dtype=mx.float32)
        x = (x * weights).sum(axis=-1)
        return x.reshape(B, A, 4)


class Detect(nn.Module):
    """YOLO11 anchor-free detection head.

    Regression branch: Conv → Conv → Conv2d (standard)
    Classification branch: DWConv+Conv → DWConv+Conv → Conv2d (DW-separable)
    """

    def __init__(self, nc: int = 1, ch: tuple[int, ...] = (256, 512, 512)):
        super().__init__()
        self.nc = nc
        self.nl = len(ch)
        self.reg_max = 16
        self.no = nc + self.reg_max * 4

        c2 = max(16, ch[0] // 4, self.reg_max * 4)  # 64
        c3 = max(ch[0], min(nc, 100))  # 256

        # Regression branch: Conv(ch→c2, 3) + Conv(c2→c2, 3) + Conv2d(c2→64, 1)
        self.cv2 = [
            [Conv(c, c2, 3), Conv(c2, c2, 3), nn.Conv2d(c2, self.reg_max * 4, 1)]
            for c in ch
        ]

        # Classification branch (DW-separable):
        # [DWConv(ch,3)+Conv(ch→c3,1)] + [DWConv(c3,3)+Conv(c3→c3,1)] + Conv2d(c3→nc,1)
        self.cv3 = [
            [
                [Conv(c, c, 3, g=c), Conv(c, c3, 1)],       # DW-sep pair 1
                [Conv(c3, c3, 3, g=c3), Conv(c3, c3, 1)],   # DW-sep pair 2
                nn.Conv2d(c3, nc, 1),                         # Final
            ]
            for c in ch
        ]

        self.dfl = DFL(self.reg_max)
        self._strides = [8.0, 16.0, 32.0]

    def __call__(self, feats: List[mx.array]) -> mx.array:
        """feats: [P3, P4, P5] in NHWC → (B, total_anchors, 4+nc)"""
        all_boxes = []
        all_cls = []

        for i, feat in enumerate(feats):
            # Regression branch
            reg = feat
            for layer in self.cv2[i]:
                reg = layer(reg)

            # Classification branch (nested DW-sep)
            cls = feat
            for pair in self.cv3[i][:2]:  # Two DW-sep pairs
                for layer in pair:
                    cls = layer(cls)
            cls = self.cv3[i][2](cls)  # Final Conv2d

            B, H, W, _ = feat.shape

            reg = reg.reshape(B, H * W, self.reg_max * 4)
            cls = cls.reshape(B, H * W, self.nc)

            # DFL decode
            dist = self.dfl(reg)  # (B, H*W, 4) distances

            # Anchor grid
            stride = self._strides[i]
            gy, gx = mx.meshgrid(
                mx.arange(H, dtype=mx.float32) + 0.5,
                mx.arange(W, dtype=mx.float32) + 0.5,
                indexing="ij",
            )
            grid = mx.stack([gx.reshape(-1), gy.reshape(-1)], axis=-1)

            # dist2bbox: (lt, rb) → (x1, y1, x2, y2)
            lt = dist[..., :2]
            rb = dist[..., 2:]
            x1y1 = (grid[None] - lt) * stride
            x2y2 = (grid[None] + rb) * stride
            boxes = mx.concatenate([x1y1, x2y2], axis=-1)

            all_boxes.append(boxes)
            all_cls.append(mx.sigmoid(cls))

        boxes = mx.concatenate(all_boxes, axis=1)
        scores = mx.concatenate(all_cls, axis=1)
        return mx.concatenate([boxes, scores], axis=-1)


# ---------------------------------------------------------------------------
# Full YOLO11m model — flat sequential with ultralytics layer numbering
# ---------------------------------------------------------------------------

def _upsample_2x(x: mx.array, target_hw: Tuple[int, int]) -> mx.array:
    """Nearest-neighbor 2x upsample (NHWC)."""
    tH, tW = target_hw
    x = mx.repeat(x, repeats=2, axis=1)[:, :tH]
    x = mx.repeat(x, repeats=2, axis=2)[:, :, :tW]
    return x


class YOLO11mModel(nn.Module):
    """Complete YOLO11m detection model.

    Uses ultralytics layer numbering so weight keys map directly:
    model.N.rest → backbone_N.rest / neck_N.rest / head.rest
    """

    def __init__(self, nc: int = 1):
        super().__init__()
        self.nc = nc

        # ── Backbone (layers 0-10) ──
        self.backbone_0 = Conv(3, 64, 3, 2)
        self.backbone_1 = Conv(64, 128, 3, 2)
        self.backbone_2 = C3k2(128, 256, n=1, e=0.25, shortcut=False)
        self.backbone_3 = Conv(256, 256, 3, 2)
        self.backbone_4 = C3k2(256, 512, n=1, e=0.25, shortcut=False)
        self.backbone_5 = Conv(512, 512, 3, 2)
        self.backbone_6 = C3k2(512, 512, n=1, e=0.5, shortcut=True)
        self.backbone_7 = Conv(512, 512, 3, 2)
        self.backbone_8 = C3k2(512, 512, n=1, e=0.5, shortcut=True)
        self.backbone_9 = SPPF(512, 512, 5)
        self.backbone_10 = C2PSA(512, 512, n=1, e=0.5)

        # ── Neck (layers 13,16,17,19,20,22) ──
        self.neck_13 = C3k2(1024, 512, n=1, e=0.5, shortcut=False)
        self.neck_16 = C3k2(1024, 256, n=1, e=0.5, shortcut=False)
        self.neck_17 = Conv(256, 256, 3, 2)
        self.neck_19 = C3k2(768, 512, n=1, e=0.5, shortcut=False)
        self.neck_20 = Conv(512, 512, 3, 2)
        self.neck_22 = C3k2(1024, 512, n=1, e=0.5, shortcut=True)

        # ── Head (layer 23) ──
        self.head = Detect(nc, ch=(256, 512, 512))

    def __call__(self, x: mx.array) -> mx.array:
        """x: (B, H, W, 3) float32 [0,1] → (B, 8400, 4+nc)"""
        # Backbone
        x = self.backbone_0(x)
        x = self.backbone_1(x)
        x = self.backbone_2(x)
        x = self.backbone_3(x)
        p3 = self.backbone_4(x)       # /8, 512ch
        x = self.backbone_5(p3)
        p4 = self.backbone_6(x)       # /16, 512ch
        x = self.backbone_7(p4)
        x = self.backbone_8(x)        # /32, 512ch
        x = self.backbone_9(x)
        p5 = self.backbone_10(x)      # /32, 512ch

        # Neck — top-down
        up5 = _upsample_2x(p5, p4.shape[1:3])
        p4_prime = self.neck_13(mx.concatenate([up5, p4], axis=-1))

        up4 = _upsample_2x(p4_prime, p3.shape[1:3])
        p3_out = self.neck_16(mx.concatenate([up4, p3], axis=-1))

        # Neck — bottom-up
        d3 = self.neck_17(p3_out)
        p4_out = self.neck_19(mx.concatenate([d3, p4_prime], axis=-1))

        d4 = self.neck_20(p4_out)
        p5_out = self.neck_22(mx.concatenate([d4, p5], axis=-1))

        # Head
        return self.head([p3_out, p4_out, p5_out])
