"""Topspin Court — pretty perspective renderer (PIL). Used for videos / figures."""
from __future__ import annotations

import math
import numpy as np
from PIL import Image, ImageDraw

from .court import TABLE_L, HALF_W, NET_X, NET_H, FLOOR_Z, BALL_R, X_RACKET, RACKET_R

W, H = 640, 360
FOV = 55.0

CAM = np.array([5.4, 0.0, 2.15])
TARGET = np.array([1.25, 0.0, 0.20])

_fwd = TARGET - CAM
_fwd = _fwd / np.linalg.norm(_fwd)
_right = np.cross(_fwd, np.array([0.0, 0.0, 1.0]))
_right = _right / np.linalg.norm(_right)
_up = np.cross(_right, _fwd)

FOCAL = (W / 2) / math.tan(math.radians(FOV / 2))


def project(pts):
    """pts (..., 3) -> (pixel_xy (..., 2), depth (...))"""
    pts = np.asarray(pts, dtype=np.float64)
    rel = pts - CAM
    xc = rel @ _right
    yc = rel @ _up
    zc = rel @ _fwd
    zc_safe = np.maximum(zc, 1e-3)
    u = W / 2 + FOCAL * xc / zc_safe
    v = H / 2 - FOCAL * yc / zc_safe
    return np.stack([u, v], axis=-1), zc


def _poly(draw, pts3, fill=None, outline=None, width=1):
    uv, _ = project(np.asarray(pts3))
    draw.polygon([tuple(p) for p in uv], fill=fill, outline=outline, width=width)


def render(state, trail=None, hud=None):
    """state: dict with x,y,z,ry,rz + optional. Returns HxWx3 uint8."""
    img = Image.new("RGB", (W, H), (12, 16, 26))
    d = ImageDraw.Draw(img, "RGBA")

    # ----- floor
    fy = 4.0
    _poly(d, [(-1.5, -fy, FLOOR_Z), (7.0, -fy, FLOOR_Z), (7.0, fy, FLOOR_Z), (-1.5, fy, FLOOR_Z)],
          fill=(24, 34, 48))

    # ----- table body (thickness) + top
    th = 0.035
    _poly(d, [(0, -HALF_W, 0), (TABLE_L, -HALF_W, 0), (TABLE_L, -HALF_W, -th), (0, -HALF_W, -th)],
          fill=(150, 120, 60))
    _poly(d, [(0, HALF_W, 0), (TABLE_L, HALF_W, 0), (TABLE_L, HALF_W, -th), (0, HALF_W, -th)],
          fill=(120, 95, 45))
    _poly(d, [(0, -HALF_W, 0), (TABLE_L, -HALF_W, 0), (TABLE_L, HALF_W, 0), (0, HALF_W, 0)],
          fill=(27, 86, 173))
    # white border + centre line
    border = [(0, -HALF_W, 0), (TABLE_L, -HALF_W, 0), (TABLE_L, HALF_W, 0), (0, HALF_W, 0), (0, -HALF_W, 0)]
    uv, _ = project(np.array(border))
    d.line([tuple(p) for p in uv], fill=(235, 240, 250), width=3)
    uv, _ = project(np.array([(0, 0, 0), (TABLE_L, 0, 0)]))
    d.line([tuple(p) for p in uv], fill=(235, 240, 250), width=2)

    # ----- net
    net_quad = [(NET_X, -HALF_W, 0), (NET_X, HALF_W, 0), (NET_X, HALF_W, NET_H), (NET_X, -HALF_W, NET_H)]
    _poly(d, net_quad, fill=(220, 230, 240, 90))
    uv, _ = project(np.array([(NET_X, -HALF_W, NET_H), (NET_X, HALF_W, NET_H)]))
    d.line([tuple(p) for p in uv], fill=(245, 248, 255), width=3)

    # ----- ball trail
    if trail:
        n = len(trail)
        for i, p in enumerate(trail):
            upd, zc = project(np.array([p]))
            r = max(1.0, FOCAL * BALL_R * (0.35 + 0.65 * (i + 1) / n) / max(zc[0], 0.1))
            alpha = int(30 + 110 * (i + 1) / n)
            col = (255, 156, 60, alpha)
            d.ellipse([upd[0, 0] - r, upd[0, 1] - r, upd[0, 0] + r, upd[0, 1] + r], fill=col)

    # ----- ball shadow on table
    if 0 <= state["x"] <= TABLE_L and abs(state["y"]) <= HALF_W:
        upd, zc = project(np.array([[state["x"], state["y"], 0.0]]))
        r = max(1.0, FOCAL * BALL_R / max(zc[0], 0.1))
        d.ellipse([upd[0, 0] - r, upd[0, 1] - r, upd[0, 0] + r, upd[0, 1] + r], fill=(0, 0, 0, 90))

    # ----- ball
    upd, zc = project(np.array([[state["x"], state["y"], state["z"]]]))
    r = max(2.0, FOCAL * BALL_R / max(zc[0], 0.1))
    d.ellipse([upd[0, 0] - r, upd[0, 1] - r, upd[0, 0] + r, upd[0, 1] + r],
              fill=(255, 150, 30), outline=(255, 230, 180), width=1)

    # ----- racket (disc in the plane x = X_RACKET)
    th = np.linspace(0, 2 * math.pi, 28)
    ring = np.stack([np.full_like(th, X_RACKET),
                     state["ry"] + RACKET_R * np.cos(th),
                     state["rz"] + RACKET_R * np.sin(th)], axis=-1)
    uv, _ = project(ring)
    d.polygon([tuple(p) for p in uv], fill=(210, 48, 48), outline=(255, 215, 215))
    # handle
    uv, _ = project(np.array([[X_RACKET, state["ry"], state["rz"] - RACKET_R],
                              [X_RACKET, state["ry"], state["rz"] - RACKET_R - 0.10]]))
    d.line([tuple(uv[0]), tuple(uv[1])], fill=(120, 70, 40), width=5)

    # ----- hud
    if hud:
        try:
            from PIL import ImageFont
            font = ImageFont.load_default(size=16)
        except Exception:
            font = None
        d.text((10, 8), hud, fill=(235, 240, 250), font=font)

    return np.asarray(img, dtype=np.uint8)
