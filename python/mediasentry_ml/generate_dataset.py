"""Generates the synthetic MediaSentry training image dataset.

Every image is rendered procedurally; nothing is downloaded. Labels come from the generation
parameters only, never from feature values. See docs/DATASET.md for the full description.

Usage:
    python -m mediasentry_ml.generate_dataset --out data/dataset --scenes 270 --seed 20261117
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import math
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

from .common import CLASSES, write_json

GENERATOR_VERSION = "dataset/2"

FAMILIES = ["gradient", "geometric", "text", "texture", "shapes", "natural", "urban", "indoor", "foliage"]

# ---- Severity ranges (documented in docs/DATASET.md; a test asserts the gaps) ---------------
USABLE_GAIN = (0.90, 1.10)          # brightness jitter
USABLE_GAMMA = (0.92, 1.08)
USABLE_BLUR_SIGMA = (0.0, 0.45)     # px at 640 px width; below 0.15 no blur is applied
SCENE_TARGET_MEAN = (0.42, 0.56)    # mean luma of the clean scene

BLUR_GAUSSIAN_SIGMA = (2.0, 8.0)    # px
BLUR_BOX_SIZE = (7, 25)             # px, odd
BLUR_MOTION_LENGTH = (11, 37)       # px, odd

UNDEREXPOSED_TARGET_MEAN = (0.06, 0.20)  # mean luma after darkening
UNDEREXPOSED_GAMMA = (1.0, 2.0)

OVEREXPOSED_GAIN = (2.2, 5.0)
OVEREXPOSED_OFFSET = (0.05, 0.30)

BLACK_GAIN = (0.0, 0.02)            # residual scene content
BLACK_OFFSET = (0.0, 4.0 / 255.0)
BLACK_NOISE_SIGMA = (0.0, 1.2 / 255.0)

NOISE_SIGMA = (0.0, 2.5 / 255.0)    # sensor-like noise applied to every class
JPEG_QUALITY = (70, 96)
JPEG_PROBABILITY = 0.8

VARIANTS_PER_CLASS = 4

# ---- Hard set (pre-registered in docs/PREREGISTRATION_V2.md; evaluation only) ---------------
# Severities outside the training ranges but on the correct side of every class boundary.
HARD_USABLE_GAIN = ((0.85, 0.90), (1.10, 1.15))     # one of the two intervals, chosen at random
HARD_USABLE_GAMMA = ((0.88, 0.92), (1.08, 1.12))
HARD_USABLE_BLUR_SIGMA = (0.45, 0.60)
HARD_BLUR_GAUSSIAN_SIGMA = (1.0, 2.0)
HARD_BLUR_BOX_SIZES = (3, 5)
HARD_BLUR_MOTION_LENGTH = (5, 9)                    # odd
HARD_UNDEREXPOSED_TARGET_MEAN = (0.20, 0.28)
HARD_OVEREXPOSED_GAIN = (1.6, 2.2)
HARD_OVEREXPOSED_OFFSET = (0.0, 0.05)
HARD_BLACK_GAIN = (0.02, 0.035)
HARD_BLACK_OFFSET = (4.0 / 255.0, 6.0 / 255.0)

_WORDS = [
    "MEDIA", "SENTRY", "FRAME", "QUALITY", "ANALYSIS", "SIGNAL", "0123456789", "PIXEL", "LUMA",
    "CODEC", "The quick brown fox", "jumps over the lazy dog", "Lorem ipsum dolor", "sit amet",
    "consectetur", "abcdefghijklmnopqrstuvwxyz", "ABCDEFGHIJKLM", "42.195 km", "2026-11-17",
]


def _rng(*key: int) -> np.random.Generator:
    return np.random.default_rng([int(k) for k in key])


def _color(rng: np.random.Generator, lo: float = 0.1, hi: float = 0.9) -> tuple[int, int, int]:
    """Random 8-bit BGR colour with every channel in [lo, hi] (given as fractions of 255)."""
    return tuple(int(round(255.0 * float(v))) for v in rng.uniform(lo, hi, size=3))


def _u8(img: np.ndarray) -> np.ndarray:
    """Float BGR in [0, 1] -> uint8. Drawing (lines, text, shapes) is done on 8-bit images."""
    return np.clip(np.rint(img * 255.0), 0, 255).astype(np.uint8)


def _luma(img: np.ndarray) -> np.ndarray:
    # BGR float image -> BT.601 luma, the same weights cv::cvtColor(BGR2GRAY) uses.
    return 0.114 * img[..., 0] + 0.587 * img[..., 1] + 0.299 * img[..., 2]


def _gradient_base(rng: np.random.Generator, h: int, w: int, lo: float = 0.25, hi: float = 0.75) -> np.ndarray:
    """Smooth two-colour gradient at a random angle."""
    angle = rng.uniform(0, 2 * math.pi)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    t = (xx * math.cos(angle) + yy * math.sin(angle))
    t = (t - t.min()) / max(1e-6, float(t.max() - t.min()))
    c0 = rng.uniform(lo, hi, size=3).astype(np.float32)
    c1 = rng.uniform(lo, hi, size=3).astype(np.float32)
    return c0[None, None, :] * (1 - t[..., None]) + c1[None, None, :] * t[..., None]


def _add_detail(rng: np.random.Generator, img: np.ndarray, amount: int) -> None:
    """Fine lines, dots and small text so that blur is always visible."""
    h, w = img.shape[:2]
    for _ in range(amount):
        kind = rng.integers(0, 3)
        color = _color(rng, 0.0, 0.3) if rng.random() < 0.5 else _color(rng, 0.7, 1.0)
        if kind == 0:
            p0 = (int(rng.integers(0, w)), int(rng.integers(0, h)))
            p1 = (int(rng.integers(0, w)), int(rng.integers(0, h)))
            cv2.line(img, p0, p1, color, 1, cv2.LINE_AA)
        elif kind == 1:
            c = (int(rng.integers(0, w)), int(rng.integers(0, h)))
            cv2.circle(img, c, int(rng.integers(1, 4)), color, -1, cv2.LINE_AA)
        else:
            word = _WORDS[int(rng.integers(0, len(_WORDS)))]
            org = (int(rng.integers(0, max(1, w - 80))), int(rng.integers(12, h)))
            cv2.putText(img, word, org, cv2.FONT_HERSHEY_SIMPLEX, float(rng.uniform(0.35, 0.7)), color, 1, cv2.LINE_AA)


def _scene_gradient(rng: np.random.Generator, h: int, w: int) -> np.ndarray:
    img = _u8(_gradient_base(rng, h, w))
    _add_detail(rng, img, int(rng.integers(90, 160)))
    return img


def _scene_geometric(rng: np.random.Generator, h: int, w: int) -> np.ndarray:
    img = _u8(_gradient_base(rng, h, w, 0.35, 0.65))
    kind = int(rng.integers(0, 4))
    c0, c1 = _color(rng, 0.1, 0.45), _color(rng, 0.55, 0.9)
    if kind == 0:  # checkerboard
        cell = int(rng.integers(8, 40))
        yy, xx = np.mgrid[0:h, 0:w]
        mask = ((xx // cell + yy // cell) % 2).astype(bool)
        img[mask] = c0
        img[~mask] = c1
    elif kind == 1:  # stripes at an angle
        period = float(rng.uniform(8, 48))
        angle = rng.uniform(0, math.pi)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        phase = (xx * math.cos(angle) + yy * math.sin(angle)) / period
        mask = (np.floor(phase) % 2).astype(bool)
        img[mask] = c0
        img[~mask] = c1
    elif kind == 2:  # concentric rings
        cx, cy = rng.uniform(0.3, 0.7) * w, rng.uniform(0.3, 0.7) * h
        period = float(rng.uniform(10, 40))
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        r = np.hypot(xx - cx, yy - cy) / period
        mask = (np.floor(r) % 2).astype(bool)
        img[mask] = c0
        img[~mask] = c1
    else:  # polygons and grid lines
        for _ in range(int(rng.integers(12, 30))):
            n = int(rng.integers(3, 7))
            center = rng.uniform([0, 0], [w, h])
            radius = rng.uniform(15, 90)
            angles = np.sort(rng.uniform(0, 2 * math.pi, size=n))
            pts = np.stack([center[0] + radius * np.cos(angles), center[1] + radius * np.sin(angles)], axis=1)
            cv2.fillPoly(img, [pts.astype(np.int32)], _color(rng), cv2.LINE_AA)
            cv2.polylines(img, [pts.astype(np.int32)], True, _color(rng, 0.0, 0.25), 1, cv2.LINE_AA)
        step = int(rng.integers(24, 64))
        for x in range(step // 2, w, step):
            cv2.line(img, (x, 0), (x, h - 1), _color(rng, 0.0, 0.3), 1)
        for y in range(step // 2, h, step):
            cv2.line(img, (0, y), (w - 1, y), _color(rng, 0.0, 0.3), 1)
    _add_detail(rng, img, int(rng.integers(10, 40)))
    return img


def _scene_text(rng: np.random.Generator, h: int, w: int) -> np.ndarray:
    dark_on_light = rng.random() < 0.6
    base = rng.uniform(0.62, 0.8) if dark_on_light else rng.uniform(0.2, 0.36)
    img = _u8(np.full((h, w, 3), base, dtype=np.float32) + (_gradient_base(rng, h, w, 0.0, 0.12) - 0.06))
    y = int(rng.integers(14, 30))
    while y < h - 4:
        scale = float(rng.uniform(0.4, 1.1))
        thickness = 2 if scale > 0.85 else 1
        x = int(rng.integers(4, 30))
        ink = _color(rng, 0.02, 0.25) if dark_on_light else _color(rng, 0.78, 0.98)
        while x < w - 20:
            word = _WORDS[int(rng.integers(0, len(_WORDS)))]
            (tw, _th), _ = cv2.getTextSize(word, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
            cv2.putText(img, word, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, ink, thickness, cv2.LINE_AA)
            x += tw + int(rng.integers(8, 24))
        y += int(22 * scale) + int(rng.integers(8, 18))
    # A few blocks so exposure is not bimodal only.
    for _ in range(int(rng.integers(3, 9))):
        x0, y0 = int(rng.integers(0, w - 40)), int(rng.integers(0, h - 30))
        cv2.rectangle(img, (x0, y0), (x0 + int(rng.integers(20, 110)), y0 + int(rng.integers(10, 50))),
                      _color(rng, 0.2, 0.8), -1)
    return img


def _band_noise(rng: np.random.Generator, h: int, w: int, octaves: list[tuple[int, float]]) -> np.ndarray:
    """Sum of random fields at several scales (value noise), zero mean, roughly unit range."""
    out = np.zeros((h, w), dtype=np.float32)
    for cell, weight in octaves:
        gh, gw = max(2, h // cell + 2), max(2, w // cell + 2)
        grid = rng.standard_normal((gh, gw)).astype(np.float32)
        out += weight * cv2.resize(grid, (w, h), interpolation=cv2.INTER_CUBIC)
    return out / max(1e-6, float(np.abs(out).max()))


def _scene_texture(rng: np.random.Generator, h: int, w: int) -> np.ndarray:
    fine = int(rng.integers(2, 5))
    field = _band_noise(rng, h, w, [(48, 0.6), (12, 0.5), (fine, float(rng.uniform(0.4, 0.8)))])
    tint0 = rng.uniform(0.15, 0.5, size=3).astype(np.float32)
    tint1 = rng.uniform(0.5, 0.9, size=3).astype(np.float32)
    t = np.clip(0.5 + 0.5 * field, 0, 1)[..., None]
    img = _u8(tint0[None, None, :] * (1 - t) + tint1[None, None, :] * t)
    # Structural elements: cracks / fibres.
    for _ in range(int(rng.integers(15, 50))):
        pts = np.cumsum(rng.normal(0, 12, size=(int(rng.integers(3, 8)), 2)), axis=0) + rng.uniform([0, 0], [w, h])
        cv2.polylines(img, [pts.astype(np.int32)], False, _color(rng, 0.0, 0.35), 1, cv2.LINE_AA)
    return img


def _scene_shapes(rng: np.random.Generator, h: int, w: int) -> np.ndarray:
    img = _u8(_gradient_base(rng, h, w, 0.3, 0.7))
    for _ in range(int(rng.integers(40, 90))):
        fill = _color(rng, 0.1, 0.9)
        outline = _color(rng, 0.0, 0.3)
        x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
        a, b = int(rng.integers(8, 70)), int(rng.integers(8, 55))
        kind = int(rng.integers(0, 3))
        if kind == 0:
            cv2.rectangle(img, (x - a, y - b), (x + a, y + b), fill, -1)
            cv2.rectangle(img, (x - a, y - b), (x + a, y + b), outline, 1)
        elif kind == 1:
            cv2.circle(img, (x, y), a, fill, -1, cv2.LINE_AA)
            cv2.circle(img, (x, y), a, outline, 1, cv2.LINE_AA)
        else:
            angle = float(rng.uniform(0, 180))
            cv2.ellipse(img, (x, y), (a, b), angle, 0, 360, fill, -1, cv2.LINE_AA)
            cv2.ellipse(img, (x, y), (a, b), angle, 0, 360, outline, 1, cv2.LINE_AA)
    _add_detail(rng, img, int(rng.integers(20, 60)))
    return img.astype(np.float32) / 255.0 + 0.03 * _band_noise(rng, h, w, [(3, 1.0)])[..., None]


def _scene_natural(rng: np.random.Generator, h: int, w: int) -> np.ndarray:
    img = np.zeros((h, w, 3), dtype=np.float32)
    horizon = int(rng.uniform(0.35, 0.6) * h)
    sky_top = np.array([rng.uniform(0.6, 0.9), rng.uniform(0.45, 0.7), rng.uniform(0.25, 0.5)], dtype=np.float32)
    sky_low = np.array([rng.uniform(0.75, 0.95), rng.uniform(0.7, 0.9), rng.uniform(0.6, 0.85)], dtype=np.float32)
    for y in range(horizon):
        a = y / max(1, horizon - 1)
        img[y, :, :] = sky_top * (1 - a) + sky_low * a
    # Clouds.
    clouds = np.clip(_band_noise(rng, h, w, [(60, 1.0), (20, 0.5)]), 0, 1)[..., None]
    img[:horizon] = img[:horizon] * (1 - 0.5 * clouds[:horizon]) + 0.5 * clouds[:horizon]
    # Ground with texture (float math), then switch to 8-bit for drawing.
    ground = np.array([rng.uniform(0.15, 0.35), rng.uniform(0.35, 0.6), rng.uniform(0.25, 0.5)], dtype=np.float32)
    grass = _band_noise(rng, h, w, [(24, 0.5), (3, 0.8)])
    ground_start = horizon + int(0.08 * h)
    img[ground_start:] = ground[None, None, :] * (1.0 + 0.45 * grass[ground_start:, :, None])
    img[horizon:ground_start] = ground[None, None, :] * 0.8
    img = _u8(img)
    # Mountain ridges.
    for layer in range(int(rng.integers(2, 4))):
        base = horizon - int(rng.uniform(0.02, 0.2) * h) + layer * int(0.04 * h)
        xs = np.arange(0, w + 16, 16)
        ys = base + np.cumsum(rng.normal(0, 7, size=xs.size)).astype(np.int32)
        pts = np.concatenate([np.stack([xs, ys], axis=1), [[w, h], [0, h]]]).astype(np.int32)
        shade = 255.0 * rng.uniform(0.2, 0.5)
        ridge = (int(shade * rng.uniform(0.8, 1.1)), int(shade), int(shade * rng.uniform(0.7, 1.0)))
        # Ridges only cover the band above the textured ground.
        band = img[:ground_start]
        cv2.fillPoly(band, [pts], ridge, cv2.LINE_AA)
    # Trees: trunks and blobs of foliage.
    for _ in range(int(rng.integers(6, 18))):
        x = int(rng.integers(0, w))
        base_y = int(rng.integers(ground_start, h))
        height = int(rng.uniform(0.12, 0.4) * h)
        cv2.line(img, (x, base_y), (x, base_y - height), (26, 38, 51), int(rng.integers(2, 5)), cv2.LINE_AA)
        for _ in range(int(rng.integers(4, 9))):
            c = (x + int(rng.normal(0, 14)), base_y - height + int(rng.normal(0, 12)))
            leaf = (int(rng.uniform(13, 64)), int(rng.uniform(76, 153)), int(rng.uniform(26, 76)))
            cv2.circle(img, c, int(rng.integers(6, 18)), leaf, -1, cv2.LINE_AA)
    # Fences / wires / small details.
    _add_detail(rng, img, int(rng.integers(25, 60)))
    return img


def _scene_urban(rng: np.random.Generator, h: int, w: int) -> np.ndarray:
    """Building facades with window grids, signs and a sky band."""
    img = _u8(_gradient_base(rng, h, w, 0.45, 0.8))
    x = int(rng.integers(-20, 10))
    while x < w:
        bw = int(rng.integers(70, 190))
        top = int(rng.integers(h // 10, h // 2))
        wall = _color(rng, 0.25, 0.75)
        cv2.rectangle(img, (x, top), (x + bw, h), wall, -1)
        cw, ch = int(rng.integers(8, 18)), int(rng.integers(10, 22))
        gx, gy = cw + int(rng.integers(4, 10)), ch + int(rng.integers(5, 12))
        lit = rng.uniform(0.2, 0.7)
        for yy in range(top + 8, h - ch, gy):
            for xx in range(x + 6, x + bw - cw, gx):
                c = _color(rng, 0.6, 0.95) if rng.random() < lit else _color(rng, 0.05, 0.3)
                cv2.rectangle(img, (xx, yy), (xx + cw, yy + ch), c, -1)
                cv2.rectangle(img, (xx, yy), (xx + cw, yy + ch), (20, 20, 20), 1)
        if rng.random() < 0.6:
            sx, sy = x + int(rng.integers(5, max(6, bw - 60))), top + int(rng.integers(5, 40))
            cv2.rectangle(img, (sx, sy), (sx + 55, sy + 18), _color(rng, 0.1, 0.9), -1)
            cv2.putText(img, _WORDS[int(rng.integers(0, len(_WORDS)))][:6], (sx + 3, sy + 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, _color(rng, 0.0, 1.0), 1, cv2.LINE_AA)
        x += bw + int(rng.integers(0, 15))
    _add_detail(rng, img, int(rng.integers(20, 50)))
    return img


def _scene_indoor(rng: np.random.Generator, h: int, w: int) -> np.ndarray:
    """Room: two walls and a floor with soft lighting, furniture blocks, framed pictures."""
    base = _gradient_base(rng, h, w, 0.35, 0.7)
    # Soft light falloff from a random point.
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    lx, ly = rng.uniform(0, w), rng.uniform(0, h / 2)
    light = 1.0 - 0.45 * np.clip(np.hypot(xx - lx, yy - ly) / (0.9 * w), 0, 1)
    img = _u8(base * light[..., None])
    corner = int(rng.integers(w // 3, 2 * w // 3))
    floor = int(rng.integers(int(h * 0.6), int(h * 0.8)))
    cv2.line(img, (corner, 0), (corner, floor), _color(rng, 0.1, 0.4), 2, cv2.LINE_AA)
    cv2.rectangle(img, (0, floor), (w, h), _color(rng, 0.2, 0.6), -1)
    for k in range(0, w, int(rng.integers(18, 40))):  # floor boards
        cv2.line(img, (k, floor), (k + int(rng.integers(-30, 30)), h), _color(rng, 0.1, 0.4), 1, cv2.LINE_AA)
    for _ in range(int(rng.integers(2, 5))):  # framed pictures with fine content
        fx, fy = int(rng.integers(10, w - 90)), int(rng.integers(10, max(11, floor - 80)))
        fw, fh = int(rng.integers(40, 90)), int(rng.integers(30, 70))
        cv2.rectangle(img, (fx, fy), (fx + fw, fy + fh), _color(rng, 0.05, 0.3), 3)
        inner = img[fy + 3:fy + fh - 3, fx + 3:fx + fw - 3]
        if inner.size:
            noise = rng.integers(0, 256, size=inner.shape[:2], dtype=np.uint8)
            inner[...] = cv2.cvtColor(cv2.GaussianBlur(noise, (0, 0), 1.0), cv2.COLOR_GRAY2BGR)
    for _ in range(int(rng.integers(3, 7))):  # furniture
        bx, bw = int(rng.integers(0, w - 60)), int(rng.integers(40, 160))
        bh = int(rng.integers(30, 120))
        top = max(0, floor - bh + int(rng.integers(0, 40)))
        cv2.rectangle(img, (bx, top), (bx + bw, min(h - 1, top + bh)), _color(rng, 0.15, 0.7), -1)
        cv2.rectangle(img, (bx, top), (bx + bw, min(h - 1, top + bh)), _color(rng, 0.0, 0.25), 1)
    _add_detail(rng, img, int(rng.integers(30, 70)))
    return img


def _scene_foliage(rng: np.random.Generator, h: int, w: int) -> np.ndarray:
    """Dense organic strokes and leaf-like ellipses over a green-brown base."""
    field = _band_noise(rng, h, w, [(40, 0.7), (10, 0.4)])
    t = np.clip(0.5 + 0.5 * field, 0, 1)[..., None]
    dark = np.array([rng.uniform(0.05, 0.2), rng.uniform(0.2, 0.4), rng.uniform(0.05, 0.2)], np.float32)
    light = np.array([rng.uniform(0.2, 0.45), rng.uniform(0.5, 0.8), rng.uniform(0.3, 0.6)], np.float32)
    img = _u8(dark[None, None, :] * (1 - t) + light[None, None, :] * t)
    for _ in range(int(rng.integers(250, 500))):
        c = (int(rng.integers(0, w)), int(rng.integers(0, h)))
        axes = (int(rng.integers(3, 14)), int(rng.integers(2, 7)))
        g = float(rng.uniform(0.25, 0.9))
        col = (int(255 * g * rng.uniform(0.2, 0.6)), int(255 * g), int(255 * g * rng.uniform(0.2, 0.7)))
        cv2.ellipse(img, c, axes, float(rng.uniform(0, 180)), 0, 360, col, -1, cv2.LINE_AA)
        if rng.random() < 0.3:
            cv2.ellipse(img, c, axes, float(rng.uniform(0, 180)), 0, 360, (10, 40, 10), 1, cv2.LINE_AA)
    for _ in range(int(rng.integers(10, 30))):  # twigs
        pts = np.cumsum(rng.normal(0, 10, size=(int(rng.integers(4, 9)), 2)), axis=0) + rng.uniform([0, 0], [w, h])
        cv2.polylines(img, [pts.astype(np.int32)], False, _color(rng, 0.05, 0.3), 1, cv2.LINE_AA)
    return img


_SCENE_BUILDERS = {
    "gradient": _scene_gradient,
    "geometric": _scene_geometric,
    "text": _scene_text,
    "texture": _scene_texture,
    "shapes": _scene_shapes,
    "natural": _scene_natural,
    "urban": _scene_urban,
    "indoor": _scene_indoor,
    "foliage": _scene_foliage,
}


def render_scene(family: str, seed: int, scene_index: int, height: int, width: int) -> np.ndarray:
    """Renders the clean source scene as float32 BGR in [0, 1] with mid-range exposure."""
    rng = _rng(seed, scene_index, 1)
    img = _SCENE_BUILDERS[family](rng, height, width)
    img = img.astype(np.float32) / 255.0 if img.dtype == np.uint8 else img.astype(np.float32)
    img = np.clip(img, 0.0, 1.0)
    # Normalize exposure and guarantee some global contrast.
    luma = _luma(img)
    std = float(luma.std())
    if std < 0.12:
        mean = float(luma.mean())
        img = np.clip((img - mean) * (0.12 / max(std, 1e-3)) + mean, 0.0, 1.0)
    target = float(rng.uniform(*SCENE_TARGET_MEAN))
    for _ in range(3):  # clipping changes the mean slightly; iterate
        mean = float(_luma(img).mean())
        img = np.clip(img * (target / max(mean, 1e-3)), 0.0, 1.0)
    return img


# ---- Degradations ---------------------------------------------------------------------------

def _lerp(bounds: tuple[float, float], s: float) -> float:
    return bounds[0] + (bounds[1] - bounds[0]) * s


def _odd(v: float) -> int:
    k = int(round(v))
    return k if k % 2 == 1 else k + 1


def make_usable(img: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, str, float]:
    gain = float(rng.uniform(*USABLE_GAIN))
    gamma = float(rng.uniform(*USABLE_GAMMA))
    out = np.clip(np.power(img, gamma) * gain, 0.0, 1.0)
    sigma = float(rng.uniform(*USABLE_BLUR_SIGMA))
    if sigma >= 0.15:
        out = cv2.GaussianBlur(out, (0, 0), sigma)
    return out, "none", 0.0


def make_blurry(img: np.ndarray, rng: np.random.Generator, s: float) -> tuple[np.ndarray, str, float]:
    kind = ["gaussian", "box", "motion"][int(rng.integers(0, 3))]
    if kind == "gaussian":
        out = cv2.GaussianBlur(img, (0, 0), _lerp(BLUR_GAUSSIAN_SIGMA, s))
    elif kind == "box":
        k = _odd(_lerp(BLUR_BOX_SIZE, s))
        out = cv2.blur(img, (k, k))
    else:
        length = _odd(_lerp(BLUR_MOTION_LENGTH, s))
        kernel = np.zeros((length, length), dtype=np.float32)
        angle = float(rng.uniform(0, math.pi))
        c = (length - 1) / 2.0
        dx, dy = math.cos(angle) * c, math.sin(angle) * c
        k8 = np.zeros((length, length), dtype=np.uint8)
        cv2.line(k8, (int(round(c - dx)), int(round(c - dy))), (int(round(c + dx)), int(round(c + dy))), 255, 1)
        kernel = k8.astype(np.float32)
        kernel /= max(1e-6, float(kernel.sum()))
        out = cv2.filter2D(img, -1, kernel, borderType=cv2.BORDER_REFLECT_101)
    gain = float(rng.uniform(*USABLE_GAIN))
    return np.clip(out * gain, 0.0, 1.0), kind, s


def make_underexposed(img: np.ndarray, rng: np.random.Generator, s: float) -> tuple[np.ndarray, str, float]:
    # s = 0 is the mildest case (mean luma 0.20), s = 1 the darkest (0.06).
    target = _lerp((UNDEREXPOSED_TARGET_MEAN[1], UNDEREXPOSED_TARGET_MEAN[0]), s)
    gamma = float(rng.uniform(*UNDEREXPOSED_GAMMA))
    shaped = np.power(img, gamma)
    mean = float(_luma(shaped).mean())
    return np.clip(shaped * (target / max(mean, 1e-4)), 0.0, 1.0), "gamma_gain", s


def make_overexposed(img: np.ndarray, rng: np.random.Generator, s: float) -> tuple[np.ndarray, str, float]:
    gain = _lerp(OVEREXPOSED_GAIN, s)
    offset = float(rng.uniform(*OVEREXPOSED_OFFSET))
    return np.clip(img * gain + offset, 0.0, 1.0), "gain_clip", s


def make_black(img: np.ndarray, rng: np.random.Generator, s: float) -> tuple[np.ndarray, str, float]:
    if s == 0.0:
        return np.zeros_like(img), "pure_black", s
    gain = float(rng.uniform(*BLACK_GAIN))
    offset = float(rng.uniform(*BLACK_OFFSET))
    return np.clip(img * gain + offset, 0.0, 1.0), "near_black", s


def _pick(rng: np.random.Generator, intervals) -> float:
    lo, hi = intervals[int(rng.integers(0, len(intervals)))]
    return float(rng.uniform(lo, hi))


def make_usable_hard(img, rng):
    gain = _pick(rng, HARD_USABLE_GAIN)
    gamma = _pick(rng, HARD_USABLE_GAMMA)
    out = np.clip(np.power(img, gamma) * gain, 0.0, 1.0)
    out = cv2.GaussianBlur(out, (0, 0), float(rng.uniform(*HARD_USABLE_BLUR_SIGMA)))
    return out, "hard_usable", 0.0


def make_blurry_hard(img, rng, s):
    kind = ["gaussian", "box", "motion"][int(rng.integers(0, 3))]
    if kind == "gaussian":
        out = cv2.GaussianBlur(img, (0, 0), _lerp(HARD_BLUR_GAUSSIAN_SIGMA, s * 0.999))
    elif kind == "box":
        k = HARD_BLUR_BOX_SIZES[0] if s < 0.5 else HARD_BLUR_BOX_SIZES[1]
        out = cv2.blur(img, (k, k))
    else:
        length = min(HARD_BLUR_MOTION_LENGTH[1], _odd(_lerp(HARD_BLUR_MOTION_LENGTH, s)))
        k8 = np.zeros((length, length), dtype=np.uint8)
        angle = float(rng.uniform(0, math.pi))
        c = (length - 1) / 2.0
        dx, dy = math.cos(angle) * c, math.sin(angle) * c
        cv2.line(k8, (int(round(c - dx)), int(round(c - dy))), (int(round(c + dx)), int(round(c + dy))), 255, 1)
        kernel = k8.astype(np.float32)
        kernel /= max(1e-6, float(kernel.sum()))
        out = cv2.filter2D(img, -1, kernel, borderType=cv2.BORDER_REFLECT_101)
    gain = float(rng.uniform(*USABLE_GAIN))
    return np.clip(out * gain, 0.0, 1.0), "hard_" + kind, s


def make_underexposed_hard(img, rng, s):
    # s = 0 the darkest hard case (just above 0.20), s = 1 the mildest (0.28).
    target = _lerp((HARD_UNDEREXPOSED_TARGET_MEAN[0] + 1e-3, HARD_UNDEREXPOSED_TARGET_MEAN[1]), s)
    shaped = np.power(img, float(rng.uniform(*UNDEREXPOSED_GAMMA)))
    mean = float(_luma(shaped).mean())
    return np.clip(shaped * (target / max(mean, 1e-4)), 0.0, 1.0), "hard_gamma_gain", s


def make_overexposed_hard(img, rng, s):
    gain = _lerp(HARD_OVEREXPOSED_GAIN, s * 0.999)
    offset = float(rng.uniform(*HARD_OVEREXPOSED_OFFSET))
    return np.clip(img * gain + offset, 0.0, 1.0), "hard_gain_clip", s


def make_black_hard(img, rng, s):
    gain = _lerp(HARD_BLACK_GAIN, s)
    offset = float(rng.uniform(*HARD_BLACK_OFFSET))
    return np.clip(img * gain + offset, 0.0, 1.0), "hard_near_black", s


def apply_nuisance(img: np.ndarray, rng: np.random.Generator, label: str) -> np.ndarray:
    """Sensor noise and JPEG compression, applied to every class; returns uint8 BGR."""
    out = img
    if label == "black_frame":
        sigma = float(rng.uniform(*BLACK_NOISE_SIGMA))
    else:
        sigma = float(rng.uniform(*NOISE_SIGMA))
    if sigma > 0:
        out = out + rng.normal(0.0, sigma, size=out.shape).astype(np.float32)
    u8 = np.clip(np.rint(out * 255.0), 0, 255).astype(np.uint8)
    if rng.random() < JPEG_PROBABILITY:
        quality = int(rng.integers(JPEG_QUALITY[0], JPEG_QUALITY[1] + 1))
        ok, buf = cv2.imencode(".jpg", u8, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if not ok:
            raise RuntimeError("JPEG encode failed")
        u8 = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return u8


def scene_variants(clean: np.ndarray, seed: int, scene_index: int, variants: int, hard: bool = False):
    """Yields (label, variant_index, defect_kind, severity, variant_seed, uint8 image).

    hard=True uses the pre-registered hard-set ranges (separate random stream).
    """
    for class_index, label in enumerate(CLASSES):
        for v in range(variants):
            variant_seed = (scene_index * 1000 + class_index * 50 + v) + 1 + (500 if hard else 0)
            rng = _rng(seed, scene_index, 3 if hard else 2, class_index, v)
            # Stratified severity: variant v draws from the v-th of `variants` equal buckets.
            s = float((v + rng.uniform(0.0, 1.0)) / variants)
            if hard:
                maker = {"usable": lambda: make_usable_hard(clean, rng),
                         "blurry": lambda: make_blurry_hard(clean, rng, s),
                         "underexposed": lambda: make_underexposed_hard(clean, rng, s),
                         "overexposed": lambda: make_overexposed_hard(clean, rng, s),
                         "black_frame": lambda: make_black_hard(clean, rng, s)}[label]
                img, kind, severity = maker()
                yield label, v, kind, severity, variant_seed, apply_nuisance(img, rng, label)
                continue
            if label == "usable":
                img, kind, severity = make_usable(clean, rng)
            elif label == "blurry":
                img, kind, severity = make_blurry(clean, rng, s)
            elif label == "underexposed":
                img, kind, severity = make_underexposed(clean, rng, s)
            elif label == "overexposed":
                img, kind, severity = make_overexposed(clean, rng, s)
            else:
                img, kind, severity = make_black(clean, rng, 0.0 if v == 0 else s)
            yield label, v, kind, severity, variant_seed, apply_nuisance(img, rng, label)


MANIFEST_COLUMNS = [
    "image_path", "scene_id", "family", "label", "severity", "defect_kind", "seed",
    "generator_version",
]


def generate(out_dir: Path, scenes: int, seed: int, width: int = 640, height: int = 360,
             variants: int = VARIANTS_PER_CLASS, quiet: bool = False, hard: bool = False) -> dict:
    if scenes < len(FAMILIES) * 2:
        raise ValueError(f"need at least {len(FAMILIES) * 2} scenes (2 per family)")
    if width % 2 or height % 2:
        raise ValueError("width and height must be even (the codec round trip encodes 4:2:0)")
    out_dir = Path(out_dir)
    images_dir = out_dir / "images"
    if images_dir.exists():
        shutil.rmtree(images_dir)
    images_dir.mkdir(parents=True)
    rows: list[dict[str, str]] = []
    content = hashlib.sha256()
    for scene_index in range(scenes):
        family = FAMILIES[scene_index % len(FAMILIES)]
        scene_id = f"scene_{scene_index:04d}"
        clean = render_scene(family, seed, scene_index, height, width)
        scene_dir = images_dir / scene_id
        scene_dir.mkdir()
        for label, v, kind, severity, variant_seed, img in scene_variants(clean, seed, scene_index, variants, hard):
            name = f"{label}_{v}.png"
            path = scene_dir / name
            if not cv2.imwrite(str(path), img, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
                raise RuntimeError(f"cannot write {path}")
            content.update(img.tobytes())
            rows.append({
                "image_path": f"images/{scene_id}/{name}",
                "scene_id": scene_id,
                "family": family,
                "label": label,
                "severity": f"{severity:.4f}",
                "defect_kind": kind,
                "seed": str(variant_seed),
                "generator_version": GENERATOR_VERSION,
            })
        if not quiet and (scene_index + 1) % 20 == 0:
            print(f"  rendered {scene_index + 1}/{scenes} scenes", file=sys.stderr)
    manifest_path = out_dir / "manifest.csv"
    with open(manifest_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=MANIFEST_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    counts = {c: sum(1 for r in rows if r["label"] == c) for c in CLASSES}
    info = {
        "generator_version": GENERATOR_VERSION,
        "synthetic": True,
        "seed": seed,
        "scenes": scenes,
        "families": FAMILIES,
        "width": width,
        "height": height,
        "variants_per_class": variants,
        "hard_set": hard,
        "images": len(rows),
        "class_counts": counts,
        "pixel_sha256": content.hexdigest(),
    }
    write_json(out_dir / "dataset_info.json", info)
    return info


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, help="output directory (images/, manifest.csv, dataset_info.json)")
    parser.add_argument("--scenes", type=int, default=270, help="number of source scenes (default 270)")
    parser.add_argument("--seed", type=int, default=20261117)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=360)
    parser.add_argument("--variants", type=int, default=VARIANTS_PER_CLASS, help="images per class per scene")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--hard", action="store_true",
                        help="generate the pre-registered hard set (evaluation only) instead of the training set")
    args = parser.parse_args(argv)
    info = generate(Path(args.out), args.scenes, args.seed, args.width, args.height, args.variants, args.quiet,
                    args.hard)
    print(f"wrote {info['images']} synthetic images from {info['scenes']} scenes to {args.out}")
    print(f"class counts: {info['class_counts']}")
    print(f"pixel sha256: {info['pixel_sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
