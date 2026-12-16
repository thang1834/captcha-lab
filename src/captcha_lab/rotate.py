"""Rotation-angle estimation between a reference image and a rotated copy.

Method: unwrap both images into polar coordinates around their centre (a
rotation becomes a horizontal shift), then find the shift with the best
normalised correlation. This measures the angle between two images you supply
(e.g. your own challenge generator's upright reference vs. the rotated render);
it does not guess "which way is up" for an arbitrary photo — that needs a
learned model such as RotNet, tracked in ``registry/models.yaml``.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from PIL import Image

from .slider import ImageLike, _to_gray
from .types import SolveResult


def _polar_unwrap(gray: np.ndarray, angles: int = 720, radii: int = 64) -> np.ndarray:
    h, w = gray.shape
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    max_r = min(cx, cy)
    theta = np.linspace(0, 2 * np.pi, angles, endpoint=False)
    r = np.linspace(max_r * 0.15, max_r * 0.98, radii)
    xs = cx + np.outer(np.cos(theta), r)
    ys = cy + np.outer(np.sin(theta), r)
    x0 = np.clip(np.floor(xs).astype(int), 0, w - 2)
    y0 = np.clip(np.floor(ys).astype(int), 0, h - 2)
    fx, fy = xs - x0, ys - y0
    top = gray[y0, x0] * (1 - fx) + gray[y0, x0 + 1] * fx
    bottom = gray[y0 + 1, x0] * (1 - fx) + gray[y0 + 1, x0 + 1] * fx
    return top * (1 - fy) + bottom * fy  # shape (angles, radii)


def estimate_rotation(reference: ImageLike, rotated: ImageLike) -> SolveResult:
    """Estimate how many degrees ``rotated`` is turned vs. ``reference``.

    Positive means counter-clockwise in image coordinates as rendered by
    Pillow's ``Image.rotate(angle)``. The answer is in (-180, 180].
    """
    started = time.perf_counter()
    ref = _polar_unwrap(_to_gray(reference))
    rot = _polar_unwrap(_to_gray(rotated))
    # Collapse radii into one angular profile, then circular cross-correlation.
    a = ref.mean(axis=1)
    b = rot.mean(axis=1)
    a = a - a.mean()
    b = b - b.mean()
    corr = np.fft.irfft(np.fft.rfft(b) * np.conj(np.fft.rfft(a)), n=len(a))
    denom = float(np.sqrt((a**2).sum() * (b**2).sum())) or 1.0
    shift = int(np.argmax(corr))
    peak = float(corr[shift] / denom)
    # Image y grows downward, so a Pillow counter-clockwise rotation appears
    # as a negative shift in polar (theta) coordinates.
    angle = -shift * 360.0 / len(a)
    if angle <= -180:
        angle += 360.0
    return SolveResult(
        task="rotate",
        answer={"angle_degrees": round(angle, 2)},
        confidence=peak,
        abstained=peak < 0.5,
        model="polar-correlation",
        latency_ms=(time.perf_counter() - started) * 1000,
    )
