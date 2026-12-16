"""Slider / jigsaw gap localisation with plain NumPy + Pillow.

The expert answers one narrow question: given a background image and a puzzle
piece image, where (x, y) does the piece belong? It does not drive a browser,
simulate drags, or talk to any captcha vendor. Use it on challenges you own or
are authorised to test.

Method: normalised cross-correlation computed with FFTs (the same family of
template matching OpenCV's ``matchTemplate`` uses), optionally on gradient
magnitude ("edges") which is more robust when the piece is a cut-out with a
shadow/outline instead of an exact copy of the background patch.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from PIL import Image

from .types import SolveResult

ImageLike = str | Path | Image.Image | np.ndarray


def _to_gray(image: ImageLike) -> np.ndarray:
    if isinstance(image, np.ndarray):
        arr = image.astype(np.float64)
        if arr.ndim == 3:
            arr = arr[..., :3].mean(axis=2)
        return arr
    if isinstance(image, (str, Path)):
        image = Image.open(image)
    return np.asarray(image.convert("L"), dtype=np.float64)


def _edges(gray: np.ndarray) -> np.ndarray:
    gx = np.zeros_like(gray)
    gy = np.zeros_like(gray)
    gx[:, 1:] = np.diff(gray, axis=1)
    gy[1:, :] = np.diff(gray, axis=0)
    return np.hypot(gx, gy)


def _to_rgb(image: ImageLike) -> np.ndarray:
    if isinstance(image, np.ndarray):
        arr = image.astype(np.float64)
        if arr.ndim == 2:
            return np.stack([arr] * 3, axis=2)
        return arr[..., :3]
    if isinstance(image, (str, Path)):
        image = Image.open(image)
    return np.asarray(image.convert("RGB"), dtype=np.float64)


def _ncc_map(background: np.ndarray, piece: np.ndarray) -> np.ndarray:
    """Normalised cross-correlation of ``piece`` at every valid position.

    Accepts HxW (grayscale/edges) or HxWx3 (colour). Colour matters: two
    icons can share the same luminance while differing in hue, and a
    grayscale-only match then ties at score 1.0 on the wrong icon.
    """
    if background.ndim == 2:
        background = background[:, :, None]
    if piece.ndim == 2:
        piece = piece[:, :, None]
    bh, bw, channels = background.shape
    ph, pw, _ = piece.shape
    if ph > bh or pw > bw:
        raise ValueError("piece must not be larger than background")
    piece_centered = piece - piece.mean(axis=(0, 1), keepdims=True)
    piece_norm = float(np.sqrt((piece_centered**2).sum()))
    if piece_norm == 0:
        raise ValueError("piece image is blank")

    # Cross-correlation via FFT per channel, summed: correlate background
    # with the flipped, centred piece.
    shape = (bh + ph, bw + pw)
    corr = np.zeros((bh - ph + 1, bw - pw + 1), dtype=np.float64)
    for channel in range(channels):
        bg_fft = np.fft.rfft2(background[:, :, channel], shape)
        piece_fft = np.fft.rfft2(piece_centered[::-1, ::-1, channel], shape)
        channel_corr = np.fft.irfft2(bg_fft * piece_fft, shape)
        # Valid top-left positions live at [ph-1:bh, pw-1:bw].
        corr += channel_corr[ph - 1 : bh, pw - 1 : bw]

    # Local sums / sums of squares via integral images for the denominator.
    def integral(a: np.ndarray) -> np.ndarray:
        return np.pad(a, ((1, 0), (1, 0))).cumsum(axis=0).cumsum(axis=1)

    def window_sums(a: np.ndarray) -> np.ndarray:
        ii = integral(a)
        return ii[ph:, pw:] - ii[:-ph, pw:] - ii[ph:, :-pw] + ii[:-ph, :-pw]

    n = float(ph * pw)
    local_var = np.zeros_like(corr)
    for channel in range(channels):
        local_sum = window_sums(background[:, :, channel])
        local_sq = window_sums(background[:, :, channel] ** 2)
        local_var += np.maximum(local_sq - local_sum**2 / n, 0.0)
    denom = np.sqrt(local_var) * piece_norm
    with np.errstate(divide="ignore", invalid="ignore"):
        ncc = np.where(denom > 0, corr / np.maximum(denom, 1e-12), -1.0)
    return np.clip(ncc, -1.0, 1.0)


def locate_piece(
    background: ImageLike,
    piece: ImageLike,
    *,
    use_edges: bool = False,
    y_range: tuple[int, int] | None = None,
) -> SolveResult:
    """Return the most likely top-left ``(x, y)`` of ``piece`` in ``background``.

    ``confidence`` is the peak NCC score in [-1, 1]; treat values below ~0.5 as
    unreliable and abstain upstream. ``y_range`` restricts the vertical search
    band (slider pieces usually travel on one row).
    """
    started = time.perf_counter()
    if use_edges:
        bg = _edges(_to_gray(background))
        pc = _edges(_to_gray(piece))
    else:
        bg = _to_rgb(background)
        pc = _to_rgb(piece)
    scores = _ncc_map(bg, pc)
    if y_range is not None:
        lo, hi = max(0, y_range[0]), min(scores.shape[0], y_range[1] + 1)
        if lo >= hi:
            raise ValueError("y_range does not overlap the search area")
        band = np.full_like(scores, -2.0)
        band[lo:hi] = scores[lo:hi]
        scores = band
    y, x = np.unravel_index(int(np.argmax(scores)), scores.shape)
    peak = float(scores[y, x])
    return SolveResult(
        task="slider",
        answer={"x": int(x), "y": int(y)},
        confidence=peak,
        abstained=peak < 0.5,
        model="numpy-ncc-edges" if use_edges else "numpy-ncc",
        latency_ms=(time.perf_counter() - started) * 1000,
        detail={"piece_size": [int(pc.shape[1]), int(pc.shape[0])]},
    )
