"""Synthetic benchmark: generate your own challenges, measure the experts.

Synthetic data keeps the benchmark legal to redistribute and reproducible.
Numbers here say how an expert does on *this generator*, not on any vendor's
live challenges — always re-measure on data you are authorised to use.
"""

from __future__ import annotations

import random
import statistics
import time
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from .rotate import estimate_rotation
from .slider import locate_piece


def _random_background(rng: random.Random, width: int, height: int) -> Image.Image:
    arr = np.zeros((height, width, 3), dtype=np.uint8)
    base = np.array([rng.randint(40, 200) for _ in range(3)], dtype=float)
    gradient = np.linspace(0, rng.uniform(-60, 60), width)[None, :, None]
    arr[:] = np.clip(base + gradient, 0, 255)
    # Per-pixel texture: without it, flat regions make a cropped piece match
    # many positions exactly and the benchmark measures ties, not localisation.
    noise = np.random.default_rng(rng.randrange(1 << 30)).normal(0, 14, arr.shape)
    image = Image.fromarray(np.clip(arr.astype(float) + noise, 0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(image)
    for _ in range(rng.randint(8, 20)):
        x, y = rng.randint(0, width), rng.randint(0, height)
        r = rng.randint(6, 42)
        color = tuple(rng.randint(0, 255) for _ in range(3))
        if rng.random() < 0.5:
            draw.ellipse([x - r, y - r, x + r, y + r], fill=color)
        else:
            draw.rectangle([x - r, y - r // 2, x + r, y + r // 2], fill=color)
    return image


def make_slider_case(rng: random.Random) -> tuple[Image.Image, Image.Image, tuple[int, int]]:
    background = _random_background(rng, 320, 180)
    piece_size = rng.choice([36, 44, 52])
    x = rng.randint(60, 320 - piece_size - 10)
    y = rng.randint(20, 180 - piece_size - 10)
    piece = background.crop((x, y, x + piece_size, y + piece_size))
    return background, piece, (x, y)


def make_rotate_case(rng: random.Random) -> tuple[Image.Image, Image.Image, float]:
    reference = _random_background(rng, 240, 240)
    angle = rng.uniform(-170, 170)
    # Pillow rotates counter-clockwise for positive angles; expand=False keeps
    # the centre fixed, matching estimate_rotation's convention.
    rotated = reference.rotate(angle, resample=Image.BILINEAR)
    return reference, rotated, angle


def _angle_error(a: float, b: float) -> float:
    return abs((a - b + 180) % 360 - 180)


def run_synthetic_benchmark(cases: int = 30, seed: int = 42) -> dict[str, Any]:
    rng = random.Random(seed)

    slider_errors: list[float] = []
    slider_latency: list[float] = []
    for _ in range(cases):
        background, piece, (tx, ty) = make_slider_case(rng)
        result = locate_piece(background, piece)
        slider_errors.append(abs(result.answer["x"] - tx) + abs(result.answer["y"] - ty))
        slider_latency.append(result.latency_ms or 0.0)

    rotate_errors: list[float] = []
    rotate_latency: list[float] = []
    for _ in range(cases):
        reference, rotated, angle = make_rotate_case(rng)
        result = estimate_rotation(reference, rotated)
        rotate_errors.append(_angle_error(result.answer["angle_degrees"], angle))
        rotate_latency.append(result.latency_ms or 0.0)

    def summary(errors: list[float], latency: list[float], tolerance: float) -> dict[str, Any]:
        return {
            "cases": len(errors),
            "within_tolerance_rate": sum(e <= tolerance for e in errors) / len(errors),
            "tolerance": tolerance,
            "mean_error": round(statistics.mean(errors), 3),
            "max_error": round(max(errors), 3),
            "mean_latency_ms": round(statistics.mean(latency), 2),
        }

    return {
        "seed": seed,
        "generated_at_unix": int(time.time()),
        "slider": summary(slider_errors, slider_latency, tolerance=2),  # pixels (Manhattan)
        "rotate": summary(rotate_errors, rotate_latency, tolerance=3),  # degrees
    }


def text_metrics(predictions: list[str], references: list[str]) -> dict[str, Any]:
    """Exact-match rate and character error rate for a text expert."""
    if len(predictions) != len(references) or not references:
        raise ValueError("predictions and references must be non-empty and equal length")

    def edit_distance(a: str, b: str) -> int:
        row = list(range(len(b) + 1))
        for i, ca in enumerate(a, 1):
            prev, row[0] = row[0], i
            for j, cb in enumerate(b, 1):
                prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (ca != cb))
        return row[-1]

    exact = sum(p == r for p, r in zip(predictions, references, strict=True))
    edits = sum(edit_distance(p, r) for p, r in zip(predictions, references, strict=True))
    chars = sum(len(r) for r in references) or 1
    return {
        "cases": len(references),
        "exact_match_rate": exact / len(references),
        "character_error_rate": edits / chars,
    }
