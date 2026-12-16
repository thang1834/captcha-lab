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

from .audio import normalize_transcript
from .click import locate_click_sequence
from .grid import select_tiles
from .math_expert import solve_math_text
from .rotate import estimate_rotation
from .router_classifier import RouterClassifier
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


def make_click_case(
    rng: random.Random, targets: int = 3
) -> tuple[Image.Image, list[Image.Image], list[tuple[int, int]]]:
    """Background with distinct icon patches; templates are their crops."""
    background = _random_background(rng, 360, 240)
    draw = ImageDraw.Draw(background)
    templates: list[Image.Image] = []
    centres: list[tuple[int, int]] = []
    positions = [(40, 40), (160, 120), (280, 50), (90, 170), (300, 170)]
    rng.shuffle(positions)
    size = 36
    for x, y in positions[:targets]:
        color = tuple(rng.randint(0, 255) for _ in range(3))
        draw.rectangle([x, y, x + size, y + size], fill=color, outline=(0, 0, 0), width=3)
        draw.ellipse([x + 8, y + 8, x + size - 8, y + size - 8], fill=(255, 255, 255))
        templates.append(background.crop((x, y, x + size + 1, y + size + 1)))
        centres.append((x + size // 2, y + size // 2))
    return background, templates, centres


def make_router_case(rng: random.Random, label: str) -> Image.Image:
    """One synthetic image per router class (distinct layout by construction)."""
    if label == "text":
        image = Image.new("RGB", (220, 56), (245, 245, 245))
        draw = ImageDraw.Draw(image)
        x = 12
        for _ in range(5):
            draw.rectangle([x, rng.randint(10, 18), x + 16, rng.randint(36, 46)], fill=(20, 20, 20))
            x += 38
        return image
    if label == "grid":
        image = Image.new("RGB", (180, 180), (255, 255, 255))
        draw = ImageDraw.Draw(image)
        for row in range(3):
            for col in range(3):
                color = tuple(rng.randint(60, 220) for _ in range(3))
                draw.rectangle(
                    [col * 60 + 2, row * 60 + 2, col * 60 + 58, row * 60 + 58], fill=color
                )
        return image
    if label == "slider":
        return _random_background(rng, 320, 180)
    if label == "rotate":
        image = _random_background(rng, 200, 200)
        draw = ImageDraw.Draw(image)
        draw.ellipse([25, 25, 175, 175], outline=(255, 255, 255), width=6)
        return image
    raise ValueError(f"unknown router label: {label}")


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

    click_errors: list[float] = []
    click_latency: list[float] = []
    for _ in range(cases):
        background, templates, centres = make_click_case(rng)
        result = locate_click_sequence(background, templates)
        points = result.answer["points"]
        click_errors.append(
            max(
                abs(p["x"] - tx) + abs(p["y"] - ty)
                for p, (tx, ty) in zip(points, centres, strict=True)
            )
        )
        click_latency.append(result.latency_ms or 0.0)

    math_correct = 0
    for _ in range(cases):
        a, b = rng.randint(2, 99), rng.randint(2, 99)
        op, expected = rng.choice(
            [("+", a + b), ("-", a - b), ("x", a * b)]
        )
        result = solve_math_text(f"{a} {op} {b} = ?")
        math_correct += int(result.answer == expected)

    digit_words = ["khong", "mot", "hai", "ba", "bon", "nam", "sau", "bay", "tam", "chin"]
    audio_correct = 0
    for _ in range(cases):
        digits = [rng.randint(0, 9) for _ in range(5)]
        transcript = " ".join(digit_words[d] for d in digits)
        audio_correct += int(
            normalize_transcript(transcript) == "".join(str(d) for d in digits)
        )

    labels = ["text", "grid", "slider", "rotate"]
    train_rng = random.Random(seed + 1)
    classifier = RouterClassifier.train(
        [(make_router_case(train_rng, label), label) for label in labels for _ in range(12)]
    )
    router_correct = 0
    router_cases = 0
    for label in labels:
        for _ in range(max(2, cases // 3)):
            decision = classifier.predict(make_router_case(rng, label))
            router_correct += int(decision.task == label)
            router_cases += 1

    grid_correct = 0
    for _ in range(cases):
        truth = sorted(rng.sample(range(9), rng.randint(1, 4)))
        scores = [rng.uniform(0.75, 0.99) if i in truth else rng.uniform(0.01, 0.4) for i in range(9)]
        selected, _confidence = select_tiles(scores)
        grid_correct += int(selected == truth)

    return {
        "seed": seed,
        "generated_at_unix": int(time.time()),
        "slider": summary(slider_errors, slider_latency, tolerance=2),  # pixels (Manhattan)
        "rotate": summary(rotate_errors, rotate_latency, tolerance=3),  # degrees
        "click": summary(click_errors, click_latency, tolerance=2),
        "math": {"cases": cases, "exact_match_rate": math_correct / cases},
        "audio_normalize": {"cases": cases, "exact_match_rate": audio_correct / cases},
        "router_classifier": {
            "cases": router_cases,
            "accuracy": router_correct / router_cases,
            "note": "synthetic layouts, distinct by construction",
        },
        "grid_selection_logic": {
            "cases": cases,
            "exact_match_rate": grid_correct / cases,
            "note": "score-to-selection logic only, not vision accuracy",
        },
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
