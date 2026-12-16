"""Grid expert: tile geometry + selection logic + optional CLIP/OWL adapters.

Tile splitting and score-to-selection are pure and unit-tested. The vision
adapters need ``captcha-lab[grid]`` (transformers + torch) and a model id you
vetted; research numbers for zero-shot grid solving are modest (see
``registry/models.yaml``), so the expert abstains unless scores are decisive.
"""

from __future__ import annotations

import time
from pathlib import Path

from PIL import Image

from .types import SolveResult


def split_grid(
    width: int, height: int, rows: int = 3, cols: int = 3
) -> list[tuple[int, int, int, int]]:
    """Return xyxy boxes for a rows×cols grid, row-major order."""
    boxes = []
    for row in range(rows):
        for col in range(cols):
            boxes.append(
                (
                    col * width // cols,
                    row * height // rows,
                    (col + 1) * width // cols,
                    (row + 1) * height // rows,
                )
            )
    return boxes


def select_tiles(
    scores: list[float],
    *,
    threshold: float = 0.5,
    relative_margin: float = 0.15,
) -> tuple[list[int], float]:
    """Pick tile indices from per-tile scores; return (indices, confidence).

    A tile is selected when its score clears ``threshold``. Confidence is the
    gap between the weakest selected and strongest unselected score, so a
    borderline grid yields low confidence and the caller abstains.
    """
    selected = [i for i, score in enumerate(scores) if score >= threshold]
    if not selected:
        return [], 0.0
    weakest = min(scores[i] for i in selected)
    unselected = [s for i, s in enumerate(scores) if i not in selected]
    strongest_rest = max(unselected) if unselected else 0.0
    confidence = max(0.0, min(1.0, (weakest - strongest_rest) / max(relative_margin, 1e-9) / 2 + 0.5))
    if weakest - strongest_rest < 0:
        confidence = 0.0
    return selected, confidence


def grid_with_clip(
    image: str | Path | Image.Image,
    prompt: str,
    *,
    model_id: str,
    rows: int = 3,
    cols: int = 3,
    threshold: float = 0.5,
) -> SolveResult:
    """Score each tile against ``prompt`` with CLIP and select matches."""
    started = time.perf_counter()
    try:
        import torch
        from transformers import CLIPModel, CLIPProcessor
    except ImportError:
        return SolveResult(
            task="grid",
            abstained=True,
            model=model_id,
            detail={"reason": "transformers/torch not installed: pip install 'captcha-lab[grid]'"},
        )
    pil = Image.open(image).convert("RGB") if isinstance(image, (str, Path)) else image.convert("RGB")
    boxes = split_grid(pil.width, pil.height, rows, cols)
    tiles = [pil.crop(box) for box in boxes]
    model = CLIPModel.from_pretrained(model_id)
    processor = CLIPProcessor.from_pretrained(model_id)
    inputs = processor(
        text=[prompt, f"not {prompt}"],
        images=tiles,
        return_tensors="pt",
        padding=True,
    )
    with torch.no_grad():
        logits = model(**inputs).logits_per_image.softmax(dim=1)
    scores = [float(row[0]) for row in logits]
    selected, confidence = select_tiles(scores, threshold=threshold)
    return SolveResult(
        task="grid",
        answer={"tiles": selected, "rows": rows, "cols": cols},
        confidence=confidence,
        abstained=not selected or confidence < 0.5,
        model=model_id,
        latency_ms=(time.perf_counter() - started) * 1000,
        detail={"scores": [round(s, 4) for s in scores], "prompt": prompt},
    )
