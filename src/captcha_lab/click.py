"""Click-in-order expert: locate a sequence of target templates in an image.

This covers the measurable core of icon/character click challenges when the
caller supplies the target glyphs/icons (e.g. from their own challenge
generator or a labelled dataset): each template is located with normalised
cross-correlation and the centres are returned in the requested order.

For unknown icons, use a detector you trained on authorised data — see
``training.yolo_label`` for the dataset format and ``registry/models.yaml``
for detector references. No vendor challenge is fetched or submitted here.
"""

from __future__ import annotations

import time

from .slider import ImageLike, locate_piece
from .types import SolveResult


def locate_click_sequence(
    background: ImageLike,
    templates: list[ImageLike],
    *,
    use_edges: bool = False,
    min_confidence: float = 0.5,
) -> SolveResult:
    """Return ordered click centres for ``templates`` inside ``background``."""
    started = time.perf_counter()
    if not templates:
        return SolveResult(
            task="click",
            abstained=True,
            model="numpy-ncc-sequence",
            detail={"reason": "no templates supplied"},
        )
    points: list[dict[str, int]] = []
    scores: list[float] = []
    for template in templates:
        result = locate_piece(background, template, use_edges=use_edges)
        width, height = result.detail["piece_size"]
        points.append(
            {
                "x": result.answer["x"] + width // 2,
                "y": result.answer["y"] + height // 2,
            }
        )
        scores.append(result.confidence or 0.0)
    confidence = min(scores)
    return SolveResult(
        task="click",
        answer={"points": points},
        confidence=confidence,
        abstained=confidence < min_confidence,
        model="numpy-ncc-edges-sequence" if use_edges else "numpy-ncc-sequence",
        latency_ms=(time.perf_counter() - started) * 1000,
        detail={"scores": [round(s, 4) for s in scores]},
    )
