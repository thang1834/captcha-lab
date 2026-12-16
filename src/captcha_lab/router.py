"""Task router: decide which expert should see an input, or abstain.

Routing is deliberately conservative and based on what the caller actually
supplies (a piece+background pair is a slider; an audio file is audio), not on
guessing a vendor from a screenshot. A learned image classifier router is on
the roadmap; until it is benchmarked, unknown inputs abstain.
"""

from __future__ import annotations

from dataclasses import dataclass

TASKS = (
    "text",
    "math",
    "slider",
    "rotate",
    "click",
    "grid",
    "audio",
    "invisible",  # checkbox / score-based / managed: no image to solve
    "proof_of_work",
    "unknown",
)


@dataclass(slots=True)
class RouteDecision:
    task: str
    confidence: float
    reason: str

    @property
    def abstained(self) -> bool:
        return self.task in {"unknown", "invisible", "proof_of_work"}


def route(
    *,
    declared_task: str | None = None,
    has_piece_image: bool = False,
    has_reference_image: bool = False,
    is_audio: bool = False,
    prompt: str | None = None,
) -> RouteDecision:
    if declared_task:
        task = declared_task.strip().lower()
        if task in TASKS:
            return RouteDecision(task, 1.0, "caller declared the task")
        return RouteDecision("unknown", 0.0, f"unrecognised declared task: {declared_task!r}")
    if is_audio:
        return RouteDecision("audio", 0.95, "audio input supplied")
    if has_piece_image:
        return RouteDecision("slider", 0.9, "background + piece pair supplied")
    if has_reference_image:
        return RouteDecision("rotate", 0.85, "reference + rotated pair supplied")
    if prompt:
        lowered = prompt.lower()
        if any(word in lowered for word in ("click", "select all", "chọn", "nhấn vào")):
            return RouteDecision("grid", 0.6, "prompt asks to select/click images")
        if any(symbol in prompt for symbol in ("+", "-", "×", "=", "?")) and any(
            char.isdigit() for char in prompt
        ):
            return RouteDecision("math", 0.6, "prompt looks like an arithmetic question")
    return RouteDecision(
        "unknown",
        0.0,
        "not enough signal: declare the task or supply piece/reference/audio inputs",
    )
