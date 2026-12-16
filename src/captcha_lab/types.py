"""Shared result types for every captcha-lab expert."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(slots=True)
class SolveResult:
    """One expert's answer.

    ``abstained=True`` means the expert refused to guess (missing optional
    dependency, low confidence, unsupported input). Callers should treat an
    abstention as "route to a human / another expert", never as a wrong answer
    to submit blindly.
    """

    task: str
    answer: Any = None
    confidence: float | None = None
    abstained: bool = False
    model: str = ""
    latency_ms: float | None = None
    detail: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
