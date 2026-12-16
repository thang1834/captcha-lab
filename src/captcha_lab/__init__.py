"""captcha-lab: a router + experts + benchmark for captcha research.

For studying captcha difficulty, accessibility, and testing systems you own or
are authorised to test. See README.md for scope and non-goals.
"""

from .benchmark import run_synthetic_benchmark, text_metrics
from .rotate import estimate_rotation
from .router import RouteDecision, route
from .slider import locate_piece
from .text import read_text_ddddocr, read_text_trocr
from .types import SolveResult

__version__ = "0.1.0"

__all__ = [
    "RouteDecision",
    "SolveResult",
    "__version__",
    "estimate_rotation",
    "locate_piece",
    "read_text_ddddocr",
    "read_text_trocr",
    "route",
    "run_synthetic_benchmark",
    "text_metrics",
]
