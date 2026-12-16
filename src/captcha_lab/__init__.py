"""captcha-lab: a router + experts + benchmark for captcha research.

For studying captcha difficulty, accessibility, and testing systems you own or
are authorised to test. See README.md for scope and non-goals.
"""

from .audio import normalize_transcript, transcribe_audio
from .benchmark import run_synthetic_benchmark, text_metrics
from .click import locate_click_sequence
from .grid import grid_with_clip, select_tiles, split_grid
from .math_expert import solve_math_image, solve_math_text
from .rotate import estimate_rotation
from .router import RouteDecision, route
from .router_classifier import RouterClassifier
from .slider import locate_piece
from .text import read_text_ddddocr, read_text_trocr
from .types import SolveResult

__version__ = "0.3.0"

__all__ = [
    "RouteDecision",
    "RouterClassifier",
    "SolveResult",
    "__version__",
    "estimate_rotation",
    "grid_with_clip",
    "locate_click_sequence",
    "locate_piece",
    "normalize_transcript",
    "read_text_ddddocr",
    "read_text_trocr",
    "route",
    "run_synthetic_benchmark",
    "select_tiles",
    "solve_math_image",
    "solve_math_text",
    "split_grid",
    "text_metrics",
    "transcribe_audio",
]
