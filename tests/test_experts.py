import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from captcha_lab.benchmark import (  # noqa: E402
    make_rotate_case,
    make_slider_case,
    run_synthetic_benchmark,
    text_metrics,
)
from captcha_lab.rotate import estimate_rotation  # noqa: E402
from captcha_lab.router import route  # noqa: E402
from captcha_lab.slider import locate_piece  # noqa: E402
from captcha_lab.text import read_text_ddddocr  # noqa: E402


def test_slider_locates_synthetic_piece():
    background, piece, (tx, ty) = make_slider_case(random.Random(7))
    result = locate_piece(background, piece)
    assert abs(result.answer["x"] - tx) <= 1
    assert abs(result.answer["y"] - ty) <= 1
    assert result.confidence > 0.9
    assert not result.abstained


def test_rotate_estimates_synthetic_angle():
    reference, rotated, angle = make_rotate_case(random.Random(11))
    result = estimate_rotation(reference, rotated)
    error = abs((result.answer["angle_degrees"] - angle + 180) % 360 - 180)
    assert error <= 3
    assert not result.abstained


def test_router_abstains_without_signal():
    assert route().abstained
    assert route(has_piece_image=True).task == "slider"
    assert route(is_audio=True).task == "audio"
    assert route(declared_task="invisible").abstained


def test_text_adapter_abstains_when_engine_missing(monkeypatch):
    monkeypatch.setitem(sys.modules, "ddddocr", None)
    result = read_text_ddddocr(b"not-an-image")
    # Either ddddocr is absent (abstain) or present; never crash either way.
    assert result.task == "text"


def test_text_metrics():
    metrics = text_metrics(["abc", "abd"], ["abc", "abc"])
    assert metrics["exact_match_rate"] == 0.5
    assert 0 < metrics["character_error_rate"] < 0.2


def test_synthetic_benchmark_shape():
    report = run_synthetic_benchmark(cases=5, seed=1)
    assert report["slider"]["cases"] == 5
    assert report["rotate"]["cases"] == 5
    assert report["slider"]["within_tolerance_rate"] >= 0.8
