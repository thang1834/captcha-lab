import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from captcha_lab.audio import normalize_transcript, transcribe_audio  # noqa: E402
from captcha_lab.benchmark import make_click_case, make_router_case  # noqa: E402
from captcha_lab.click import locate_click_sequence  # noqa: E402
from captcha_lab.grid import grid_with_clip, select_tiles, split_grid  # noqa: E402
from captcha_lab.math_expert import solve_math_text  # noqa: E402
from captcha_lab.router_classifier import RouterClassifier  # noqa: E402
from captcha_lab.training import (  # noqa: E402
    Charset,
    generate_synthetic_dataset,
    load_manifest,
    yolo_label,
)


def test_click_sequence_order_and_centres():
    background, templates, centres = make_click_case(random.Random(5))
    result = locate_click_sequence(background, templates)
    assert not result.abstained
    for point, (tx, ty) in zip(result.answer["points"], centres, strict=True):
        assert abs(point["x"] - tx) <= 1
        assert abs(point["y"] - ty) <= 1


def test_math_solver_and_safety():
    assert solve_math_text("26 + 7 = ?").answer == 33
    assert solve_math_text("45-6=?").answer == 39
    assert solve_math_text("3 x 4").answer == 12
    assert solve_math_text("không có phép tính").abstained
    assert solve_math_text("__import__('os')").abstained


def test_audio_normalize_vietnamese_and_english():
    assert normalize_transcript("bốn hai chín") == "429"
    assert normalize_transcript("four two nine") == "429"
    assert normalize_transcript("một hai ba bốn năm") == "12345"
    assert normalize_transcript("A B 3", digits_only=False) == "AB3"
    # Adapter abstains cleanly when faster-whisper is absent; never crashes.
    assert transcribe_audio("missing.wav").task == "audio"


def test_router_classifier_synthetic(tmp_path=None):
    labels = ["text", "grid", "slider", "rotate"]
    rng = random.Random(9)
    classifier = RouterClassifier.train(
        [(make_router_case(rng, label), label) for label in labels for _ in range(10)]
    )
    correct = 0
    total = 0
    for label in labels:
        for _ in range(10):
            decision = classifier.predict(make_router_case(rng, label))
            correct += int(decision.task == label)
            total += 1
    # Baseline classifier on synthetic layouts: useful, not perfect.
    assert correct / total >= 0.7


def test_grid_geometry_and_selection():
    boxes = split_grid(300, 300, rows=3, cols=3)
    assert len(boxes) == 9
    assert boxes[0] == (0, 0, 100, 100)
    assert boxes[-1] == (200, 200, 300, 300)
    selected, confidence = select_tiles([0.9, 0.1, 0.85, 0.2])
    assert selected == [0, 2]
    assert confidence > 0.5
    # Adapter abstains cleanly when transformers/torch are absent.
    assert grid_with_clip("missing.png", "bus", model_id="openai/clip").task == "grid"


def test_training_utilities(tmp_path=None):
    charset = Charset("0123ab")
    assert charset.decode_ctc([0, 1, 1, 0, 5, 6, 6]) == "0ab"
    assert yolo_label((10, 10, 30, 30), 100, 100) == "0 0.200000 0.200000 0.200000 0.200000"
    if tmp_path is not None:
        manifest = generate_synthetic_dataset(tmp_path / "data", 4, seed=3)
        rows = load_manifest(manifest)
        assert len(rows) == 4
        assert all(path.exists() and len(text) == 5 for path, text in rows)
