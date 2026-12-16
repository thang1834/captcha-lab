"""Hugging Face ZeroGPU Space for captcha-lab (free demo/testing).

Copy this folder's three files (app.py, requirements.txt, README.md) to the
root of a Gradio Space and pick the ZeroGPU hardware. CPU experts (slider,
rotate, click, math, benchmark) run without touching the GPU quota; only the
TrOCR tab requests a GPU slice via @spaces.GPU.

Scope: research / accessibility / testing systems you own or are authorised
to test. Do not upload other people's live challenges here.
"""

from __future__ import annotations

import io
import json

# Work around a gradio_client bug: get_type/_json_schema_to_python_type crash
# with "argument of type 'bool' is not iterable" when a component schema has a
# boolean additionalProperties, which breaks the /info endpoint and makes the
# frontend report "No API found". Treat boolean schemas as Any. Must run
# before importing gradio.
try:
    import gradio_client.utils as _gc_utils

    _orig_get_type = _gc_utils.get_type
    _orig_json_schema_to_python_type = _gc_utils._json_schema_to_python_type

    def _safe_get_type(schema):
        if not isinstance(schema, dict):
            return "Any"
        return _orig_get_type(schema)

    def _safe_json_schema_to_python_type(schema, defs=None):
        if not isinstance(schema, dict):
            return "Any"
        return _orig_json_schema_to_python_type(schema, defs)

    _gc_utils.get_type = _safe_get_type
    _gc_utils._json_schema_to_python_type = _safe_json_schema_to_python_type
except Exception:
    pass

import gradio as gr
from PIL import Image

from captcha_lab import (
    estimate_rotation,
    locate_click_sequence,
    locate_piece,
    run_synthetic_benchmark,
    solve_math_text,
)

try:
    import spaces

    gpu = spaces.GPU
except ImportError:  # local run without the ZeroGPU runtime
    def gpu(*_args, **_kwargs):
        def decorator(fn):
            return fn

        return decorator


def _json(result):
    return json.dumps(result.to_dict(), ensure_ascii=False, indent=2)


def slider_fn(background, piece, edges):
    if background is None or piece is None:
        return "Cần cả ảnh nền và mảnh ghép."
    return _json(locate_piece(background, piece, use_edges=edges))


def rotate_fn(reference, rotated):
    if reference is None or rotated is None:
        return "Cần cả ảnh tham chiếu và ảnh đã xoay."
    return _json(estimate_rotation(reference, rotated))


def click_fn(background, templates):
    if background is None or not templates:
        return "Cần ảnh nền và ít nhất một template icon theo thứ tự."
    images = [Image.open(path) for path in templates]
    return _json(locate_click_sequence(background, images))


_ddddocr_engine = None


def digits_fn(image):
    """Read digit/text captcha locally on CPU with ddddocr (no GPU quota).

    Measured 2026-12-16 on synthetic digits: 20/20 clean, 30/30 distorted,
    ~0.05 s/image, versus the maintainer's captcha-v2 Space model at 0/2 on
    out-of-domain fonts and ~13 s/image. ddddocr is therefore the default
    text expert; digits-space stays a registry entry, not the default.
    """
    global _ddddocr_engine
    if image is None:
        return "Cần một ảnh captcha số/text."
    try:
        import ddddocr
    except ImportError:
        return json.dumps(
            {"task": "text", "abstained": True, "model": "ddddocr",
             "detail": {"reason": "ddddocr not installed in this Space"}},
            ensure_ascii=False, indent=2)
    if _ddddocr_engine is None:
        _ddddocr_engine = ddddocr.DdddOcr(show_ad=False)
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="PNG")
    text = _ddddocr_engine.classification(buf.getvalue())
    return json.dumps(
        {"task": "text", "answer": text, "confidence": None,
         "abstained": not bool(text), "model": "ddddocr"},
        ensure_ascii=False, indent=2)


def math_fn(expression):
    return _json(solve_math_text(expression))


def benchmark_fn(cases, seed):
    report = run_synthetic_benchmark(cases=int(cases), seed=int(seed))
    return json.dumps(report, ensure_ascii=False, indent=2)


@gpu(duration=120)
def trocr_fn(image, model_id):
    """TrOCR on the ZeroGPU slice; model_id is supplied and vetted by you."""
    if image is None:
        return "Cần một ảnh captcha text."
    if not model_id.strip():
        return "Nhập Hugging Face model id của TrOCR bạn đã kiểm tra license."
    import torch
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel

    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = TrOCRProcessor.from_pretrained(model_id.strip())
    model = VisionEncoderDecoderModel.from_pretrained(model_id.strip()).to(device)
    pixel_values = processor(images=image.convert("RGB"), return_tensors="pt").pixel_values
    generated = model.generate(pixel_values.to(device), max_new_tokens=32)
    text = processor.batch_decode(generated, skip_special_tokens=True)[0]
    return json.dumps(
        {"task": "text", "answer": text, "model": model_id.strip(), "device": device},
        ensure_ascii=False,
        indent=2,
    )


with gr.Blocks(title="captcha-lab") as demo:
    gr.Markdown(
        "# captcha-lab — ZeroGPU demo\n"
        "Router + experts cho nghiên cứu captcha và kiểm thử hệ thống của bạn. "
        "Các tab CPU không tốn quota GPU; chỉ tab TrOCR dùng ZeroGPU."
    )
    with gr.Tab("Slider"):
        bg = gr.Image(type="pil", label="Ảnh nền")
        piece = gr.Image(type="pil", label="Mảnh ghép")
        edges = gr.Checkbox(label="Match theo cạnh (edges)")
        out = gr.Textbox(label="Kết quả JSON", lines=12)
        gr.Button("Định vị mảnh ghép").click(slider_fn, [bg, piece, edges], out)
    with gr.Tab("Rotate"):
        ref = gr.Image(type="pil", label="Ảnh tham chiếu")
        rot = gr.Image(type="pil", label="Ảnh đã xoay")
        out = gr.Textbox(label="Kết quả JSON", lines=12)
        gr.Button("Ước lượng góc").click(rotate_fn, [ref, rot], out)
    with gr.Tab("Click"):
        bg = gr.Image(type="pil", label="Ảnh nền")
        templates = gr.File(
            label="Template icon theo thứ tự click", file_count="multiple", type="filepath"
        )
        out = gr.Textbox(label="Kết quả JSON", lines=12)
        gr.Button("Định vị dãy click").click(click_fn, [bg, templates], out)
    with gr.Tab("Math"):
        expr = gr.Textbox(label="Biểu thức, ví dụ: 26 + 7 = ?")
        out = gr.Textbox(label="Kết quả JSON", lines=12)
        gr.Button("Giải").click(math_fn, expr, out)
    with gr.Tab("Số/Text (ddddocr, CPU)"):
        img = gr.Image(type="pil", label="Ảnh captcha số/text")
        out = gr.Textbox(label="Kết quả JSON", lines=12)
        gr.Button("Đọc bằng ddddocr (không tốn quota GPU)").click(digits_fn, img, out)
    with gr.Tab("Text (TrOCR, ZeroGPU)"):
        img = gr.Image(type="pil", label="Ảnh captcha text")
        model_id = gr.Textbox(
            label="TrOCR model id (bạn tự kiểm tra license)",
            placeholder="microsoft/trocr-small-printed",
        )
        out = gr.Textbox(label="Kết quả JSON", lines=12)
        gr.Button("Đọc bằng TrOCR (dùng quota GPU)").click(trocr_fn, [img, model_id], out)
    with gr.Tab("Benchmark synthetic"):
        cases = gr.Slider(5, 50, value=10, step=5, label="Số case/expert")
        seed = gr.Number(value=42, label="Seed", precision=0)
        out = gr.Textbox(label="Báo cáo JSON", lines=16)
        gr.Button("Chạy benchmark").click(benchmark_fn, [cases, seed], out)


if __name__ == "__main__":
    demo.launch()
