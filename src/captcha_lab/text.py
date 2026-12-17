"""Text-captcha OCR adapters.

The core package ships no OCR weights. Adapters wrap optional engines:

- ``ddddocr`` (``pip install captcha-lab[ddddocr]``) — offline ONNX models
  purpose-built for captcha text; see ``registry/models.yaml``.
- ``trocr`` (``pip install captcha-lab[trocr]``) — Hugging Face TrOCR
  fine-tunes; you must pass the model id you vetted (license + data source).

If the engine is not installed the adapter abstains instead of crashing, so a
router can fall back to another expert or a human.
"""

from __future__ import annotations

import io
import time
from pathlib import Path

from .types import SolveResult


def _image_bytes(image: str | Path | bytes) -> bytes:
    if isinstance(image, bytes):
        return image
    return Path(image).read_bytes()


def read_text_ddddocr(image: str | Path | bytes, *, beta: bool = False) -> SolveResult:
    started = time.perf_counter()
    try:
        import ddddocr  # type: ignore[import-not-found]
    except ImportError:
        return SolveResult(
            task="text",
            abstained=True,
            model="ddddocr",
            detail={"reason": "ddddocr not installed: pip install 'captcha-lab[ddddocr]'"},
        )
    ocr = ddddocr.DdddOcr(show_ad=False, beta=beta)
    text = ocr.classification(_image_bytes(image))
    return SolveResult(
        task="text",
        answer=text,
        confidence=None,  # ddddocr classification exposes no calibrated score
        abstained=not bool(text),
        model="ddddocr-beta" if beta else "ddddocr",
        latency_ms=(time.perf_counter() - started) * 1000,
    )


def read_text_trocr(image: str | Path | bytes, *, model_id: str) -> SolveResult:
    started = time.perf_counter()
    try:
        from PIL import Image
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel
    except ImportError:
        return SolveResult(
            task="text",
            abstained=True,
            model=model_id,
            detail={"reason": "transformers/torch not installed: pip install 'captcha-lab[trocr]'"},
        )
    processor = TrOCRProcessor.from_pretrained(model_id)
    model = VisionEncoderDecoderModel.from_pretrained(model_id)
    pil = Image.open(io.BytesIO(_image_bytes(image))).convert("RGB")
    pixel_values = processor(images=pil, return_tensors="pt").pixel_values
    generated = model.generate(pixel_values, max_length=32)
    text = processor.batch_decode(generated, skip_special_tokens=True)[0].strip()
    return SolveResult(
        task="text",
        answer=text,
        confidence=None,
        abstained=not bool(text),
        model=model_id,
        latency_ms=(time.perf_counter() - started) * 1000,
    )

