"""Text-captcha OCR adapters.

The core package ships no OCR weights. Adapters wrap optional engines:

- ``ddddocr`` (``pip install captcha-lab[ddddocr]``) — offline ONNX models
  purpose-built for captcha text; see ``registry/models.yaml``.
- ``trocr`` (``pip install captcha-lab[trocr]``) — Hugging Face TrOCR
  fine-tunes; you must pass the model id you vetted (license + data source).
- ``digits-space`` — the maintainer's own CRNN-CTC digit model served from
  the Hugging Face Space ``Thangnd163063/captcha-v2`` (Flask ``POST
  /predict``, base64 in ``data``, digits out in ``result``; vocabulary
  ``0-9``, max length 5, input resized to 160x60 grayscale server-side).
  Note this sends the image to that Space; use it only for images you are
  authorised to test.

If the engine is not installed the adapter abstains instead of crashing, so a
router can fall back to another expert or a human.
"""

from __future__ import annotations

import base64
import io
import json
import time
import urllib.error
import urllib.request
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

DIGITS_SPACE_ENDPOINT = "https://thangnd163063-captcha-v2.hf.space/predict"


def read_digits_space(
    image: str | Path | bytes,
    *,
    endpoint: str = DIGITS_SPACE_ENDPOINT,
    timeout: float = 120.0,
) -> SolveResult:
    """Read a numeric captcha (<=5 digits) via the maintainer's Space API.

    The Space runs a small CRNN-CTC Keras model on free CPU, so a request
    can take seconds and may time out while the Space wakes; on any error
    this abstains instead of raising.
    """
    started = time.perf_counter()
    payload = json.dumps(
        {"data": base64.b64encode(_image_bytes(image)).decode("ascii")}
    ).encode()
    request = urllib.request.Request(
        endpoint, data=payload, headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, ValueError) as error:
        return SolveResult(
            task="text",
            abstained=True,
            model="digits-space",
            latency_ms=(time.perf_counter() - started) * 1000,
            detail={"reason": f"digits Space unreachable: {error}"},
        )
    text = str(body.get("result", "")).strip()
    return SolveResult(
        task="text",
        answer=text,
        confidence=None,  # CTC greedy decode exposes no calibrated score
        abstained=not text.isdigit(),
        model="digits-space",
        latency_ms=(time.perf_counter() - started) * 1000,
        detail={"endpoint": endpoint},
    )
