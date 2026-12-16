"""Optional FastAPI service wrapping the same experts as the CLI.

Install with ``pip install 'captcha-lab[api]'`` and run::

    uvicorn captcha_lab.api:app --host 127.0.0.1 --port 8000

Bind to localhost / your own network: this is a research tool for systems
you own or are authorised to test, not a public solving service.
"""

from __future__ import annotations

import io

from PIL import Image


def create_app():
    try:
        from fastapi import FastAPI, File, UploadFile
        from pydantic import BaseModel
    except ImportError as exc:
        raise RuntimeError(
            "fastapi not installed: pip install 'captcha-lab[api]'"
        ) from exc

    from .benchmark import run_synthetic_benchmark
    from .click import locate_click_sequence
    from .math_expert import solve_math_text
    from .rotate import estimate_rotation
    from .router import route
    from .slider import locate_piece

    app = FastAPI(title="captcha-lab", version="0.3.0")

    class RouteRequest(BaseModel):
        task: str | None = None
        piece: bool = False
        reference: bool = False
        audio: bool = False
        prompt: str | None = None

    class MathRequest(BaseModel):
        text: str

    async def _image(upload: UploadFile) -> Image.Image:
        return Image.open(io.BytesIO(await upload.read())).convert("RGB")

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "service": "captcha-lab"}

    @app.post("/route")
    def route_endpoint(request: RouteRequest) -> dict:
        decision = route(
            declared_task=request.task,
            has_piece_image=request.piece,
            has_reference_image=request.reference,
            is_audio=request.audio,
            prompt=request.prompt,
        )
        return {
            "task": decision.task,
            "confidence": decision.confidence,
            "abstained": decision.abstained,
            "reason": decision.reason,
        }

    @app.post("/math")
    def math_endpoint(request: MathRequest) -> dict:
        return solve_math_text(request.text).to_dict()

    @app.post("/slider")
    async def slider_endpoint(background: UploadFile = File(...), piece: UploadFile = File(...)) -> dict:
        return locate_piece(await _image(background), await _image(piece)).to_dict()

    @app.post("/rotate")
    async def rotate_endpoint(reference: UploadFile = File(...), rotated: UploadFile = File(...)) -> dict:
        return estimate_rotation(await _image(reference), await _image(rotated)).to_dict()

    @app.post("/click")
    async def click_endpoint(background: UploadFile = File(...), templates: list[UploadFile] = File(...)) -> dict:
        images = [await _image(template) for template in templates]
        return locate_click_sequence(await _image(background), images).to_dict()

    @app.get("/benchmark")
    def benchmark_endpoint(cases: int = 10, seed: int = 42) -> dict:
        return run_synthetic_benchmark(cases=max(1, min(cases, 50)), seed=seed)

    return app


try:
    app = create_app()
except RuntimeError:
    app = None  # type: ignore[assignment]


def main() -> None:
    if app is None:
        raise SystemExit("fastapi not installed: pip install 'captcha-lab[api]'")
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)


if __name__ == "__main__":
    main()
