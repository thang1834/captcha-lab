# Changelog

## Unreleased

- Removed the maintainer's numeric-captcha Space adapter and registry entry;
  ddddocr is the default digit/text expert.

## 0.3.0 — 2026-12-16

- Grid expert (tile splitting, score-to-selection logic, optional CLIP
  adapter), FastAPI service, CPU Dockerfile, benchmark report, GitHub
  Actions CI (Python 3.10 + 3.12, pytest + benchmark smoke test).
- Hugging Face ZeroGPU Space (`space/`, live at
  https://huggingface.co/spaces/Thangnd163063/captcha-lab) with Slider,
  Rotate, Click, Math, digit/text (ddddocr, CPU), Text (TrOCR, ZeroGPU)
  and synthetic Benchmark tabs.
- Colour (3-channel) NCC for slider/click so same-luminance icons no longer
  tie at score 1.0 on the wrong icon.
- Measured ddddocr on synthetic digits: 20/20 clean, 30/30 distorted,
  ~0.05 s/image local CPU; made it the default digit/text expert.

## 0.2.0 — 2026-12-16

- Click-in-order, audio (faster-whisper adapter + Vietnamese/English
  transcript normalisation), math (safe AST parser) experts.
- Nearest-centroid router classifier with margin abstention.
- Training pipeline helpers: CTC charset/decode, CSV manifest, synthetic
  text dataset, YOLO label conversion, TrOCR fine-tune config, experimental
  CRNN-CTC trainer.

## 0.1.0 — 2026-12-16

- MVP: captcha family catalog, model/dataset registry with license and
  source, conservative router with abstention, slider NCC and rotate
  polar-correlation experts, optional ddddocr/TrOCR text adapters,
  synthetic benchmark, JSON CLI, MIT license.
