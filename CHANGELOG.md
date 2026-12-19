# Changelog

## Unreleased

- Removed the maintainer's numeric-captcha Space adapter and registry entry;
  ddddocr is the default digit/text expert.
- Docs/board bookkeeping (2026-12-18): added the LMS-lite docs set
  (`docs/01-product.md` … `docs/06-planning.md`, `docs/adr/`,
  `docs/issue-catalog.md`, `docs/workflow.md`, `DESIGN.md`), opened phase
  issues #1–#3 and created Project board #17
  (https://github.com/users/thang1834/projects/17). Board status sync for
  #1–#3 is still pending (needs browser) — not yet synced.
- Bookkeeping catch-up (2026-12-20): status comments on issues #1–#3
  against the real 0.1.0–0.3.0 state; synced `docs/issue-catalog.md` and
  `docs/06-planning.md` with the actual issue numbers/titles. No code
  change, no release, no deploy.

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
