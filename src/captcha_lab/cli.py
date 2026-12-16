"""Command line interface: ``captcha-lab <command> ...`` (JSON on stdout)."""

from __future__ import annotations

import argparse
import json
import sys

from .audio import normalize_transcript, transcribe_audio
from .benchmark import run_synthetic_benchmark
from .click import locate_click_sequence
from .grid import grid_with_clip
from .math_expert import solve_math_image, solve_math_text
from .rotate import estimate_rotation
from .router import route
from .slider import locate_piece
from .text import read_digits_space, read_text_ddddocr, read_text_trocr


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="captcha-lab", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("slider", help="locate a puzzle piece in a background image")
    p.add_argument("background")
    p.add_argument("piece")
    p.add_argument("--edges", action="store_true", help="match on gradient magnitude")

    p = sub.add_parser("rotate", help="estimate rotation of an image vs. a reference")
    p.add_argument("reference")
    p.add_argument("rotated")

    p = sub.add_parser("text", help="read a text captcha image with an optional OCR engine")
    p.add_argument("image")
    p.add_argument("--engine", choices=["ddddocr", "trocr", "digits-space"], default="ddddocr")
    p.add_argument("--model-id", help="Hugging Face model id (required for --engine trocr)")

    p = sub.add_parser("route", help="ask the router which expert fits an input")
    p.add_argument("--task", help="declared task, e.g. text/slider/rotate/grid/audio")
    p.add_argument("--piece", action="store_true", help="a piece image is supplied")
    p.add_argument("--reference", action="store_true", help="a reference image is supplied")
    p.add_argument("--audio", action="store_true", help="the input is audio")
    p.add_argument("--prompt", help="the challenge prompt text, if any")

    p = sub.add_parser("click", help="locate target templates in order")
    p.add_argument("background")
    p.add_argument("templates", nargs="+")
    p.add_argument("--edges", action="store_true")

    p = sub.add_parser("math", help="solve an arithmetic expression from text or image")
    p.add_argument("input", help="expression text, or image path with --image")
    p.add_argument("--image", action="store_true")
    p.add_argument("--engine", choices=["ddddocr", "trocr"], default="ddddocr")
    p.add_argument("--model-id")

    p = sub.add_parser("audio", help="transcribe an audio file (faster-whisper) or normalise a transcript")
    p.add_argument("input", help="audio path, or transcript text with --transcript")
    p.add_argument("--transcript", action="store_true")
    p.add_argument("--model-id", default="small")
    p.add_argument("--language")

    p = sub.add_parser("grid", help="select grid tiles matching a prompt with CLIP")
    p.add_argument("image")
    p.add_argument("prompt")
    p.add_argument("--model-id", required=True, help="Hugging Face CLIP model id you vetted")
    p.add_argument("--rows", type=int, default=3)
    p.add_argument("--cols", type=int, default=3)

    p = sub.add_parser("benchmark", help="run the synthetic benchmark (all experts)")
    p.add_argument("--cases", type=int, default=30)
    p.add_argument("--seed", type=int, default=42)

    args = parser.parse_args(argv)

    if args.command == "slider":
        result = locate_piece(args.background, args.piece, use_edges=args.edges)
        print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    elif args.command == "rotate":
        result = estimate_rotation(args.reference, args.rotated)
        print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    elif args.command == "text":
        if args.engine == "trocr":
            if not args.model_id:
                parser.error("--model-id is required for --engine trocr")
            result = read_text_trocr(args.image, model_id=args.model_id)
        elif args.engine == "digits-space":
            result = read_digits_space(args.image)
        else:
            result = read_text_ddddocr(args.image)
        print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    elif args.command == "route":
        decision = route(
            declared_task=args.task,
            has_piece_image=args.piece,
            has_reference_image=args.reference,
            is_audio=args.audio,
            prompt=args.prompt,
        )
        print(
            json.dumps(
                {
                    "task": decision.task,
                    "confidence": decision.confidence,
                    "abstained": decision.abstained,
                    "reason": decision.reason,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    elif args.command == "click":
        result = locate_click_sequence(args.background, args.templates, use_edges=args.edges)
        print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    elif args.command == "math":
        if args.image:
            result = solve_math_image(args.input, engine=args.engine, model_id=args.model_id)
        else:
            result = solve_math_text(args.input)
        print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    elif args.command == "audio":
        if args.transcript:
            print(json.dumps({"task": "audio", "answer": normalize_transcript(args.input)}, indent=2))
        else:
            result = transcribe_audio(args.input, model_id=args.model_id, language=args.language)
            print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    elif args.command == "grid":
        result = grid_with_clip(
            args.image, args.prompt, model_id=args.model_id, rows=args.rows, cols=args.cols
        )
        print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    elif args.command == "benchmark":
        print(json.dumps(run_synthetic_benchmark(args.cases, args.seed), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
