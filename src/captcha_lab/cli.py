"""Command line interface: ``captcha-lab <command> ...`` (JSON on stdout)."""

from __future__ import annotations

import argparse
import json
import sys

from .benchmark import run_synthetic_benchmark
from .rotate import estimate_rotation
from .router import route
from .slider import locate_piece
from .text import read_text_ddddocr, read_text_trocr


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
    p.add_argument("--engine", choices=["ddddocr", "trocr"], default="ddddocr")
    p.add_argument("--model-id", help="Hugging Face model id (required for --engine trocr)")

    p = sub.add_parser("route", help="ask the router which expert fits an input")
    p.add_argument("--task", help="declared task, e.g. text/slider/rotate/grid/audio")
    p.add_argument("--piece", action="store_true", help="a piece image is supplied")
    p.add_argument("--reference", action="store_true", help="a reference image is supplied")
    p.add_argument("--audio", action="store_true", help="the input is audio")
    p.add_argument("--prompt", help="the challenge prompt text, if any")

    p = sub.add_parser("benchmark", help="run the synthetic slider+rotate benchmark")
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
    elif args.command == "benchmark":
        print(json.dumps(run_synthetic_benchmark(args.cases, args.seed), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
