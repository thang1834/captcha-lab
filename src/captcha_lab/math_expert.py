"""Math expert: extract an arithmetic expression and evaluate it safely.

Evaluation walks the Python AST and only allows numbers, + - * / // % ** and
parentheses — never ``eval``. Image input goes through the text adapters first.
"""

from __future__ import annotations

import ast
import operator
import re
import time
from pathlib import Path

from .types import SolveResult

_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}

_EXPRESSION = re.compile(r"[-+0-9][0-9\s+\-*/().%xX×÷]*[0-9)]")


def extract_expression(text: str) -> str | None:
    """Pull the arithmetic expression out of OCR text like ``'26 + 7 = ?'``."""
    cleaned = (
        text.replace("×", "*")
        .replace("x", "*")
        .replace("X", "*")
        .replace("÷", "/")
        .replace("=", " ")
        .replace("?", " ")
        .replace(",", ".")
    )
    match = _EXPRESSION.search(cleaned)
    if not match:
        return None
    expression = match.group(0).strip().rstrip("+-*/.%(").strip()
    return expression or None


def _evaluate(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _evaluate(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        left, right = _evaluate(node.left), _evaluate(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 12:
            raise ValueError("exponent too large")
        return _OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_evaluate(node.operand))
    raise ValueError(f"disallowed expression element: {type(node).__name__}")


def solve_math_text(text: str) -> SolveResult:
    started = time.perf_counter()
    expression = extract_expression(text)
    if expression is None:
        return SolveResult(
            task="math",
            abstained=True,
            model="ast-arithmetic",
            detail={"reason": "no arithmetic expression found", "input": text},
        )
    try:
        value = _evaluate(ast.parse(expression, mode="eval"))
    except (ValueError, SyntaxError, ZeroDivisionError) as exc:
        return SolveResult(
            task="math",
            abstained=True,
            model="ast-arithmetic",
            detail={"reason": str(exc), "expression": expression},
        )
    answer: int | float = int(value) if float(value).is_integer() else value
    return SolveResult(
        task="math",
        answer=answer,
        confidence=1.0,
        model="ast-arithmetic",
        latency_ms=(time.perf_counter() - started) * 1000,
        detail={"expression": expression},
    )


def solve_math_image(image: str | Path | bytes, *, engine: str = "ddddocr", model_id: str | None = None) -> SolveResult:
    """OCR the image with a text adapter, then solve the expression."""
    from .text import read_text_ddddocr, read_text_trocr

    if engine == "trocr":
        if not model_id:
            return SolveResult(
                task="math",
                abstained=True,
                model="trocr+ast",
                detail={"reason": "model_id is required for engine=trocr"},
            )
        ocr = read_text_trocr(image, model_id=model_id)
    else:
        ocr = read_text_ddddocr(image)
    if ocr.abstained or not ocr.answer:
        return SolveResult(
            task="math",
            abstained=True,
            model=f"{ocr.model}+ast",
            detail={"reason": "OCR abstained", "ocr": ocr.to_dict()},
        )
    result = solve_math_text(str(ocr.answer))
    result.model = f"{ocr.model}+ast"
    result.detail["ocr_text"] = ocr.answer
    return result
