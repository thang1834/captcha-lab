"""Audio expert: ASR adapter + transcript normalisation.

Audio captcha is a transcription task. The adapter wraps faster-whisper
(optional dependency, model id chosen and vetted by the caller); the
normaliser — the part that decides whether a transcript becomes the right
code — is pure Python and unit-tested for Vietnamese and English digit words.
"""

from __future__ import annotations

import re
import time
import unicodedata
from pathlib import Path

from .types import SolveResult

_DIGIT_WORDS = {
    # English
    "zero": "0", "oh": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
    # Vietnamese (diacritic-stripped forms; "một/mốt", "bốn/tư", "năm/lăm",
    # "sáu", "bảy", "tám", "chín" all collapse after stripping)
    "khong": "0", "mot": "1", "hai": "2", "ba": "3", "bon": "4", "tu": "4",
    "nam": "5", "lam": "5", "sau": "6", "bay": "7", "tam": "8", "chin": "9",
}


def _strip_diacritics(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", text)
    return "".join(c for c in decomposed if unicodedata.category(c) != "Mn")


def normalize_transcript(transcript: str, *, digits_only: bool = True) -> str:
    """Turn an ASR transcript into a captcha code.

    >>> normalize_transcript("bốn hai chín")
    '429'
    >>> normalize_transcript("four two nine")
    '429'
    >>> normalize_transcript("A B 3", digits_only=False)
    'AB3'
    """
    cleaned = _strip_diacritics(transcript.lower())
    tokens = re.findall(r"[a-z0-9]+", cleaned)
    out: list[str] = []
    for token in tokens:
        if token in _DIGIT_WORDS:
            out.append(_DIGIT_WORDS[token])
        elif token.isdigit():
            out.append(token)
        elif not digits_only:
            # Spelled letters ("a", "be", "ce"...) keep their first letter;
            # multi-letter words are dropped as ASR filler.
            if len(token) == 1:
                out.append(token.upper())
    return "".join(out)


def transcribe_audio(
    audio_path: str | Path,
    *,
    model_id: str = "small",
    language: str | None = None,
    digits_only: bool = True,
) -> SolveResult:
    """Transcribe an audio file you own / are authorised to process."""
    started = time.perf_counter()
    try:
        from faster_whisper import WhisperModel  # type: ignore[import-not-found]
    except ImportError:
        return SolveResult(
            task="audio",
            abstained=True,
            model=f"faster-whisper:{model_id}",
            detail={"reason": "faster-whisper not installed: pip install 'captcha-lab[audio]'"},
        )
    model = WhisperModel(model_id, device="cpu", compute_type="int8")
    segments, info = model.transcribe(str(audio_path), language=language)
    transcript = " ".join(segment.text.strip() for segment in segments).strip()
    code = normalize_transcript(transcript, digits_only=digits_only)
    return SolveResult(
        task="audio",
        answer=code,
        confidence=None,
        abstained=not bool(code),
        model=f"faster-whisper:{model_id}",
        latency_ms=(time.perf_counter() - started) * 1000,
        detail={"transcript": transcript, "language": getattr(info, "language", language)},
    )
