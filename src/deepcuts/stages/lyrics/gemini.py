"""Audio-verified and audio-transcribed karaoke lyrics via Google AI Studio (Gemini API).

Solves forced-alignment overfitting when published/LRCLIB lyrics don't match the recording
(e.g. live performances with altered phrasing, phantom backing echoes not present in vocals.wav,
or arbitrary phonetic guesses like "mah-mah-mah-mah, hm, hm" over wordless outro vocalizations).

Uses pure `httpx` + `ffmpeg` (zero extra Python dependencies) and reads `$GEMINI_API_KEY`.
"""

from __future__ import annotations

import base64
import logging
import os
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Literal

import httpx

from deepcuts.errors import DeepcutsError
from deepcuts.models import SongMeta
from deepcuts.stages.lyrics.lrc import is_lrc

log = logging.getLogger(__name__)

GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"
FENCE_RE = re.compile(r"^```[a-zA-Z0-9_-]*\s*\n(.*?)\n```$", re.DOTALL)


def _encode_vocals_mp3(vocals_wav: Path) -> bytes:
    """Compact mono 64kbps MP3 (~0.5 MB/min) well inside Gemini's 20 MB inline audio limit."""
    with tempfile.TemporaryDirectory() as td:
        mp3 = Path(td) / "vocals.mp3"
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(vocals_wav),
                "-ac",
                "1",
                "-ar",
                "24000",
                "-b:a",
                "64k",
                str(mp3),
            ],
            check=True,
        )
        return mp3.read_bytes()


def _clean_response_text(raw: str) -> str:
    txt = raw.strip()
    m = FENCE_RE.match(txt)
    if m:
        txt = m.group(1).strip()
    lines = [ln.rstrip() for ln in txt.splitlines()]
    # Drop leading commentary lines if any slipped before the first LRC timestamp
    first_lrc = next((i for i, ln in enumerate(lines) if re.match(r"^\[\d{1,2}:\d{2}", ln)), None)
    if first_lrc is not None and first_lrc > 0:
        lines = lines[first_lrc:]
    return "\n".join(lines).strip() + "\n"


def _build_prompt(
    mode: Literal["verify", "transcribe"],
    meta: SongMeta,
    draft_lyrics: str | None,
) -> str:
    base_rules = (
        "You are preparing an exact singable karaoke lyric sheet from an isolated vocal stem.\n"
        f"Track: {meta.artist} — {meta.title} (language: {meta.language}, duration: {meta.duration:.0f}s).\n"
        "Strict rules:\n"
        "1. Output ONLY timestamped LRC lines in `[mm:ss.xx] lyric text` format — no commentary, "
        "no markdown code fences, no section headers like [Chorus] or [Verse].\n"
        "2. Transcribe ONLY words actually sung aloud in this vocal stem. Never invent words "
        "during instrumental breaks.\n"
        "3. Keep EVERY audible sung word, post-line ad-lib (e.g. a trailed 'yeah' after a line), "
        "repeated refrain, and live variation exactly as performed.\n"
        "4. Omit phantom parenthetical echoes ONLY when that time span is genuinely silent in this vocal stem.\n"
        "5. Keep audible rhythmic vocalizations and hums ('Ohh, ohh', 'mah-mah-mah-mah', 'hm, hm', 'la-la') "
        "when the singer actually vocalizes them in the stem — never delete real sung outro vocalizations.\n"
        "6. Keep timestamps monotonically increasing and aligned to when each sung line begins."
    )
    if mode == "verify" and draft_lyrics:
        return (
            base_rules
            + "\n\nBelow is the published/draft lyric sheet. Listen carefully to the vocal stem "
            "and return the AUDIO-VERIFIED LRC: preserve correct spelling and accurate timestamps "
            "where they match the audio, fix any lines the singer changed/repeated/skipped, drop "
            "phantom echoes not in the audio, and remove arbitrary non-lexical filler.\n\n"
            f"--- DRAFT LYRICS ---\n{draft_lyrics.strip()}\n--- END DRAFT ---"
        )
    return (
        base_rules + "\n\nListen carefully to the full vocal stem and transcribe every sung line."
    )


def transcribe_or_verify_lyrics(
    vocals_wav: Path,
    meta: SongMeta,
    *,
    mode: Literal["verify", "transcribe"] = "verify",
    draft_lyrics: str | None = None,
    model: str = "gemini-3.5-flash",
    api_key_env: str = "GEMINI_API_KEY",
    timeout: float = 120.0,
) -> tuple[str, str, str]:
    """Call Gemini native audio via Google AI Studio REST API.

    Returns `(content, kind, source)` where `kind` is `"lrc"` or `"txt"`.
    """
    api_key = os.environ.get(api_key_env, "").strip()
    if not api_key:
        raise DeepcutsError(
            f"lyrics.mode={mode!r} requires ${api_key_env} (your Google AI Studio API key). "
            f"Export it first: export {api_key_env}='...'"
        )
    mp3_bytes = _encode_vocals_mp3(vocals_wav)
    prompt = _build_prompt(mode, meta, draft_lyrics)
    url = f"{GEMINI_API_BASE}/{model}:generateContent"
    payload = {
        "contents": [
            {
                "parts": [
                    {
                        "inline_data": {
                            "mime_type": "audio/mpeg",
                            "data": base64.b64encode(mp3_bytes).decode("ascii"),
                        }
                    },
                    {"text": prompt},
                ]
            }
        ],
        "generationConfig": {"temperature": 0.1},
    }
    try:
        resp = httpx.post(
            url,
            params={"key": api_key},
            json=payload,
            timeout=timeout,
        )
    except Exception as exc:
        raise DeepcutsError(f"Gemini lyrics API request failed: {exc}") from exc
    if resp.status_code != 200:
        detail = resp.text[:300]
        raise DeepcutsError(f"Gemini lyrics API error (HTTP {resp.status_code}): {detail}")
    data = resp.json()
    try:
        parts = data["candidates"][0]["content"]["parts"]
        raw_text = "".join(p.get("text", "") for p in parts)
    except (KeyError, IndexError, TypeError) as exc:
        raise DeepcutsError(f"Unexpected Gemini response shape: {data}") from exc
    cleaned = _clean_response_text(raw_text)
    if not cleaned.strip():
        raise DeepcutsError("Gemini returned empty lyrics")
    kind = "lrc" if is_lrc(cleaned) else "txt"
    return cleaned, kind, f"gemini:{mode}:{model}"
