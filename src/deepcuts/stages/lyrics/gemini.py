"""Audio-verified and audio-transcribed karaoke lyrics via Google AI Studio (Gemini API).

Solves forced-alignment overfitting when published/LRCLIB lyrics don't match the recording
(e.g. live performances with altered phrasing, phantom backing echoes not present in vocals.wav,
or arbitrary phonetic guesses like "mah-mah-mah-mah, hm, hm" over wordless outro vocalizations).

Uses pure `httpx` + `ffmpeg` (zero extra Python dependencies) and reads `$GEMINI_API_KEY`.
"""

from __future__ import annotations

import base64
import difflib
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


LRC_PREFIX_RE = re.compile(r"^((?:\[\d{1,2}:\d{2}(?:[.:]\d{1,3})?\])+)\s*(.*)$")


def phonetic_key(text: str) -> str:
    """Compact English consonant-skeleton phonetic key (zero external deps).

    Maps near-homophones ("I'll" / "All", "I'm" / "am", "know" / "no", "there" / "their",
    "your" / "you're", "fun" / "funs") to identical or near-identical keys while keeping
    distinct content words ("meat" / "sheet", "night" / "light", "wallet" / "bottle") apart.
    """
    s = re.sub(r"[^a-z\s]", "", text.lower()).strip()
    if not s:
        return ""
    out: list[str] = []
    for w in s.split():
        w = re.sub(r"^kn", "n", w)
        w = re.sub(r"^wr", "r", w)
        w = re.sub(r"^wh", "w", w)
        w = re.sub(r"ph", "f", w)
        w = re.sub(r"gh", "", w)
        w = re.sub(r"ck", "k", w)
        w = re.sub(r"qu", "kw", w)
        w = re.sub(r"sh|ch|tch", "X", w)
        w = re.sub(r"th", "T", w)
        w = re.sub(r"ng", "N", w)
        w = re.sub(r"c(?=[eiy])", "s", w)
        w = re.sub(r"c", "k", w)
        w = re.sub(r"x", "ks", w)
        w = re.sub(r"z", "s", w)
        w = re.sub(r"([aeiouy])[wh]+$", r"\1", w)
        lead_v = "V" if (w and w[0] in "aeiouy") else ""
        cons = re.sub(r"[aeiouy]+", "", w)
        cons = re.sub(r"(.)\1+", r"\1", cons)
        out.append(lead_v + cons)
    return "".join(out)


def phonetic_similarity(a: str, b: str) -> float:
    """Return phonetic similarity in [0, 1] between two short word spans."""
    ka, kb = phonetic_key(a), phonetic_key(b)
    if not ka or not kb:
        return 0.0
    if ka == kb:
        return 1.0
    base = difflib.SequenceMatcher(None, ka, kb).ratio()

    def _coarse(k: str) -> str:
        k = k.translate(str.maketrans("dtbpvf", "TTPPFF"))
        k = re.sub(r"[lnrN]", "L", k)
        return re.sub(r"(.)\1+", r"\1", k)

    c_ratio = difflib.SequenceMatcher(None, _coarse(ka), _coarse(kb)).ratio()
    score = 0.70 * base + 0.30 * c_ratio
    if ka[0] != kb[0] and ka[0] != "V" and kb[0] != "V":
        score *= 0.80
    return score


def _strip_lrc_prefix(line: str) -> tuple[str, str]:
    m = LRC_PREFIX_RE.match(line.strip())
    if m:
        return m.group(1), m.group(2).strip()
    return "", line.strip()


def _norm_tok(tok: str) -> str:
    return re.sub(r"[^a-z0-9']", "", tok.lower())


def _is_formatting_cleanup(o_span: list[str], v_span: list[str]) -> bool:
    """True when the replacement is purely spelling/punctuation cleanup (e.g. 'Con-trol my self'
    -> 'Control myself', '&' -> 'And'). Keep the cleaner verified form in those cases.
    """
    o_flat = re.sub(r"[^a-z0-9]", "", "".join(o_span).lower())
    v_flat = re.sub(r"[^a-z0-9]", "", "".join(v_span).lower())
    if o_flat and o_flat == v_flat:
        return True
    return " ".join(o_span).strip() == "&" and " ".join(v_span).strip().lower() == "and"


def _reconcile_line(
    official_body: str,
    verified_body: str,
    *,
    phonetic_threshold: float = 0.65,
) -> str:
    o_words = official_body.split()
    v_words = verified_body.split()
    if not o_words or not v_words:
        return verified_body
    o_norm = [_norm_tok(w) for w in o_words]
    v_norm = [_norm_tok(w) for w in v_words]
    sm = difflib.SequenceMatcher(None, o_norm, v_norm)
    rebuilt: list[str] = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            rebuilt.extend(v_words[j1:j2])
        elif tag == "insert":
            # Heard words that do not exist in official -> trust transcription fully
            rebuilt.extend(v_words[j1:j2])
        elif tag == "delete":
            # Phantom words/echoes omitted by audio verification -> trust deletion
            continue
        elif tag == "replace":
            o_span = o_words[i1:i2]
            v_span = v_words[j1:j2]
            if _is_formatting_cleanup(o_span, v_span):
                rebuilt.extend(v_span)
            elif phonetic_similarity(" ".join(o_span), " ".join(v_span)) >= phonetic_threshold:
                # Phonetically similar slip (e.g. "I'll" -> "All", "fun" -> "funs") -> trust official
                rebuilt.extend(o_span)
            else:
                # Distinct word actually sung differently -> trust transcription
                rebuilt.extend(v_span)
    return " ".join(rebuilt)


def reconcile_verified_with_official(
    verified_text: str,
    official_text: str,
    *,
    line_match_threshold: float = 0.50,
    phonetic_threshold: float = 0.65,
) -> str:
    """Reconcile audio-verified lyrics against the official/draft lyric sheet.

    - Phonetically similar substitutions on matched lines revert to official wording
      (prevents ASR reverb/homophone slips like "I'll bite my tongue" -> "All bite my tongue").
    - Inserted words, added verses/outros, deleted phantom echoes, and genuinely distinct
      live variations trust the audio transcription fully.
    """
    o_bodies = [body for ln in official_text.splitlines() if (body := _strip_lrc_prefix(ln)[1])]
    if not o_bodies:
        return verified_text

    o_norm_lines = [[_norm_tok(w) for w in b.split()] for b in o_bodies]
    out_lines: list[str] = []
    for raw_ln in verified_text.splitlines():
        if not raw_ln.strip():
            out_lines.append("")
            continue
        prefix, v_body = _strip_lrc_prefix(raw_ln)
        if not v_body:
            out_lines.append(raw_ln)
            continue
        v_norm = [_norm_tok(w) for w in v_body.split()]
        v_flat = re.sub(r"[^a-z0-9]", "", v_body.lower())
        best_idx = -1
        best_score = 0.0
        for idx, o_norm in enumerate(o_norm_lines):
            if not o_norm:
                continue
            o_flat = re.sub(r"[^a-z0-9]", "", o_bodies[idx].lower())
            if v_flat and o_flat == v_flat:
                best_score, best_idx = 1.0, idx
                break
            tok_sim = difflib.SequenceMatcher(None, o_norm, v_norm).ratio()
            ph_sim = phonetic_similarity(o_bodies[idx], v_body)
            score = max(tok_sim, 0.5 * tok_sim + 0.5 * ph_sim)
            if score > best_score:
                best_score = score
                best_idx = idx
        if best_idx >= 0 and best_score >= line_match_threshold:
            v_body = _reconcile_line(
                o_bodies[best_idx],
                v_body,
                phonetic_threshold=phonetic_threshold,
            )
        out_lines.append(f"{prefix} {v_body}".strip() if prefix else v_body)
    return "\n".join(out_lines).strip() + "\n"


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
        "6. Keep timestamps monotonically increasing and aligned to when each sung line begins.\n"
        "7. Ambiguity tie-breaker: when a word or phrase in the draft lyric sheet sounds phonetically "
        "plausible/similar to what is sung in a reverbed or dense mix (e.g. 'I'll' vs 'All', 'fun' vs 'funs', "
        "'I love' vs 'In a', 'Long for me' vs 'Want from me'), ALWAYS preserve the draft wording. Only "
        "replace a draft word when the singer clearly sings a genuinely different word."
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
    if mode == "verify" and draft_lyrics:
        cleaned = reconcile_verified_with_official(cleaned, draft_lyrics)
    kind = "lrc" if is_lrc(cleaned) else "txt"
    return cleaned, kind, f"gemini:{mode}:{model}"
