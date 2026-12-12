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


def _encode_clip_mp3(vocals_wav: Path, start_s: float, end_s: float) -> bytes:
    with tempfile.TemporaryDirectory() as td:
        mp3 = Path(td) / "clip.mp3"
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-ss",
                f"{max(0.0, start_s):.3f}",
                "-to",
                f"{end_s:.3f}",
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


def _format_lrc_ts(sec: float) -> str:
    sec = max(0.0, float(sec))
    mm = int(sec // 60)
    ss = sec - mm * 60
    return f"[{mm:02d}:{ss:05.2f}]"


def _expand_long_nonlexical_text(txt: str, span_s: float) -> str:
    """Repeat a single sustained non-lexical vocalization ('Oh' -> 'Oh, oh') when its unbroken
    belt exceeds 5.6s so every aligned word stays <= 5.8s without hitting the 6s runaway cap.
    """
    import math

    from deepcuts.stages.align.matching import is_nonlexical_word

    words = txt.split()
    if not words or not all(is_nonlexical_word(w) for w in words):
        return txt
    needed = max(len(words), int(math.ceil(max(0.5, span_s) / 5.4)))
    if needed <= len(words):
        return txt
    base = words[-1].rstrip(",.;:!?")
    out = [w.rstrip(",") for w in words]
    while len(out) < needed:
        out.append(base.lower())
    return ", ".join(out)


def compute_window_stem_sbr(
    vocals_wav: Path,
    instrumental_wav: Path | None,
    t0: float,
    t1: float,
) -> tuple[float, float]:
    """Compute `(median_sbr_db, p90_sbr_db)` where `SBR = vocals_db - instrumental_db` over `[t0, t1]`.

    Real unaccompanied or foreground singing has `p90_sbr_db > 0 dB` (often `+3` to `+45 dB`),
    whereas Roformer synth/guitar bleed leaking from a loud instrumental pad has strongly negative
    SBR (`median <= -8 dB`, `p90 <= -2.5 dB`).
    """
    if instrumental_wav is None or not instrumental_wav.exists():
        return 10.0, 15.0
    from deepcuts.stages.align.islands import extract_vocal_features

    fv = extract_vocal_features(vocals_wav, use_vad=False, use_f0=False)
    fi = extract_vocal_features(instrumental_wav, use_vad=False, use_f0=False)
    n = min(len(fv.levels_db), len(fi.levels_db))
    a = max(0, int(t0 / fv.frame_s))
    b = min(n, max(a + 1, int(round(t1 / fv.frame_s))))
    if b <= a:
        return 0.0, 0.0
    sbr = sorted(fv.levels_db[f] - fi.levels_db[f] for f in range(a, b))
    med = sbr[len(sbr) // 2]
    p90 = sbr[min(len(sbr) - 1, int(0.9 * len(sbr)))]
    return round(float(med), 1), round(float(p90), 1)


def fill_uncovered_vocal_spans(
    vocals_wav: Path,
    meta: SongMeta,
    uncovered_windows: list[tuple[float, float, str, str]],
    current_lrc: str,
    *,
    model: str = "gemini-3.5-flash",
    api_key_env: str = "GEMINI_API_KEY",
    timeout: float = 120.0,
    bleed_spans_out: list[tuple[float, float]] | None = None,
    mix_wav: Path | None = None,
    instrumental_wav: Path | None = None,
) -> tuple[str, int]:
    """Second-pass Dual-Clip (`Full Mix` + `Vocal Stem`) + Cross-Stem `SBR` Gemini check over
    uncovered vocal-stem islands.

    Passing both the original full mix clip and the isolated vocal stem clip prevents formant-shaped
    Roformer synth/guitar bleed from fooling the audio model into hallucinating ghostly 'Mmm'/'Ah'
    hums when no lead singer is present.
    """
    import json as _json

    from deepcuts.stages.align.matching import is_nonlexical_word

    if not uncovered_windows:
        return current_lrc, 0
    api_key = os.environ.get(api_key_env, "").strip()
    if not api_key:
        return current_lrc, 0

    has_mix = mix_wav is not None and mix_wav.exists()
    parts: list[dict] = [
        {
            "text": (
                f"You are auditing {len(uncovered_windows)} unaligned audio window(s) from "
                f"{meta.artist} — {meta.title} (language: {meta.language}) to decide whether karaoke lyrics "
                "should be displayed.\n"
                + (
                    "For each window, you receive PAIR (A = FULL ORIGINAL MIX, B = SEPARATED VOCAL STEM) plus "
                    "measured Vocal-minus-Instrumental Stem Ratio (`SBR`).\n"
                    "CRITICAL WARNING: Vocal stem separators (Roformer) pass human formant bands (300Hz-3.5kHz), "
                    "so shoegaze synths, plucked synth leads, fuzz guitars, or ambient textures leaking into B "
                    "often sound deceptively like ghostly 'Mmm' or 'Aaah' humming if you only listen to B! "
                    "Always listen to A (FULL MIX) first, then B (VOCAL STEM).\n"
                    if has_mix
                    else ""
                )
                + "Classify `kind` for each window as either:\n"
                '- `"sung"`: A real foreground human lead singer is clearly singing words or a deliberate lead vocal melody/ad-lib that a karaoke singer sings along to.\n'
                '- `"bleed"`: Instrumental synth/guitar/organ bleed, room/crowd applause, unvoiced breath, OR an indistinct ambient background pad/texture with NO foreground human lead vocal.\n'
                "Rules:\n"
                "1. For `sung` clips, provide every distinct sung phrase with `offset_s` and `end_s` in seconds from the START of that clip (`0.0` .. clip duration).\n"
                "2. Do NOT repeat `prev_line` or `next_line` if you only hear a <=0.3s tail/pickup at the clip edge.\n"
                '3. For `bleed` clips, return `"kind": "bleed", "lines": []`.\n'
                '4. Return strict JSON: `{"clips": [{"id": 1, "kind": "sung", "lines": [{"offset_s": 0.1, "end_s": 6.4, "text": "..."}]}]}`.'
            )
        }
    ]

    clip_meta: list[tuple[int, float, float, float, float, str, str, float, float]] = []
    for idx, (t0, t1, prev_txt, nxt_txt) in enumerate(uncovered_windows, start=1):
        c0 = max(0.0, t0 - 0.15)
        c1 = max(c0 + 0.5, t1 + 0.15)
        sbr_med, sbr_p90 = compute_window_stem_sbr(vocals_wav, instrumental_wav, t0, t1)
        vox_mp3 = _encode_clip_mp3(vocals_wav, c0, c1)
        clip_meta.append((idx, t0, t1, c0, c1, prev_txt, nxt_txt, sbr_med, sbr_p90))
        parts.append(
            {
                "text": (
                    f"\n--- WINDOW {idx} (duration {c1 - c0:.2f}s; song time {c0:.1f}s–{c1:.1f}s; "
                    f"vox-inst SBR median={sbr_med:+.1f}dB, p90={sbr_p90:+.1f}dB; "
                    f"prev_line={prev_txt!r}; next_line={nxt_txt!r}) ---"
                )
            }
        )
        if has_mix and mix_wav is not None:
            mix_mp3 = _encode_clip_mp3(mix_wav, c0, c1)
            parts.append({"text": f"WINDOW {idx}A — FULL ORIGINAL MIX:"})
            parts.append(
                {
                    "inline_data": {
                        "mime_type": "audio/mpeg",
                        "data": base64.b64encode(mix_mp3).decode("ascii"),
                    }
                }
            )
            parts.append({"text": f"WINDOW {idx}B — SEPARATED VOCAL STEM:"})
        parts.append(
            {
                "inline_data": {
                    "mime_type": "audio/mpeg",
                    "data": base64.b64encode(vox_mp3).decode("ascii"),
                }
            }
        )

    url = f"{GEMINI_API_BASE}/{model}:generateContent"
    payload = {
        "contents": [{"parts": parts}],
        "generationConfig": {"temperature": 0.1, "responseMimeType": "application/json"},
    }
    resp = httpx.post(url, params={"key": api_key}, json=payload, timeout=timeout)
    if resp.status_code != 200:
        log.warning("Gemini uncovered-span fill HTTP %d: %s", resp.status_code, resp.text[:200])
        return current_lrc, 0
    try:
        raw_txt = "".join(
            p.get("text", "") for p in resp.json()["candidates"][0]["content"]["parts"]
        )
        parsed = _json.loads(raw_txt)
        clips_map = {int(c["id"]): c for c in parsed.get("clips", [])}
    except Exception as exc:
        log.warning("Could not parse Gemini uncovered-span JSON: %s", exc)
        return current_lrc, 0

    # Parse existing timestamped LRC entries
    entries: list[tuple[float, str]] = []
    for raw_ln in current_lrc.splitlines():
        m = LRC_PREFIX_RE.match(raw_ln.strip())
        if not m:
            continue
        ts_block, body = m.group(1), m.group(2).strip()
        if not body:
            continue
        tm = re.search(r"\[(\d{1,2}):(\d{2}(?:[.:]\d{1,3})?)\]", ts_block)
        if tm:
            t_val = int(tm.group(1)) * 60.0 + float(tm.group(2).replace(":", "."))
            entries.append((t_val, body))

    def _norm(s: str) -> str:
        return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()

    added = 0
    for cid, raw_t0, raw_t1, c0, c1, prev_txt, nxt_txt, sbr_med, sbr_p90 in clip_meta:
        dur = c1 - c0
        c_obj = clips_map.get(cid, {})
        kind = str(c_obj.get("kind", "sung")).lower()
        c_lines = c_obj.get("lines", []) or []
        if kind in ("bleed", "stem_bleed_or_pad") or not c_lines:
            if kind in ("bleed", "stem_bleed_or_pad") and bleed_spans_out is not None:
                bleed_spans_out.append((round(raw_t0, 2), round(raw_t1, 2)))
            continue
        clip_added = 0
        saw_bleed_hum = False
        for item in c_lines:
            txt = str(item.get("text", "")).strip()
            txt = re.sub(r"^\[\d{1,2}:\d{2}(?:[.:]\d{1,3})?\]\s*", "", txt).strip()
            if not txt or txt.upper() in (
                "NONE",
                "SILENT",
                "[SILENT]",
                "[INSTRUMENTAL]",
                "BLEED",
                "CROWD_OR_BLEED",
                "STEM_BLEED_OR_PAD",
            ):
                continue
            # Physical SBR veto: if instrumental is >=3.0 dB louder at p90 and >=8.5 dB louder at
            # median, a pure non-lexical hum ('Mmm'/'Ah') is formant-shaped instrumental bleed.
            if (
                sbr_p90 <= -3.0
                and sbr_med <= -8.5
                and all(is_nonlexical_word(w) for w in txt.split())
            ):
                saw_bleed_hum = True
                continue
            off = max(0.0, min(dur - 0.1, float(item.get("offset_s", 0.0))))
            end_off = max(off + 0.4, min(dur, float(item.get("end_s", dur))))
            abs_t = c0 + off
            nt = _norm(txt)
            if not nt:
                continue
            if any(_norm(eb) == nt and abs(et - abs_t) < 2.5 for et, eb in entries):
                continue
            if dur < 4.5 and (nt == _norm(prev_txt) and off < 0.7):
                continue
            if dur < 4.5 and (nt == _norm(nxt_txt) and (dur - off) < 0.9):
                continue
            txt = _expand_long_nonlexical_text(txt, end_off - off)
            entries.append((round(abs_t, 2), txt))
            added += 1
            clip_added += 1
        if (
            clip_added == 0
            and bleed_spans_out is not None
            and (kind in ("bleed", "stem_bleed_or_pad") or saw_bleed_hum)
        ):
            bleed_spans_out.append((round(raw_t0, 2), round(raw_t1, 2)))

    if added == 0:
        return current_lrc, 0
    entries.sort(key=lambda pair: pair[0])
    merged_lrc = "\n".join(f"{_format_lrc_ts(t)} {body}" for t, body in entries) + "\n"
    return merged_lrc, added
