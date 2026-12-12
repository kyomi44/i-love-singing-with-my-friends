"""Frontier aligner: Qwen3-ForcedAligner-0.6B (Apache 2.0) inside vocal-island chunks.

Why Qwen3-ForcedAligner-0.6B:
  - Foundation audio-language forced aligner explicitly trained on singing and music/BGM as well as
    speech, avoiding the spiky-emission bias of speech-only CTC models (MMS).
  - Non-autoregressive timestamp prediction across word/character granularity, including native CJK.
  - Apache 2.0 licensed, 0.6B params (fast on a single L4 GPU), handles up to 5-minute chunks
    (we feed it bounded 5-35 s vocal-island chunks from Stage 1 + Stage 2).
"""

from __future__ import annotations

import logging
import subprocess
import tempfile
from pathlib import Path

from deepcuts.config import AlignConfig
from deepcuts.errors import MissingExtra
from deepcuts.models import Line, Word
from deepcuts.stages.align.coarse import (
    AlignmentChunk,
    build_silent_stanza_chunks,
    estimate_lrc_island_offset,
    group_into_chunks,
    match_lines_to_islands,
    transcribe_islands,
)
from deepcuts.stages.align.islands import Island, detect_islands, extract_vocal_features
from deepcuts.stages.align.matching import (
    expand_rhythmic_word,
    is_nonlexical_word,
    match_words,
)
from deepcuts.stages.align.polish import (
    calibrate_confidence,
    close_legato_gaps,
    fit_to_voicing,
    snap_to_onsets,
)
from deepcuts.stages.align.singability import detect_syllable_nuclei, repair_pileups
from deepcuts.text import is_alignable

log = logging.getLogger(__name__)

DEFAULT_QWEN3_MODEL = "Qwen/Qwen3-ForcedAligner-0.6B"

# ISO 639-3 (meta.language) -> Qwen3-ForcedAligner language name.
QWEN3_LANGUAGES: dict[str, str] = {
    "eng": "English",
    "chi": "Chinese",
    "zho": "Chinese",
    "cmn": "Chinese",
    "yue": "Cantonese",
    "jpn": "Japanese",
    "kor": "Korean",
    "fra": "French",
    "fre": "French",
    "deu": "German",
    "ger": "German",
    "spa": "Spanish",
    "ita": "Italian",
    "por": "Portuguese",
    "rus": "Russian",
    "ara": "Arabic",
    "tur": "Turkish",
    "vie": "Vietnamese",
    "tha": "Thai",
    "ind": "Indonesian",
    "hin": "Hindi",
}


def qwen3_language(iso639_3: str) -> str:
    """Map ISO 639-3 code to Qwen3-ForcedAligner's language name."""
    return QWEN3_LANGUAGES.get(iso639_3.lower().strip(), "English")


def _norm_chars(s: str) -> str:
    return "".join(ch for ch in s.lower() if ch.isalnum())


def map_qwen_tokens(
    words: list[Word], items: list[tuple[str, float, float]], offset: float
) -> None:
    """Map Qwen3-ForcedAligner `(text, start, end)` items back onto lyric `Word` objects.

    Handles both word-level outputs (English, Romance, etc.) and character-level outputs (CJK)
    where multiple returned items correspond to a single lyric word.
    """
    targets = [w for w in words if is_alignable(w.text)]
    if not targets or not items:
        return

    # Expand multi-beat rhythmic hyphenations (`mah-mah-mah-mah` -> 4 virtual proxies) so the
    # parent word spans all N rhythmic attacks rather than collapsing to 1 syllable.
    proxy_words: list[Word] = []
    proxy_groups: list[tuple[Word, list[Word]]] = []
    for w in targets:
        parts = expand_rhythmic_word(w.text)
        proxies = [Word(text=p) for p in parts]
        proxy_words.extend(proxies)
        proxy_groups.append((w, proxies))

    # Fast path: word-level alignment via SequenceMatcher.
    got_texts = [t for t, _, _ in items]
    mapping = match_words([pw.text for pw in proxy_words], got_texts)
    matched = sum(1 for m in mapping if m is not None)
    if matched >= max(1, len(proxy_words) // 2):
        for pw, idx in zip(proxy_words, mapping, strict=True):
            if idx is None:
                continue
            _, s, e = items[idx]
            pw.start = offset + float(s)
            pw.end = offset + float(e)
            pw.confidence = 0.05 if (float(e) - float(s)) < 0.03 else 0.85
        for orig_w, proxies in proxy_groups:
            timed_p = [pw for pw in proxies if pw.timed]
            if timed_p:
                orig_w.start = timed_p[0].start
                orig_w.end = timed_p[-1].end
                orig_w.confidence = min(pw.confidence or 0.85 for pw in timed_p)
        return

    # Character-span fallback (e.g. Japanese/Chinese where aligner returns per-character items).
    char_spans: list[tuple[str, float, float]] = []
    for text, s, e in items:
        norm = _norm_chars(text)
        if not norm:
            continue
        dur = max(0.0, float(e) - float(s))
        for k, ch in enumerate(norm):
            cs = float(s) + dur * k / len(norm)
            ce = float(s) + dur * (k + 1) / len(norm)
            char_spans.append((ch, cs, ce))

    if not char_spans:
        return
    cursor = 0
    for w in targets:
        want = _norm_chars(w.text)
        if not want:
            continue
        # Find where `want` matches starting from cursor (small lookahead for minor drops).
        found_start: int | None = None
        found_end: int | None = None
        for look in range(cursor, min(len(char_spans), cursor + 8)):
            if char_spans[look][0] == want[0]:
                end_pos = min(len(char_spans), look + len(want))
                found_start = look
                found_end = end_pos
                break
        if found_start is not None and found_end is not None and found_end > found_start:
            w.start = offset + char_spans[found_start][1]
            w.end = offset + char_spans[found_end - 1][2]
            w.confidence = 0.85
            cursor = found_end


def _slice_chunk(audio: Path, start: float, end: float, dst: Path) -> Path:
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-ss", f"{start:.3f}", "-to", f"{end:.3f}",
        "-i", str(audio),
        "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(dst),
    ]  # fmt: skip
    subprocess.run(cmd, check=True)
    return dst


def _cuda_dtype(torch_mod, device: str):
    """Select bfloat16 on Ampere+ (`sm_80+`), float16 on Turing/Volta (e.g. RTX 2080 `sm_75`),
    and float32 on CPU/MPS so 8GB Turing cards get native Tensor Core speed without bf16 emulation.
    """
    if not device.startswith("cuda"):
        return torch_mod.float32
    try:
        if torch_mod.cuda.is_available() and torch_mod.cuda.is_bf16_supported():
            return torch_mod.bfloat16
    except Exception:
        pass
    return torch_mod.float16


def split_inline_parenthetical(words: list[Word]) -> tuple[list[Word], list[Word]]:
    """Split a line's words into `(main_words, trailing_parenthetical_words)`.

    Songs like Black Country, New Road - Salem Sisters have trailing overlapping backing lines
    written inline: `As the fire beneath (just pray the rain will come to pass)`. Aligning the
    parenthetical backing words in the same 1D pass as the lead vocal steals the next lead line's
    entrance (`Creeps` crushed to 10ms). Separating trailing `(...)` words lets Qwen3 nail the
    lead vocal phrase cleanly, then places the trailing parenthetical echo into the inter-line
    window before the next lead line without ever pushing the next lead line late.
    """
    if len(words) < 3:
        return words, []
    open_idx: int | None = None
    for idx, w in enumerate(words):
        if idx > 0 and w.text.lstrip().startswith("("):
            open_idx = idx
            break
    if open_idx is None:
        return words, []
    if not words[-1].text.rstrip().endswith(")"):
        return words, []
    return words[:open_idx], words[open_idx:]


def _anchors_verified(lines: list[Line], islands: list[Island]) -> bool:
    """True when every line has an LRC anchor and >=80% of non-parenthetical lines land on real
    vocal islands (allowing 1-2 short ad-lib lines like `Yeah` / `(That's what's up)` without
    throwing away verified LRC anchors for the entire song).
    """
    if not lines or not islands or not all(line.anchor is not None for line in lines):
        return False
    anchors = [float(line.anchor) for line in lines]  # type: ignore[arg-type]
    if any(b < a - 0.05 for a, b in zip(anchors, anchors[1:], strict=False)):
        return False
    offset = estimate_lrc_island_offset(anchors, islands)
    core_dists: list[float] = []
    for line, a in zip(lines, anchors, strict=True):
        txt = line.text.strip()
        is_adlib = (txt.startswith("(") and txt.endswith(")")) or len(line.words) <= 1
        t = a + offset
        d = min(
            0.0 if (isl.start <= t <= isl.end) else min(abs(t - isl.start), abs(t - isl.end))
            for isl in islands
        )
        if not is_adlib or len(lines) <= 4:
            core_dists.append(d)
    if not core_dists:
        return False
    close = sum(1 for d in core_dists if d <= 1.6)
    sorted_d = sorted(core_dists)
    p90 = sorted_d[min(len(sorted_d) - 1, int(0.9 * len(sorted_d)))]
    return (close / len(core_dists)) >= 0.82 and p90 <= 3.5 and core_dists[0] <= 5.0


def _is_closed_hum(text: str) -> bool:
    alpha = "".join(ch for ch in text.lower() if ch.isalpha())
    return alpha in {"hm", "hmm", "hmmm", "mm", "mmm"}


def _find_rhythmic_burst(
    nuclei: list[float], t0: float, t1: float, beats: int
) -> tuple[float, float] | None:
    """Locate the most regular `beats`-syllable rhythmic burst inside `[t0, t1]`."""
    cand = [t for t in nuclei if t0 - 0.05 <= t <= t1 + 0.05]
    if len(cand) < beats or beats < 2:
        return None
    best_score = 1e9
    best_span: tuple[float, float] | None = None
    for k in range(len(cand) - beats + 1):
        seq = cand[k : k + beats]
        dts = [b - a for a, b in zip(seq, seq[1:], strict=False)]
        if any(dt < 0.20 or dt > 0.85 for dt in dts):
            continue
        mean_dt = sum(dts) / len(dts)
        variance = sum((dt - mean_dt) ** 2 for dt in dts) / len(dts)
        # Prefer tight rhythmic regularity (low tempo variance, ~0.35-0.55s beat spacing).
        score = variance + 0.08 * abs(mean_dt - 0.45)
        if score < best_score:
            best_score = score
            best_span = (max(t0, seq[0] - 0.05), min(t1, seq[-1] + max(0.35, mean_dt * 1.6)))
    return best_span


def align_nonlexical_lines_to_breaths(
    lines: list[Line],
    active: list[bool],
    levels_db: list[float],
    nuclei: list[float],
    frame_s: float,
    *,
    duration: float,
    line_bounds: list[tuple[float, float]] | None = None,
) -> None:
    """Re-layout pure non-lexical vocalization lines (`Ohh, ohh`, `Ohh, mah-mah-mah-mah, hm, hm`)
    across real breath-delimited sub-phrases whenever Qwen3 dumps all tokens into the first few
    seconds and leaves >2.0s of active singing uncovered.
    """
    n = min(len(active), len(levels_db))
    if n == 0 or frame_s <= 0:
        return

    for i, line in enumerate(lines):
        alignable = [w for w in line.words if is_alignable(w.text)]
        if len(alignable) < 2 or not all(is_nonlexical_word(w.text) for w in alignable):
            continue

        prev_end = lines[i - 1].end if (i > 0 and lines[i - 1].end is not None) else 0.0
        if line_bounds is not None and i < len(line_bounds):
            b_lo, b_hi = line_bounds[i]
            win_lo = max(prev_end + 0.06, b_lo)
            if i + 1 < len(lines):
                nxt_ln = lines[i + 1]
                nxt_align = [w for w in nxt_ln.words if is_alignable(w.text)]
                nxt_is_nonlex = bool(nxt_align) and all(
                    is_nonlexical_word(w.text) for w in nxt_align
                )
                if i + 1 < len(line_bounds) and nxt_is_nonlex:
                    win_hi = min(b_hi, line_bounds[i + 1][0] + 0.15)
                elif nxt_ln.start is not None:
                    win_hi = min(b_hi, float(nxt_ln.start) - 0.06)
                else:
                    win_hi = b_hi
            else:
                win_hi = min(duration, max(b_hi, win_lo + 20.0))
        else:
            win_lo = max(prev_end + 0.06, float(line.start or 0.0))
            nxt_s = (
                float(lines[i + 1].start)  # type: ignore[arg-type]
                if (i + 1 < len(lines) and lines[i + 1].start is not None)
                else min(duration, win_lo + 18.0)
            )
            win_hi = nxt_s - 0.06

        if win_hi - win_lo < 1.2:
            continue
        f_lo = max(0, int(win_lo / frame_s))
        f_hi = min(n, int(round(win_hi / frame_s)))
        if f_hi - f_lo < 10:
            continue
        win_peak = max(levels_db[f_lo:f_hi])
        if win_peak < -42.0:
            continue

        sung_floor = max(-37.0, win_peak - 19.0)
        sung_frames = [
            f
            for f in range(f_lo, f_hi)
            if levels_db[f] >= sung_floor
            and (active[f] or levels_db[f] >= max(-34.0, win_peak - 18.0))
        ]
        if len(sung_frames) * frame_s < 1.2:
            continue
        first_t = max(win_lo, sung_frames[0] * frame_s)
        last_t = min(win_hi, (sung_frames[-1] + 1) * frame_s)

        cur_start = float(line.start) if line.start is not None else last_t
        cur_end = float(line.end) if line.end is not None else first_t
        if (
            all(w.timed for w in alignable)
            and (last_t - cur_end) <= 2.0
            and (cur_start - first_t) <= 2.0
        ):
            continue

        # Segment [first_t, last_t] into breath-delimited sub-phrases.
        f0 = sung_frames[0]
        f1 = sung_frames[-1] + 1
        win_rad = max(5, int(round(0.60 / frame_s)))
        is_breath = [False] * (f1 - f0)
        for f in range(f0, f1):
            db = levels_db[f]
            if db < sung_floor:
                is_breath[f - f0] = True
                continue
            left_pk = max(levels_db[max(f0, f - win_rad) : f + 1])
            right_pk = max(levels_db[f : min(f1, f + win_rad)])
            if db <= min(left_pk, right_pk) - 8.5:
                is_breath[f - f0] = True

        min_breath_f = max(3, int(round(0.12 / frame_s)))
        sub_phrases: list[tuple[float, float, float]] = []  # (start_s, end_s, mean_db)
        cur_s: int | None = None
        b_run = 0
        for idx_rel, br in enumerate(is_breath):
            f = f0 + idx_rel
            if not br:
                if cur_s is None:
                    cur_s = f
                b_run = 0
            else:
                b_run += 1
                if cur_s is not None and b_run >= min_breath_f:
                    sp_e = f - b_run + 1
                    if (sp_e - cur_s) * frame_s >= 0.35:
                        mdb = sum(levels_db[cur_s:sp_e]) / max(1, sp_e - cur_s)
                        sub_phrases.append((cur_s * frame_s, sp_e * frame_s, mdb))
                    cur_s = None
        if cur_s is not None and (f1 - cur_s) * frame_s >= 0.35:
            mdb = sum(levels_db[cur_s:f1]) / max(1, f1 - cur_s)
            sub_phrases.append((cur_s * frame_s, f1 * frame_s, mdb))

        if not sub_phrases:
            sub_phrases = [(first_t, last_t, win_peak)]

        # Separate trailing closed-mouth hums (`hm, hm`) onto trailing softer hum sub-phrase(s)
        # when a clear breath + >=6 dB softness drop marks the hum coda.
        tail_hums = 0
        while tail_hums < len(alignable) - 1 and _is_closed_hum(
            alignable[len(alignable) - 1 - tail_hums].text
        ):
            tail_hums += 1

        main_words = alignable
        main_sps = sub_phrases
        if tail_hums > 0 and len(sub_phrases) >= 2 and sub_phrases[-1][2] <= win_peak - 6.0:
            hum_words = alignable[-tail_hums:]
            h_s, h_e, _ = sub_phrases[-1]
            h_step = max(0.20, (h_e - h_s) / len(hum_words))
            for k, hw in enumerate(hum_words):
                hw.start = round(h_s + k * h_step, 3)
                hw.end = round(
                    min(h_e, h_s + (k + 1) * h_step - (0.04 if k + 1 < len(hum_words) else 0.0)), 3
                )
                hw.confidence = 0.75
            main_words = alignable[:-tail_hums]
            main_sps = sub_phrases[:-1]

        if not main_words or not main_sps:
            continue

        m_lo = main_sps[0][0]
        m_hi = main_sps[-1][1]
        # Check if one of `main_words` is a >=3-beat rhythmic repeat (`mah-mah-mah-mah`) that locks
        # onto a clear rhythmic syllable-nucleus burst inside [m_lo, m_hi].
        rhythmic_idx = next(
            (k for k, w in enumerate(main_words) if len(expand_rhythmic_word(w.text)) >= 3),
            None,
        )
        placed = False
        if rhythmic_idx is not None:
            beats = len(expand_rhythmic_word(main_words[rhythmic_idx].text))
            # Search inside the sub-phrase overlapping the middle/back of main_sps
            burst = _find_rhythmic_burst(nuclei, m_lo, m_hi, beats)
            if burst is not None:
                b_s, b_e = burst
                # Extend b_e to the end of whichever sub-phrase contains b_s
                for sp_s, sp_e, _ in main_sps:
                    if sp_s - 0.15 <= b_s <= sp_e:
                        b_e = min(sp_e, max(b_e, sp_e))
                        break
                rw = main_words[rhythmic_idx]
                rw.start = round(b_s, 3)
                rw.end = round(min(b_e, b_s + 5.95), 3)
                rw.confidence = 0.80
                before_ws = main_words[:rhythmic_idx]
                after_ws = main_words[rhythmic_idx + 1 :]
                if before_ws:
                    _distribute_words_over_subphrases(
                        before_ws,
                        [(s, min(e, b_s - 0.06)) for s, e, _ in main_sps if s < b_s - 0.15],
                        m_lo,
                        max(m_lo + 0.2, b_s - 0.06),
                    )
                if after_ws:
                    _distribute_words_over_subphrases(
                        after_ws,
                        [(max(s, rw.end + 0.06), e) for s, e, _ in main_sps if e > rw.end + 0.15],
                        min(m_hi - 0.2, rw.end + 0.06),
                        m_hi,
                    )
                placed = True

        if not placed:
            _distribute_words_over_subphrases(
                main_words, [(s, e) for s, e, _ in main_sps], m_lo, m_hi
            )


def _distribute_words_over_subphrases(
    words: list[Word],
    sps: list[tuple[float, float]],
    fallback_lo: float,
    fallback_hi: float,
) -> None:
    """Place `words` across breath-delimited `(start, end)` sub-phrases without bridging breaths."""
    if not words:
        return
    clean_sps = [(s, e) for s, e in sps if e - s >= 0.20]
    if not clean_sps:
        clean_sps = [(fallback_lo, max(fallback_lo + 0.2 * len(words), fallback_hi))]

    if len(words) == len(clean_sps):
        for w, (s, e) in zip(words, clean_sps, strict=True):
            w.start = round(s, 3)
            w.end = round(min(e, s + 5.95), 3)
            w.confidence = 0.75
        return

    total_dur = sum(e - s for s, e in clean_sps)
    step = total_dur / len(words)
    cursor_sp = 0
    cursor_t = clean_sps[0][0]
    for k, w in enumerate(words):
        if cursor_sp >= len(clean_sps):
            cursor_sp = len(clean_sps) - 1
        sp_s, sp_e = clean_sps[cursor_sp]
        s = max(cursor_t, sp_s)
        rem_in_sp = sp_e - s
        if k == len(words) - 1:
            e = clean_sps[-1][1] if cursor_sp == len(clean_sps) - 1 else sp_e
        elif rem_in_sp <= step * 1.25 and cursor_sp + 1 < len(clean_sps):
            e = sp_e
            cursor_sp += 1
            cursor_t = clean_sps[cursor_sp][0]
        else:
            e = min(sp_e, s + step)
            cursor_t = e
        if e - s > 5.95:
            e = s + 5.95
        w.start = round(s, 3)
        w.end = round(max(s + 0.08, e), 3)
        w.confidence = 0.75


class Qwen3Aligner:
    """Four-stage frontier aligner: vocal islands -> coarse ASR match -> Qwen3 -> F0 polish."""

    name = "qwen3"

    def __init__(self, cfg: AlignConfig, device: str) -> None:
        try:
            import torch
            from qwen_asr import Qwen3ForcedAligner
        except ImportError as exc:
            raise MissingExtra("align-qwen", "qwen-asr", cause=str(exc)) from exc
        self._torch = torch
        self.cfg = cfg
        self.device = device
        model_id = cfg.qwen3_model or DEFAULT_QWEN3_MODEL
        dtype = _cuda_dtype(torch, device)
        device_map = "cuda:0" if device == "cuda" else device
        self.model = Qwen3ForcedAligner.from_pretrained(
            model_id,
            dtype=dtype,
            device_map=device_map,
        )

    def align(
        self, audio: Path, lines: list[Line], language: str, strategy: str
    ) -> tuple[list[Line], float | None]:
        out = [line.model_copy(deep=True) for line in lines]
        if not out:
            return out, None

        # Stage 1: Vocal features (energy + Silero VAD + SwiftF0) -> vocal islands.
        feats = extract_vocal_features(
            audio,
            rel_db=self.cfg.silence_rel_db if self.cfg.silence_rel_db is not None else 35.0,
            hangover_s=self.cfg.silence_hangover,
            use_vad=self.cfg.use_vad,
            use_f0=self.cfg.use_f0,
        )
        islands = detect_islands(
            feats.active,
            feats.levels_db,
            feats.vad_probs if feats.has_vad else None,
            feats.f0_voiced if feats.has_f0 else None,
            feats.frame_s,
            merge_gap=self.cfg.island_merge_gap,
            min_dur=self.cfg.island_min_dur,
            pad=self.cfg.island_pad,
        )
        log.info(
            "detected %d vocal islands (%.1fs active / %.1fs total)",
            len(islands),
            sum(isl.duration for isl in islands),
            feats.duration,
        )

        # Stage 2: Coarse ASR on islands + monotonic structural matching.
        has_anchors = all(line.anchor is not None for line in out)
        use_anchored = (strategy == "anchored" and has_anchors) or (
            strategy in ("islands", "auto") and _anchors_verified(out, islands)
        )
        tokens = (
            transcribe_islands(
                audio,
                islands,
                language,
                self.device,
                model_name=self.cfg.coarse_asr_model,
                aligner_model=self.model,
            )
            if (self.cfg.coarse_asr and islands and not use_anchored)
            else []
        )
        matches, offset = match_lines_to_islands(
            out,
            islands,
            tokens or None,
            duration=feats.duration,
            pad_before=self.cfg.window_pad_before,
            pad_after=self.cfg.window_pad_after,
        )
        grounded = bool(tokens) or has_anchors
        stanza_line_bounds: list[tuple[float, float]] | None = None
        if use_anchored or (has_anchors and offset is not None):
            chunks, stanza_line_bounds = build_silent_stanza_chunks(
                out,
                float(offset or 0.0),
                feats.active,
                feats.levels_db,
                feats.frame_s,
                feats.duration,
            )
        else:
            chunks = group_into_chunks(matches, grounded=grounded)
        log.info(
            "grouped %d lines into %d singing chunks (grounded=%s)", len(out), len(chunks), grounded
        )

        # Stage 3: Fine alignment inside each bounded singing chunk via Qwen3-ForcedAligner.
        # Trailing inline parenthetical backing phrases `Lead phrase (overlapping echo)` are
        # held aside during the main vocal pass so they never crush the next lead line's entrance,
        # then placed cleanly into the remaining inter-line window.
        paren_tails: list[tuple[int, list[Word]]] = []
        for li, ln in enumerate(out):
            mw, pw = split_inline_parenthetical(ln.words)
            if pw:
                ln.words = mw
                paren_tails.append((li, pw))

        lang_name = qwen3_language(language)
        with tempfile.TemporaryDirectory() as td:
            tmp_dir = Path(td)
            for ci, chunk in enumerate(chunks):
                chunk_words = [w for li in chunk.line_indices for w in out[li].words]
                alignable = [w for w in chunk_words if is_alignable(w.text)]
                if not alignable or chunk.end - chunk.start < 0.1:
                    continue
                chunk_wav = _slice_chunk(audio, chunk.start, chunk.end, tmp_dir / f"chunk_{ci}.wav")
                text = " ".join(part for w in alignable for part in expand_rhythmic_word(w.text))
                try:
                    with self._torch.inference_mode():
                        res = self.model.align(
                            audio=str(chunk_wav),
                            text=text,
                            language=lang_name,
                        )
                    items = [
                        (str(item.text), float(item.start_time), float(item.end_time))
                        for item in (res[0] if res else [])
                    ]
                    map_qwen_tokens(chunk_words, items, offset=chunk.start)
                except Exception as exc:
                    log.debug(
                        "qwen3 alignment failed on chunk %d (%.1f-%.1fs): %s",
                        ci,
                        chunk.start,
                        chunk.end,
                        exc,
                    )

            # Stage 3b: Single-bar Qwen3 rescue for any line dropped inside a multi-line stanza
            # chunk (e.g. repeated refrains skipped by multi-line attention) so `fill_missing`
            # never falls back to blind character-length linear interpolation (`conf=0.0`).
            rescue_bounds = (
                stanza_line_bounds
                if stanza_line_bounds is not None
                else [(m.start, m.end) for m in matches]
            )
            for li, ln_r in enumerate(out):
                al_r = [w for w in ln_r.words if is_alignable(w.text)]
                if (
                    not al_r
                    or all(w.timed for w in al_r)
                    or all(is_nonlexical_word(w.text) for w in al_r)
                ):
                    continue
                prev_ends = [float(w.end) for p in out[:li] for w in p.words if w.end is not None]
                next_starts = [
                    float(w.start) for nx in out[li + 1 :] for w in nx.words if w.start is not None
                ]
                b_lo, b_hi = rescue_bounds[li] if li < len(rescue_bounds) else (0.0, feats.duration)
                r_lo = max(prev_ends[-1] + 0.04 if prev_ends else 0.0, b_lo - 0.35)
                r_hi = min(
                    next_starts[0] - 0.04 if next_starts else feats.duration,
                    max(b_hi + 1.5, r_lo + 4.5),
                )
                if r_hi - r_lo < 0.35 and next_starts:
                    r_lo = max(0.0, (prev_ends[-1] + 0.02) if prev_ends else b_lo)
                    r_hi = min(feats.duration, next_starts[0] - 0.02)
                if r_hi - r_lo < 0.25 or r_hi - r_lo > 28.0:
                    continue
                for w in ln_r.words:
                    w.start = w.end = w.confidence = None
                retry_wav = _slice_chunk(audio, r_lo, r_hi, tmp_dir / f"retry_line_{li}.wav")
                r_text = " ".join(part for w in al_r for part in expand_rhythmic_word(w.text))
                try:
                    with self._torch.inference_mode():
                        res_r = self.model.align(
                            audio=str(retry_wav),
                            text=r_text,
                            language=lang_name,
                        )
                    r_items = [
                        (str(item.text), float(item.start_time), float(item.end_time))
                        for item in (res_r[0] if res_r else [])
                    ]
                    map_qwen_tokens(ln_r.words, r_items, offset=r_lo)
                    log.info(
                        "single-bar Qwen3 rescued dropped line %d in %.2f-%.2fs: %s",
                        li + 1,
                        r_lo,
                        r_hi,
                        ln_r.text,
                    )
                except Exception as exc:
                    log.debug("single-bar Qwen3 rescue failed on line %d: %s", li + 1, exc)

        # Free VRAM before loading 20ms CTC refinement (crucial on 8GB cards like RTX 2080).
        if self.device.startswith("cuda"):
            self._torch.cuda.empty_cache()

        # Stage 3.5: Two-brain refinement — Qwen3 nailed each line's [start, end] (even across
        # melismas), while 20ms monotonic CTC refines intra-line word flow on non-melisma lines
        # (eliminating Qwen3's 80ms frame quantization) and repairs any remaining pileups.
        from deepcuts.stages.align.prosody import vocal_floors as _vocal_floors

        _lf = _vocal_floors(feats.levels_db)[0] if feats.levels_db else -28.0
        # Inside already-grounded lyric bars, keep loud singing frames (>= loud_floor) active even
        # when speech-trained Silero VAD / monophonic F0 drops out on raspy singing or fricatives,
        # so neither `repair_pileups` nor `ctc._mask_silence` punches fake silence holes mid-phrase.
        singing_active = [
            a or (db >= _lf) for a, db in zip(feats.active, feats.levels_db, strict=False)
        ] or feats.active
        nuclei = detect_syllable_nuclei(
            feats.levels_db, feats.onset_strength, singing_active, feats.frame_s
        )
        per_line_chunks = use_anchored or (has_anchors and offset is not None)
        line_bounds = (
            stanza_line_bounds
            if stanza_line_bounds is not None
            else ([(m.start, m.end) for m in matches] if per_line_chunks else None)
        )
        ctc_repair = self._make_ctc_repair(audio, language, singing_active)
        if per_line_chunks and offset is not None and line_bounds is not None:
            self._repair_anchor_invasions(
                out,
                float(offset),
                line_bounds,
                singing_active,
                nuclei,
                feats.frame_s,
                ctc_repair=ctc_repair,
                levels_db=feats.levels_db,
                onset_strength=feats.onset_strength,
            )

        from deepcuts.stages.align.prosody import (
            enforce_acoustic_bar_invariants,
            ratchet_bar_edits,
            repair_prosody_and_cutoffs,
        )

        # Monotonic per-bar quality snapshot: no post-Qwen3 stage can worsen a bar's defect score
        # or overwrite real acoustic word timings with flat uniform spacing.
        snap = [ln.model_copy(deep=True) for ln in out]

        self._refine_lines_with_ctc(
            out,
            singing_active,
            feats.frame_s,
            ctc_repair,
            line_bounds=line_bounds,
            levels_db=feats.levels_db,
        )
        snap = ratchet_bar_edits(
            snap, out, singing_active, feats.levels_db, feats.frame_s, "ctc_refine"
        )

        repaired = repair_pileups(
            out,
            singing_active,
            nuclei,
            feats.frame_s,
            duration=feats.duration,
            realign_fn=ctc_repair,
            line_bounds=line_bounds,
            levels_db=feats.levels_db,
            onset_strength=feats.onset_strength,
        )
        if repaired:
            log.info("singability repair fixed %d collapsed/frozen span(s)", repaired)
        snap = ratchet_bar_edits(
            snap, out, feats.active, feats.levels_db, feats.frame_s, "repair_pileups"
        )

        # Recover post-silence line entrances where Qwen3 skipped a soft opening consonant/syllable
        # (e.g. breathy "Wishing they..." or "Maybe yes..." after a clean silent pause).
        self._recover_post_silence_entrances(
            out,
            chunks,
            feats.active,
            feats.levels_db,
            nuclei,
            feats.frame_s,
            ctc_repair=ctc_repair,
        )
        snap = ratchet_bar_edits(
            snap, out, feats.active, feats.levels_db, feats.frame_s, "recover_entrances"
        )

        # Recover missed opening melisma entrances on verified anchored lines (e.g. a 6s held
        # "Ohhhhh, hm" split by a micro-breath where Qwen3 latched onto the post-breath tail).
        if per_line_chunks and offset is not None:
            self._recover_anchored_melisma_starts(
                out, offset, feats.active, feats.levels_db, feats.frame_s
            )
            snap = ratchet_bar_edits(
                snap, out, feats.active, feats.levels_db, feats.frame_s, "recover_melisma"
            )

        # Stage 4: Sustained sung-vowel hold, closed-loop Stage 3.6 prosody/cutoff/chorus repair,
        # breath-locked non-lexical layout, and parentheticals.
        fit_to_voicing(
            out,
            singing_active,
            feats.f0_voiced,
            feats.frame_s,
            has_f0=feats.has_f0,
            levels_db=feats.levels_db,
            onset_strength=feats.onset_strength,
        )
        snap = ratchet_bar_edits(
            snap, out, singing_active, feats.levels_db, feats.frame_s, "fit_to_voicing"
        )

        prosody_fixed = repair_prosody_and_cutoffs(
            out,
            singing_active,
            feats.levels_db,
            feats.onset_strength,
            feats.frame_s,
            ctc_repair=ctc_repair,
        )
        if prosody_fixed:
            log.info("prosody & chorus-prior repair fixed %d bar(s)", prosody_fixed)
            snap = ratchet_bar_edits(
                snap, out, singing_active, feats.levels_db, feats.frame_s, "repair_prosody"
            )
            fit_to_voicing(
                out,
                singing_active,
                feats.f0_voiced,
                feats.frame_s,
                has_f0=feats.has_f0,
                levels_db=feats.levels_db,
                onset_strength=feats.onset_strength,
            )
            snap = ratchet_bar_edits(
                snap, out, singing_active, feats.levels_db, feats.frame_s, "fit_to_voicing_2"
            )
        align_nonlexical_lines_to_breaths(
            out,
            singing_active,
            feats.levels_db,
            nuclei,
            feats.frame_s,
            duration=feats.duration,
            line_bounds=line_bounds,
        )
        for li, pwords in paren_tails:
            mw = [w for w in out[li].words if w.timed]
            if not mw:
                out[li].words.extend(pwords)
                continue
            nxt_starts = [
                w.start for nxt_ln in out[li + 1 :] for w in nxt_ln.words if w.start is not None
            ]
            raw_hi = (
                nxt_starts[0] if nxt_starts else min(feats.duration, float(mw[-1].end) + 2.5)  # type: ignore[arg-type]
            )
            lo = float(mw[-1].end)  # type: ignore[arg-type]
            max_paren_span = max(1.0, 0.48 * len(pwords))
            hi = min(raw_hi, lo + max_paren_span)
            min_need = max(0.32, 0.10 * len(pwords))
            if hi - lo < min_need:
                last_w = mw[-1]
                last_dur = float(last_w.end) - float(last_w.start)  # type: ignore[arg-type]
                borrow = min(max(0.0, last_dur - 0.18), min_need - max(0.0, hi - lo))
                if borrow > 0:
                    last_w.end = round(float(last_w.end) - borrow, 3)  # type: ignore[arg-type]
                    lo = float(last_w.end)
            hi = max(hi, lo + min_need)
            step_p = (hi - lo) / max(1, len(pwords))
            for k, pw in enumerate(pwords):
                pw.start = round(lo + k * step_p, 3)
                pw.end = round(lo + (k + 1) * step_p, 3)
                pw.confidence = 0.35
            out[li].words.extend(pwords)
        snap_to_onsets(
            out,
            feats.onset_strength,
            singing_active,
            feats.frame_s,
            max_shift=self.cfg.onset_snap_ms / 1000.0,
        )
        if self.cfg.legato_gap_close:
            close_legato_gaps(out, singing_active, feats.frame_s)
        snap_paren = [ln.model_copy(deep=True) for ln in out]
        enforce_acoustic_bar_invariants(
            out, singing_active, feats.levels_db, feats.onset_strength, feats.frame_s
        )
        ratchet_bar_edits(
            snap_paren, out, singing_active, feats.levels_db, feats.frame_s, "acoustic_invariants"
        )
        calibrate_confidence(
            out, matches, singing_active, feats.f0_voiced, feats.frame_s, has_f0=feats.has_f0
        )
        return out, offset

    def _refine_lines_with_ctc(
        self,
        lines: list[Line],
        active: list[bool],
        frame_s: float,
        ctc_repair,
        *,
        line_bounds: list[tuple[float, float]] | None = None,
        levels_db: list[float] | None = None,
    ) -> None:
        """Refine intra-line word boundaries at 20ms CTC resolution inside Qwen3's line windows.

        A/B-gated by `line_prosody_penalty`:
          - Clean slow/melisma lines (mean word duration > 0.75s and zero prosody defects) keep
            Qwen3's singing-trained timings untouched.
          - Normal-speed lines only accept CTC if CTC introduces zero prosody/reverb-tail defects
            (preventing speech-trained CTC from dumping held sung vowels onto breath releases).
          - Slow lines where Qwen3 committed a melisma steal (`qwen_pen > 0`) allow CTC to rescue
            them when CTC strictly improves bar health.
        """
        from deepcuts.stages.align.prosody import line_prosody_penalty, vocal_floors

        n_act = len(active)
        lv = levels_db if levels_db is not None else []
        lf, bf = vocal_floors(lv[:n_act]) if lv else (-28.0, -35.5)
        for i, line in enumerate(lines):
            alignable = [w for w in line.words if is_alignable(w.text)]
            if len(alignable) < 2 or line.start is None or line.end is None:
                continue
            if all(is_nonlexical_word(w.text) for w in alignable):
                continue  # non-lexical vocalizations are handled by singing Qwen3 + breath layout
            span = line.end - line.start
            if span <= 0.15:
                continue
            is_slow = (span / len(alignable)) > 0.75
            qwen_pen = (
                line_prosody_penalty(
                    line.words, active, lv, frame_s, loud_floor=lf, breath_floor=bf
                )
                if lv
                else 0.0
            )
            timed_cur = [w for w in alignable if w.timed]
            max_interior_qwen = max(
                (float(w.end) - float(w.start) for w in timed_cur[:-1]),  # type: ignore[arg-type]
                default=0.0,
            )
            if is_slow and qwen_pen == 0.0 and max_interior_qwen < 1.35:
                continue  # clean slow/melisma line with compact interior words: keep Qwen3
            prev_end = lines[i - 1].end if (i > 0 and lines[i - 1].end is not None) else 0.0
            next_start = (
                lines[i + 1].start
                if (i + 1 < len(lines) and lines[i + 1].start is not None)
                else n_act * frame_s
            )
            f_lo = max(0, int(line.start / frame_s))
            f_hi = min(n_act, int(round(line.end / frame_s)))
            act_frames = [f for f in range(f_lo, f_hi) if active[f]]
            clean_start = act_frames[0] * frame_s if act_frames else line.start
            ws = max(prev_end, clean_start - 0.12)
            we = min(next_start, line.end + 0.20)
            if line_bounds is not None and i < len(line_bounds):
                ws = max(ws, line_bounds[i][0])
                we = min(we, line_bounds[i][1])
            if we - ws < 0.20:
                continue
            orig_last_end = line.end
            trial = [w.model_copy(deep=True) for w in line.words]
            for tw in trial:
                tw.start = tw.end = tw.confidence = None
            if ctc_repair(trial, ws, we) and all(tw.timed for tw in trial if is_alignable(tw.text)):
                timed_t = [tw for tw in trial if tw.timed]
                max_gap = max(
                    (b.start - a.end for a, b in zip(timed_t, timed_t[1:], strict=False)),  # type: ignore[operator]
                    default=0.0,
                )
                min_dur_t = min(
                    (float(tw.end) - float(tw.start) for tw in timed_t),  # type: ignore[arg-type]
                    default=0.0,
                )
                gap_cap = 0.25 if (is_slow and qwen_pen == 0.0) else 0.9
                if max_gap <= gap_cap and (not is_slow or min_dur_t >= 0.12):
                    # Speech-trained CTC emits spiky 1-frame tokens and <blank> on held sung
                    # vowels; never let CTC chop Qwen3's phrase-final vowel sustain when active.
                    if timed_t and orig_last_end is not None and timed_t[-1].end < orig_last_end:  # type: ignore[operator]
                        fa = max(0, int(float(timed_t[-1].end) / frame_s))  # type: ignore[arg-type]
                        fb = min(n_act, max(fa + 1, int(round(orig_last_end / frame_s))))
                        if sum(1 for f in range(fa, fb) if active[f]) / max(1, fb - fa) >= 0.65:
                            timed_t[-1].end = orig_last_end
                    if lv:
                        ctc_pen = line_prosody_penalty(
                            trial, active, lv, frame_s, loud_floor=lf, breath_floor=bf
                        )
                        if is_slow and qwen_pen == 0.0 and ctc_pen > 0.0:
                            continue
                        if is_slow and qwen_pen > 0.0 and ctc_pen >= qwen_pen:
                            continue
                        if not is_slow and ctc_pen > qwen_pen:
                            continue
                    line.words = trial

    @staticmethod
    def _repair_anchor_invasions(
        lines: list[Line],
        offset: float,
        line_bounds: list[tuple[float, float]],
        active: list[bool],
        nuclei: list[float],
        frame_s: float,
        *,
        ctc_repair=None,
        levels_db: list[float] | None = None,
        onset_strength: list[float] | None = None,
    ) -> None:
        """If Qwen3 skipped a bar inside a multi-line stanza chunk (pushing line `i` >=0.8s past
        line `i+1`'s anchor and crowding line `i+1` >1.1s late), re-partition lines `i` and `i+1`
        inside their anchored windows via 20ms CTC Viterbi or singing-prosody alignment.
        """
        from deepcuts.stages.align.prosody import realign_words_with_prosody
        from deepcuts.stages.align.singability import distribute_on_syllable_nuclei

        n_lines = len(lines)
        for i in range(n_lines - 1):
            ln_a, ln_b = lines[i], lines[i + 1]
            if ln_a.anchor is None or ln_b.anchor is None:
                continue
            ta = [w for w in ln_a.words if is_alignable(w.text) and w.timed]
            tb = [w for w in ln_b.words if is_alignable(w.text) and w.timed]
            if not ta or not tb:
                continue
            anc_a = float(ln_a.anchor) + offset
            anc_b = float(ln_b.anchor) + offset
            end_a = float(ta[-1].end)  # type: ignore[arg-type]
            start_b = float(tb[0].start)  # type: ignore[arg-type]
            # Line A invaded Line B's bar and pushed Line B >1.0s past its verified anchor
            if end_a > anc_b + 0.65 and start_b > anc_b + 1.0:
                prev_e = (
                    float(lines[i - 1].end) if (i > 0 and lines[i - 1].end is not None) else 0.0
                )
                win_a0 = max(prev_e + 0.05, min(float(ta[0].start), anc_a))  # type: ignore[arg-type]
                win_a1 = max(win_a0 + 0.5, anc_b - 0.05)
                win_b0 = anc_b - 0.35
                win_b1 = max(win_b0 + 0.6, float(tb[-1].end), line_bounds[i + 1][1])  # type: ignore[arg-type]
                for ln_x, w0, w1 in ((ln_a, win_a0, win_a1), (ln_b, win_b0, win_b1)):
                    done = False
                    if ctc_repair is not None:
                        trial = [w.model_copy(deep=True) for w in ln_x.words]
                        for tw in trial:
                            tw.start = tw.end = tw.confidence = None
                        if ctc_repair(trial, w0, w1) and all(
                            tw.timed for tw in trial if is_alignable(tw.text)
                        ):
                            ln_x.words = trial
                            done = True
                    if not done:
                        al_x = [w for w in ln_x.words if is_alignable(w.text)]
                        if levels_db:
                            realign_words_with_prosody(
                                al_x,
                                max(0.0, w0),
                                w1,
                                active,
                                levels_db,
                                onset_strength or [],
                                frame_s,
                            )
                        else:
                            distribute_on_syllable_nuclei(
                                al_x, max(0.0, w0), w1, active, nuclei, frame_s
                            )
                # Maintain strict monotonicity across the repaired boundary
                ta2 = [w for w in ln_a.words if w.timed]
                tb2 = [w for w in ln_b.words if w.timed]
                if ta2 and tb2 and float(ta2[-1].end) > float(tb2[0].start):  # type: ignore[arg-type]
                    ta2[-1].end = tb2[0].start

    @staticmethod
    def _recover_post_silence_entrances(
        lines: list[Line],
        chunks: list[AlignmentChunk],
        active: list[bool],
        levels_db: list[float],
        nuclei: list[float],
        frame_s: float,
        *,
        ctc_repair=None,
    ) -> None:
        """Snap/realign any post-silence line entrance that lags a sustained vocal burst by >240ms."""

        n = min(len(active), len(levels_db)) if levels_db else len(active)
        if n == 0 or frame_s <= 0 or not lines:
            return
        loud_floor = -30.0
        if levels_db:
            ranked = sorted(levels_db[:n])
            p95 = ranked[min(n - 1, int(0.95 * n))]
            loud_floor = max(-30.0, p95 - 14.0)
        breath_floor = loud_floor - 7.5

        chunk_starts = {ch.line_indices[0]: ch.start for ch in chunks if ch.line_indices}
        min_burst_f = max(1, int(round(0.14 / frame_s)))
        min_sil_f = max(1, int(round(0.22 / frame_s)))

        for i, line in enumerate(lines):
            alignable = [w for w in line.words if is_alignable(w.text) and w.timed]
            if not alignable or all(is_nonlexical_word(w.text) for w in alignable):
                continue
            w0 = alignable[0]
            s0 = float(w0.start)  # type: ignore[arg-type]
            e_last = float(alignable[-1].end)  # type: ignore[arg-type]
            prev_end = float(lines[i - 1].end) if (i > 0 and lines[i - 1].end is not None) else 0.0

            win_lo: float | None = None
            if i in chunk_starts:
                win_lo = max(prev_end + 0.08, chunk_starts[i])
            else:
                f_prev = max(0, int(round(prev_end / frame_s)))
                f_cur = min(n, int(s0 / frame_s))
                if f_cur - f_prev >= min_sil_f + min_burst_f:
                    # 1) Match check_late_line_onsets: detect >=0.22s breath/silence valley
                    sil_end_f: int | None = None
                    f = f_prev
                    while f < f_cur:
                        is_quiet = (not active[f]) or (
                            bool(levels_db) and levels_db[f] < breath_floor
                        )
                        if not is_quiet:
                            f += 1
                            continue
                        r0 = f
                        while f < f_cur and (
                            (not active[f]) or (bool(levels_db) and levels_db[f] < breath_floor)
                        ):
                            f += 1
                        if f - r0 >= min_sil_f:
                            sil_end_f = f
                    if sil_end_f is not None:
                        win_lo = sil_end_f * frame_s

                # 2) Uncovered inter-line legato pickup (0.55s <= gap <= 2.45s without full silence)
                if win_lo is None and levels_db and 0.55 <= (s0 - prev_end) <= 2.45:
                    g_lo = max(0, int((prev_end + 0.12) / frame_s))
                    g_hi = min(n, int((s0 - 0.06) / frame_s))
                    loud_dur = (
                        sum(1 for f in range(g_lo, g_hi) if levels_db[f] >= loud_floor) * frame_s
                    )
                    if loud_dur >= 0.48 and g_hi > g_lo + 2:
                        trough_f = min(range(g_lo, g_hi), key=lambda f: levels_db[f])
                        t_trough = trough_f * frame_s
                        # If prev line sustained up to the dip, extend prev line's final word to dip
                        if i > 0 and t_trough >= prev_end + 0.35:
                            prev_timed = [w for w in lines[i - 1].words if w.timed]
                            if prev_timed and not is_nonlexical_word(prev_timed[-1].text):
                                prev_timed[-1].end = round(min(s0 - 0.08, t_trough), 3)
                                prev_end = float(prev_timed[-1].end)
                        rem_loud = (
                            sum(1 for f in range(trough_f, g_hi) if levels_db[f] >= loud_floor)
                            * frame_s
                        )
                        if rem_loud >= 0.35:
                            win_lo = max(prev_end + 0.04, t_trough)

            if win_lo is None or s0 - win_lo <= 0.24:
                continue
            f_lo = max(0, int(win_lo / frame_s))
            f_hi = min(n, int(s0 / frame_s))
            # Find first sustained (>=140ms) loud vocal burst in [win_lo, s0] (immune to speech-VAD drop)
            attack_f: int | None = None
            run = 0
            for f in range(f_lo, f_hi):
                is_loud = (levels_db[f] >= loud_floor) if levels_db else active[f]
                if is_loud:
                    run += 1
                    if run >= min_burst_f:
                        attack_f = f - run + 1
                        break
                else:
                    run = 0
            if attack_f is None:
                continue
            t_attack = attack_f * frame_s
            lag = s0 - t_attack
            if lag <= 0.24 or lag > 4.0:
                continue

            # 1) Try 20ms CTC Viterbi across [t_attack - 0.08, e_last + 0.12]
            fixed_by_ctc = False
            if ctc_repair is not None and len(alignable) >= 2:
                trial = [w.model_copy(deep=True) for w in line.words]
                for tw in trial:
                    tw.start = tw.end = tw.confidence = None
                if ctc_repair(trial, max(prev_end, t_attack - 0.08), e_last + 0.12) and all(
                    tw.timed for tw in trial if is_alignable(tw.text)
                ):
                    timed_t = [tw for tw in trial if tw.timed]
                    if timed_t and abs(float(timed_t[0].start) - t_attack) <= 0.26:  # type: ignore[arg-type]
                        if float(timed_t[-1].end) < e_last:  # type: ignore[arg-type]
                            timed_t[-1].end = round(e_last, 3)
                        line.words = trial
                        fixed_by_ctc = True
            if fixed_by_ctc:
                continue

            # 2) Deterministic acoustic onset recovery: pull back ONLY word 1's onset so Qwen3's
            # real acoustic word timestamps on words 2..N are NEVER overwritten with flat spacing.
            new_w0_start = round(max(prev_end + 0.04, t_attack), 3)
            w0.start = new_w0_start
            if len(alignable) >= 2:
                next_w_s = float(alignable[1].start)  # type: ignore[arg-type]
                if float(w0.end) > next_w_s - 0.02:  # type: ignore[arg-type]
                    w0.end = round(max(new_w0_start + 0.08, next_w_s - 0.02), 3)
            if float(w0.end) < new_w0_start + 0.12:  # type: ignore[arg-type]
                lim_e = (
                    float(alignable[1].start) - 0.02  # type: ignore[arg-type]
                    if len(alignable) >= 2
                    else e_last
                )
                w0.end = round(max(new_w0_start + 0.08, min(lim_e, new_w0_start + 0.24)), 3)
            w0.confidence = max(float(w0.confidence or 0.0), 0.70)

    @staticmethod
    def _recover_anchored_melisma_starts(
        lines: list[Line],
        offset: float,
        active: list[bool],
        levels_db: list[float],
        frame_s: float,
    ) -> None:
        """Pull back a late line-initial word when >=1s of active/belted singing sits right at its
        verified LRC anchor (e.g. a 6s held "Ohhhhh, hm" split by a brief breath before "hm").
        """
        n = len(active)
        if n == 0 or frame_s <= 0:
            return
        has_db = len(levels_db) == n
        for i, line in enumerate(lines):
            if line.anchor is None:
                continue
            timed = [w for w in line.words if w.timed]
            if not timed:
                continue
            w0 = timed[0]
            prev_end = lines[i - 1].end if (i > 0 and lines[i - 1].end is not None) else 0.0
            exp_s = max(prev_end + 0.15, float(line.anchor) + offset)
            if float(w0.start) - exp_s <= 3.0:  # type: ignore[arg-type]
                continue
            f_lo = max(0, int((exp_s - 0.30) / frame_s))
            f_hi = min(n, int((float(w0.start) - 0.15) / frame_s))  # type: ignore[arg-type]
            act_frames = [
                f for f in range(f_lo, f_hi) if active[f] or (has_db and levels_db[f] >= -26.0)
            ]
            if len(act_frames) * frame_s >= 1.0:
                new_s = max(prev_end + 0.05, act_frames[0] * frame_s)
                if new_s < float(w0.start) - 1.0:  # type: ignore[arg-type]
                    w0.start = round(new_s, 3)
                    lim_e = (
                        float(timed[1].start) - 0.05  # type: ignore[arg-type]
                        if len(timed) > 1
                        else float(w0.end)  # type: ignore[arg-type]
                    )
                    mel_end = min(lim_e, new_s + 5.95, (act_frames[-1] + 1) * frame_s)
                    w0.end = round(max(float(w0.end), mel_end), 3)  # type: ignore[arg-type]
                    w0.confidence = max(float(w0.confidence or 0.0), 0.70)

    def _make_ctc_repair(self, audio: Path, language: str, active: list[bool]):
        """Lazy monotonic 20ms CTC Viterbi aligner (silence-masked) inside bounded windows."""
        state: dict[str, object] = {}

        def repair(words: list[Word], t0: float, t1: float) -> bool:
            if "failed" in state:
                return False
            if "ctc" not in state:
                try:
                    from deepcuts.stages.align.ctc import CtcAligner

                    ctc = CtcAligner(self.cfg, self.device)
                    wav = ctc._cfa.load_audio(str(audio), ctc.model.dtype, ctc.model.device)
                    with self._torch.inference_mode():
                        emissions, stride = ctc._cfa.generate_emissions(
                            ctc.model, wav, batch_size=self.cfg.batch_size
                        )
                    ctc.stride_ms = float(stride)
                    n_em = int(emissions.shape[0])
                    act_pad = (active + [False] * max(0, n_em - len(active)))[:n_em]
                    if any(act_pad):
                        emissions = ctc._mask_silence(emissions, act_pad)
                    state["ctc"] = ctc
                    state["emissions"] = emissions
                except Exception as exc:
                    log.debug(
                        "CTC two-brain repair unavailable (%s); using syllable-nuclei DP", exc
                    )
                    state["failed"] = True
                    return False
            ctc = state["ctc"]
            emissions = state["emissions"]
            return bool(ctc._align_words(emissions, words, t0, t1, language, "edges"))  # type: ignore[attr-defined]

        return repair
