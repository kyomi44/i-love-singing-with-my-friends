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
    estimate_lrc_island_offset,
    group_into_chunks,
    match_lines_to_islands,
    transcribe_islands,
)
from deepcuts.stages.align.islands import Island, detect_islands, extract_vocal_features
from deepcuts.stages.align.matching import match_words, normalize_melisma_word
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

    # Fast path: word-level alignment via SequenceMatcher.
    got_texts = [t for t, _, _ in items]
    mapping = match_words([w.text for w in targets], got_texts)
    matched = sum(1 for m in mapping if m is not None)
    if matched >= max(1, len(targets) // 2):
        for w, idx in zip(targets, mapping, strict=True):
            if idx is None:
                continue
            _, s, e = items[idx]
            w.start = offset + float(s)
            w.end = offset + float(e)
            # Honest confidence: collapsed zero-duration NAR tokens never get 0.85.
            w.confidence = 0.05 if (float(e) - float(s)) < 0.03 else 0.85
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
        if use_anchored or (has_anchors and offset is not None):
            chunks = [
                AlignmentChunk(start=m.start, end=m.end, line_indices=[m.line_idx]) for m in matches
            ]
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
                text = " ".join(normalize_melisma_word(w.text) for w in alignable)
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

        # Free VRAM before loading 20ms CTC refinement (crucial on 8GB cards like RTX 2080).
        if self.device.startswith("cuda"):
            self._torch.cuda.empty_cache()

        # Stage 3.5: Two-brain refinement — Qwen3 nailed each line's [start, end] (even across
        # melismas), while 20ms monotonic CTC refines intra-line word flow on non-melisma lines
        # (eliminating Qwen3's 80ms frame quantization) and repairs any remaining pileups.
        nuclei = detect_syllable_nuclei(
            feats.levels_db, feats.onset_strength, feats.active, feats.frame_s
        )
        per_line_chunks = use_anchored or (has_anchors and offset is not None)
        line_bounds = [(m.start, m.end) for m in matches] if per_line_chunks else None
        ctc_repair = self._make_ctc_repair(audio, language, feats.active)
        self._refine_lines_with_ctc(
            out, feats.active, feats.frame_s, ctc_repair, line_bounds=line_bounds
        )
        repaired = repair_pileups(
            out,
            feats.active,
            nuclei,
            feats.frame_s,
            duration=feats.duration,
            realign_fn=ctc_repair,
            line_bounds=line_bounds,
        )
        if repaired:
            log.info("singability repair fixed %d collapsed/frozen span(s)", repaired)

        # Recover missed opening melisma entrances on verified anchored lines (e.g. a 6s held
        # "Ohhhhh, hm" split by a micro-breath where Qwen3 latched onto the post-breath tail).
        if per_line_chunks and offset is not None:
            self._recover_anchored_melisma_starts(
                out, offset, feats.active, feats.levels_db, feats.frame_s
            )

        # Stage 4: Sustained sung-vowel hold, trailing inline parentheticals, onset snap, legato.
        fit_to_voicing(
            out,
            feats.active,
            feats.f0_voiced,
            feats.frame_s,
            has_f0=feats.has_f0,
            levels_db=feats.levels_db,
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
            feats.active,
            feats.frame_s,
            max_shift=self.cfg.onset_snap_ms / 1000.0,
        )
        if self.cfg.legato_gap_close:
            close_legato_gaps(out, feats.active, feats.frame_s)
        calibrate_confidence(
            out, matches, feats.active, feats.f0_voiced, feats.frame_s, has_f0=feats.has_f0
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
    ) -> None:
        """Refine intra-line word boundaries at 20ms CTC resolution inside Qwen3's line windows.

        Melisma lines (mean word duration > 0.75s, e.g. long held vowels where speech CTC
        hallucinates extra transitions) keep Qwen3's singing-trained timings untouched.
        """
        n_act = len(active)
        for i, line in enumerate(lines):
            alignable = [w for w in line.words if is_alignable(w.text)]
            if len(alignable) < 2 or line.start is None or line.end is None:
                continue
            span = line.end - line.start
            if span <= 0.15 or (span / len(alignable)) > 0.75:
                continue  # slow/melisma line: keep singing-trained Qwen3 timings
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
                if max_gap <= 0.9:
                    # Speech-trained CTC emits spiky 1-frame tokens and <blank> on held sung
                    # vowels; never let CTC chop Qwen3's phrase-final vowel sustain when active.
                    if timed_t and orig_last_end is not None and timed_t[-1].end < orig_last_end:  # type: ignore[operator]
                        fa = max(0, int(float(timed_t[-1].end) / frame_s))  # type: ignore[arg-type]
                        fb = min(n_act, max(fa + 1, int(round(orig_last_end / frame_s))))
                        if sum(1 for f in range(fa, fb) if active[f]) / max(1, fb - fa) >= 0.65:
                            timed_t[-1].end = orig_last_end
                    line.words = trial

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
