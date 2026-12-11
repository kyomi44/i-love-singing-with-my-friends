"""Stage 2: Coarse structural alignment of known lyrics to vocal islands.

Decouples *where in the song each line is sung* from *exact word-level boundaries*:
  1. Optionally transcribe only the vocal islands with a fast ASR model (Whisper turbo / Qwen3-ASR).
     On a 9-minute song with 90 s of singing, ASR only runs on those 90 s.
  2. Align the known lyric words to the island transcript with fuzzy monotonic sequence alignment
     (semi-global Needleman-Wunsch), so repeated choruses stay in order, ad-libs/humming in the
     audio are skipped cheaply, and garbage LRC stamps (e.g. 0:00 for a 2:53 intro) can't mislead.
  3. Group contiguous lines into bounded `AlignmentChunk`s inside their true vocal islands so the
     fine aligner (Stage 3) never sees long instrumentals.

When ASR is unavailable or disabled, falls back to matching lines against vocal islands using an
outlier-robust LRC-to-island shift search (or proportional island mapping for unsynced lyrics).

All matching and chunking logic is pure Python and unit-tested without ML models.
"""

from __future__ import annotations

import difflib
import logging
import statistics
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from deepcuts.models import Line
from deepcuts.stages.align.islands import Island
from deepcuts.stages.align.matching import normalize_melisma_word
from deepcuts.text import is_alignable

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class TimedToken:
    """One word/token produced by coarse island ASR on the real song timeline."""

    text: str
    start: float
    end: float
    island_idx: int


@dataclass
class LineMatch:
    """Coarse placement of a single lyric line onto the song timeline."""

    line_idx: int
    start: float
    end: float
    island_indices: list[int] = field(default_factory=list)
    text_sim: float | None = None
    """0..1 phonetic/text agreement with coarse ASR, or None when matched without ASR."""
    matched_words: int = 0
    total_words: int = 0


@dataclass
class AlignmentChunk:
    """A contiguous group of lyric lines localized to a bounded singing region."""

    start: float
    end: float
    line_indices: list[int]
    island_indices: list[int] = field(default_factory=list)


def _norm(s: str) -> str:
    s2 = normalize_melisma_word(s)
    return "".join(ch for ch in s2.lower() if ch.isalnum())


def word_similarity(a: str, b: str) -> float:
    """0..1 similarity between two normalized words (fast exact path + SequenceMatcher)."""
    na, nb = _norm(a), _norm(b)
    if not na or not nb:
        return 0.0
    if na == nb:
        return 1.0
    if na in nb or nb in na:
        shorter, longer = (na, nb) if len(na) <= len(nb) else (nb, na)
        if len(shorter) >= 3:
            return max(0.65, len(shorter) / len(longer))
    return difflib.SequenceMatcher(None, na, nb).ratio()


def align_words_to_tokens(
    lyric_words: list[str],
    tokens: list[TimedToken],
    *,
    match_threshold: float = 0.55,
    skip_token_penalty: float = 0.08,
    skip_lyric_penalty: float = 0.35,
) -> list[tuple[int, float] | None]:
    """Semi-global monotonic DP aligning known lyric words to coarse ASR tokens.

    Skipping an ASR token (ad-lib, backing vocal, hallucination) is cheap; skipping a lyric word
    is moderately penalized; matching similar words earns positive score. Returns for each lyric
    word either `(token_idx, similarity)` or `None`.
    """
    m, n = len(lyric_words), len(tokens)
    if m == 0 or n == 0:
        return [None] * m

    # Pre-normalize tokens once.
    norm_l = [_norm(w) for w in lyric_words]
    norm_t = [_norm(t.text) for t in tokens]

    # dp[i][j] = best score aligning lyric_words[:i] with tokens[:j].
    # 0 = diag (match), 1 = up (skip lyric), 2 = left (skip token).
    neg_inf = -1e9
    dp = [[neg_inf] * (n + 1) for _ in range(m + 1)]
    bt = [[0] * (n + 1) for _ in range(m + 1)]

    for j in range(n + 1):
        dp[0][j] = 0.0  # free leading tokens (e.g. intro humming / vocalizations)
        bt[0][j] = 2
    for i in range(1, m + 1):
        dp[i][0] = -i * skip_lyric_penalty
        bt[i][0] = 1

    for i in range(1, m + 1):
        wl = norm_l[i - 1]
        row_dp = dp[i]
        prev_dp = dp[i - 1]
        row_bt = bt[i]
        for j in range(1, n + 1):
            wt = norm_t[j - 1]
            if wl == wt and wl:
                sim = 1.0
            elif wl and wt:
                sim = word_similarity(wl, wt)
            else:
                sim = 0.0

            # Diagonal: reward strong matches, penalize poor substitutions.
            pair_score = (1.0 + sim) if sim >= match_threshold else (sim - 0.6)
            best = prev_dp[j - 1] + pair_score
            move = 0

            # Up: skip lyric word (ASR missed or garbled it).
            up = prev_dp[j] - skip_lyric_penalty
            if up > best:
                best = up
                move = 1

            # Left: skip ASR token (ad-lib, echo, extra vocalization).
            left = row_dp[j - 1] - skip_token_penalty
            if left > best:
                best = left
                move = 2

            row_dp[j] = best
            row_bt[j] = move

    # Free trailing tokens: pick best j in the last row.
    best_j = max(range(n + 1), key=lambda j: dp[m][j])
    out: list[tuple[int, float] | None] = [None] * m
    i, j = m, best_j
    while i > 0:
        move = bt[i][j]
        if move == 0 and j > 0:
            sim = word_similarity(norm_l[i - 1], norm_t[j - 1])
            if sim >= match_threshold:
                out[i - 1] = (j - 1, sim)
            i -= 1
            j -= 1
        elif move == 1:
            i -= 1
        else:
            j -= 1
    return out


def _densest_token_cluster(
    toks: list[tuple[TimedToken, float]], max_gap: float = 6.0
) -> list[tuple[TimedToken, float]]:
    """Keep the cluster with the most matched tokens so one stray chorus hit can't stretch a line."""
    if len(toks) <= 1:
        return toks
    clusters: list[list[tuple[TimedToken, float]]] = [[toks[0]]]
    for item in toks[1:]:
        prev_tok = clusters[-1][-1][0]
        if item[0].start - prev_tok.end > max_gap:
            clusters.append([item])
        else:
            clusters[-1].append(item)
    return max(
        clusters, key=lambda c: (len(c), sum(s for _, s in c), -(c[-1][0].end - c[0][0].start))
    )


def estimate_lrc_island_offset(
    anchors: list[float],
    islands: list[Island],
    *,
    max_shift: float = 15.0,
    step: float = 0.25,
) -> float:
    """Find the shift that puts the most LRC anchors inside vocal islands (outlier-robust).

    Unlike a simple median over all lines, a garbage stamp (like 0:00 for a 2:53 intro) only
    loses 1 vote instead of pulling the window off the singing.
    """
    if not anchors or not islands:
        return 0.0
    best_shift = 0.0
    best_score = -1.0
    n_steps = int(round(2 * max_shift / step))
    for k in range(n_steps + 1):
        shift = -max_shift + k * step
        hits = 0.0
        for a in anchors:
            t = a + shift
            for isl in islands:
                if isl.start <= t <= isl.end:
                    # Slight bonus for landing near the start of an island / small shift.
                    hits += 1.0
                    break
        # Tie-break toward smaller shift magnitude.
        score = hits - abs(shift) * 1e-4
        if score > best_score:
            best_score = score
            best_shift = shift
    return round(best_shift, 3)


def match_lines_to_islands(
    lines: list[Line],
    islands: list[Island],
    tokens: list[TimedToken] | None = None,
    *,
    duration: float | None = None,
    pad_before: float = 0.5,
    pad_after: float = 0.8,
) -> tuple[list[LineMatch], float | None]:
    """Match each lyric line to its true singing region using coarse ASR tokens and/or islands.

    Returns `(line_matches, estimated_lrc_offset)`.
    """
    if not lines:
        return [], None
    if duration is None:
        duration = max((isl.end for isl in islands), default=0.0)

    if tokens:
        return _match_with_asr(
            lines, islands, tokens, duration=duration, pad_before=pad_before, pad_after=pad_after
        )
    return _match_without_asr(
        lines, islands, duration=duration, pad_before=pad_before, pad_after=pad_after
    )


def _match_with_asr(
    lines: list[Line],
    islands: list[Island],
    tokens: list[TimedToken],
    *,
    duration: float,
    pad_before: float,
    pad_after: float,
) -> tuple[list[LineMatch], float | None]:
    flat_words: list[str] = []
    word_line_idx: list[int] = []
    line_word_counts: list[int] = []
    for li, line in enumerate(lines):
        alignable = [w.text for w in line.words if is_alignable(w.text)]
        line_word_counts.append(len(alignable))
        for text in alignable:
            flat_words.append(text)
            word_line_idx.append(li)

    alignment = align_words_to_tokens(flat_words, tokens)

    per_line: list[list[tuple[TimedToken, float]]] = [[] for _ in lines]
    for li, hit in zip(word_line_idx, alignment, strict=True):
        if hit is not None:
            tok_idx, sim = hit
            per_line[li].append((tokens[tok_idx], sim))

    # Build initial matches for lines that matched ASR tokens.
    matches: list[LineMatch | None] = [None] * len(lines)
    anchor_deltas: list[float] = []
    for li, hits in enumerate(per_line):
        total = line_word_counts[li]
        if not hits:
            continue
        cluster = _densest_token_cluster(hits)
        s = max(0.0, cluster[0][0].start - pad_before)
        e = min(duration, cluster[-1][0].end + pad_after)
        isl_ids = sorted({tok.island_idx for tok, _ in cluster})
        sim_score = sum(sim for _, sim in cluster) / max(1, total)
        matches[li] = LineMatch(
            line_idx=li,
            start=round(s, 3),
            end=round(e, 3),
            island_indices=isl_ids,
            text_sim=round(min(1.0, sim_score), 3),
            matched_words=len(cluster),
            total_words=total,
        )
        if lines[li].anchor is not None and sim_score >= 0.4:
            anchor_deltas.append(cluster[0][0].start - lines[li].anchor)  # type: ignore[operator]

    lrc_offset = round(float(statistics.median(anchor_deltas)), 3) if anchor_deltas else None
    if lrc_offset is None and islands and all(line.anchor is not None for line in lines):
        lrc_offset = round(
            estimate_lrc_island_offset([float(line.anchor) for line in lines], islands),  # type: ignore[arg-type]
            3,
        )

    # Guard against chorus-repeat steals: when >=4 lines confirm a tight, consistent LRC offset,
    # drop weak partial ASR matches (<=2 words, sim < 0.55) that jumped >2.0s off their anchor.
    consistent_lrc = (
        lrc_offset is not None
        and len(anchor_deltas) >= 4
        and sum(1 for d in anchor_deltas if abs(d - lrc_offset) <= 1.0)
        >= max(4, len(anchor_deltas) // 2)
    )
    if consistent_lrc and lrc_offset is not None:
        for li, m in enumerate(matches):
            if m is None or lines[li].anchor is None:
                continue
            if (m.text_sim or 0.0) >= 0.55 or m.matched_words >= 3:
                continue
            est = float(lines[li].anchor) + lrc_offset
            if abs((m.start + pad_before) - est) > 2.0:
                matches[li] = None

    # Fill any unmatched lines monotonically between their matched neighbours.
    resolved: list[LineMatch] = []
    for li, m in enumerate(matches):
        if m is not None:
            resolved.append(m)
            continue
        prev_m = next((x for x in reversed(matches[:li]) if x is not None), None)
        next_m = next((x for x in matches[li + 1 :] if x is not None), None)
        lo = prev_m.end if prev_m is not None else (islands[0].start if islands else 0.0)
        hi = next_m.start if next_m is not None else (islands[-1].end if islands else duration)
        if hi <= lo:
            lo = max(0.0, lo - 0.5)
            hi = min(duration, lo + 4.0)
        # If this line has an LRC anchor and it falls inside [lo, hi] after offset, narrow to it.
        if lines[li].anchor is not None and lrc_offset is not None:
            est = lines[li].anchor + lrc_offset  # type: ignore[operator]
            if lo - 1.0 <= est <= hi + 1.0:
                s = max(lo, est - pad_before)
                e = min(hi, est + 6.0)
                if e > s + 0.2:
                    lo, hi = s, e
        # Prefer active islands inside [lo, hi].
        overlapping = [idx for idx, isl in enumerate(islands) if isl.end > lo and isl.start < hi]
        if overlapping:
            lo = max(lo, islands[overlapping[0]].start)
            hi = min(hi, islands[overlapping[-1]].end)
        resolved.append(
            LineMatch(
                line_idx=li,
                start=round(lo, 3),
                end=round(max(hi, lo + 0.5), 3),
                island_indices=overlapping,
                text_sim=0.0,
                matched_words=0,
                total_words=line_word_counts[li],
            )
        )
    return resolved, lrc_offset


def _match_without_asr(
    lines: list[Line],
    islands: list[Island],
    *,
    duration: float,
    pad_before: float,
    pad_after: float,
) -> tuple[list[LineMatch], float | None]:
    """Fallback when ASR is disabled/unavailable: map lines onto vocal islands directly."""
    if not islands:
        # Degenerate silent stem: span the whole duration evenly.
        step = duration / max(1, len(lines))
        return [
            LineMatch(line_idx=i, start=round(i * step, 3), end=round((i + 1) * step, 3))
            for i in range(len(lines))
        ], None

    has_anchors = all(line.anchor is not None for line in lines)
    if has_anchors:
        anchors = [float(line.anchor) for line in lines]  # type: ignore[arg-type]
        offset = estimate_lrc_island_offset(anchors, islands)
        shifted = [a + offset for a in anchors]
        out: list[LineMatch] = []
        max_line_span = 20.0
        for i, s in enumerate(shifted):
            nxt = shifted[i + 1] if i + 1 < len(shifted) else min(duration, s + 15.0)
            has_end = lines[i].anchor_end is not None
            end = (lines[i].anchor_end + offset) if has_end else nxt  # type: ignore[operator]
            ws = max(0.0, s - pad_before)
            we = min(duration, max(end, s + 0.5) + pad_after)
            # Snap to overlapping islands; if the anchor landed in silence (e.g. bad 0:00 stamp),
            # snap to the nearest island after the previous line.
            overlapping = [
                idx for idx, isl in enumerate(islands) if isl.end > ws and isl.start < we
            ]
            # An oversized single-line window (> 20 s) usually means a bogus early LRC stamp
            # (e.g. 0:00 for a 2:53 entrance) or a long instrumental after the line.
            if len(overlapping) > 1 and (we - ws) > max_line_span:
                near_start = [idx for idx in overlapping if islands[idx].start <= s + max_line_span]
                if near_start and not (
                    has_end and islands[near_start[0]].start - s > max_line_span
                ):
                    # Keep islands near the line's anchor (ignore later instrumental blips).
                    overlapping = near_start
                else:
                    # Bogus early start with a real anchor_end/nxt: keep the last island before end.
                    last = overlapping[-1]
                    overlapping = [
                        idx for idx in overlapping if islands[last].start - islands[idx].end <= 3.0
                    ]
            # Don't let an open-ended line window steal the next line's island.
            if not has_end and i + 1 < len(shifted) and len(overlapping) > 1:
                before_nxt = [idx for idx in overlapping if islands[idx].start < nxt - 0.5]
                if before_nxt:
                    overlapping = before_nxt
                    we = min(we, nxt - 0.1)

            if not overlapping:
                prev_end = out[-1].end if out else 0.0
                cand = [idx for idx, isl in enumerate(islands) if isl.end > prev_end]
                if cand:
                    nearest = min(cand, key=lambda idx: abs(islands[idx].start - s))
                    overlapping = [nearest]
                    ws, we = islands[nearest].start, islands[nearest].end
            else:
                ws = max(ws, islands[overlapping[0]].start)
                we = min(we, islands[overlapping[-1]].end)
            out.append(
                LineMatch(
                    line_idx=i,
                    start=round(ws, 3),
                    end=round(max(we, ws + 0.5), 3),
                    island_indices=overlapping,
                    text_sim=None,
                    total_words=sum(1 for w in lines[i].words if is_alignable(w.text)),
                )
            )
        return out, offset

    # Unsynced lyrics without ASR: distribute lines proportionally across total active island time.
    total_active = sum(isl.duration for isl in islands)
    weights = [max(1, sum(len(w.text) for w in line.words)) for line in lines]
    total_w = sum(weights)
    out = []
    # Walk along the concatenated active timeline.
    cursor = 0.0
    cum_islands: list[tuple[float, float, int]] = []
    acc = 0.0
    for idx, isl in enumerate(islands):
        cum_islands.append((acc, acc + isl.duration, idx))
        acc += isl.duration

    def comp_to_real(ct: float) -> tuple[float, int]:
        for c0, c1, idx in cum_islands:
            if ct <= c1 + 1e-9:
                return islands[idx].start + max(0.0, ct - c0), idx
        return islands[-1].end, len(islands) - 1

    for i, wt in enumerate(weights):
        span = total_active * wt / total_w
        s, i0 = comp_to_real(cursor)
        e, i1 = comp_to_real(cursor + span)
        cursor += span
        out.append(
            LineMatch(
                line_idx=i,
                start=round(max(0.0, s - pad_before), 3),
                end=round(min(duration, e + pad_after), 3),
                island_indices=list(range(i0, i1 + 1)),
                text_sim=None,
                total_words=sum(1 for w in lines[i].words if is_alignable(w.text)),
            )
        )
    return out, None


def group_into_chunks(
    matches: list[LineMatch],
    *,
    max_gap: float = 2.0,
    max_chunk_dur: float = 35.0,
    max_lines: int = 8,
    grounded: bool = True,
    max_single_pass_dur: float = 270.0,
) -> list[AlignmentChunk]:
    """Group neighbouring lines that live in the same singing stretch into bounded chunks.

    Lines separated by a long instrumental (> max_gap) are guaranteed to land in separate chunks,
    so the fine aligner never sees an instrumental gap between them.

    When `grounded=False` (unsynced lyrics with no coarse ASR), avoid blindly slicing a short track
    (<= max_single_pass_dur) by character proportion, which can cut right through a verse.
    """
    if not matches:
        return []
    if not grounded:
        total_start = matches[0].start
        total_end = max(m.end for m in matches)
        if total_end - total_start <= max_single_pass_dur:
            all_islands = sorted({idx for m in matches for idx in m.island_indices})
            return [
                AlignmentChunk(
                    start=total_start,
                    end=total_end,
                    line_indices=[m.line_idx for m in matches],
                    island_indices=all_islands,
                )
            ]
    chunks: list[AlignmentChunk] = []
    for m in matches:
        if not chunks:
            chunks.append(
                AlignmentChunk(
                    start=m.start,
                    end=m.end,
                    line_indices=[m.line_idx],
                    island_indices=list(m.island_indices),
                )
            )
            continue
        cur = chunks[-1]
        same_island = bool(set(cur.island_indices) & set(m.island_indices))
        gap = m.start - cur.end
        merged_end = max(cur.end, m.end)
        merged_dur = merged_end - cur.start
        if (
            (same_island or gap <= max_gap)
            and merged_dur <= max_chunk_dur
            and len(cur.line_indices) < max_lines
        ):
            cur.end = merged_end
            cur.line_indices.append(m.line_idx)
            cur.island_indices = sorted(set(cur.island_indices) | set(m.island_indices))
        else:
            chunks.append(
                AlignmentChunk(
                    start=m.start,
                    end=m.end,
                    line_indices=[m.line_idx],
                    island_indices=list(m.island_indices),
                )
            )
    return chunks


# ---- Coarse island ASR (lazy imports) --------------------------------------------------

DEFAULT_QWEN3_ASR_MODEL = "Qwen/Qwen3-ASR-0.6B"


def _slice_wav(audio_path: Path, start: float, end: float, dst: Path) -> Path:
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-ss", f"{start:.3f}", "-to", f"{end:.3f}",
        "-i", str(audio_path),
        "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(dst),
    ]  # fmt: skip
    subprocess.run(cmd, check=True)
    return dst


def _transcribe_islands_qwen3(
    audio_path: Path,
    islands: list[Island],
    language: str,
    device: str,
    model_name: str = DEFAULT_QWEN3_ASR_MODEL,
    aligner_model=None,
) -> list[TimedToken] | None:
    """Singing-grade PyTorch-native coarse ASR on vocal islands via Qwen3-ASR.

    Returns `None` if `qwen_asr` isn't installed or fails to load (so caller can fall back).
    """
    try:
        import torch
        from qwen_asr import Qwen3ASRModel
    except ImportError:
        return None

    from deepcuts.stages.align.qwen3 import _cuda_dtype, qwen3_language

    lang_name = qwen3_language(language)
    dtype = _cuda_dtype(torch, device)
    device_map = "cuda:0" if device == "cuda" else device
    try:
        asr = Qwen3ASRModel.from_pretrained(
            model_name,
            dtype=dtype,
            device_map=device_map,
            max_inference_batch_size=8,
            max_new_tokens=256,
        )
    except Exception as exc:
        log.warning("Qwen3-ASR %r failed to load (%s); trying fallback", model_name, exc)
        return None

    tokens: list[TimedToken] = []
    with tempfile.TemporaryDirectory() as td:
        tmp_dir = Path(td)
        valid: list[tuple[int, Island, Path]] = []
        for idx, isl in enumerate(islands):
            if isl.duration < 0.15:
                continue
            wav = _slice_wav(audio_path, isl.start, isl.end, tmp_dir / f"isl_{idx}.wav")
            valid.append((idx, isl, wav))

        if not valid:
            return []

        try:
            with torch.inference_mode():
                results = asr.transcribe(
                    audio=[str(w) for _, _, w in valid],
                    language=[lang_name] * len(valid),
                )
        except Exception as exc:
            log.warning("Qwen3-ASR transcription failed (%s)", exc)
            return None

        for (idx, isl, wav), res in zip(valid, results, strict=False):
            text = str(getattr(res, "text", "") or "").strip()
            if not text:
                continue
            # If we already have a loaded Qwen3ForcedAligner, get exact word timestamps on the island.
            aligned_ok = False
            if aligner_model is not None:
                try:
                    with torch.inference_mode():
                        al = aligner_model.align(audio=str(wav), text=text, language=lang_name)
                    for item in al[0] if al else []:
                        tok_text = str(item.text).strip()
                        if not tok_text:
                            continue
                        tokens.append(
                            TimedToken(
                                text=tok_text,
                                start=round(isl.start + float(item.start_time), 3),
                                end=round(isl.start + float(item.end_time), 3),
                                island_idx=idx,
                            )
                        )
                    aligned_ok = True
                except Exception as exc:
                    log.debug("island %d Qwen3 word-timing fallback (%s)", idx, exc)

            if not aligned_ok:
                words = text.split()
                if not words:
                    continue
                step = isl.duration / len(words)
                for k, w_txt in enumerate(words):
                    tokens.append(
                        TimedToken(
                            text=w_txt,
                            start=round(isl.start + k * step, 3),
                            end=round(isl.start + (k + 1) * step, 3),
                            island_idx=idx,
                        )
                    )

    # Release ASR weights promptly so VRAM stays free for downstream alignment (critical on 8GB RTX 2080).
    import gc

    del asr
    gc.collect()
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    log.info("coarse Qwen3-ASR: %d tokens across %d vocal islands", len(tokens), len(islands))
    return tokens


def transcribe_islands(
    audio_path: Path,
    islands: list[Island],
    language: str,
    device: str,
    model_name: str = "large-v3-turbo",
    *,
    aligner_model=None,
) -> list[TimedToken]:
    """Run fast ASR *only* on the vocal islands and return real-timeline TimedTokens.

    Prefers PyTorch-native `Qwen3-ASR` (trained on singing + BGM, no cuDNN/ctranslate2 issues),
    then falls back to `faster-whisper` (with automatic CPU fallback if CUDA cuDNN is missing).
    """
    if not islands:
        return []

    # 1. Prefer Qwen3-ASR when installed (singing-capable + PyTorch-native).
    qwen_model = model_name if "qwen" in model_name.lower() else DEFAULT_QWEN3_ASR_MODEL
    qwen_tokens = _transcribe_islands_qwen3(
        audio_path, islands, language, device, model_name=qwen_model, aligner_model=aligner_model
    )
    if qwen_tokens is not None:
        return qwen_tokens

    # 2. Fallback: faster-whisper (with automatic CPU int8 fallback if CUDA cuDNN fails).
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        log.debug("neither qwen-asr nor faster-whisper installed; skipping coarse island ASR")
        return []

    from deepcuts.lang import to_iso1

    lang2 = to_iso1(language)
    fw_attempts = [("cuda", "float16"), ("cpu", "int8")] if device == "cuda" else [("cpu", "int8")]

    for fw_device, compute_type in fw_attempts:
        try:
            model = WhisperModel(model_name, device=fw_device, compute_type=compute_type)
        except Exception as exc:
            log.warning("faster-whisper load failed on %s (%s)", fw_device, exc)
            continue

        tokens: list[TimedToken] = []
        failed = False
        with tempfile.TemporaryDirectory() as td:
            tmp_dir = Path(td)
            for idx, isl in enumerate(islands):
                if isl.duration < 0.15:
                    continue
                chunk_wav = _slice_wav(audio_path, isl.start, isl.end, tmp_dir / f"isl_{idx}.wav")
                try:
                    segments, _ = model.transcribe(
                        str(chunk_wav),
                        language=lang2,
                        word_timestamps=True,
                        vad_filter=False,
                        condition_on_previous_text=False,
                    )
                    for seg in segments:
                        for w in getattr(seg, "words", None) or []:
                            text = str(w.word).strip()
                            if not text:
                                continue
                            tokens.append(
                                TimedToken(
                                    text=text,
                                    start=round(isl.start + float(w.start), 3),
                                    end=round(isl.start + float(w.end), 3),
                                    island_idx=idx,
                                )
                            )
                except Exception as exc:
                    log.warning(
                        "faster-whisper failed on %s island %d (%.1f-%.1fs): %s",
                        fw_device,
                        idx,
                        isl.start,
                        isl.end,
                        exc,
                    )
                    failed = True
                    break
        if not failed or tokens:
            import gc

            del model
            gc.collect()
            log.info(
                "coarse ASR (%s): %d tokens across %d vocal islands",
                fw_device,
                len(tokens),
                len(islands),
            )
            return tokens

    return []
