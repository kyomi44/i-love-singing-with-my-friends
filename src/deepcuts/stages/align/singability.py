"""Acoustic syllable-nucleus detection, physical singability constraints, and pileup repair.

Solves the "frozen word + comical 10ms zipper" failure mode observed on non-autoregressive
forced aligners (like Qwen3-ForcedAligner) when a chunk boundary or repeated/non-lexical token
("da da dadada", "Ch- ch- ch-") causes words to collapse onto the exact same timestamp.

How it works (pure Python, zero torch):
  1. Estimate syllable count per word (`estimate_syllables`), supporting both Latin and CJK text.
  2. Detect acoustic syllable nuclei (vocal envelope peaks + onsets) from `vocals.wav` to measure
     the singer's *actual local singing rate* (so ballads enforce slow realistic floors while fast
     rap verses automatically get a faster budget).
  3. Reject physically impossible / collapsed raw aligner tokens *before* `enforce_monotonic` can
     smear them into 10ms zippers — also unlocking any immediately preceding word that absorbed
     the collapsed words' duration.
  4. Repair each bad span either via an optional monotonic acoustic re-aligner (e.g. CTC Viterbi
     over just that local window — "two-brain fusion") or via syllable-weighted snapping onto
     the detected vocal syllable nuclei inside active singing frames.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable

from deepcuts.models import Line, Word
from deepcuts.text import is_alignable

log = logging.getLogger(__name__)

_VOWEL_GROUP_RE = re.compile(r"[aeiouy]+")
_CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]")


def estimate_syllables(text: str) -> int:
    """Estimate spoken/sung syllable count for a word (Latin + CJK + digits, minimum 1)."""
    cjk = _CJK_RE.findall(text)
    if cjk:
        return max(1, len(cjk))
    digits = re.findall(r"\d", text)
    clean = re.sub(r"[^a-z]", "", text.lower())
    if not clean:
        return max(1, round(1.3 * len(digits))) if digits else 1
    if len(clean) <= 2:
        return 1
    # Count vowel groups, then adjust silent trailing 'e' (keeping '-le' like 'little'/'table').
    groups = _VOWEL_GROUP_RE.findall(clean)
    count = len(groups)
    if clean.endswith("e") and not clean.endswith("le") and count > 1:
        count -= 1
    if (
        clean.endswith(("es", "ed"))
        and not clean.endswith(("ted", "ded", "ses", "zes", "ches", "shes"))
        and count > 1
    ):
        count -= 1
    return max(1, count)


def detect_syllable_nuclei(
    levels_db: list[float],
    onset_strength: list[float],
    active: list[bool],
    frame_s: float,
    *,
    min_sep_s: float = 0.09,
    min_onset: float = 0.16,
    min_prominence_db: float = 2.0,
) -> list[float]:
    """Detect vocal syllable-nucleus timestamps from stem energy peaks and vocal onsets.

    `min_sep_s = 0.09` allows up to ~11 syllables/sec (accommodating fast rap) while preventing
    vibrato/frame jitter from double-counting a single vowel.
    """
    n = min(len(levels_db), len(active))
    if n < 3:
        return []
    onsets = onset_strength if len(onset_strength) >= n else [0.0] * n

    # 3-frame moving average smooths single-frame noise without blurring 100ms syllables.
    smooth = [
        (levels_db[max(0, i - 1)] + levels_db[i] + levels_db[min(n - 1, i + 1)]) / 3.0
        for i in range(n)
    ]
    min_sep_f = max(1, round(min_sep_s / frame_s))

    peaks: list[tuple[int, float]] = []
    for f in range(1, n - 1):
        if not active[f]:
            continue
        is_energy_peak = (
            smooth[f] >= smooth[f - 1]
            and smooth[f] > smooth[f + 1]
            and (smooth[f] - min(smooth[max(0, f - 3)], smooth[min(n - 1, f + 3)]))
            >= min_prominence_db
        )
        is_strong_onset = (
            onsets[f] >= min_onset and onsets[f] >= onsets[f - 1] and onsets[f] >= onsets[f + 1]
        )
        if not (is_energy_peak or is_strong_onset):
            continue
        score = smooth[f] + 15.0 * onsets[f]
        if peaks and (f - peaks[-1][0]) < min_sep_f:
            if score > peaks[-1][1]:
                peaks[-1] = (f, score)
        else:
            peaks.append((f, score))

    return [round(f * frame_s, 3) for f, _ in peaks]


def local_syllable_rate(
    nuclei: list[float],
    t0: float,
    t1: float,
    *,
    context_s: float = 3.0,
    min_rate: float = 2.5,
    max_rate: float = 10.5,
) -> float:
    """Estimate the singer's actual local syllable rate (syl/s) around [t0, t1]."""
    lo = max(0.0, t0 - context_s)
    hi = max(lo + 0.5, t1 + context_s)
    count = sum(1 for t in nuclei if lo <= t <= hi)
    rate = count / (hi - lo)
    return max(min_rate, min(max_rate, rate))


def max_plausible_sps(nuclei: list[float], t0: float, t1: float) -> float:
    """Upper bound on physically plausible syllables/sec for [t0, t1] (adapts to fast rap)."""
    if not nuclei:
        return 8.5
    local = local_syllable_rate(nuclei, t0, t1)
    # Allow ~1.8x the local average (so brief fast bursts inside a verse stay intact), min 6.0.
    return max(6.0, min(14.0, local * 1.8))


def min_word_duration(text: str, max_sps: float) -> float:
    """Minimum physically plausible duration (seconds) for a word at `max_sps`."""
    syl = estimate_syllables(text)
    return max(0.045, (syl / max_sps) * 0.55)


def is_collapsed_word(
    w: Word,
    next_start: float | None,
    max_sps: float,
    *,
    prev_end: float | None = None,
) -> bool:
    """True if a raw aligner word collapsed onto a zero/impossible duration or bin collision.

    80ms-frame NAR aligners (like Qwen3-ForcedAligner) often assign two fast consecutive words to
    the *exact same* 80ms bin (`start_a == start_b`, `dur == 0.08s`), so checking overlap against
    `prev_end` and `next_start` is essential before `enforce_monotonic` pushes them apart.
    """
    if w.start is None or w.end is None:
        return True
    dur = w.end - w.start
    if dur < min_word_duration(w.text, max_sps):
        return True
    if next_start is not None and (next_start <= w.start + 0.015 or w.end > next_start + 0.02):
        return True
    return bool(prev_end is not None and prev_end > w.start + 0.02)


def distribute_on_syllable_nuclei(
    words: list[Word],
    span_start: float,
    span_end: float,
    active: list[bool],
    nuclei: list[float],
    frame_s: float,
    *,
    confidence: float = 0.35,
) -> None:
    """In place: place `words` across [span_start, span_end] using active audio + syllable weights.

    Words are allocated duration proportional to syllable count over the *active singing frames*
    inside [span_start, span_end] (never stretching across silent gaps), and word starts gently
    snap to nearby vocal syllable nuclei while preserving strict monotonicity.
    """
    if not words:
        return
    span_end = max(span_end, span_start + 0.08 * len(words))
    n = len(active)

    # Collect active frame intervals inside [span_start, span_end].
    a_f = max(0, int(span_start / frame_s))
    b_f = min(n, int(round(span_end / frame_s))) if n > 0 else 0
    active_idx = [f for f in range(a_f, b_f) if active[f]]

    # Build a monotonic active-time timeline so words skip internal silences automatically.
    if len(active_idx) >= max(2, len(words)):
        timeline = [f * frame_s for f in active_idx]
    else:
        steps = max(2, round((span_end - span_start) / frame_s))
        timeline = [span_start + (span_end - span_start) * k / steps for k in range(steps)]

    weights = [estimate_syllables(w.text) for w in words]
    total_w = sum(weights)
    m = len(timeline)

    # Compute ideal syllable-proportional boundaries along the active timeline.
    raw_starts: list[float] = []
    raw_ends: list[float] = []
    acc = 0.0
    for wt in weights:
        i0 = min(m - 1, int(round(acc / total_w * (m - 1))))
        acc += wt
        i1 = min(m - 1, max(i0, int(round(acc / total_w * (m - 1)))))
        s = max(span_start, timeline[i0])
        e = timeline[i1] + frame_s
        raw_starts.append(s)
        raw_ends.append(max(e, s + 0.05))

    # Snap starts gently to nearby vocal syllable nuclei (within ±120ms) without breaking order.
    span_nuclei = [t for t in nuclei if span_start - 0.05 <= t <= span_end + 0.05]
    if span_nuclei:
        for k in range(len(words)):
            lo = raw_starts[k - 1] + 0.05 if k > 0 else span_start
            hi = raw_ends[k] - 0.05
            if hi <= lo:
                continue
            cand = [t for t in span_nuclei if abs(t - raw_starts[k]) <= 0.12 and lo <= t <= hi]
            if cand:
                snapped = min(cand, key=lambda t: abs(t - raw_starts[k]))
                raw_starts[k] = snapped
                if k > 0 and raw_ends[k - 1] > snapped:
                    raw_ends[k - 1] = snapped

    for k in range(1, len(words)):
        if raw_starts[k] < raw_ends[k - 1]:
            if raw_starts[k] >= raw_starts[k - 1] + 0.05:
                raw_ends[k - 1] = raw_starts[k]
            else:
                raw_starts[k] = raw_ends[k - 1]
                raw_ends[k] = max(raw_ends[k], raw_starts[k] + 0.05)

    for w, s, e in zip(words, raw_starts, raw_ends, strict=True):
        w.start = round(s, 3)
        w.end = round(max(e, s + 0.05), 3)
        w.confidence = confidence


RepairCallback = Callable[[list[Word], float, float], bool]
"""Optional acoustic re-aligner (e.g. monotonic CTC Viterbi) over `(words, t0, t1) -> ok`."""


def repair_pileups(
    lines: list[Line],
    active: list[bool],
    nuclei: list[float],
    frame_s: float,
    *,
    duration: float | None = None,
    realign_fn: RepairCallback | None = None,
    line_bounds: list[tuple[float, float]] | None = None,
    levels_db: list[float] | None = None,
    onset_strength: list[float] | None = None,
) -> int:
    """Detect and repair collapsed/piled-up words and frozen-neighbor spans in place.

    Returns the number of repaired spans. Runs *before* `enforce_monotonic` so zero-duration
    NAR pileups are caught instead of smeared into 10ms zippers.
    """
    flat: list[tuple[int, int, Word]] = [
        (li, wi, w)
        for li, line in enumerate(lines)
        for wi, w in enumerate(line.words)
        if is_alignable(w.text)
    ]
    n = len(flat)
    if n == 0:
        return 0
    song_end = duration if duration is not None else len(active) * frame_s

    # 1. Identify collapsed / bin-collided / impossible raw words.
    bad = [False] * n
    for idx, (_, _, w) in enumerate(flat):
        prev_e = flat[idx - 1][2].end if idx > 0 else None
        nxt_s = flat[idx + 1][2].start if idx + 1 < n else None
        t0 = w.start if w.start is not None else 0.0
        t1 = w.end if w.end is not None else t0 + 0.5
        sps = max_plausible_sps(nuclei, t0, t1)
        if is_collapsed_word(w, nxt_s, sps, prev_end=prev_e):
            bad[idx] = True

    # 1b. Catch orphan line-initial words snapped onto the previous line's tail (e.g. "I" grabbed
    # from a previous overlapping singer's reverb tail, leaving a >=0.7s dead gap or stretched word 2).
    for idx in range(1, n - 1):
        li, wi, w0 = flat[idx]
        prev_li, _, prev_w = flat[idx - 1]
        nxt_li, _, w1 = flat[idx + 1]
        if (
            wi != 0
            or prev_li == li
            or nxt_li != li
            or prev_w.end is None
            or w0.start is None
            or w0.end is None
            or w1.start is None
            or w1.end is None
        ):
            continue
        if w0.start - prev_w.end <= 0.05:
            mid_gap = w1.start - w0.end
            w0_dur = w0.end - w0.start
            w1_dur = w1.end - w1.start
            if mid_gap >= 0.70:
                bad[idx] = True
            elif (
                w0_dur <= 0.14
                and w1_dur >= 1.40
                and (w1.confidence is None or w1.confidence < 0.25)
            ):
                bad[idx] = True
                bad[idx + 1] = True

    # 1c. Catch abnormally stretched line-initial short words (>1.35s on <=4 chars, e.g. "I"
    # stretched 5.06s across an instrumental gap on The Dare - Girls L26/L27) and collapsed
    # melisma hyphenations (`why-y` crushed to <=0.18s followed by a >=1.2s voiced gap).
    for idx, (li, wi, w) in enumerate(flat):
        if bad[idx] or w.start is None or w.end is None:
            continue
        dur = w.end - w.start
        alpha = "".join(ch for ch in w.text.lower() if ch.isalpha())
        if (
            wi == 0
            and idx + 1 < n
            and flat[idx + 1][0] == li
            and len(alpha) <= 4
            and "-" not in w.text
            and dur > 1.35
        ):
            # Only flag a long line-initial short word when it stretched across dead silence
            # (e.g. "I" spanning a 5s instrumental gap), never when a ballad singer genuinely
            # holds the opening syllable ("Ohhhhh", "Thiiiis", "Frooom").
            stretched_silence = True
            if active and frame_s > 0:
                f0 = max(0, int(w.start / frame_s))
                f1 = min(len(active), max(f0 + 1, int(round(w.end / frame_s))))
                act_frames = [f for f in range(f0, f1) if active[f]]
                act_ratio = len(act_frames) / max(1, f1 - f0)
                lead_sil = ((act_frames[0] - f0) * frame_s) if act_frames else dur
                if lead_sil < 0.45 and act_ratio >= 0.55:
                    stretched_silence = False
            if stretched_silence:
                bad[idx] = True
        elif "-" in w.text and dur <= 0.20 and idx + 1 < n and flat[idx + 1][0] == li:
            nxt_w = flat[idx + 1][2]
            if nxt_w.start is not None and (nxt_w.start - w.end) >= 1.0:
                bad[idx] = True

    # 1d. Catch crammed lines (>=3 words on the same line compressed to >6.5 words/sec, e.g.
    # Dean Blunt - 1 L20/L21 `Da da dadada` piled up at 12 w/s) so the whole line redistributes
    # across active vocal nuclei.
    by_line: dict[int, list[int]] = {}
    for idx, (li, _, _) in enumerate(flat):
        by_line.setdefault(li, []).append(idx)
    for _li, idxs in by_line.items():
        if len(idxs) < 3:
            continue
        ws_line = [flat[k][2] for k in idxs]
        if all(w.start is not None and w.end is not None for w in ws_line):
            span = max(1e-3, float(ws_line[-1].end) - float(ws_line[0].start))  # type: ignore[arg-type]
            if (len(ws_line) / span) > 6.5:
                for k in idxs:
                    bad[k] = True

    # Also catch a word frozen over an absurdly long span when adjacent to collapsed words on the
    # same line (or ungrounded multi-line span), never infecting an anchored neighboring line.
    for idx, (li, _, w) in enumerate(flat):
        if bad[idx] or w.start is None or w.end is None:
            continue
        dur = w.end - w.start
        syl = estimate_syllables(w.text)
        expected = max(0.5, 0.35 * syl)
        same_prev = idx > 0 and bad[idx - 1] and (line_bounds is None or flat[idx - 1][0] == li)
        same_next = idx + 1 < n and bad[idx + 1] and (line_bounds is None or flat[idx + 1][0] == li)
        if (same_prev or same_next) and dur > max(1.3, 3.0 * expected):
            bad[idx] = True

    if not any(bad):
        return 0

    # 2. Group contiguous bad indices (bridging isolated 1-word islands within the same line).
    for idx in range(1, n - 1):
        if (
            bad[idx - 1]
            and bad[idx + 1]
            and (line_bounds is None or flat[idx - 1][0] == flat[idx][0] == flat[idx + 1][0])
        ):
            bad[idx] = True

    repaired = 0
    i = 0
    while i < n:
        if not bad[i]:
            i += 1
            continue
        j = i
        base_li = flat[i][0]
        while j < n and bad[j]:
            if line_bounds is not None and flat[j][0] != base_li:
                break
            j += 1

        # Determine physical window [lo, hi] bounded by the neighbouring good words.
        prev_good = flat[i - 1][2] if i > 0 else None
        next_good = flat[j][2] if j < n else None

        span_words = [flat[k][2] for k in range(i, j)]
        raw_starts = [w.start for w in span_words if w.start is not None]
        raw_ends = [w.end for w in span_words if w.end is not None]

        lo = (
            prev_good.end
            if (prev_good and prev_good.end is not None)
            else (min(raw_starts) if raw_starts else 0.0)
        )
        hi = (
            next_good.start
            if (next_good and next_good.start is not None)
            else (max(raw_ends) if raw_ends else song_end)
        )

        # When per-line grounded/anchored windows exist, never drag a line earlier than its
        # verified window start (e.g. across a 10s ballad pause into the previous line's tail)
        # or spill past its window ceiling.
        has_line_bound = line_bounds is not None and 0 <= base_li < len(line_bounds)
        if has_line_bound:
            b_lo, b_hi = line_bounds[base_li]  # type: ignore[index]
            lo = max(lo, b_lo)
            if next_good is None or (j < n and flat[j][0] > base_li):
                if not (next_good and next_good.start is not None):
                    hi = max(hi, b_hi)
                hi = min(hi, b_hi)

        # Never pull a line-initial word backward across an inter-line silent pause (>=250ms)
        # into the previous line's reverb tail (when ungrounded by per-line LRC bounds).
        if (
            not has_line_bound
            and i > 0
            and flat[i - 1][0] < flat[i][0]
            and hi - lo > 0.6
            and active
        ):
            f_lo = max(0, int(lo / frame_s))
            f_hi = min(len(active), int(round(hi / frame_s)))
            min_sil_frames = max(1, int(round(0.25 / frame_s)))
            # Find the last silent run >=250ms before `hi` (the next good word's start)
            sil_run = 0
            last_sil_end: int | None = None
            for f in range(f_lo, f_hi):
                if not active[f]:
                    sil_run += 1
                    if sil_run >= min_sil_frames:
                        last_sil_end = f + 1
                else:
                    sil_run = 0
            if last_sil_end is not None and last_sil_end * frame_s < hi - 0.12:
                lo = max(lo, last_sil_end * frame_s)

        # Cap overly wide open or cross-line edges so a failed word doesn't eat a long pause/outro.
        est_dur = sum(estimate_syllables(w.text) for w in span_words) * 0.45
        open_tail = next_good is None or (has_line_bound and j < n and flat[j][0] > base_li)
        if prev_good is None and hi - lo > max(12.0, est_dur * 3.0):
            lo = max(0.0, hi - max(6.0, est_dur * 1.5))
        if open_tail and hi - lo > max(6.0 if has_line_bound else 12.0, est_dur * 3.5):
            hi = min(song_end, hi, lo + max(3.5 if has_line_bound else 6.0, est_dur * 2.2))
        # Also cap an interior single line-initial word so it never sits >1.2s before word 2.
        if (
            len(span_words) == 1
            and flat[i][1] == 0
            and next_good is not None
            and j < n
            and flat[j][0] == flat[i][0]
            and hi - lo > 1.2
        ):
            lo = max(lo, hi - min(1.0, max(0.35, est_dur)))

        if hi <= lo + 0.05 * len(span_words) or (
            len(span_words) >= 3 and (len(span_words) / max(1e-3, hi - lo)) > 6.2
        ):
            # If the bad/crammed span has too little room (e.g. an outro vamp crammed into 0.46s
            # with open trailing audio), expand into active singing up to neighbour bounds.
            need = max(0.24 * len(span_words), est_dur * 0.75)
            max_hi = next_good.start if (next_good and next_good.start is not None) else song_end
            min_lo = prev_good.end if (prev_good and prev_good.end is not None) else 0.0
            if has_line_bound:
                b_lo, b_hi = line_bounds[base_li]  # type: ignore[index]
                min_lo = max(min_lo, b_lo)
                # Only clamp to `b_hi` when `b_hi - min_lo` actually has physical room (`<= 5.8 w/s`);
                # otherwise let a cramped LRC ceiling expand into open audio before `next_good`.
                if (next_good is None or (j < n and flat[j][0] > base_li)) and (
                    b_hi - min_lo >= need
                ):
                    max_hi = min(max_hi, b_hi)
            hi = min(max_hi, max(hi, lo + need))
            if hi - lo < need and lo > min_lo:
                lo = max(min_lo, hi - need)

        # First try monotonic acoustic re-alignment (Two-Brain CTC fallback) if provided.
        ctc_ok = False
        if realign_fn is not None and hi - lo >= 0.15:
            trial = [w.model_copy(deep=True) for w in span_words]
            for tw in trial:
                tw.start = tw.end = tw.confidence = None
            if realign_fn(trial, lo, hi):
                sps = max_plausible_sps(nuclei, lo, hi)
                if all(
                    tw.timed
                    and not is_collapsed_word(
                        tw, trial[k + 1].start if k + 1 < len(trial) else None, sps
                    )
                    for k, tw in enumerate(trial)
                ):
                    for dst, src in zip(span_words, trial, strict=True):
                        dst.start, dst.end = src.start, src.end
                        dst.confidence = min(src.confidence or 0.45, 0.65)
                    ctc_ok = True

        if not ctc_ok:
            if levels_db:
                from deepcuts.stages.align.prosody import realign_words_with_prosody

                realign_words_with_prosody(
                    span_words,
                    lo,
                    hi,
                    active,
                    levels_db,
                    onset_strength or [],
                    frame_s,
                )
            else:
                distribute_on_syllable_nuclei(
                    span_words, lo, hi, active, nuclei, frame_s, confidence=0.30
                )
        repaired += 1
        log.info(
            "repaired %d collapsed/frozen word(s) in %.2f-%.2fs via %s",
            len(span_words),
            lo,
            hi,
            "CTC" if ctc_ok else "syllable-nuclei DP",
        )
        i = j

    return repaired
