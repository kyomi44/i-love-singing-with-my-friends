"""Stage 4: Acoustic boundary polishing (F0 voicing + onset snapping) and calibrated confidence.

Fixes the two perceptual timing issues left after raw forced alignment:
  1. Highlight lag: acoustic aligners often place word starts slightly after the perceptual vocal
     onset; `snap_to_onsets` gently pulls starts toward the nearest strong vocal onset (±60 ms).
  2. Reverb/hangover drag: `fit_to_voicing` trims silent padding and extends word ends *only*
     while vocal F0 stays continuously voiced (held notes/melismas), stopping sharply when the
     singer releases the note instead of dragging across reverb tails.

And `calibrate_confidence` replaces uncalibrated CTC log-probs (which scored ~97% on silence) with
a composite of aligner score, actual vocal activity coverage, and coarse ASR agreement.

All functions are pure Python and unit-tested without torch.
"""

from __future__ import annotations

from deepcuts.models import Line
from deepcuts.stages.align.coarse import LineMatch


def fit_to_voicing(
    lines: list[Line],
    active: list[bool],
    f0_voiced: list[bool] | None,
    frame_s: float,
    *,
    has_f0: bool = False,
    max_hold: float = 4.5,
) -> None:
    """In place: trim words to active singing and hold through continuous F0 voicing only."""
    words = [w for line in lines for w in line.words if w.start is not None and w.end is not None]
    n = len(active)
    if not words or n == 0:
        return
    voicing = f0_voiced if (has_f0 and f0_voiced is not None and len(f0_voiced) == n) else active

    # 1. Trim padding outside active singing.
    for w in words:
        a = max(0, int(w.start / frame_s))  # type: ignore[operator]
        b = min(n, int(round(w.end / frame_s)))  # type: ignore[operator]
        idx = [f for f in range(a, b) if active[f] or voicing[f]]
        if idx:
            w.start = max(w.start, idx[0] * frame_s)  # type: ignore[type-var]
            w.end = min(w.end, (idx[-1] + 1) * frame_s)  # type: ignore[type-var]

    # 2. Hold through continuously voiced notes:
    #    - Phrase-final words (last word in a line, or before a >= 0.35s pause) may hold up to
    #      `max_hold` through sustained F0.
    #    - Inner words in a flowing phrase only extend by a brief tail (<= 0.12s) so they never
    #      greedily steal the next word's note.
    last_in_line = {id(line.words[-1]) for line in lines if line.words}
    for i, w in enumerate(words):
        next_start = words[i + 1].start if i + 1 < len(words) else n * frame_s
        gap_after = next_start - w.end  # type: ignore[operator]
        is_phrase_end = (i == len(words) - 1) or (id(w) in last_in_line) or (gap_after >= 0.35)
        hold_limit = (w.start + max_hold) if is_phrase_end else (w.end + 0.12)  # type: ignore[operator]
        cap = min(next_start, hold_limit)  # type: ignore[type-var]
        f = int(round(w.end / frame_s))  # type: ignore[operator]
        while f < n and voicing[f] and (f + 1) * frame_s <= cap:
            f += 1
        w.end = max(w.end, min(f * frame_s, cap))  # type: ignore[type-var]


def close_legato_gaps(
    lines: list[Line],
    active: list[bool],
    frame_s: float,
    *,
    max_gap: float = 0.60,
    min_active_ratio: float = 0.75,
) -> None:
    """In place: close intra-line gaps up to `max_gap` when the voice stays continuously active.

    Eliminates visual `zip -> stop -> zip` wipe stutter during continuous legato singing while
    keeping real breaths (where `active` drops) open so the wipe pauses naturally.
    """
    n = len(active)
    if n == 0:
        return
    for line in lines:
        timed = [w for w in line.words if w.start is not None and w.end is not None]
        for a, b in zip(timed, timed[1:], strict=False):
            gap = b.start - a.end  # type: ignore[operator]
            if not (0.0 < gap <= max_gap):
                continue
            f0 = max(0, int(a.end / frame_s))  # type: ignore[operator]
            f1 = min(n, max(f0 + 1, int(round(b.start / frame_s))))  # type: ignore[operator]
            ratio = sum(1 for f in range(f0, f1) if active[f]) / max(1, f1 - f0)
            if ratio >= min_active_ratio:
                a.end = b.start


def snap_to_onsets(
    lines: list[Line],
    onset_strength: list[float],
    active: list[bool],
    frame_s: float,
    *,
    max_shift: float = 0.06,
    min_onset: float = 0.25,
    min_dur: float = 0.05,
) -> None:
    """In place: pull word starts gently toward the nearest strong vocal onset within ±max_shift."""
    words = [w for line in lines for w in line.words if w.start is not None and w.end is not None]
    n = min(len(onset_strength), len(active))
    if not words or n == 0 or max_shift <= 0:
        return

    rad = max(1, round(max_shift / frame_s))
    for i, w in enumerate(words):
        prev_bound = words[i - 1].end if i > 0 else 0.0
        f0 = int(round(w.start / frame_s))  # type: ignore[operator]
        lo = max(0, f0 - rad)
        hi = min(n - 1, f0 + rad)
        best_f: int | None = None
        best_score = 0.0
        for f in range(lo, hi + 1):
            if not active[f] or onset_strength[f] < min_onset:
                continue
            # Prefer strong onsets close to the aligned start.
            dist_pen = 1.0 - 0.35 * (abs(f - f0) / max(1, rad))
            score = onset_strength[f] * dist_pen
            if score > best_score:
                best_score = score
                best_f = f
        if best_f is None:
            continue
        cand = best_f * frame_s
        if cand >= prev_bound and cand <= w.end - min_dur:  # type: ignore[operator]
            w.start = cand


def calibrate_confidence(
    lines: list[Line],
    matches: list[LineMatch],
    active: list[bool],
    f0_voiced: list[bool] | None,
    frame_s: float,
    *,
    has_f0: bool = False,
) -> None:
    """In place: calibrate per-word confidence using vocal coverage and coarse ASR agreement.

    Words sitting in silence get capped near 0 so they are always flagged for review.
    """
    n = len(active)
    if n == 0:
        return
    voicing = f0_voiced if (has_f0 and f0_voiced is not None and len(f0_voiced) == n) else active
    match_by_line = {m.line_idx: m for m in matches}

    for li, line in enumerate(lines):
        m = match_by_line.get(li)
        asr_sim = m.text_sim if m is not None else None
        for w in line.words:
            if w.start is None or w.end is None:
                continue
            a = max(0, int(w.start / frame_s))
            b = min(n, max(a + 1, int(round(w.end / frame_s))))
            span_len = max(1, b - a)
            cov = sum(1 for f in range(a, b) if active[f] or voicing[f]) / span_len

            if cov < 0.1:
                w.confidence = round(0.15 * (cov / 0.1), 3)
                continue

            base = w.confidence if w.confidence is not None else 0.85
            cov_factor = 0.35 + 0.65 * cov
            asr_factor = (0.5 + 0.5 * asr_sim) if asr_sim is not None else 1.0
            w.confidence = round(max(0.0, min(1.0, base * cov_factor * asr_factor)), 3)
