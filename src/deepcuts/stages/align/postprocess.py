"""Turn raw aligner output into timings that *feel* right on screen.

Order matters: fill gaps -> clamp runaway words -> make monotonic -> close micro-gaps.
All functions are pure (they work on deep copies) so they're easy to test and reuse.
"""

from __future__ import annotations

from deepcuts.config import AlignConfig
from deepcuts.models import Line, Overrides, Word

PER_WORD = 0.6  # seconds per word when we have to invent timing


def _copy(lines: list[Line]) -> list[Line]:
    return [line.model_copy(deep=True) for line in lines]


def _flat(lines: list[Line]) -> list[Word]:
    return [w for line in lines for w in line.words]


def _left_bound(lines: list[Line], li: int) -> float | None:
    if lines[li].anchor is not None:
        return lines[li].anchor
    for prev in reversed(lines[:li]):
        if prev.end is not None:
            return prev.end
    return None


def _right_bound(lines: list[Line], li: int) -> float | None:
    for nxt in lines[li + 1 :]:
        if nxt.start is not None:
            return nxt.start
        if nxt.anchor is not None:
            return nxt.anchor
    return None


def fill_missing(lines: list[Line]) -> list[Line]:
    """Interpolate untimed words (numbers, symbols, alignment failures), weighted by length."""
    lines = _copy(lines)
    for li, line in enumerate(lines):
        words = line.words
        n = len(words)
        i = 0
        while i < n:
            if words[i].timed:
                i += 1
                continue
            j = i
            while j < n and not words[j].timed:
                j += 1
            count = j - i
            left = words[i - 1].end if i > 0 else _left_bound(lines, li)
            right = words[j].start if j < n else _right_bound(lines, li)
            if left is None and right is None:
                left = 0.0
            if left is None:
                left = max(0.0, right - PER_WORD * count)  # type: ignore[operator]
            if right is None or right <= left:
                right = left + PER_WORD * count
            if i == 0 and line.anchor is None:
                left = max(left, right - PER_WORD * count)  # don't stretch back over a break
            if j == n:
                right = min(right, left + PER_WORD * count)  # ...or forward into one
            weights = [max(1, len(w.text)) for w in words[i:j]]
            total = sum(weights)
            t = left
            for w, wt in zip(words[i:j], weights, strict=True):
                d = (right - left) * wt / total
                w.start, w.end, w.confidence = t, t + d, 0.0
                t += d
            i = j
    return lines


def clamp_long_words(
    lines: list[Line], max_dur: float, *, max_final_dur: float | None = None
) -> list[Line]:
    """A line's first word tends to swallow leading silence; later words swallow trailing.

    Also caps line-initial short words (<=2 syllables) when followed by another word on the same
    line so a 1-letter word like "I" or "Oh" can never stretch backward across a 4-5s instrumental
    break (e.g. The Dare - Girls L26/L27).
    """
    lines = _copy(lines)
    for line in lines:
        timed_idx = [k for k, w in enumerate(line.words) if w.timed]
        if len(timed_idx) >= 2:
            k0 = timed_idx[0]
            w0 = line.words[k0]
            alpha = "".join(ch for ch in w0.text.lower() if ch.isalpha())
            # Low-confidence short line-initial word (<=4 chars, conf < 0.35) stretched across an
            # instrumental gap (e.g. The Dare - Girls L26 c=0.095, L27 c=0.198): cap to <=1.2s.
            if (
                w0.confidence is not None
                and w0.confidence < 0.35
                and len(alpha) <= 4
                and "-" not in w0.text
                and (w0.end - w0.start) > 1.35  # type: ignore[operator]
            ):
                cap = 0.85 if len(alpha) <= 2 else 1.20
                w0.start = w0.end - cap  # type: ignore[operator]
        n_words = len(line.words)
        for k, w in enumerate(line.words):
            eff_max = (
                max_final_dur
                if (max_final_dur is not None and n_words >= 3 and k == n_words - 1)
                else max_dur
            )
            if w.timed and w.end - w.start > eff_max:  # type: ignore[operator]
                if k == 0:
                    w.start = w.end - eff_max  # type: ignore[operator]
                else:
                    w.end = w.start + eff_max  # type: ignore[operator]
    return lines


def enforce_monotonic(lines: list[Line], min_dur: float) -> list[Line]:
    """Enforce strict monotonicity AND guarantee every timed word has duration >= min_dur.

    First pass pushes starts forward by `step = max(0.04, min_dur)`. Second pass clamps `a.end`
    at `b.start`, which previously could crush `a` down to 10ms when `b.start` sat only 10ms ahead;
    now if `b.start - a.start < step`, we borrow gently backward into available slack or push
    subsequent starts forward so zero words ever end up < `step` (`jagged_word` eliminated).
    """
    lines = _copy(lines)
    flat = [w for w in _flat(lines) if w.timed]
    if not flat:
        return lines
    step = max(0.04, min_dur)

    # Pass 1: forward start spacing by at least `step`.
    prev_start = -1e9
    for w in flat:
        if prev_start > -1e8 and w.start < prev_start + step:  # type: ignore[operator]
            w.start = prev_start + step
        if w.end < w.start + step:  # type: ignore[operator]
            w.end = w.start + step  # type: ignore[operator]
        prev_start = float(w.start)  # type: ignore[arg-type]

    # Pass 2: non-overlapping ends, preserving >= step duration.
    for idx in range(len(flat) - 1):
        a, b = flat[idx], flat[idx + 1]
        if a.end > b.start:  # type: ignore[operator]
            if b.start - a.start >= step - 1e-9:  # type: ignore[operator]
                a.end = b.start
            else:
                prev_lim = float(flat[idx - 1].end) if idx > 0 else 0.0  # type: ignore[arg-type]
                pulled_start = max(prev_lim, float(b.start) - step)  # type: ignore[arg-type]
                a.start = pulled_start
                a.end = pulled_start + step
                if b.start < a.end:  # type: ignore[operator]
                    shift = float(a.end) - float(b.start)  # type: ignore[arg-type]
                    b.start = float(a.end)
                    b.end = max(float(b.end), float(b.start) + step + shift * 0.0)  # type: ignore[arg-type]

    # Final safety sweep: strictly monotonic and >= step everywhere.
    cursor = 0.0
    for idx, w in enumerate(flat):
        if idx > 0 and w.start < cursor:  # type: ignore[operator]
            w.start = cursor
        if w.end < w.start + step - 1e-9:  # type: ignore[operator]
            w.end = float(w.start) + step  # type: ignore[arg-type]
        if idx + 1 < len(flat) and flat[idx + 1].start < w.end:  # type: ignore[operator]
            flat[idx + 1].start = w.end
        cursor = float(w.end)  # type: ignore[arg-type]
    return lines


def close_gaps(lines: list[Line], gap: float) -> list[Line]:
    lines = _copy(lines)
    for line in lines:
        for a, b in zip(line.words, line.words[1:], strict=False):
            if a.timed and b.timed and 0 < b.start - a.end <= gap:  # type: ignore[operator]
                a.end = b.start
    return lines


def _round(lines: list[Line]) -> list[Line]:
    for w in _flat(lines):
        if w.start is not None:
            w.start = round(w.start, 3)
        if w.end is not None:
            w.end = round(w.end, 3)
        if w.confidence is not None:
            w.confidence = round(w.confidence, 3)
    return lines


def finalize(lines: list[Line], cfg: AlignConfig) -> list[Line]:
    lines = fill_missing(lines)
    lines = clamp_long_words(lines, cfg.max_word_dur, max_final_dur=max(cfg.max_word_dur, 10.0))
    lines = enforce_monotonic(lines, cfg.min_word_dur)
    lines = close_gaps(lines, cfg.gap_close)
    return _round(lines)


def apply_overrides(lines: list[Line], ov: Overrides) -> list[Line]:
    lines = _copy(lines)
    for i, line in enumerate(lines):
        shift = (ov.global_offset_ms + ov.line_shift_ms.get(i, 0)) / 1000
        if not shift:
            continue
        for w in line.words:
            if w.start is not None:
                w.start = max(0.0, w.start + shift)
            if w.end is not None:
                w.end = max(0.0, w.end + shift)
    return lines


def low_confidence(
    lines: list[Line], threshold: float, word_threshold: float = 0.0
) -> list[tuple[int, float]]:
    """(index, mean confidence) of lines worth a listen: low mean, or any very weak word."""
    out = []
    for i, line in enumerate(lines):
        confs = [w.confidence for w in line.words if w.confidence is not None]
        mean = line.confidence or 0.0
        if mean < threshold or (confs and min(confs) < word_threshold):
            out.append((i, mean))
    return out
