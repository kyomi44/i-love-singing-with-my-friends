"""Using synced (LRC) line times as priors without trusting them blindly.

Community LRC files are often timed against a different master/edit than your file, so the
`auto` strategy first aligns the whole song globally, measures the median offset between the
aligned line starts and the LRC anchors, shifts the anchors by it, and only then refines each
line inside a tight window around its (corrected) anchor.
"""

from __future__ import annotations

import statistics

from deepcuts.models import Line


def line_windows(
    starts: list[float],
    ends: list[float | None],
    duration: float,
    pad_before: float,
    pad_after: float,
    max_len: float = 25.0,
) -> list[tuple[float, float]]:
    """Search window per line: [anchor - pad, next anchor (or explicit end) + pad]."""
    out: list[tuple[float, float]] = []
    n = len(starts)
    for i, s in enumerate(starts):
        nxt = starts[i + 1] if i + 1 < n else min(duration, s + max_len)
        end = ends[i] if ends[i] is not None else nxt
        end = min(max(end, s + 0.5), s + max_len)
        ws = max(0.0, s - pad_before)
        we = min(duration, end + pad_after)
        out.append((ws, max(we, min(duration, ws + 0.5))))
    return out


def estimate_offset(lines: list[Line], min_conf: float = 0.5, min_lines: int = 3) -> float:
    """Median (aligned start - LRC anchor) over confidently aligned lines."""
    pairs = [
        (line.start - line.anchor, line.confidence or 0.0)
        for line in lines
        if line.anchor is not None and line.start is not None
    ]
    good = [d for d, c in pairs if c >= min_conf]
    pool = good if len(good) >= min_lines else [d for d, _ in pairs]
    return float(statistics.median(pool)) if pool else 0.0


MAX_WORD_GAP = 4.0
"""A sung line never pauses this long between two words. A longer gap means some words
landed somewhere else in the song (seen on real audio: a line split across 78 s)."""


MIN_LINE_CONFIDENCE = 0.05
"""Below this the aligner forced the words somewhere nobody is singing (masked silence scores
~0): on real audio, a line whose LRC stamp was 3 minutes early came back at 0:00 with 0.00."""

MAX_WORD_SPAN = 6.0
"""A single word longer than this is spanning silence, not holding a note (same as the
max_word_dur clamp in post-processing, which would otherwise hide the problem)."""


def word_clusters(
    line: Line, max_gap: float = MAX_WORD_GAP, max_word: float = MAX_WORD_SPAN
) -> list[list[int]]:
    """Indices of the line's timed words, grouped wherever two neighbours are > max_gap apart.

    A word longer than max_word only counts up to max_word: on real audio one word ran 47 s
    from a vocal blip to where the rest of the line was sung, with no gap between words.
    """
    out: list[list[int]] = []
    prev_end: float | None = None
    for i, w in enumerate(line.words):
        if w.start is None or w.end is None:
            continue
        if prev_end is None or w.start - prev_end > max_gap:
            out.append([])
        out[-1].append(i)
        prev_end = min(w.end, w.start + max_word)
    return out


def is_compact(line: Line, max_gap: float = MAX_WORD_GAP, max_word: float = MAX_WORD_SPAN) -> bool:
    return len(word_clusters(line, max_gap, max_word)) <= 1


def main_cluster(line: Line, max_gap: float = MAX_WORD_GAP) -> tuple[float, float] | None:
    """(start, end) of the cluster that's really the line: the one with most of its words.

    Ties go to the cluster nearest the line's LRC anchor if it has one, else the tighter one.
    (Not the more confident one: words stretched over silence score near-certain.)
    """
    clusters = word_clusters(line, max_gap)
    if not clusters:
        return None

    def span(c: list[int]) -> tuple[float, float]:
        return line.words[c[0]].start, line.words[c[-1]].end  # type: ignore[return-value]

    def score(c: list[int]) -> tuple[int, float, float]:
        s, e = span(c)
        near = -abs(s - line.anchor) if line.anchor is not None else 0.0
        return len(c), near, -(e - s) / len(c)

    return span(max(clusters, key=score))


def placed(line: Line) -> bool:
    """Every word timed, somewhere somebody is actually singing."""
    return all(w.timed for w in line.words) and (line.confidence or 0.0) >= MIN_LINE_CONFIDENCE


def pick_best(
    global_lines: list[Line], anchored_lines: list[Line], margin: float = 0.05
) -> list[Line]:
    """Per line, keep the anchored result unless the global one is clearly more confident.

    A result whose words are split by a long silence (see MAX_WORD_GAP) doesn't count as usable,
    however confident: words stretched across silence score near-certain (see activity.py).
    """
    out: list[Line] = []
    for g, a in zip(global_lines, anchored_lines, strict=True):
        a_timed, g_timed = placed(a), placed(g)
        a_ok, g_ok = a_timed and is_compact(a), g_timed and is_compact(g)
        ca, cg = a.confidence or 0.0, g.confidence or 0.0
        if a_ok and (ca >= cg - margin or not g_ok):
            chosen = a
        elif g_ok:
            chosen = g
        else:
            # neither usable: hand ctc._recompact the one it can repair (timed, with the most
            # words together); an untimed line would only be interpolated, wherever that lands
            def repairable(x: Line, timed: bool) -> tuple[bool, int]:
                return timed, max((len(c) for c in word_clusters(x)), default=0)

            chosen = a if repairable(a, a_timed) >= repairable(g, g_timed) else g
        chosen = chosen.model_copy(deep=True)
        chosen.anchor, chosen.anchor_end = a.anchor, a.anchor_end  # keep corrected anchors
        out.append(chosen)
    return out
