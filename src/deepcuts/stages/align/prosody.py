"""Stage 3.6: Intra-bar singing prosody, early-cutoff tail absorption, and chorus self-consistency.

Closes the four intra-bar failure modes that edge-only alignment checks miss:
  1. Function-word melisma stealing & relative word squashing: e.g. unstressed "I" / "the" / "you"
     freezing for 1.8-2.7s across a ballad melisma while a content word ("mine", "voice", "there")
     collapses to 80-160ms.
  2. Two-brain CTC poisoning & intra-bar voiced holes / dead-tail words: speech-trained CTC
     emitting `<blank>` across a 2s held sung vowel and dumping the word onto a -28 dB breath tail.
  3. Pre-breath early line cutoffs (the 0.6-3.0s post-line blind spot): a line ending 1.8s early
     while continuous loud singing ("for yooooou") finishes before the breath pause.
  4. Repeat / chorus parallel-bar inconsistency: using a song's own healthy chorus/verse twin as a
     zero-label melodic duration prior to repair a drifted repeat bar.

Pure Python (zero torch dependency) so it runs identically on CPU, Modal, and Cloud Run workers.
"""

from __future__ import annotations

import logging
import re
import statistics
from collections.abc import Callable

from deepcuts.models import Line, Word
from deepcuts.stages.align.matching import is_nonlexical_word
from deepcuts.stages.align.singability import estimate_syllables
from deepcuts.text import is_alignable

log = logging.getLogger(__name__)

UNSTRESSED_FUNCTION_WORDS: frozenset[str] = frozenset(
    {
        "i",
        "i'm",
        "i'll",
        "i'd",
        "i've",
        "the",
        "a",
        "an",
        "to",
        "of",
        "in",
        "on",
        "at",
        "for",
        "with",
        "so",
        "if",
        "or",
        "and",
        "as",
        "be",
        "is",
        "it",
        "it's",
        "my",
        "your",
        "you",
        "you're",
        "you'd",
        "that",
        "that's",
        "this",
        "who",
        "how",
        "can",
        "will",
        "shall",
        "than",
        "do",
        "but",
    }
)

LEADING_INTERJECTIONS: frozenset[str] = frozenset(
    {"oh", "ohh", "ooh", "ah", "ahh", "hey", "well", "yeah", "mm", "hm", "hmm"}
)


def normalize_lyric_token(text: str) -> str:
    return re.sub(r"[^a-z0-9']", "", text.lower())


def is_unstressed_function_word(text: str) -> bool:
    return normalize_lyric_token(text) in UNSTRESSED_FUNCTION_WORDS


def is_content_word(text: str) -> bool:
    tok = normalize_lyric_token(text)
    return bool(tok) and tok not in UNSTRESSED_FUNCTION_WORDS and (len(tok) >= 3 or tok.isdigit())


def vocal_floors(levels_db: list[float]) -> tuple[float, float]:
    """Return `(loud_floor_db, breath_floor_db)` calibrated to the stem's 95th-percentile level."""
    if not levels_db:
        return -28.0, -35.5
    ranked = sorted(levels_db)
    p95 = ranked[min(len(ranked) - 1, int(0.95 * len(ranked)))]
    loud = max(-29.0, p95 - 13.5)
    return loud, loud - 7.5


def line_prosody_defects(
    words: list[Word],
    active: list[bool],
    levels_db: list[float],
    frame_s: float,
    *,
    loud_floor: float | None = None,
    breath_floor: float | None = None,
) -> list[tuple[str, str]]:
    """Return `(code, detail)` intra-bar prosody or acoustic defects for one line's words."""
    ws = [
        w
        for w in words
        if w.start is not None and w.end is not None and not w.text.lstrip().startswith("(")
    ]
    if len(ws) < 2 or frame_s <= 0:
        return []
    if all(is_nonlexical_word(w.text) for w in ws):
        return []

    toks = [normalize_lyric_token(w.text) for w in ws]
    if all(t in LEADING_INTERJECTIONS for t in toks if t):
        return []

    n = min(len(active), len(levels_db)) if levels_db else len(active)
    if loud_floor is None or breath_floor is None:
        lf, bf = vocal_floors(levels_db[:n]) if levels_db else (-28.0, -35.5)
        loud_floor = lf if loud_floor is None else loud_floor
        breath_floor = bf if breath_floor is None else breath_floor

    ls = float(ws[0].start)  # type: ignore[arg-type]
    le = float(ws[-1].end)  # type: ignore[arg-type]
    durs = [float(w.end) - float(w.start) for w in ws]  # type: ignore[arg-type]
    med_dur = statistics.median(durs)
    max_d = max(durs)

    lpk = -99.0
    if levels_db and n > 0:
        i0 = max(0, int(ls / frame_s))
        i1 = min(n, max(i0 + 1, int(round(le / frame_s))))
        lpk = max(levels_db[i0:i1], default=-99.0)

    defects: list[tuple[str, str]] = []

    # 1. Intra-line voiced holes & trailing post-silence split words
    if levels_db and n > 0:
        for j in range(len(ws) - 1):
            w_end = float(ws[j].end)  # type: ignore[arg-type]
            nxt_s = float(ws[j + 1].start)  # type: ignore[arg-type]
            g = nxt_s - w_end
            if g >= 0.45:
                h0 = max(0, int((w_end + 0.04) / frame_s))
                h1 = min(n, int((nxt_s - 0.04) / frame_s))
                vdur = (
                    sum(1 for f in range(h0, h1) if active[f] and levels_db[f] >= loud_floor)
                    * frame_s
                )
                qrun = max_q = 0
                for f in range(h0, h1):
                    qrun = qrun + 1 if ((not active[f]) or levels_db[f] < breath_floor) else 0
                    max_q = max(max_q, qrun)
                if vdur >= 0.35 and max_q * frame_s < 0.22:
                    defects.append(
                        (
                            "intra_voiced_hole",
                            f"{g:.2f}s gap ({vdur:.2f}s loud singing) between "
                            f"{ws[j].text!r} and {ws[j + 1].text!r}",
                        )
                    )
                elif (
                    j == len(ws) - 2
                    and max_q * frame_s >= 0.35
                    and durs[-1] <= 0.24
                    and is_content_word(ws[-1].text)
                ):
                    defects.append(
                        (
                            "quiet_tail_word",
                            f"final word {ws[-1].text!r} ({durs[-1]:.2f}s) stranded after "
                            f"{max_q * frame_s:.2f}s silence",
                        )
                    )

    # 2. Quiet reverb-tail words, function-word melisma steals, and relative word squashes
    non_max_durs = sorted(durs)[:-1] if len(durs) >= 3 else durs
    non_max_mean = sum(non_max_durs) / max(1, len(non_max_durs))

    for j, w in enumerate(ws):
        wd = durs[j]
        tok = toks[j]
        if not tok:
            continue
        if j == 0 and tok in LEADING_INTERJECTIONS:
            continue
        content = is_content_word(w.text)
        if levels_db and n > 0 and lpk > -32.0 and wd <= 0.28:
            w0 = max(0, int(float(w.start) / frame_s))  # type: ignore[arg-type]
            w1 = min(n, max(w0 + 1, int(round(float(w.end) / frame_s))))  # type: ignore[arg-type]
            wpk = max(levels_db[w0:w1], default=-99.0)
            drop = lpk - wpk
            if (content and drop >= 14.0) or drop >= 18.5:
                defects.append(
                    (
                        "quiet_tail_word",
                        f"word {w.text!r} ({wd:.2f}s) sits {drop:.1f} dB below line peak",
                    )
                )

        if (
            tok in UNSTRESSED_FUNCTION_WORDS
            and j < len(ws) - 1
            and not w.text.rstrip().endswith((",", ";", ":", "—"))
            and wd >= 1.15
        ):
            min_content = min(
                (durs[k] for k in range(len(ws)) if k != j and is_content_word(ws[k].text)),
                default=9.0,
            )
            is_singable_pronoun = tok in ("i", "i'm", "you", "my", "me")
            bloated_fns = sum(
                1
                for k in range(len(ws) - 1)
                if normalize_lyric_token(ws[k].text) in UNSTRESSED_FUNCTION_WORDS
                and durs[k] >= 1.15
            )
            if (
                (min_content <= 0.24 and wd >= 1.25)
                or (not is_singable_pronoun and wd >= 1.15 and durs[-1] < 2.20)
                or (len(ws) >= 5 and bloated_fns >= 2 and durs[-1] < 2.20)
            ):
                defects.append(
                    (
                        "melisma_steal",
                        f"function word {w.text!r} spans {wd:.2f}s (min content word {min_content:.2f}s)",
                    )
                )

        if content and med_dur >= 0.30 and non_max_mean >= 0.30 and max_d >= 1.60 and wd <= 0.16:
            defects.append(
                (
                    "relative_squash",
                    f"content word {w.text!r} squashed to {wd:.2f}s in slow bar "
                    f"(median {med_dur:.2f}s, max {max_d:.2f}s)",
                )
            )
        elif (
            0 < j < len(ws) - 1
            and len(tok) >= 3
            and wd <= 0.085
            and durs[j - 1] >= 0.55
            and max_d >= 2.20
            and med_dur >= 0.40
        ):
            defects.append(
                (
                    "relative_squash",
                    f"word {w.text!r} squashed to {wd * 1000:.0f}ms next to {max_d:.2f}s hold",
                )
            )

    return defects


def line_prosody_penalty(
    words: list[Word],
    active: list[bool],
    levels_db: list[float],
    frame_s: float,
    *,
    loud_floor: float | None = None,
    breath_floor: float | None = None,
) -> float:
    """Scalar penalty (`0.0` = clean singing prosody) for A/B gating CTC vs Qwen3 line timings."""
    weights = {
        "intra_voiced_hole": 3.0,
        "quiet_tail_word": 3.0,
        "melisma_steal": 2.5,
        "relative_squash": 2.0,
    }
    return sum(
        weights.get(code, 2.0)
        for code, _ in line_prosody_defects(
            words,
            active,
            levels_db,
            frame_s,
            loud_floor=loud_floor,
            breath_floor=breath_floor,
        )
    )


def flat_fallback_reason(line: Line) -> str | None:
    """Detect lexical bars whose words were never acoustically aligned (or got overwritten by flat
    linear/syllable interpolation: `conf=0.0`, uniform `conf<=0.35`, or metronome syllable rate).
    """
    from deepcuts.stages.align.matching import expand_rhythmic_word

    ws = [
        w
        for w in line.words
        if w.start is not None and w.end is not None and not w.text.lstrip().startswith("(")
    ]
    if len(ws) < 3:
        return None
    if all(is_nonlexical_word(w.text) for w in ws) or any(
        len(expand_rhythmic_word(w.text)) >= 3 for w in ws
    ):
        return None

    confs = [float(w.confidence) for w in ws if w.confidence is not None]
    if len(confs) == len(ws) and max(confs) == 0.0:
        return "unaligned bar fell back to linear character interpolation (conf=0.00)"
    if (
        len(ws) >= 4
        and len(confs) == len(ws)
        and max(confs) <= 0.36
        and (max(confs) - min(confs)) <= 0.01
    ):
        return f"bar fell back to uniform syllable interpolation (conf={confs[0]:.2f})"

    rates = [
        (float(w.end) - float(w.start)) / max(1, estimate_syllables(w.text))  # type: ignore[arg-type]
        for w in ws
    ]
    mean_r = sum(rates) / len(rates)
    cv = (max(rates) - min(rates)) / max(1e-6, mean_r)
    if (len(ws) >= 5 and cv < 0.12) or (len(ws) == 4 and cv < 0.09):
        return f"flat uniform syllable spacing across {len(ws)} words (spread={cv:.3f})"
    return None


def bar_defect_score(
    line: Line,
    active: list[bool],
    levels_db: list[float],
    frame_s: float,
    *,
    loud_floor: float | None = None,
    breath_floor: float | None = None,
) -> float:
    """Unified per-bar defect penalty (`0.0` = healthy) for the monotonic post-processing ratchet."""
    from deepcuts.stages.align.singability import is_alignable

    al = [w for w in line.words if is_alignable(w.text) and not w.text.lstrip().startswith("(")]
    if not al:
        return 0.0
    untimed = sum(1 for w in al if not w.timed)
    if untimed:
        return 50.0 * untimed

    ws = [w for w in al if w.start is not None and w.end is not None]
    score = 0.0
    prev_e = -1e9
    for k_w, w in enumerate(ws):
        s, e = float(w.start), float(w.end)  # type: ignore[arg-type]
        if s < prev_e - 1e-3 or e < s + 0.038:
            score += 30.0
        cap_w = 10.05 if (len(ws) >= 2 and k_w == len(ws) - 1) else 6.05
        if e - s > cap_w:
            score += 20.0
        prev_e = max(prev_e, e)

    eff_gap = 8.0 if all(is_nonlexical_word(w.text) for w in ws) else 4.0
    if any(float(b.start) - float(a.end) > eff_gap for a, b in zip(ws, ws[1:], strict=False)):  # type: ignore[arg-type]
        score += 25.0

    if len(ws) >= 3:
        span = max(1e-3, float(ws[-1].end) - float(ws[0].start))  # type: ignore[arg-type]
        med_d = statistics.median(float(w.end) - float(w.start) for w in ws)  # type: ignore[arg-type]
        if (len(ws) / span) > 6.5 or med_d < 0.10 - 1e-6:
            score += 25.0

    if flat_fallback_reason(line) is not None:
        score += 22.0

    for code, detail in line_prosody_defects(
        ws, active, levels_db, frame_s, loud_floor=loud_floor, breath_floor=breath_floor
    ):
        if code == "intra_voiced_hole":
            m_l = re.search(r"\((\d+(?:\.\d+)?)s loud singing\)", detail)
            score += 15.0 if (m_l and float(m_l.group(1)) >= 1.0) else 3.5
        elif code == "quiet_tail_word":
            score += 3.0
        elif code == "melisma_steal":
            score += 2.5
        else:
            score += 2.0
    return score


def ratchet_bar_edits(
    snapshot: list[Line],
    current: list[Line],
    active: list[bool],
    levels_db: list[float],
    frame_s: float,
    stage_name: str = "",
) -> list[Line]:
    """Monotonic per-bar A/B quality ratchet: reject any post-processor mutation on bar `i` that
    worsens `bar_defect_score` (e.g. replacing real word timings with flat spacing or chopping
    >=0.65s of loud singing) whenever reverting bar `i` preserves strict inter-bar monotonicity.
    """
    if len(snapshot) != len(current) or not current:
        return [ln.model_copy(deep=True) for ln in current]
    n = min(len(active), len(levels_db))
    lf, bf = vocal_floors(levels_db[:n]) if (levels_db and n > 0) else (-28.0, -35.5)

    def _loud_cov(ln: Line) -> float:
        if n == 0 or frame_s <= 0 or ln.start is None or ln.end is None:
            return 0.0
        fa = max(0, int(float(ln.start) / frame_s))
        fb = min(n, int(round(float(ln.end) / frame_s)))
        return sum(1 for f in range(fa, fb) if levels_db[f] >= lf) * frame_s

    for i in range(len(current)):
        prev_ln = snapshot[i]
        cur_ln = current[i]
        if prev_ln.words == cur_ln.words:
            continue
        if all(is_nonlexical_word(w.text) for w in cur_ln.words if w.text.strip()):
            continue  # non-lexical breath/anchor layout owns pure vocalization bars
        pen_before = bar_defect_score(
            prev_ln, active, levels_db, frame_s, loud_floor=lf, breath_floor=bf
        )
        pen_after = bar_defect_score(
            cur_ln, active, levels_db, frame_s, loud_floor=lf, breath_floor=bf
        )
        cov_delta = _loud_cov(cur_ln) - _loud_cov(prev_ln)
        # Credit genuine vocal-onset / pre-breath cutoff recovery; penalize chopping loud singing
        eff_after = (
            pen_after - (4.0 if cov_delta >= 0.55 else 0.0) + (8.0 if cov_delta <= -0.65 else 0.0)
        )
        if eff_after > pen_before + 0.15:
            # Verify reverting bar `i` will not overlap bar `i-1` or `i+1`
            left_lim = (
                float(current[i - 1].end) if (i > 0 and current[i - 1].end is not None) else -1e9
            )
            right_lim = (
                float(current[i + 1].start)
                if (i + 1 < len(current) and current[i + 1].start is not None)
                else 1e9
            )
            if (
                prev_ln.start is not None
                and prev_ln.end is not None
                and float(prev_ln.start) >= left_lim - 1e-3
                and float(prev_ln.end) <= right_lim + 1e-3
            ):
                log.info(
                    "ratchet rejected %s regression on L%02d (score %.1f -> %.1f, Δcov=%+.2fs): %s",
                    stage_name or "stage",
                    i + 1,
                    pen_before,
                    eff_after,
                    cov_delta,
                    cur_ln.text,
                )
                current[i] = prev_ln.model_copy(deep=True)

    return [ln.model_copy(deep=True) for ln in current]


def parallel_line_groups(
    lines: list[Line],
) -> dict[tuple[str, ...], list[tuple[int, int, list[Word]]]]:
    """Group lexical lines (`>= 4` tokens) by normalized word sequence (ignoring an optional
    1-word leading interjection like `'Oh,'`).

    Each entry is `(line_idx, word_offset, matched_timed_words)`.
    """
    groups: dict[tuple[str, ...], list[tuple[int, int, list[Word]]]] = {}
    for i, ln in enumerate(lines):
        ws = [
            w
            for w in ln.words
            if w.start is not None and w.end is not None and not w.text.lstrip().startswith("(")
        ]
        if len(ws) < 4 or all(is_nonlexical_word(w.text) for w in ws):
            continue
        toks = [normalize_lyric_token(w.text) for w in ws]
        if any(not t for t in toks):
            continue
        off = 1 if (len(toks) >= 5 and toks[0] in LEADING_INTERJECTIONS) else 0
        key = tuple(toks[off:])
        if len(key) >= 4:
            groups.setdefault(key, []).append((i, off, ws[off:]))
    return {k: v for k, v in groups.items() if len(v) >= 2}


def find_parallel_bar_mismatches(
    lines: list[Line],
    *,
    penalties: dict[int, float] | None = None,
) -> list[tuple[int, int, str, list[float]]]:
    """Compare repeated/parallel lines across a song.

    Returns `(bad_line_idx, ref_line_idx, detail, ref_word_durations)` for each mismatched repeat.
    """
    out: list[tuple[int, int, str, list[float]]] = []
    for key, group in parallel_line_groups(lines).items():
        # Pick cleanest reference bar: lowest prosody penalty (if given), then largest min word dur.
        ref_li, _, ref_ws = max(
            group,
            key=lambda g: (
                -(penalties.get(g[0], 0.0) if penalties else 0.0),
                min(float(w.end) - float(w.start) for w in g[2]),  # type: ignore[arg-type]
            ),
        )
        if penalties and penalties.get(ref_li, 0.0) > 0.0:
            continue
        ref_durs = [max(0.05, float(w.end) - float(w.start)) for w in ref_ws]  # type: ignore[arg-type]
        ref_span = max(0.1, float(ref_ws[-1].end) - float(ref_ws[0].start))  # type: ignore[arg-type]
        ref_shares = [d / ref_span for d in ref_durs]

        for li, _, ws_i in group:
            if li == ref_li:
                continue
            sp_i = max(0.1, float(ws_i[-1].end) - float(ws_i[0].start))  # type: ignore[arg-type]
            if sp_i < 0.64 * ref_span and (ref_span - sp_i) >= 1.1:
                out.append(
                    (
                        li,
                        ref_li,
                        f"bar span {sp_i:.2f}s vs parallel line {ref_li + 1} ({ref_span:.2f}s)",
                        ref_durs,
                    )
                )
                continue
            durs_i = [max(0.01, float(w.end) - float(w.start)) for w in ws_i]  # type: ignore[arg-type]
            shares_i = [d / sp_i for d in durs_i]
            for k, tok in enumerate(key):
                d_ref = ref_durs[k]
                d_cur = durs_i[k]
                ratio = max(d_ref, d_cur) / max(0.03, min(d_ref, d_cur))
                share_flip = (
                    abs(shares_i[k] - ref_shares[k]) >= 0.34
                    and ratio >= 3.0
                    and k < len(key) - 1
                    and tok in UNSTRESSED_FUNCTION_WORDS
                )
                word_collapse = d_ref >= 0.48 and d_cur <= 0.12 and ratio >= 4.5
                if share_flip or word_collapse:
                    out.append(
                        (
                            li,
                            ref_li,
                            f"word {tok!r} spans {d_cur:.2f}s vs {d_ref:.2f}s on parallel line {ref_li + 1}",
                            ref_durs,
                        )
                    )
                    break
    return out


def detect_early_line_cutoffs(
    lines: list[Line],
    active: list[bool],
    levels_db: list[float],
    frame_s: float,
) -> list[tuple[int, float, str]]:
    """Detect lines that ended >=0.65s early while continuous loud singing finishes before a breath.

    Returns `(line_idx, true_tail_end_s, detail)`.
    """
    n = min(len(active), len(levels_db))
    if n == 0 or frame_s <= 0 or not lines:
        return []
    loud_floor, _ = vocal_floors(levels_db[:n])
    dip_floor = loud_floor - 3.5  # >=17 dB below p95 handles reverbed ballad breath valleys
    near_f = max(1, int(round(0.34 / frame_s)))
    max_dip_f = max(1, int(round(0.24 / frame_s)))
    min_breath_f = max(1, int(round(0.18 / frame_s)))

    found: list[tuple[int, float, str]] = []
    for i, ln in enumerate(lines):
        ws = [w for w in ln.words if w.start is not None and w.end is not None]
        if not ws or all(is_nonlexical_word(w.text) for w in ws):
            continue
        le = float(ws[-1].end)  # type: ignore[arg-type]
        nxt_starts = [
            float(w.start) for nxt in lines[i + 1 :] for w in nxt.words if w.start is not None
        ]
        nxt_s = nxt_starts[0] if nxt_starts else n * frame_s
        if not (0.70 <= (nxt_s - le) <= 4.5):
            continue
        t0_f = max(0, int(round(le / frame_s)))
        t1_f = min(n, int(nxt_s / frame_s))
        first_loud = next(
            (f for f in range(t0_f, min(t1_f, t0_f + near_f)) if levels_db[f] >= loud_floor),
            None,
        )
        if first_loud is None:
            continue
        f = first_loud
        dip = 0
        loud_cnt = 0
        last_loud = first_loud
        while f < t1_f:
            if levels_db[f] >= loud_floor:
                loud_cnt += 1
                last_loud = f
                dip = 0
            else:
                dip += 1
                if dip > max_dip_f:
                    break
            f += 1
        qrun = max_qrun = 0
        for k in range(last_loud + 1, t1_f):
            if levels_db[k] < dip_floor:
                qrun += 1
                max_qrun = max(max_qrun, qrun)
            else:
                qrun = 0
        loud_s = loud_cnt * frame_s
        if loud_s >= 0.65 and max_qrun >= min_breath_f:
            tail_end = round((last_loud + 1) * frame_s, 3)
            found.append(
                (
                    i,
                    tail_end,
                    f"{loud_s:.2f}s of loud singing continues immediately after line end "
                    f"({le:.2f}–{tail_end:.2f}s) before breath",
                )
            )
    return found


def realign_words_with_prosody(
    words: list[Word],
    w0: float,
    w1: float,
    active: list[bool],
    levels_db: list[float],
    onset_strength: list[float],
    frame_s: float,
    *,
    prior_weights: list[float] | None = None,
) -> None:
    """Place `words` across `[w0, w1]` using either a parallel chorus sibling's empirical weights
    or capped function-word + syllable + phrase-final melisma weights, snapping word transitions
    to local consonant occlusion dips and vocal onset peaks.
    """
    if not words or frame_s <= 0:
        return
    k_words = len(words)
    w1 = max(w1, w0 + 0.07 * k_words)
    n = min(len(active), len(levels_db)) if levels_db else len(active)
    f0 = max(0, int(round(w0 / frame_s)))
    f1 = (
        min(n, max(f0 + 2, int(round(w1 / frame_s)))) if n > 0 else max(2, int(round(w1 / frame_s)))
    )

    # Active-frame timeline (including loud raspy belts where speech-VAD dropped).
    loud_f_floor = vocal_floors(levels_db[:n])[0] if (levels_db and n > 0) else -28.0
    act_frames = (
        [
            f
            for f in range(f0, f1)
            if active[f] or (bool(levels_db) and levels_db[f] >= loud_f_floor)
        ]
        if n > 0
        else []
    )
    if len(act_frames) >= max(4, k_words * 2):
        timeline = [f * frame_s for f in act_frames]
    else:
        steps = max(4, f1 - f0)
        timeline = [w0 + (w1 - w0) * s / steps for s in range(steps)]
    active_dur = len(timeline) * frame_s

    if prior_weights is not None and len(prior_weights) == k_words and sum(prior_weights) > 0:
        tot = sum(prior_weights)
        targets = [active_dur * (pw / tot) for pw in prior_weights]
    else:
        base: list[float] = []
        caps: list[float] = []
        flex: list[float] = []
        for idx, w in enumerate(words):
            is_last = idx == k_words - 1
            has_comma = w.text.rstrip().endswith((",", ";", ":"))
            syl = estimate_syllables(w.text)
            if not is_last and not has_comma and is_unstressed_function_word(w.text):
                base.append(min(0.24, 0.18 * syl))
                caps.append(0.42)
                flex.append(0.15)
            elif is_last:
                base.append(0.42 * syl)
                caps.append(99.0)
                flex.append(2.6 + 0.4 * syl)
            elif has_comma:
                base.append(0.36 * syl)
                caps.append(2.2)
                flex.append(1.1 * syl)
            else:
                base.append(0.34 * syl)
                caps.append(2.4)
                flex.append(0.85 * syl)

        sum_base = sum(base)
        if active_dur <= sum_base:
            targets = [active_dur * (b / max(1e-6, sum_base)) for b in base]
        else:
            targets = list(base)
            extra = active_dur - sum_base
            for _ in range(3):
                open_idx = [j for j in range(k_words) if targets[j] < caps[j] - 1e-4]
                if not open_idx or extra <= 1e-4:
                    break
                f_sum = sum(flex[j] for j in open_idx)
                used = 0.0
                for j in open_idx:
                    add = min(caps[j] - targets[j], extra * (flex[j] / max(1e-6, f_sum)))
                    targets[j] += add
                    used += add
                extra -= used
            if extra > 1e-4:
                targets[-1] += extra

    # Map cumulative target durations onto the active-frame timeline.
    m = len(timeline)
    tot_t = max(1e-6, sum(targets))
    ideal_bounds: list[float] = [timeline[0]]
    acc = 0.0
    for j in range(k_words - 1):
        acc += targets[j]
        idx_t = min(m - 1, max(0, int(round((acc / tot_t) * (m - 1)))))
        ideal_bounds.append(timeline[idx_t])
    ideal_bounds.append(max(w1, timeline[-1] + frame_s))

    # Snap interior boundaries to local consonant dips + vocal onset peaks within ±0.24s.
    if levels_db and n > 0 and k_words >= 2:
        has_ons = len(onset_strength) >= n
        line_pk = max(levels_db[f0:f1], default=-20.0)
        rad_f = max(1, int(round(0.24 / frame_s)))
        for b_idx in range(1, k_words):
            prev_b = ideal_bounds[b_idx - 1]
            next_b_approx = ideal_bounds[b_idx + 1]
            prev_min = 0.12 if is_unstressed_function_word(words[b_idx - 1].text) else 0.22
            next_min = 0.12 if is_unstressed_function_word(words[b_idx].text) else 0.22
            lo_t = prev_b + prev_min
            hi_t = next_b_approx - next_min
            if hi_t <= lo_t + frame_s:
                ideal_bounds[b_idx] = min(
                    max(ideal_bounds[b_idx], prev_b + 0.08), next_b_approx - 0.08
                )
                continue
            center_f = int(round(ideal_bounds[b_idx] / frame_s))
            prev_f = max(f0, int(round(prev_b / frame_s)))
            s_lo = max(f0 + 1, int(round(lo_t / frame_s)), center_f - rad_f)
            s_hi = min(f1 - 1, int(round(hi_t / frame_s)), center_f + rad_f)
            if s_hi <= s_lo:
                ideal_bounds[b_idx] = max(lo_t, min(hi_t, ideal_bounds[b_idx]))
                continue
            best_f = min(max(center_f, s_lo), s_hi)
            best_score = -1e9
            for f in range(s_lo, s_hi + 1):
                # Never trap the preceding word inside a silent stop-consonant closure.
                prev_word_pk = max(levels_db[prev_f : max(prev_f + 1, f)], default=-99.0)
                if prev_word_pk < line_pk - 13.5:
                    continue
                win_lo = max(f0, f - 5)
                win_hi = min(f1, f + 6)
                neigh_pk = max(levels_db[win_lo:win_hi], default=levels_db[f])
                # Prefer the rising attack right after a consonant dip (`f-1` or `f-2` is the trough).
                trough = min(levels_db[max(f0, f - 2) : f + 1])
                dip_db = max(0.0, neigh_pk - trough)
                attack_bonus = 2.0 if levels_db[min(f1 - 1, f + 1)] >= trough + 3.0 else 0.0
                ons = onset_strength[f] if has_ons else 0.0
                dist_pen = 4.5 * (abs(f - center_f) / max(1, rad_f))
                score = dip_db + attack_bonus + 10.0 * ons - dist_pen
                if score > best_score:
                    best_score = score
                    best_f = f
            ideal_bounds[b_idx] = round(best_f * frame_s, 3)

    # Enforce strict monotonicity and active-pause breaks between consecutive words.
    for j, w in enumerate(words):
        s = max(w0 if j == 0 else float(words[j - 1].end), ideal_bounds[j])  # type: ignore[arg-type]
        e = max(s + 0.06, ideal_bounds[j + 1])
        # Trim trailing inactive frames on interior words so real intra-line breaths stay clean.
        if j < k_words - 1 and n > 0:
            sf = max(0, int(round(s / frame_s)))
            ef = min(n, max(sf + 1, int(round(e / frame_s))))
            act_sub = [f for f in range(sf, ef) if active[f]]
            if act_sub:
                s = max(s, act_sub[0] * frame_s)
                e = max(s + 0.06, min(e, (act_sub[-1] + 1) * frame_s))
        w.start = round(s, 3)
        w.end = round(e, 3)
        w.confidence = 0.60


def repair_prosody_and_cutoffs(
    lines: list[Line],
    active: list[bool],
    levels_db: list[float],
    onset_strength: list[float],
    frame_s: float,
    *,
    ctc_repair: Callable[[list[Word], float, float], bool] | None = None,
) -> int:
    """Closed-loop Stage 3.6 self-audit & repair across all lines of a track.

    1. Trims post-silence tail words that invaded the next line's opening syllable (e.g. L38->L39).
    2. Absorbs continuous pre-breath singing cut off immediately after `line.end` (e.g. L45).
    3. Repairs any line with intra-bar prosody/acoustic defects or parallel-chorus mismatch,
       borrowing healthy chorus sibling proportions whenever available.
    """
    n = min(len(active), len(levels_db))
    if n == 0 or frame_s <= 0 or not lines:
        return 0
    loud_floor, breath_floor = vocal_floors(levels_db[:n])
    repaired_lines: set[int] = set()
    target_windows: dict[int, tuple[float, float]] = {}

    # Step A: Trim stranded post-silence tail word that invaded next line's post-breath attack.
    min_sil_f = max(1, int(round(0.35 / frame_s)))
    for i in range(len(lines) - 1):
        ws = [
            w
            for w in lines[i].words
            if w.start is not None and w.end is not None and is_alignable(w.text)
        ]
        nxt_ws = [
            w
            for w in lines[i + 1].words
            if w.start is not None and w.end is not None and is_alignable(w.text)
        ]
        if len(ws) < 3 or not nxt_ws or all(is_nonlexical_word(w.text) for w in ws):
            continue
        last_w = ws[-1]
        prev_w = ws[-2]
        last_dur = float(last_w.end) - float(last_w.start)  # type: ignore[arg-type]
        gap_in = float(last_w.start) - float(prev_w.end)  # type: ignore[arg-type]
        gap_nxt = float(nxt_ws[0].start) - float(last_w.end)  # type: ignore[arg-type]
        if last_dur <= 0.24 and gap_in >= 0.45 and gap_nxt <= 0.14:
            f_a = max(0, int(float(prev_w.end) / frame_s))  # type: ignore[arg-type]
            f_b = min(n, int(round(float(last_w.start) / frame_s)))  # type: ignore[arg-type]
            qrun = 0
            sil_start_f: int | None = None
            for f in range(f_a, f_b):
                if (not active[f]) or levels_db[f] < breath_floor:
                    if qrun == 0:
                        cand_start = f
                    qrun += 1
                    if qrun >= min_sil_f and sil_start_f is None:
                        sil_start_f = cand_start  # type: ignore[possibly-undefined]
                else:
                    qrun = 0
            if sil_start_f is not None:
                true_end = max(float(ws[0].start) + 0.5, sil_start_f * frame_s)  # type: ignore[arg-type]
                stolen_start = float(last_w.start)  # type: ignore[arg-type]
                target_windows[i] = (float(ws[0].start), true_end)  # type: ignore[arg-type]
                # Give the post-silence onset back to next line's opening word
                if stolen_start < float(nxt_ws[0].start):  # type: ignore[arg-type]
                    nxt_ws[0].start = round(stolen_start, 3)
                repaired_lines.add(i)

    # Step B: Absorb continuous pre-breath early-cutoff tails (0.7s-4.5s gap blind spot),
    # and if the next line lagged a post-breath entrance right after that breath, snap it too.
    dip_floor = loud_floor - 3.5
    min_breath_f = max(1, int(round(0.18 / frame_s)))
    for li, tail_end, _ in detect_early_line_cutoffs(lines, active, levels_db, frame_s):
        ws = [w for w in lines[li].words if w.start is not None and w.end is not None]
        if ws:
            cur_s = target_windows.get(li, (float(ws[0].start), float(ws[-1].end)))[0]  # type: ignore[arg-type]
            target_windows[li] = (cur_s, tail_end)
            repaired_lines.add(li)
            if li + 1 < len(lines):
                nxt_ws = [
                    w for w in lines[li + 1].words if w.start is not None and w.end is not None
                ]
                if nxt_ws:
                    fa = min(n, int(round(tail_end / frame_s)))
                    fb = min(n, int(float(nxt_ws[0].start) / frame_s))  # type: ignore[arg-type]
                    qrun = 0
                    breath_end: int | None = None
                    for f in range(fa, fb):
                        if levels_db[f] < dip_floor:
                            qrun += 1
                            if qrun >= min_breath_f:
                                breath_end = f + 1
                        elif breath_end is not None and levels_db[f] >= loud_floor:
                            cand_s = round(f * frame_s, 3)
                            if float(nxt_ws[0].start) - cand_s >= 0.14:  # type: ignore[arg-type]
                                nxt_ws[0].start = cand_s
                            break
                        else:
                            qrun = 0

    # Step B2: Uncram lines compressed >6.3 w/s or median word dur <105ms into open neighbour audio.
    for li, ln in enumerate(lines):
        ws_t = [
            w
            for w in ln.words
            if w.start is not None and w.end is not None and not w.text.lstrip().startswith("(")
        ]
        if len(ws_t) < 3:
            continue
        s0, e1 = target_windows.get(li, (float(ws_t[0].start), float(ws_t[-1].end)))  # type: ignore[arg-type]
        span = max(1e-3, e1 - s0)
        durs_t = [float(w.end) - float(w.start) for w in ws_t]  # type: ignore[arg-type]
        if (len(ws_t) / span) > 6.3 or statistics.median(durs_t) < 0.105:
            prev_ends = [
                float(w.end) for prev in lines[:li] for w in prev.words if w.end is not None
            ]
            nxt_starts = [
                float(w.start) for nxt in lines[li + 1 :] for w in nxt.words if w.start is not None
            ]
            lo_lim = (prev_ends[-1] + 0.04) if prev_ends else 0.0
            hi_lim = (nxt_starts[0] - 0.04) if nxt_starts else n * frame_s
            need = max(0.22 * len(ws_t), sum(estimate_syllables(w.text) for w in ws_t) * 0.20)
            if e1 - s0 < need:
                # Expand forward across voiced audio first, then backward if needed.
                f_end = min(n, int(round(e1 / frame_s)))
                f_cap = min(n, int(round(min(hi_lim, s0 + need * 1.4) / frame_s)))
                while f_end < f_cap and (active[f_end] or levels_db[f_end] >= breath_floor):
                    f_end += 1
                e1 = max(e1, min(hi_lim, f_end * frame_s))
                if e1 - s0 < need and s0 > lo_lim:
                    f_st = max(0, int(round(s0 / frame_s)))
                    f_lo_cap = max(0, int(round(max(lo_lim, e1 - need * 1.3) / frame_s)))
                    while f_st > f_lo_cap and (
                        active[f_st - 1] or levels_db[f_st - 1] >= breath_floor
                    ):
                        f_st -= 1
                    s0 = min(s0, max(lo_lim, f_st * frame_s))
                if e1 - s0 < need:
                    e1 = min(hi_lim, max(e1, s0 + need))
            target_windows[li] = (s0, e1)
            repaired_lines.add(li)

    # Step C: Compute per-line prosody penalties and parallel chorus sibling priors.
    penalties = {
        i: line_prosody_penalty(
            ln.words, active, levels_db, frame_s, loud_floor=loud_floor, breath_floor=breath_floor
        )
        for i, ln in enumerate(lines)
    }
    for i, pen in penalties.items():
        if pen > 0.0:
            repaired_lines.add(i)

    priors: dict[int, list[float]] = {}
    for bad_li, _ref_li, _detail, ref_durs in find_parallel_bar_mismatches(
        lines, penalties=penalties
    ):
        repaired_lines.add(bad_li)
        priors[bad_li] = ref_durs

    # Also lend healthy parallel chorus weights to any bar already flagged by penalties/cutoff!
    for _key, group in parallel_line_groups(lines).items():
        clean_refs = [
            g for g in group if penalties.get(g[0], 9.0) == 0.0 and g[0] not in repaired_lines
        ]
        if not clean_refs:
            continue
        ref_li, _, ref_ws = max(
            clean_refs,
            key=lambda g: min(float(w.end) - float(w.start) for w in g[2]),  # type: ignore[arg-type]
        )
        ref_durs = [max(0.05, float(w.end) - float(w.start)) for w in ref_ws]  # type: ignore[arg-type]
        for li, _off, _ws_i in group:
            if li != ref_li and li in repaired_lines and li not in priors:
                priors[li] = ref_durs

    if not repaired_lines:
        return 0

    # Step D: Repair each flagged bar inside its clean window [w0, w1].
    fixed = 0
    for li in sorted(repaired_lines):
        ln = lines[li]
        ws = [w for w in ln.words if is_alignable(w.text) and not w.text.lstrip().startswith("(")]
        timed = [w for w in ws if w.start is not None and w.end is not None]
        if len(timed) < 2:
            continue
        w0, w1 = target_windows.get(li, (float(timed[0].start), float(timed[-1].end)))  # type: ignore[arg-type]
        prev_ends = [float(w.end) for prev in lines[:li] for w in prev.words if w.end is not None]
        nxt_starts = [
            float(w.start) for nxt in lines[li + 1 :] for w in nxt.words if w.start is not None
        ]
        if prev_ends:
            w0 = max(w0, prev_ends[-1])
        if nxt_starts:
            w1 = min(w1, nxt_starts[0] - 0.02)
        if w1 <= w0 + 0.12:
            continue

        # Build prior weights aligned to full `ws` (handling 1-word leading interjection offset).
        line_prior = priors.get(li)
        if line_prior is not None and len(line_prior) == len(ws) - 1:
            tok0 = normalize_lyric_token(ws[0].text)
            line_prior = [0.28, *line_prior] if tok0 in LEADING_INTERJECTIONS else None
        elif line_prior is not None and len(line_prior) != len(ws):
            line_prior = None

        # Always try real 20ms phonetic CTC alignment first before falling back to heuristic
        # syllable prosody whenever no empirical parallel-chorus sibling prior overrides it.
        used_ctc = False
        if ctc_repair is not None and line_prior is None:
            trial = [w.model_copy(deep=True) for w in ws]
            for tw in trial:
                tw.start = tw.end = tw.confidence = None
            if ctc_repair(trial, w0, w1) and all(tw.timed for tw in trial):
                pen_t = line_prosody_penalty(
                    trial,
                    active,
                    levels_db,
                    frame_s,
                    loud_floor=loud_floor,
                    breath_floor=breath_floor,
                )
                if pen_t == 0.0:
                    for dst, src in zip(ws, trial, strict=True):
                        dst.start, dst.end, dst.confidence = src.start, src.end, src.confidence
                    used_ctc = True

        if not used_ctc:
            realign_words_with_prosody(
                ws,
                w0,
                w1,
                active,
                levels_db,
                onset_strength,
                frame_s,
                prior_weights=line_prior,
            )
        fixed += 1
        log.info(
            "prosody repair fixed line %d (%.2f-%.2fs, prior=%s): %r",
            li + 1,
            w0,
            w1,
            bool(line_prior),
            ln.text,
        )

    return fixed


def enforce_acoustic_bar_invariants(
    lines: list[Line],
    active: list[bool],
    levels_db: list[float],
    onset_strength: list[float],
    frame_s: float,
) -> int:
    """Final post-voicing acoustic invariant pass (immune to speech-VAD dropouts & reattack chops):

    1. Compacts any split line (>4s lexical / >8s non-lexical intra-line gap) onto its main vocal cluster.
    2. Re-seats any extreme LRC anchor-drifted line (>6.5s) onto its anchored vocal island (or clears
       a stale unvoiced anchor when the anchor window is silent).
    3. Absorbs any remaining `early_line_cutoff` tail directly without re-chopping.
    4. Pulls back any remaining `late_line_onset` (both post-silence entrance lag and 0.55-2.4s
       uncovered inter-line legato pickups).
    """
    from deepcuts.evals import check_alignment, check_late_line_onsets

    n = min(len(active), len(levels_db))
    if n == 0 or frame_s <= 0 or not lines:
        return 0
    loud_floor, breath_floor = vocal_floors(levels_db[:n])
    energy_active = [active[f] or levels_db[f] >= breath_floor for f in range(n)]
    touched = 0

    def _bounds_around(li: int) -> tuple[float, float]:
        pe = [float(w.end) for p in lines[:li] for w in p.words if w.end is not None]
        ns = [float(w.start) for nx in lines[li + 1 :] for w in nx.words if w.start is not None]
        return (pe[-1] + 0.04 if pe else 0.0), (ns[0] - 0.04 if ns else n * frame_s)

    # 0. Anchor-lock pure non-lexical vocalization lines ("Oh", "Ooh, ooh", "Mm, ooh", "Ah")
    # onto their anchored loud vocal stem islands so lexical aligners (Qwen3) never fling an
    # intro/outro vocalization 20-35s away or pile consecutive vocalization bars together.
    import math as _math

    from deepcuts.models import Word as _Word

    for li, ln in enumerate(lines):
        ws = [w for w in ln.words if w.start is not None and w.end is not None]
        if not ws or ln.anchor is None or not all(is_nonlexical_word(w.text) for w in ws):
            continue
        prev_ends = [float(w.end) for p in lines[:li] for w in p.words if w.end is not None]
        lo_lim = prev_ends[-1] + 0.05 if prev_ends else 0.0
        # For the upper bound, look ahead past consecutive non-lexical siblings using their anchors
        # so piled-up non-lexical starts don't block seating onto the anchored vocal island.
        hi_lim = n * frame_s
        for lj in range(li + 1, len(lines)):
            nxt = lines[lj]
            nxt_ws = [w for w in nxt.words if w.start is not None and w.end is not None]
            nxt_nonlex = bool(nxt_ws) and all(is_nonlexical_word(w.text) for w in nxt_ws)
            if nxt_nonlex and nxt.anchor is not None and float(nxt.anchor) > float(ln.anchor) + 0.8:
                hi_lim = min(hi_lim, float(nxt.anchor) - 0.05)
                break
            if nxt_ws and not nxt_nonlex:
                hi_lim = min(hi_lim, float(nxt_ws[0].start) - 0.05)
                break
        anc = float(ln.anchor)
        search_lo = max(lo_lim, anc - 0.75)
        search_hi = min(hi_lim, max(search_lo + 0.5, anc + 16.0))
        if search_hi <= search_lo + 0.4:
            continue
        fa = max(0, int(search_lo / frame_s))
        fb = min(n, int(round(search_hi / frame_s)))
        loud_frames = [f for f in range(fa, fb) if levels_db[f] >= loud_floor]
        if len(loud_frames) * frame_s < 0.45:
            continue
        # Walk forward from the first loud frame near anchor until a >=0.55s breath/silence gap
        isl_s_f = loud_frames[0]
        # Include gentle breath onset up to 0.25s before first loud frame
        while (
            isl_s_f > fa
            and levels_db[isl_s_f - 1] >= breath_floor
            and (loud_frames[0] - isl_s_f) * frame_s < 0.25
        ):
            isl_s_f -= 1
        max_gap_f = max(2, int(round(0.55 / frame_s)))
        isl_e_f = isl_s_f
        gap_run = 0
        for f in range(isl_s_f, fb):
            if levels_db[f] >= breath_floor:
                isl_e_f = f + 1
                gap_run = 0
            else:
                gap_run += 1
                if gap_run >= max_gap_f and (isl_e_f - isl_s_f) * frame_s >= 1.2:
                    break
        isl_s = round(max(lo_lim, isl_s_f * frame_s), 3)
        isl_e = round(min(hi_lim, max(isl_s + 0.4, isl_e_f * frame_s)), 3)
        isl_dur = isl_e - isl_s
        cur_s = float(ws[0].start)  # type: ignore[arg-type]
        cur_e = float(ws[-1].end)  # type: ignore[arg-type]
        ov = max(0.0, min(cur_e, isl_e) - max(cur_s, isl_s))
        if abs(cur_s - isl_s) > 1.5 or ov < 0.65 * isl_dur:
            needed = max(len(ln.words), int(_math.ceil(isl_dur / 5.5)))
            if needed > len(ln.words):
                base = ln.words[-1].text.rstrip(",.;:!?")
                for k in range(len(ln.words)):
                    if not ln.words[k].text.endswith(","):
                        ln.words[k].text = ln.words[k].text.rstrip(",.;:!?") + ","
                while len(ln.words) < needed:
                    tok = base.lower() + ("," if len(ln.words) + 1 < needed else "")
                    ln.words.append(_Word(text=tok, start=isl_s, end=isl_e, confidence=0.75))
            step_t = isl_dur / len(ln.words)
            for k, w in enumerate(ln.words):
                ws_k = round(isl_s + k * step_t, 3)
                we_k = round(
                    isl_e
                    if k + 1 == len(ln.words)
                    else min(isl_e, isl_s + (k + 1) * step_t - 0.03),
                    3,
                )
                w.start = ws_k
                w.end = max(round(ws_k + 0.08, 3), we_k)
                w.confidence = 0.75
            ln.anchor = round(isl_s, 2)
            touched += 1

    # 1. Fix split_line (>4s / >8s intra-line gap) and severe intra_voiced_hole (>=1.0s)
    for li, ln in enumerate(lines):
        ws = [w for w in ln.words if w.start is not None and w.end is not None]
        if len(ws) < 2:
            continue
        eff_gap = 8.0 if all(is_nonlexical_word(w.text) for w in ws) else 4.0
        has_split = any(
            float(b.start) - float(a.end) > eff_gap  # type: ignore[arg-type]
            for a, b in zip(ws, ws[1:], strict=False)
        )
        if has_split:
            lo_lim, hi_lim = _bounds_around(li)
            mids = sorted((float(w.start) + float(w.end)) * 0.5 for w in ws)  # type: ignore[arg-type]
            med_t = mids[len(mids) // 2]
            w0 = max(lo_lim, med_t - 2.0)
            w1 = min(hi_lim, max(w0 + 0.8, med_t + 2.5))
            realign_words_with_prosody(
                ws, w0, w1, energy_active, levels_db, onset_strength, frame_s
            )
            touched += 1
            continue
        defects = line_prosody_defects(
            ws, energy_active, levels_db, frame_s, loud_floor=loud_floor, breath_floor=breath_floor
        )
        if (
            any(code == "intra_voiced_hole" for code, _ in defects)
            or flat_fallback_reason(ln) is not None
        ) and not all(is_nonlexical_word(w.text) for w in ws):
            lo_lim, hi_lim = _bounds_around(li)
            w0 = max(lo_lim, float(ws[0].start))  # type: ignore[arg-type]
            w1 = min(hi_lim, float(ws[-1].end))  # type: ignore[arg-type]
            realign_words_with_prosody(
                ws, w0, w1, energy_active, levels_db, onset_strength, frame_s
            )
            touched += 1

    # 1b. Acoustic breath-valley repair for `orphan_lead_word` (line `li`'s first word snapped onto
    # `lines[li-1]`'s trailing vowel across an inter-line breath pause, leaving a >=0.50s dead gap
    # before word 2 or a <=0.14s word 1 + >=1.35s stretched word 2).
    for li in range(1, len(lines)):
        prev_ws = [
            w
            for w in lines[li - 1].words
            if w.start is not None and w.end is not None and not w.text.lstrip().startswith("(")
        ]
        cur_ws = [
            w
            for w in lines[li].words
            if w.start is not None and w.end is not None and not w.text.lstrip().startswith("(")
        ]
        if not prev_ws or len(cur_ws) < 2:
            continue
        w0, w1 = cur_ws[0], cur_ws[1]
        prev_e = float(prev_ws[-1].end)  # type: ignore[arg-type]
        s0, e0 = float(w0.start), float(w0.end)  # type: ignore[arg-type]
        s1, e1 = float(w1.start), float(w1.end)  # type: ignore[arg-type]
        lead_gap = s0 - prev_e
        mid_gap = s1 - e0
        w0_dur = e0 - s0
        w1_dur = e1 - s1
        if lead_gap > 0.06:
            continue

        if mid_gap >= 0.50:
            # Word 1 snapped onto prev line tail with an explicit gap [e0, s1] before word 2.
            fa = max(0, int((s0 + 0.04) / frame_s))
            fb = min(n, int((s1 - 0.04) / frame_s))
            if fb > fa + 2:
                val_f = min(range(fa, fb), key=lambda f: levels_db[f])
                t_val = val_f * frame_s
                # Let prev line's final word hold up to the last voiced frame before the breath valley
                pre_voiced = [
                    f
                    for f in range(max(0, int(prev_e / frame_s)), val_f)
                    if levels_db[f] >= breath_floor
                ]
                if pre_voiced:
                    prev_ws[-1].end = round(min(t_val - 0.04, (pre_voiced[-1] + 1) * frame_s), 3)
                # Seat w0 onto the post-valley vocal onset right before s1
                post_voiced = [
                    f
                    for f in range(val_f + 1, min(n, int(s1 / frame_s)))
                    if levels_db[f] >= breath_floor
                ]
                new_s0 = (
                    max(float(prev_ws[-1].end) + 0.08, post_voiced[0] * frame_s)  # type: ignore[arg-type]
                    if post_voiced
                    else max(float(prev_ws[-1].end) + 0.08, s1 - min(0.38, max(0.18, w0_dur)))  # type: ignore[arg-type]
                )
                new_s0 = max(new_s0, s1 - 0.52)
                new_s0 = min(new_s0, s1 - 0.12)
                w0.start = round(new_s0, 3)
                w0.end = round(s1 - 0.02, 3)
                touched += 1
        elif w0_dur <= 0.14 and w1_dur >= 1.35 and mid_gap <= 0.05:
            # Word 1 crushed (<=0.14s) onto prev line while word 2 stretched across the breath dip.
            fa = max(0, int((s0 + 0.12) / frame_s))
            fb = min(n, int((e1 - 0.22) / frame_s))
            if fb > fa + 3:
                val_f = min(range(fa, fb), key=lambda f: levels_db[f])
                t_val = val_f * frame_s
                cand_prev_end = prev_e
                pre_voiced = [
                    f
                    for f in range(max(0, int(float(prev_ws[0].start) / frame_s)), val_f)  # type: ignore[arg-type]
                    if levels_db[f] >= breath_floor
                ]
                if pre_voiced and t_val > prev_e + 0.25:
                    cand_prev_end = round(min(t_val - 0.05, (pre_voiced[-1] + 1) * frame_s), 3)
                post_voiced = [f for f in range(val_f + 1, fb) if levels_db[f] >= breath_floor]
                new_s0 = (
                    max(cand_prev_end + 0.08, post_voiced[0] * frame_s)
                    if post_voiced
                    else max(cand_prev_end + 0.08, t_val + 0.10)
                )
                if new_s0 < e1 - 0.28:
                    if cand_prev_end > prev_e:
                        if len(prev_ws) >= 2:
                            realign_words_with_prosody(
                                prev_ws,
                                float(prev_ws[0].start),  # type: ignore[arg-type]
                                cand_prev_end,
                                energy_active,
                                levels_db,
                                onset_strength,
                                frame_s,
                            )
                        else:
                            prev_ws[-1].end = cand_prev_end
                    w0.start = round(max(float(prev_ws[-1].end) + 0.04, new_s0), 3)  # type: ignore[arg-type]
                    w0_span = min(0.32, (e1 - float(w0.start)) * 0.35)
                    w0.end = round(float(w0.start) + max(0.12, w0_span), 3)
                    w1.start = round(float(w0.end) + 0.02, 3)
                    touched += 1

    # 2. Fix extreme anchor_drift (>6.5s error)
    aln_issues = check_alignment(lines)
    anchored = [
        float(ln.start) - float(ln.anchor)
        for i, ln in enumerate(lines)
        if ln.start is not None and ln.anchor is not None and not (i == 0 and ln.anchor < 5.0)
    ]
    med_shift = statistics.median(anchored) if anchored else 0.0
    for iss in aln_issues:
        if iss.code == "anchor_drift" and iss.severity == "error":
            li = iss.line_idx
            ln = lines[li]
            ws = [w for w in ln.words if w.start is not None and w.end is not None]
            if not ws or ln.anchor is None:
                continue
            lo_lim, hi_lim = _bounds_around(li)
            exp_s = float(ln.anchor) + med_shift
            cand_lo = max(lo_lim, exp_s - 0.5)
            cand_hi = min(hi_lim, max(cand_lo + 0.6, exp_s + 3.8))
            f_a = max(0, int(cand_lo / frame_s))
            f_b = min(n, int(round(cand_hi / frame_s)))
            voiced_s = sum(1 for f in range(f_a, f_b) if levels_db[f] >= loud_floor) * frame_s
            if cand_hi - cand_lo >= 0.6 and voiced_s >= 0.35:
                realign_words_with_prosody(
                    ws, cand_lo, cand_hi, energy_active, levels_db, onset_strength, frame_s
                )
            else:
                # Stale LRC anchor pointing into an already-occupied or silent window
                ln.anchor = round(float(ws[0].start) - med_shift, 2)  # type: ignore[arg-type]
            touched += 1

    # 3 & 4. Iteratively close early_line_cutoff and late_line_onset errors (2 passes for cascades)
    for _pass in range(2):
        for li, tail_end, _ in detect_early_line_cutoffs(lines, energy_active, levels_db, frame_s):
            ws = [
                w
                for w in lines[li].words
                if w.start is not None and w.end is not None and not w.text.lstrip().startswith("(")
            ]
            if not ws:
                continue
            lo_lim, hi_lim = _bounds_around(li)
            new_end = min(hi_lim, tail_end)
            if new_end > float(ws[-1].end) + 0.20:  # type: ignore[arg-type]
                max_hold = 9.95 if len(ws) >= 2 else 5.95
                capped_end = min(new_end, float(ws[-1].start) + max_hold)  # type: ignore[arg-type]
                if capped_end > float(ws[-1].end) + 0.15:  # type: ignore[arg-type]
                    ws[-1].end = round(capped_end, 3)
                    touched += 1

        onset_errs = [
            x
            for x in check_late_line_onsets(lines, active, levels_db, frame_s)
            if x.severity == "error"
        ]
        for iss in onset_errs:
            li = iss.line_idx
            ws = [
                w
                for w in lines[li].words
                if w.start is not None and w.end is not None and not w.text.lstrip().startswith("(")
            ]
            if not ws:
                continue
            lo_lim, hi_lim = _bounds_around(li)
            cur_s = float(ws[0].start)  # type: ignore[arg-type]
            cur_e = min(hi_lim, float(ws[-1].end))  # type: ignore[arg-type]
            m_post = re.search(r"\((\d+(?:\.\d+)?)s vs (\d+(?:\.\d+)?)s\)", iss.detail)
            if m_post:
                t_att = max(lo_lim, float(m_post.group(1)))
                if 0.20 <= (cur_s - t_att) <= 4.5:
                    ws[0].start = round(t_att, 3)
                    if float(ws[0].end) - t_att > 5.95:  # type: ignore[arg-type]
                        lim_w0 = (
                            min(float(ws[1].start) - 0.03, t_att + 5.95)  # type: ignore[arg-type]
                            if len(ws) >= 2
                            else t_att + 5.95
                        )
                        ws[0].end = round(max(t_att + 0.12, lim_w0), 3)
                    touched += 1
                continue

            # Uncovered inter-line singing between prev_end and cur_s
            if li > 0:
                prev_ws = [
                    w for w in lines[li - 1].words if w.start is not None and w.end is not None
                ]
                if prev_ws:
                    pe = float(prev_ws[-1].end)  # type: ignore[arg-type]
                    g0 = max(0, int((pe + 0.08) / frame_s))
                    g1 = min(n, int((cur_s - 0.06) / frame_s))
                    if g1 > g0 + 2:
                        tf = min(range(g0, g1), key=lambda f: levels_db[f])
                        tt = round(tf * frame_s, 3)
                        prev_ws[-1].end = min(
                            float(prev_ws[-1].start) + 5.95,  # type: ignore[arg-type]
                            max(float(prev_ws[-1].end), min(cur_s - 0.08, tt)),  # type: ignore[arg-type]
                        )
                        new_s = round(min(cur_s, float(prev_ws[-1].end) + 0.06), 3)
                        if cur_s - new_s >= 0.18:
                            ws[0].start = new_s
                            if float(ws[0].end) - new_s > 5.95:  # type: ignore[arg-type]
                                lim_w0 = (
                                    min(float(ws[1].start) - 0.03, new_s + 5.95)  # type: ignore[arg-type]
                                    if len(ws) >= 2
                                    else new_s + 5.95
                                )
                                ws[0].end = round(max(new_s + 0.12, lim_w0), 3)
                        touched += 1

    return touched
