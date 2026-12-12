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
from deepcuts.stages.align.matching import is_nonlexical_word
from deepcuts.stages.align.prosody import is_unstressed_function_word


def fit_to_voicing(
    lines: list[Line],
    active: list[bool],
    f0_voiced: list[bool] | None,
    frame_s: float,
    *,
    has_f0: bool = False,
    levels_db: list[float] | None = None,
    onset_strength: list[float] | None = None,
    max_hold: float = 5.95,
) -> None:
    """In place: trim words to active singing and hold through sustained sung vowels.

    Bridges short (<=220ms) pitch-tracker dropouts caused by nasal codas (`I'm`, `on`, `lying`),
    consonants, or raw vibrato/vocal fry while stopping cleanly at the true note release (before
    room reverb decays below the line's vocal reference level).
    """
    words = [w for line in lines for w in line.words if w.start is not None and w.end is not None]
    n = len(active)
    if not words or n == 0:
        return
    voicing = f0_voiced if (has_f0 and f0_voiced is not None and len(f0_voiced) == n) else active
    has_levels = levels_db is not None and len(levels_db) == n
    has_onsets = onset_strength is not None and len(onset_strength) == n

    # 1. Trim padding outside active singing (keeping loud raspy/belted frames where speech-VAD drops).
    loud_trim_floor = -26.0
    if has_levels:
        ranked_lv = sorted(levels_db)  # type: ignore[arg-type]
        loud_trim_floor = max(-29.0, ranked_lv[min(n - 1, int(0.95 * n))] - 13.5)
    for w in words:
        a = max(0, int(w.start / frame_s))  # type: ignore[operator]
        b = min(n, int(round(w.end / frame_s)))  # type: ignore[operator]
        idx = [
            f
            for f in range(a, b)
            if active[f] or voicing[f] or (has_levels and levels_db[f] >= loud_trim_floor)  # type: ignore[index]
        ]
        if idx:
            w.start = max(w.start, idx[0] * frame_s)  # type: ignore[type-var]
            w.end = min(w.end, (idx[-1] + 1) * frame_s)  # type: ignore[type-var]

    # Precompute each line's 85th-percentile sung dB reference and phrase-ending words.
    phrase_end_ids: set[int] = set()
    word_ref_db: dict[int, float] = {}
    for line in lines:
        timed = [w for w in line.words if w.start is not None and w.end is not None]
        if not timed:
            continue
        phrase_end_ids.add(id(timed[-1]))
        for k in range(len(timed) - 1):
            if timed[k + 1].text.lstrip().startswith("("):
                phrase_end_ids.add(id(timed[k]))
        if has_levels:
            f0 = max(0, int(timed[0].start / frame_s))  # type: ignore[operator]
            f1 = min(n, max(f0 + 1, int(round(timed[-1].end / frame_s))))  # type: ignore[operator]
            span_dbs = sorted(levels_db[f0:f1])  # type: ignore[index]
            ref = span_dbs[int(0.85 * (len(span_dbs) - 1))] if span_dbs else -25.0
            for w in timed:
                word_ref_db[id(w)] = ref

    # 2. Hold through sustained sung notes:
    #    - Phrase-final words (last word in a line, before inline `(echo)`, or before >=0.35s pause)
    #      hold up to `max_hold` through sustained singing, bridging brief <=220ms F0/vibrato dips.
    #    - Inner words in a flowing phrase only extend by a brief tail (<=0.12s) so they never
    #      steal the next word's attack.
    max_dip_frames = max(1, int(round(0.22 / frame_s)))
    for i, w in enumerate(words):
        next_start = words[i + 1].start if i + 1 < len(words) else n * frame_s
        gap_after = next_start - w.end  # type: ignore[operator]
        subphrase_gap = False
        if gap_after >= 0.35:
            has_clause_punct = w.text.rstrip().endswith((",", ";", ":", "—", "?", "!"))
            if has_clause_punct or not is_unstressed_function_word(w.text):
                subphrase_gap = True
            else:
                g0 = max(0, int(w.end / frame_s))  # type: ignore[operator]
                g1 = min(n, max(g0 + 1, int(round(next_start / frame_s))))  # type: ignore[operator]
                act_ratio = sum(1 for f in range(g0, g1) if active[f]) / max(1, g1 - g0)
                subphrase_gap = act_ratio < 0.80
        is_phrase_end = (i == len(words) - 1) or (id(w) in phrase_end_ids) or subphrase_gap
        if not is_phrase_end:
            cap = min(next_start, w.end + 0.12)  # type: ignore[operator,type-var]
            f = int(round(w.end / frame_s))  # type: ignore[operator]
            while f < n and voicing[f] and (f + 1) * frame_s <= cap:
                f += 1
            w.end = max(w.end, min(f * frame_s, cap))  # type: ignore[type-var]
            continue

        is_nonlex = is_nonlexical_word(w.text)
        cap = min(max(w.end, next_start - 0.04), w.start + max_hold)  # type: ignore[operator,type-var]
        if cap <= w.end:  # type: ignore[operator]
            continue
        ref_db = word_ref_db.get(id(w), -25.0)
        voiced_floor = max(-38.0, ref_db - 16.0)
        strong_floor = max(-34.0, ref_db - 11.5)
        belt_floor = max(-27.5, ref_db - 9.5)

        f_start = max(0, int(w.start / frame_s))  # type: ignore[operator]
        f_end_init = int(round(w.end / frame_s))  # type: ignore[operator]
        f_reattack_guard = max(f_end_init + int(0.16 / frame_s), f_start + int(1.0 / frame_s))
        f_lim = min(n, int(round(cap / frame_s)))
        last_sung_f = f_end_init
        dip = 0
        for f in range(f_start, f_lim):
            # Stop holding a lexical word if the singer articulates a distinct new word/ad-lib
            # re-attack after the aligner's offset (e.g. "meat" tapering to -23dB -> "yeah"
            # surging +5.5dB back to -17dB at 157.5s, including 60-80ms vowel-glide attacks).
            if not is_nonlex and has_levels and f >= f_reattack_guard:
                win_pre = levels_db[max(f_start, f - 18) : max(f_start, f - 2)]  # type: ignore[index]
                if len(win_pre) >= 8:
                    hi_cur = min(n, f + 3)
                    cur_db = sum(levels_db[f:hi_cur]) / max(1, hi_cur - f)  # type: ignore[index]
                    rmean = sum(win_pre) / len(win_pre)
                    rmin = min(win_pre)
                    tapered = rmin <= ref_db - 4.5
                    sharp_single = (
                        tapered
                        and has_onsets
                        and onset_strength[f] >= 0.35
                        and (levels_db[f] - rmin) >= 3.8
                    )  # type: ignore[index]
                    glide_surge = (
                        tapered
                        and cur_db >= voiced_floor
                        and (cur_db - rmean) >= 4.2
                        and (cur_db - rmin) >= 5.2
                    )
                    if sharp_single or glide_surge:
                        last_sung_f = min(last_sung_f, max(f_end_init, f - 2))
                        break
            if has_levels:
                db = levels_db[f]  # type: ignore[index]
                # Continues a verified word through raspy/overdriven belts (`db >= belt_floor`) even
                # when speech-trained VAD and clean-pitch F0 drop out on steady vocal distortion.
                sung = (
                    active[f] and db >= voiced_floor and (voicing[f] or db >= strong_floor)
                ) or (db >= belt_floor)
            else:
                sung = bool(voicing[f])
            if sung:
                if f + 1 > last_sung_f:
                    last_sung_f = f + 1
                dip = 0
            elif f >= f_end_init:
                in_soft_hold = active[f] or (has_levels and levels_db[f] >= voiced_floor)  # type: ignore[index]
                if in_soft_hold:
                    dip += 1
                    if dip > max_dip_frames:
                        break
                else:
                    break
        w.end = max(w.end, min(last_sung_f * frame_s, cap))  # type: ignore[type-var]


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
