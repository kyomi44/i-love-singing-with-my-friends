"""Unit tests for Stage 3.6 intra-bar singing prosody, early-cutoff absorption, chorus priors,
and Tier-1/Tier-2 prosody evals.
"""

from __future__ import annotations

from deepcuts.evals import check_alignment, check_parallel_bars, check_prosody_and_cutoffs
from deepcuts.models import Line, Word
from deepcuts.stages.align.polish import fit_to_voicing
from deepcuts.stages.align.prosody import line_prosody_penalty, repair_prosody_and_cutoffs


def _mk_line(specs: list[tuple[str, float, float]]) -> Line:
    return Line(words=[Word(text=t, start=s, end=e, confidence=0.8) for t, s, e in specs])


def test_parallel_bar_mismatch_detects_and_repairs_melisma_steal() -> None:
    frame_s = 0.02
    # 30s timeline; singing active in [10, 15.3] and [20, 25.0]
    n = int(30.0 / frame_s)
    active = [False] * n
    levels = [-60.0] * n
    onsets = [0.0] * n
    for f in range(int(10.0 / frame_s), int(15.3 / frame_s)):
        active[f] = True
        levels[f] = -14.0
    for f in range(int(20.0 / frame_s), int(25.0 / frame_s)):
        active[f] = True
        levels[f] = -14.0

    # Chorus 1 is healthy: "mine" holds 2.08s
    c1 = _mk_line(
        [
            ("That", 10.00, 10.30),
            ("I", 10.30, 10.50),
            ("had", 10.50, 10.98),
            ("mine", 10.98, 13.06),
            ("on", 13.06, 13.70),
            ("you", 13.70, 15.30),
        ]
    )
    # Chorus 2 has classic Qwen3 function-word melisma steal: "I" froze 2.71s, "mine" = 0.16s
    c2 = _mk_line(
        [
            ("That", 20.00, 20.27),
            ("I", 20.27, 22.98),
            ("had", 22.98, 23.63),
            ("mine", 23.63, 23.79),
            ("on", 23.79, 23.89),
            ("you", 23.89, 25.00),
        ]
    )
    lines = [c1, c2]

    par_issues = check_parallel_bars(lines)
    assert any(x.code == "parallel_bar_mismatch" and x.line_idx == 1 for x in par_issues)
    pros_issues = check_prosody_and_cutoffs(lines, active, levels, frame_s)
    assert any(x.code == "melisma_steal" and x.line_idx == 1 for x in pros_issues)

    fixed = repair_prosody_and_cutoffs(lines, active, levels, onsets, frame_s)
    assert fixed == 1
    d_i = c2.words[1].end - c2.words[1].start  # type: ignore[operator]
    d_mine = c2.words[3].end - c2.words[3].start  # type: ignore[operator]
    assert d_i < 0.55
    assert d_mine > 1.40
    assert check_parallel_bars(lines) == []
    assert check_prosody_and_cutoffs(lines, active, levels, frame_s) == []


def test_leading_interjection_parallel_bar_rescues_collapsed_pronoun() -> None:
    frame_s = 0.02
    n = int(20.0 / frame_s)
    active = [True] * n
    levels = [-15.0] * n
    onsets = [0.0] * n

    # Bar A: "Oh, did you ever know" (healthy)
    bar_a = _mk_line(
        [
            ("Oh,", 2.00, 2.26),
            ("did", 2.26, 2.96),
            ("you", 2.96, 3.66),
            ("ever", 3.66, 4.48),
            ("know", 4.48, 6.44),
        ]
    )
    # Bar B: "Did you ever know" where 'you' collapsed to 80ms next to 3.18s 'know'
    bar_b = _mk_line(
        [
            ("Did", 10.06, 10.74),
            ("you", 10.74, 10.82),
            ("ever", 10.82, 11.08),
            ("know", 11.08, 14.26),
        ]
    )
    lines = [bar_a, bar_b]
    issues = check_alignment(lines)
    assert any(x.code == "parallel_bar_mismatch" and x.line_idx == 1 for x in issues)

    repair_prosody_and_cutoffs(lines, active, levels, onsets, frame_s)
    assert (bar_b.words[1].end - bar_b.words[1].start) >= 0.40  # type: ignore[operator]
    assert check_alignment(lines) == []


def test_early_line_cutoff_absorbed_before_breath() -> None:
    frame_s = 0.02
    n = int(12.0 / frame_s)
    active = [False] * n
    levels = [-60.0] * n
    onsets = [0.0] * n
    # Line 1 truly sung across [1.0, 5.5], breath [5.5, 6.4], Line 2 [6.4, 10.0]
    for f in range(int(1.0 / frame_s), int(5.5 / frame_s)):
        active[f] = True
        levels[f] = -13.0
    for f in range(int(6.4 / frame_s), int(10.0 / frame_s)):
        active[f] = True
        levels[f] = -13.0

    # Aligner cut Line 1 off early at 3.7s (leaving 1.8s of -13dB singing + 0.9s breath = 2.7s gap)
    l1 = _mk_line(
        [
            ("Shall", 1.00, 1.56),
            ("I", 1.56, 1.80),
            ("be", 1.80, 2.06),
            ("the", 2.06, 2.18),
            ("one", 2.18, 2.40),
            ("for", 2.40, 2.54),
            ("you", 2.54, 3.70),
        ]
    )
    l2 = _mk_line([("Who", 6.40, 6.70), ("pinches", 6.70, 7.80), ("you", 7.80, 10.00)])
    lines = [l1, l2]

    issues = check_prosody_and_cutoffs(lines, active, levels, frame_s)
    assert any(x.code == "early_line_cutoff" and x.line_idx == 0 for x in issues)

    fixed = repair_prosody_and_cutoffs(lines, active, levels, onsets, frame_s)
    assert fixed >= 1
    assert l1.end is not None and l1.end >= 5.35
    assert not any(
        x.code == "early_line_cutoff"
        for x in check_prosody_and_cutoffs(lines, active, levels, frame_s)
    )


def test_intra_voiced_hole_and_quiet_tail_word_repaired() -> None:
    frame_s = 0.02
    n = int(8.0 / frame_s)
    active = [False] * n
    levels = [-55.0] * n
    onsets = [0.0] * n
    # Loud singing [1.0, 5.3], reverb fadeout [5.3, 5.6] at -30 dB
    for f in range(int(1.0 / frame_s), int(5.3 / frame_s)):
        active[f] = True
        levels[f] = -12.0
    for f in range(int(5.3 / frame_s), int(5.6 / frame_s)):
        active[f] = True
        levels[f] = -30.0

    # CTC dumped "enough" into the -30dB decay at [5.32, 5.52], leaving 1.46s loud hole
    ln = _mk_line(
        [
            ("Your", 1.00, 1.30),
            ("love", 1.30, 2.04),
            ("if", 2.04, 2.32),
            ("you", 2.32, 2.58),
            ("have", 2.58, 3.86),
            ("enough", 5.32, 5.52),
        ]
    )
    assert line_prosody_penalty(ln.words, active, levels, frame_s) >= 5.0
    repair_prosody_and_cutoffs([ln], active, levels, onsets, frame_s)
    assert (ln.words[-1].end - ln.words[-1].start) >= 1.20  # type: ignore[operator]
    assert line_prosody_penalty(ln.words, active, levels, frame_s) == 0.0


def test_fit_to_voicing_does_not_stretch_function_word_across_continuous_vowel() -> None:
    frame_s = 0.02
    n = int(6.0 / frame_s)
    active = [True] * n
    levels = [-14.0] * n
    ln = _mk_line([("let", 0.50, 1.20), ("you", 1.20, 1.55), ("know", 3.40, 3.60)])
    fit_to_voicing([ln], active, None, frame_s, levels_db=levels)
    # "you" is an unstressed function word before unbroken active singing: must NOT swallow [1.55, 3.40]
    assert (ln.words[1].end - ln.words[1].start) <= 0.50  # type: ignore[operator]


def test_shining_uncovered_vocal_bars_are_blocking_errors_and_anchor_locked() -> None:
    from deepcuts.evals import check_uncovered_vocals
    from deepcuts.stages.align.prosody import enforce_acoustic_bar_invariants

    frame_s = 0.02
    n = int(35.0 / frame_s)
    active = [False] * n
    levels = [-60.0] * n
    onsets = [0.0] * n
    # Intro vocalization island [1.0, 10.5] (9.5s unbroken belt) + verse [25.0, 29.0]
    for f in range(int(1.0 / frame_s), int(10.5 / frame_s)):
        active[f] = True
        levels[f] = -10.0
    for f in range(int(25.0 / frame_s), int(29.0 / frame_s)):
        active[f] = True
        levels[f] = -10.0

    # Qwen3 flung [00:01.00] "Oh" forward to [22.0, 23.0], leaving [1.0, 10.5] shining dark
    l1 = Line(anchor=1.0, words=[Word(text="Oh", start=22.0, end=23.0, confidence=0.3)])
    l2 = Line(
        anchor=25.0,
        words=[
            Word(text="In", start=25.0, end=25.4, confidence=0.9),
            Word(text="the", start=25.4, end=25.7, confidence=0.9),
            Word(text="water", start=25.7, end=29.0, confidence=0.9),
        ],
    )
    lines = [l1, l2]

    unc = check_uncovered_vocals(lines, active, levels, frame_s)
    assert any(x.code == "uncovered_vocals" and x.severity == "error" for x in unc)

    # Verified bleed exemption masks out non-vocal bleed spans cleanly
    unc_bleed = check_uncovered_vocals(
        lines, active, levels, frame_s, non_vocal_spans=[(1.0, 10.5)]
    )
    assert unc_bleed == []

    # Anchor-locked invariant seats l1 onto [1.0, 10.5] and splits >5.5s "Oh" -> "Oh, oh"
    enforce_acoustic_bar_invariants(lines, active, levels, onsets, frame_s)
    assert len(l1.words) == 2
    assert l1.start is not None and abs(l1.start - 1.0) <= 0.25
    assert l1.end is not None and abs(l1.end - 10.5) <= 0.25
    assert check_uncovered_vocals(lines, active, levels, frame_s) == []
    assert check_alignment(lines) == []


def test_flat_fallback_bar_blocked_and_rejected_by_monotonic_ratchet() -> None:
    from deepcuts.stages.align.prosody import ratchet_bar_edits

    frame_s = 0.02
    n = int(30.0 / frame_s)
    active = [True] * n
    levels = [-10.0] * n

    # Healthy Qwen3 alignment of Rolling Stones (Live) Bar 1: held "I" + held "wrong"
    good_l1 = Line(
        words=[
            Word(text="I", start=18.88, end=19.45, confidence=0.88),
            Word(text="will", start=19.45, end=19.72, confidence=0.91),
            Word(text="keep", start=19.72, end=20.12, confidence=0.94),
            Word(text="breaking", start=20.12, end=21.02, confidence=0.89),
            Word(text="cups", start=21.02, end=21.95, confidence=0.92),
            Word(text="until", start=21.95, end=22.48, confidence=0.90),
            Word(text="my", start=22.48, end=22.86, confidence=0.87),
            Word(text="left", start=22.86, end=23.38, confidence=0.93),
            Word(text="hand", start=23.38, end=23.88, confidence=0.91),
            Word(text="looks", start=23.88, end=24.38, confidence=0.89),
            Word(text="wrong", start=24.38, end=26.04, confidence=0.95),
        ]
    )
    assert check_alignment([good_l1]) == []

    # Flat 0.57s/syllable fallback bar (conf=0.35)
    flat_l1 = Line(
        words=[
            Word(text="I", start=18.88, end=19.46, confidence=0.35),
            Word(text="will", start=19.46, end=20.02, confidence=0.35),
            Word(text="keep", start=20.02, end=20.60, confidence=0.35),
            Word(text="breaking", start=20.60, end=21.74, confidence=0.35),
            Word(text="cups", start=21.74, end=22.32, confidence=0.35),
            Word(text="until", start=22.32, end=23.46, confidence=0.35),
            Word(text="my", start=23.46, end=24.04, confidence=0.35),
            Word(text="left", start=24.04, end=24.60, confidence=0.35),
            Word(text="hand", start=24.60, end=25.18, confidence=0.35),
            Word(text="looks", start=25.18, end=25.74, confidence=0.35),
            Word(text="wrong", start=25.74, end=26.34, confidence=0.35),
        ]
    )
    flat_issues = check_alignment([flat_l1])
    assert any(x.code == "flat_fallback_bar" and x.severity == "error" for x in flat_issues)

    # Monotonic ratchet must reject a post-processor that overwrote good_l1 with flat_l1
    cur = [flat_l1]
    ratchet_bar_edits([good_l1], cur, active, levels, frame_s, "bad_stage")
    assert cur[0].words[-1].start == 24.38
    assert check_alignment(cur) == []


def test_orphan_lead_word_blocked_and_repaired_across_breath_valley() -> None:
    from deepcuts.stages.align.prosody import enforce_acoustic_bar_invariants

    frame_s = 0.02
    n = int(40.0 / frame_s)
    active = [False] * n
    levels = [-60.0] * n
    onsets = [0.0] * n
    # Bar 2 ("I wanted to say") sung [24.8, 27.1], breath valley [27.1, 27.6], Bar 3 ("I missed you...") [27.6, 31.6]
    for f in range(int(24.8 / frame_s), int(27.1 / frame_s)):
        active[f] = True
        levels[f] = -14.0
    for f in range(int(27.6 / frame_s), int(31.6 / frame_s)):
        active[f] = True
        levels[f] = -12.0

    l2 = _mk_line(
        [("I", 24.84, 24.96), ("wanted", 24.96, 25.48), ("to", 25.48, 25.66), ("say", 25.66, 26.52)]
    )
    # "I" of Bar 3 snapped onto Bar 2's "say" at 26.52-26.98, leaving a 0.64s dead freeze before "missed" at 27.62
    l3 = _mk_line(
        [
            ("I", 26.52, 26.98),
            ("missed", 27.62, 28.52),
            ("you", 28.52, 28.76),
            ("when", 28.76, 29.20),
            ("you", 29.20, 29.60),
            ("walked", 29.60, 30.28),
            ("away", 30.28, 31.60),
        ]
    )
    lines = [l2, l3]
    issues = check_alignment(lines)
    assert any(x.code == "orphan_lead_word" and x.severity == "error" for x in issues)

    enforce_acoustic_bar_invariants(lines, active, levels, onsets, frame_s)
    assert l3.words[0].start is not None and l3.words[0].start >= 27.10
    assert not any(x.code == "orphan_lead_word" for x in check_alignment(lines))
