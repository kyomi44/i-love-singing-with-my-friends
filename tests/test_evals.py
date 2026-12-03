"""Unit tests for Tier 1 alignment/stem health checks and Tier 3 golden regression evals."""

from pathlib import Path

from deepcuts.evals import (
    GoldenLine,
    GoldenSpec,
    check_alignment,
    detect_lead_routing_leaks,
    evaluate_song,
    load_golden_specs,
)
from deepcuts.models import Alignment, Line, Word
from deepcuts.workspace import SongDir


def W(text, start, end, conf=0.8):
    return Word(text=text, start=start, end=end, confidence=conf)


def test_check_alignment_catches_split_crammed_runaway_and_non_monotonic():
    lines = [
        # Clean line
        Line(words=[W("hello", 1.0, 1.4), W("world", 1.4, 2.0)]),
        # Split line (4.5s intra-line gap)
        Line(words=[W("The", 10.0, 10.4), W("day", 15.0, 15.5)]),
        # Crammed line (Line 11 bug: 6 words in 0.6s = 10 w/s)
        Line(
            words=[
                W("An", 20.0, 20.06),
                W("evening", 20.06, 20.20),
                W("in", 20.20, 20.30),
                W("an", 20.30, 20.36),
                W("iron", 20.36, 20.48),
                W("maiden", 20.48, 20.60),
            ]
        ),
        # Runaway word (7.5s)
        Line(words=[W("whoa", 30.0, 37.5)]),
        # Non-monotonic (goes backwards before 37.5)
        Line(words=[W("back", 35.0, 36.0)]),
    ]
    issues = check_alignment(lines)
    by_code = {(iss.line_idx, iss.code) for iss in issues}
    assert (1, "split_line") in by_code
    assert (2, "crammed_line") in by_code
    assert (3, "runaway_word") in by_code
    assert (4, "non_monotonic") in by_code
    assert all(iss.line_idx != 0 for iss in issues)


def test_detect_lead_routing_leaks_catches_becruily_double_tracked_bug():
    lines = [
        Line(words=[W("Normal", 1.0, 2.0)]),
        Line(words=[W("An", 297.4, 298.0), W("evening", 298.0, 300.7)]),  # double-tracked lead
        Line(words=[W("(ooh", 310.0, 311.0), W("yeah)", 311.0, 312.0)]),  # parenthetical backing
    ]
    levels = [
        (-26.0, -26.2, -84.0),  # healthy lead
        (-23.3, -55.8, -23.3),  # becruily routed lead into backing!
        (-24.0, -50.0, -24.2),  # parenthetical backing -> allowed
    ]
    leaks = detect_lead_routing_leaks(lines, levels)
    assert len(leaks) == 1
    assert leaks[0].line_idx == 1 and leaks[0].code == "lead_in_backing"


def test_evaluate_song_passes_clean_and_fails_on_regression(tmp_path):
    sd = SongDir(tmp_path / "Band - Track").create()
    lines = [
        Line(words=[W("First", 10.1, 10.5), W("line", 10.5, 11.2)]),
        Line(words=[W("Second", 20.0, 20.4), W("line", 20.4, 21.0)]),
    ]
    sd.save_alignment(Alignment(lines=lines, aligner="ctc", stem="vocals.wav", strategy="islands"))

    good_spec = GoldenSpec(
        song="Band - Track",
        lines=[
            GoldenLine(line=1, text_contains="First", start=10.0, end=11.0, tol=0.3),
            GoldenLine(line=2, text_contains="Second", start=20.0, tol=0.3),
        ],
    )
    res = evaluate_song(sd, good_spec, check_stems=False)
    assert res.passed and res.mae_ms == 50.0 and res.max_err_ms == 100.0

    # Tighter tolerance triggers failure
    bad_spec = GoldenSpec(
        song="Band - Track",
        lines=[GoldenLine(line=1, start=12.0, tol=0.3)],
    )
    res_bad = evaluate_song(sd, bad_spec, check_stems=False)
    assert not res_bad.passed


def test_repo_golden_specs_parse_cleanly():
    specs = load_golden_specs(Path("evals/golden"))
    assert len(specs) >= 2
    assert any("Weird Little Birthday Girl" in s.song for s in specs)
    assert any("Salem Sisters" in s.song for s in specs)
