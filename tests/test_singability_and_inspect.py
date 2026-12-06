"""Unit tests for syllable-nucleus singability constraints, pileup repair, and waveform inspector."""

from deepcuts.models import Alignment, Line, SongMeta, Word
from deepcuts.stages.align.coarse import LineMatch, group_into_chunks
from deepcuts.stages.align.singability import (
    detect_syllable_nuclei,
    estimate_syllables,
    max_plausible_sps,
    repair_pileups,
)
from deepcuts.stages.render.inspect_plot import build_inspect_payload, render_inspect_html


def W(text, start=None, end=None, conf=0.85):
    return Word(text=text, start=start, end=end, confidence=conf)


def test_estimate_syllables_english_and_cjk():
    assert estimate_syllables("I'm") == 1
    assert estimate_syllables("little") == 2
    assert estimate_syllables("another") == 3
    assert estimate_syllables("cellophane") == 3
    assert estimate_syllables("dadada") == 3
    assert estimate_syllables("replaceable") == 4
    assert estimate_syllables("東京") == 2
    assert estimate_syllables("タワー") == 3


def test_syllable_nuclei_adapts_speed_floor_for_ballad_vs_fast_rap():
    fs = 0.02
    # 5 s track (250 frames)
    # Ballad: 1 peak every 0.40 s (~2.5 syl/s)
    ballad_db = [-25.0] * 250
    for f in range(5, 245, 20):
        ballad_db[f] = -10.0
    ballad_nuc = detect_syllable_nuclei(ballad_db, [0.0] * 250, [True] * 250, fs)

    # Fast rap: 1 peak every 0.12 s (~8.3 syl/s)
    rap_db = [-25.0] * 250
    for f in range(3, 245, 6):
        rap_db[f] = -10.0
    rap_nuc = detect_syllable_nuclei(rap_db, [0.0] * 250, [True] * 250, fs)

    assert len(rap_nuc) > len(ballad_nuc) * 2
    assert max_plausible_sps(rap_nuc, 1.0, 4.0) > max_plausible_sps(ballad_nuc, 1.0, 4.0) + 4.0


def test_repair_pileups_fixes_dean_blunt_frozen_how_and_zipper_words():
    # Exact Dean Blunt - 1 Line 18 failure: "How" stretched 2.26s while "long I would" collapsed!
    fs = 0.02
    active = [False] * 50 + [True] * 250 + [False] * 100  # singing 1.0-6.0s
    nuclei = [1.0, 1.5, 2.0, 2.5, 3.2, 4.2]
    lines = [
        Line(
            words=[
                W("How", 1.00, 3.26, 0.85),  # absorbed the 3 collapsed words!
                W("long", 3.26, 3.26, 0.05),
                W("I", 3.26, 3.26, 0.05),
                W("would", 3.26, 3.26, 0.05),
                W("stay", 3.28, 4.30, 0.85),
                W("here", 4.30, 5.80, 0.85),
            ]
        )
    ]
    repaired = repair_pileups(lines, active, nuclei, fs, duration=8.0)
    assert repaired == 1
    ws = lines[0].words
    # "How", "long", "I", "would" are now spread realistically across 1.00-3.28s, no 0.01s zippers!
    assert all((w.end - w.start) >= 0.25 for w in ws[:4])
    assert ws[0].start >= 0.99 and ws[3].end <= 3.30
    assert [w.start for w in ws] == sorted(w.start for w in ws)
    # Untouched good words stay intact
    assert ws[4].start == 3.28 and ws[5].end == 5.80


def test_repair_pileups_uses_two_brain_ctc_callback_when_valid():
    fs = 0.02
    active = [True] * 200
    lines = [
        Line(
            words=[
                W("Aim", 1.0, 1.0, 0.05),
                W("another", 1.0, 1.0, 0.05),
                W("face", 2.0, 2.6, 0.85),
            ]
        )
    ]
    called = []

    def fake_ctc(words, t0, t1):
        called.append((len(words), round(t0, 2), round(t1, 2)))
        words[0].start, words[0].end, words[0].confidence = t0, t0 + 0.35, 0.7
        words[1].start, words[1].end, words[1].confidence = t0 + 0.35, t1, 0.75
        return True

    repaired = repair_pileups(lines, active, [1.0, 1.4, 2.0], fs, duration=4.0, realign_fn=fake_ctc)
    assert repaired == 1 and len(called) == 1
    assert lines[0].words[0].end == 1.35
    assert lines[0].words[1].start == 1.35 and lines[0].words[1].end == 2.0


def test_group_into_chunks_keeps_short_ungrounded_track_as_single_pass():
    matches = [
        LineMatch(line_idx=0, start=0.0, end=25.0, island_indices=[0]),
        LineMatch(line_idx=1, start=30.0, end=55.0, island_indices=[1]),
        LineMatch(line_idx=2, start=60.0, end=85.0, island_indices=[2]),
    ]
    # Grounded -> 3 chunks (separated by 5s gaps)
    assert len(group_into_chunks(matches, grounded=True)) == 3
    # Ungrounded & <= 270s -> 1 global chunk so we never slice through the middle of a verse!
    single = group_into_chunks(matches, grounded=False)
    assert len(single) == 1 and single[0].line_indices == [0, 1, 2]
    assert single[0].start == 0.0 and single[0].end == 85.0


def test_inspect_plot_builds_self_contained_html_with_issues_and_nuclei():
    meta = SongMeta(artist="Test Artist", title="Test Song", duration=10.0, source="test")
    aln = Alignment(
        lines=[
            Line(words=[W("Hello", 1.0, 1.5, 0.9), W("world", 1.5, 2.2, 0.85)]),
            Line(
                words=[
                    W("Zip", 3.0, 3.01, 0.1),
                    W("by", 3.01, 3.02, 0.1),
                    W("now", 3.02, 3.03, 0.1),
                ]
            ),
        ],
        aligner="qwen3",
        stem="vocals.wav",
        strategy="islands",
    )
    levels = [-60.0] * 50 + [-12.0] * 100 + [-60.0] * 350
    active = [False] * 50 + [True] * 100 + [False] * 350
    payload = build_inspect_payload(meta, aln, levels, active, [0.0] * 500, 0.02)
    assert len(payload["islands"]) == 1
    assert any(iss["code"] == "crammed_line" for iss in payload["issues"])
    html_doc = render_inspect_html(payload)
    assert '<canvas id="cv"' in html_doc and "Test Artist" in html_doc
