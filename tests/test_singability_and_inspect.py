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


def test_fixes_for_all_five_catalogue_failure_modes():
    from deepcuts.evals import check_alignment, ready_for_publish
    from deepcuts.stages.align.matching import match_words, normalize_melisma_word
    from deepcuts.stages.align.postprocess import clamp_long_words, enforce_monotonic
    from deepcuts.stages.align.qwen3 import _cuda_dtype, split_inline_parenthetical

    # 1. Zero 10ms jagged words after enforce_monotonic (Salem Sisters L24/L25 & Dean Blunt L11)
    jagged_in = [
        Line(
            words=[
                W("But", 40.84, 41.40),
                W("I", 41.40, 41.92),
                W("don't", 41.92, 41.93),
                W("think", 41.93, 41.94),
                W("that", 41.94, 42.16),
            ]
        )
    ]
    mono = enforce_monotonic(jagged_in, 0.08)
    assert all((w.end - w.start) >= 0.08 - 1e-6 for w in mono[0].words)

    # 2. Line-initial 1-letter word ("I") never stretches 5s across an instrumental gap (The Dare - Girls L26)
    stretched_in = [
        Line(
            words=[
                W("I", 72.16, 77.22, 0.09),
                W("like", 77.22, 77.48, 0.7),
                W("girls", 77.48, 78.0, 0.8),
            ]
        )
    ]
    clamped = clamp_long_words(stretched_in, 6.0)
    assert (
        clamped[0].words[0].start >= 76.30
        and (clamped[0].words[0].end - clamped[0].words[0].start) <= 0.90
    )

    # 3. Trailing inline parenthetical backing vocal splits cleanly from lead phrase (Salem Sisters L24)
    lead_line = [W(t) for t in ["As", "the", "fire", "beneath", "(just", "pray", "the", "rain)"]]
    mw, pw = split_inline_parenthetical(lead_line)
    assert [w.text for w in mw] == ["As", "the", "fire", "beneath"]
    assert [w.text for w in pw] == ["(just", "pray", "the", "rain)"]

    # 4. Hyphenated melismas (`why-y`, `oh-oh`) normalize cleanly for ASR/token matching
    assert normalize_melisma_word("why-y") == "why"
    assert normalize_melisma_word("oh-oh") == "oh"
    assert match_words(["tell", "me", "why-y", "is"], ["tell", "me", "why", "is"]) == [0, 1, 2, 3]

    # 5. Crammed outro vamps (`Da da dadada` at 12 w/s) are repaired by repair_pileups
    fs = 0.02
    active = [True] * 250  # 5.0s of active singing
    nuclei = [0.2, 0.7, 1.3, 2.0, 2.6, 3.3]
    crammed_vamp = [
        Line(
            words=[
                W("Da", 1.00, 1.06, 0.15),
                W("da", 1.06, 1.14, 0.15),
                W("dadada", 1.14, 1.32, 0.15),
                W("da", 1.32, 1.38, 0.15),
                W("da", 1.38, 1.44, 0.15),
                W("da", 1.44, 1.50, 0.15),
            ]
        )
    ]
    assert repair_pileups(crammed_vamp, active, nuclei, fs, duration=4.0) == 1
    ok, blocking = ready_for_publish(crammed_vamp)
    assert ok and blocking == [] and check_alignment(crammed_vamp) == []

    # 6. Turing RTX 2080 (`is_bf16_supported() == False`) selects float16 instead of slow emulated bfloat16
    class FakeCudaNoBf16:
        @staticmethod
        def is_available():
            return True

        @staticmethod
        def is_bf16_supported():
            return False

    class FakeTorch:
        float16 = "fp16"
        bfloat16 = "bf16"
        float32 = "fp32"
        cuda = FakeCudaNoBf16()

    assert _cuda_dtype(FakeTorch, "cuda") == "fp16"
    assert _cuda_dtype(FakeTorch, "cpu") == "fp32"


def test_ballad_held_notes_and_anchored_line_bounds_never_collapse_early():
    from deepcuts.evals import ready_for_publish

    # Reproduces Cameron Winter - Drinking Age (Studio & Carnegie Hall):
    # 1) Held ballad opening note ("Ohh," 74.80-80.50s across continuous active vocals) must NOT
    #    be chopped to 80.84s by rule 1c.
    # 2) Collapsed/unaligned words on L2 (anc=65.89) and L3 (anc=72.06) with `line_bounds` must
    #    never merge or drag backward into L1's tail at 54.56s!
    fs = 0.02
    active = [True] * int(90.0 / fs)
    nuclei = [53.2, 54.0, 54.3, 65.9, 72.1, 72.6, 73.0, 73.4, 74.8, 80.9]
    lines = [
        Line(
            words=[W("everything", 53.16, 54.00), W("is", 54.00, 54.24), W("lying", 54.24, 54.56)],
            anchor=53.64,
        ),
        Line(words=[W("Today", None, None)], anchor=65.89),
        Line(
            words=[
                W("I", 72.10, 72.10, 0.05),
                W("met", 72.10, 72.10, 0.05),
                W("who", 73.22, 74.00, 0.85),
            ],
            anchor=72.06,
        ),
        Line(words=[W("Ohh,", 74.80, 80.20, 0.85), W("hm", 80.20, 82.00, 0.85)], anchor=74.80),
    ]
    bounds = [(53.14, 56.03), (65.39, 71.50), (71.56, 74.50), (74.55, 82.63)]
    repair_pileups(lines, active, nuclei, fs, duration=90.0, line_bounds=bounds)

    assert lines[1].words[0].start >= 65.39
    assert lines[2].words[0].start >= 71.56
    # Held ballad "Ohh," stays anchored at 74.80s!
    assert abs(lines[3].words[0].start - 74.80) < 0.05

    # Also verify check_alignment catches >6.5s anchor_drift as blocking error even at 72% inliers
    drifted = [
        Line(words=[W("a", 10.0, 11.0)], anchor=10.0),
        Line(words=[W("b", 20.0, 21.0)], anchor=20.0),
        Line(words=[W("c", 30.0, 31.0)], anchor=30.0),
        Line(words=[W("d", 40.0, 41.0)], anchor=40.0),
        Line(words=[W("e", 50.0, 51.0)], anchor=50.0),
        Line(words=[W("f", 60.0, 61.0)], anchor=60.0),
        Line(words=[W("g", 61.5, 62.0)], anchor=70.0),  # -8.5s collapse
        Line(words=[W("h", 62.2, 63.0)], anchor=82.0),  # -19.8s collapse
    ]
    ok, blocking = ready_for_publish(drifted)
    assert not ok and any(iss.code == "anchor_drift" for iss in blocking)
