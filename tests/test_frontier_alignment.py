"""Unit tests for the four-stage frontier alignment architecture (pure Python, no torch)."""

import pytest

from deepcuts.models import Line, Word
from deepcuts.stages.align.coarse import (
    LineMatch,
    TimedToken,
    align_words_to_tokens,
    estimate_lrc_island_offset,
    group_into_chunks,
    match_lines_to_islands,
)
from deepcuts.stages.align.islands import (
    Island,
    TimelineMap,
    compute_onset_strength,
    detect_islands,
    fuse_activity,
)
from deepcuts.stages.align.polish import calibrate_confidence, fit_to_voicing, snap_to_onsets
from deepcuts.stages.align.qwen3 import map_qwen_tokens, qwen3_language


def W(text, start=None, end=None, conf=None):
    return Word(text=text, start=start, end=end, confidence=conf)


def L(text, anchor=None):
    return Line(words=[W(t) for t in text.split()], anchor=anchor)


# ---- Stage 1: Vocal islands & timeline compression -------------------------------------


def test_fuse_activity_rejects_bleed_and_keeps_singing_from_vad_or_f0():
    # 10 frames:
    # 0-1: loud guitar bleed (high dB, VAD=0, F0=False) -> rejected
    # 2-4: sustained high vowel (VAD=0.1, F0=True) -> kept via F0
    # 5-6: unvoiced consonant (VAD=0.9, F0=False) -> kept via VAD
    # 7-9: silence (-80 dB, even if F0/VAD noisy) -> rejected by energy floor
    levels = [-15.0] * 7 + [-80.0] * 3
    vad = [0.05, 0.05, 0.1, 0.1, 0.1, 0.9, 0.9, 0.8, 0.0, 0.0]
    f0 = [False, False, True, True, True, False, False, True, False, False]
    act = fuse_activity(levels, vad, f0, hangover=0)
    assert act == [False, False, True, True, True, True, True, False, False, False]


def test_detect_islands_drops_blips_merges_pauses_and_splits_long_runs():
    fs = 0.02
    # 10 s track (500 frames):
    # 0.20-0.26s: 60ms blip -> dropped
    # 2.00-3.00s + 3.50-4.50s: 0.5s pause -> merged into one island
    # 8.00-9.00s: separate island after 3.5s instrumental gap
    n = 500
    active = [False] * n
    levels = [-90.0] * n
    f0 = [False] * n
    for a, b in [(10, 13), (100, 150), (175, 225), (400, 450)]:
        for f in range(a, b):
            active[f] = True
            levels[f] = -12.0
            f0[f] = True
    islands = detect_islands(active, levels, None, f0, fs, min_blip=0.12, merge_gap=1.2, pad=0.1)
    assert len(islands) == 2
    assert islands[0].start == pytest.approx(1.9, abs=0.02)
    assert islands[0].end == pytest.approx(4.6, abs=0.02)
    assert islands[1].start == pytest.approx(7.9, abs=0.02)
    assert islands[1].end == pytest.approx(9.1, abs=0.02)


def test_timeline_map_compresses_long_intro_and_roundtrips():
    # 9-minute song with 2:50 intro and two short verses
    islands = [Island(start=170.0, end=195.0), Island(start=305.0, end=330.0)]
    tmap = TimelineMap(islands, gap_s=0.4)
    assert tmap.compressed_duration == pytest.approx(50.4)
    assert tmap.to_real(5.0) == pytest.approx(175.0)
    assert tmap.to_real(25.4 + 10.0) == pytest.approx(315.0)
    assert tmap.to_compressed(315.0) == pytest.approx(35.4)


# ---- Stage 2: Coarse structural alignment ----------------------------------------------


def test_coarse_match_handles_long_intro_bad_lrc_stamp_and_adlibs():
    # Modeled directly on Happyness "Weird Little Birthday Girl":
    # - 2:50 instrumental intro
    # - Line 1 has a bogus LRC anchor at 0:00, actually sung at 173.7s
    # - 78-second instrumental break before Verse 2 at 305.4s
    # - ASR hears intro humming ("ooh") and a backing echo ("yeah")
    islands = [
        Island(start=173.0, end=178.0),
        Island(start=305.0, end=310.0),
    ]
    lines = [
        L("I don't know just when you get down", anchor=0.0),  # bogus 0:00 LRC stamp!
        L("Morning in your funny little world", anchor=305.0),
    ]
    tokens = [
        TimedToken("ooh", 173.1, 173.4, 0),  # intro ad-lib
        TimedToken("I", 173.7, 173.9, 0),
        TimedToken("dont", 173.9, 174.2, 0),
        TimedToken("know", 174.2, 174.5, 0),
        TimedToken("just", 174.5, 174.8, 0),
        TimedToken("when", 174.8, 175.1, 0),
        TimedToken("you", 175.1, 175.4, 0),
        TimedToken("get", 175.4, 175.7, 0),
        TimedToken("down", 175.7, 176.2, 0),
        TimedToken("yeah", 176.8, 177.2, 0),  # trailing ad-lib
        TimedToken("morning", 305.4, 306.0, 1),
        TimedToken("in", 306.0, 306.3, 1),
        TimedToken("your", 306.3, 306.7, 1),
        TimedToken("funny", 306.7, 307.2, 1),
        TimedToken("little", 307.2, 307.8, 1),
        TimedToken("world", 307.8, 308.6, 1),
    ]
    matches, _ = match_lines_to_islands(lines, islands, tokens, duration=540.0)
    # Line 1 lands at ~173s (NOT 0:00) and Line 2 lands at ~305s.
    assert 172.5 <= matches[0].start <= 174.0
    assert matches[0].end <= 178.5
    assert matches[0].text_sim >= 0.9
    assert 304.5 <= matches[1].start <= 306.0
    assert matches[1].island_indices == [1]

    # Chunking keeps them in separate chunks because of the 128s instrumental gap.
    chunks = group_into_chunks(matches)
    assert len(chunks) == 2
    assert chunks[0].line_indices == [0]
    assert chunks[1].line_indices == [1]


def test_coarse_dp_keeps_repeated_choruses_monotonic():
    words = ["stay", "with", "me", "stay", "with", "me"]
    tokens = [
        TimedToken("stay", 10.0, 10.5, 0),
        TimedToken("with", 10.5, 11.0, 0),
        TimedToken("me", 11.0, 11.5, 0),
        TimedToken("stay", 90.0, 90.5, 1),
        TimedToken("with", 90.5, 91.0, 1),
        TimedToken("me", 91.0, 91.5, 1),
    ]
    hits = align_words_to_tokens(words, tokens)
    assert [h[0] for h in hits if h is not None] == [0, 1, 2, 3, 4, 5]


def test_estimate_lrc_island_offset_ignores_outlier_stamp():
    islands = [
        Island(start=102.0, end=110.0),
        Island(start=122.0, end=130.0),
        Island(start=142.0, end=150.0),
    ]
    # True shift is +2.5s; first anchor is a bogus 0:00 stamp.
    anchors = [0.0, 100.0, 120.0, 140.0]
    shift = estimate_lrc_island_offset(anchors, islands)
    assert 2.0 <= shift <= 4.0


def test_no_asr_unsynced_fallback_skips_long_intro():
    islands = [Island(start=170.0, end=180.0)]
    lines = [L("hello world"), L("goodbye moon")]
    matches, offset = match_lines_to_islands(lines, islands, tokens=None, duration=200.0)
    assert offset is None
    assert matches[0].start >= 169.0
    assert matches[1].end <= 181.0


def test_no_asr_synced_skips_bleed_blip_under_bogus_zero_anchor():
    # Reproduces Happyness Line 1 (anchor=0.08, anchor_end=178.33) with a bleed blip at 126.5s
    # and the real singing island at 173.5-177.0s, plus Line 10/11 separation.
    islands = [
        Island(start=126.5, end=127.0),  # bleed blip during 2:50 intro
        Island(start=173.5, end=177.0),  # real Line 1
        Island(start=290.5, end=294.0),  # Line 10
        Island(start=297.4, end=301.5),  # Line 11
    ]
    line1 = Line(
        words=[W(t) for t in ["I", "don't", "know", "just", "when", "you", "get", "down"]],
        anchor=0.08,
        anchor_end=178.33,
    )
    line10 = Line(words=[W(t) for t in ["Somethings", "have", "more"]], anchor=290.62)
    line11 = Line(
        words=[W(t) for t in ["An", "evening", "in", "an", "iron", "maiden"]],
        anchor=297.47,
        anchor_end=302.2,
    )
    matches, _ = match_lines_to_islands(
        [line1, line10, line11], islands, tokens=None, duration=537.0
    )
    assert matches[0].start >= 173.0 and matches[0].island_indices == [1]
    assert matches[1].island_indices == [2] and matches[1].end < 297.4
    assert matches[2].island_indices == [3] and matches[2].start >= 297.0


# ---- Stage 3: Qwen3 token mapping (English + CJK) --------------------------------------


def test_map_qwen_tokens_english_and_cjk():
    en = [W("Weird"), W("little"), W("birthday")]
    map_qwen_tokens(en, [("Weird", 0.2, 0.6), ("little", 0.6, 1.0), ("birthday", 1.0, 1.7)], 100.0)
    assert (en[0].start, en[0].end) == (100.2, 100.6)
    assert (en[2].start, en[2].end) == (101.0, 101.7)

    # CJK: aligner returns per-character timestamps, mapped back to multi-char words
    ja = [W("東京"), W("タワー")]
    char_items = [
        ("東", 0.0, 0.2),
        ("京", 0.2, 0.5),
        ("タ", 0.5, 0.7),
        ("ワ", 0.7, 0.9),
        ("ー", 0.9, 1.2),
    ]
    map_qwen_tokens(ja, char_items, offset=10.0)
    assert (ja[0].start, ja[0].end) == (10.0, 10.5)
    assert (ja[1].start, ja[1].end) == (10.5, 11.2)
    assert qwen3_language("jpn") == "Japanese"
    assert qwen3_language("eng") == "English"


# ---- Stage 4: F0 voicing fit, onset snapping, calibrated confidence --------------------


def test_fit_to_voicing_stops_when_f0_drops_even_with_reverb_tail():
    fs = 0.02
    # 0..1.0s: active=True (reverb tail lasts until 1.0s), but F0 stops at 0.50s
    active = [True] * 50 + [False] * 50
    f0 = [True] * 25 + [False] * 75
    lines = [Line(words=[W("held", 0.1, 0.2, 0.8)])]
    fit_to_voicing(lines, active, f0, fs, has_f0=True)
    # Extends to 0.50s (where F0 ends), NOT 1.00s (where reverb tail ends).
    assert lines[0].words[0].end == pytest.approx(0.50, abs=fs)


def test_fit_to_voicing_holds_across_nasal_and_vibrato_f0_dips_without_reverb_bleed():
    fs = 0.02
    # Simulates "I don't know if iiiiiiii'm" (0.88..2.36s):
    # - 0.00..2.36s (118 frames): loud sustained vocal (-18..-26 dB), with a 120ms SwiftF0 dropout
    #   at 1.16..1.28s on the nasal [m] transition + creaky baritone fry.
    # - 2.36..3.20s (42 frames): decaying room reverb (-38..-55 dB) that must NOT be included!
    active = [True] * 140 + [False] * 20
    f0 = [True] * 58 + [False] * 6 + [True] * 35 + [False] * 61
    levels = [-19.0] * 100 + [-24.0] * 18 + [-42.0] * 22 + [-65.0] * 20
    lines = [
        Line(
            words=[
                W("I", 0.10, 0.30, 0.8),
                W("don't", 0.30, 0.56, 0.8),
                W("know", 0.56, 0.66, 0.8),
                W("if", 0.66, 0.88, 0.8),
                W("I'm", 0.88, 1.16, 0.8),
            ]
        )
    ]
    fit_to_voicing(lines, active, f0, fs, has_f0=True, levels_db=levels)
    # "I'm" drags smoothly all the way to the true 2.36s note release, stopping before the -42dB reverb tail!
    assert lines[0].words[-1].end == pytest.approx(2.36, abs=0.04)


def test_oneshot_rhythmic_expansion_reattack_stop_nonlex_breaths_and_uncovered_eval():
    from deepcuts.evals import check_alignment, check_uncovered_vocals
    from deepcuts.stages.align.matching import expand_rhythmic_word, normalize_melisma_word
    from deepcuts.stages.align.qwen3 import align_nonlexical_lines_to_breaths, map_qwen_tokens

    # 1. Single-note vowel extension collapses, while multi-beat rhythmic repeats expand!
    assert normalize_melisma_word("why-y") == "why"
    assert normalize_melisma_word("oh-oh") == "oh"
    assert expand_rhythmic_word("mah-mah-mah-mah,") == ["mah", "mah", "mah", "mah,"]

    w_mah = Word(text="mah-mah-mah-mah,")
    map_qwen_tokens(
        [w_mah],
        [
            ("mah", 10.25, 10.70),
            ("mah", 10.74, 11.18),
            ("mah", 11.20, 11.70),
            ("mah", 11.72, 13.10),
        ],
        offset=170.0,
    )
    assert (w_mah.start, w_mah.end) == (180.25, 183.10)

    # 2. Re-attack guard stops "meat" before an un-transcribed "yeah" surge, and check_uncovered_vocals flags "yeah"!
    fs = 0.02
    # 0..2.2s "meat" (-18 tapering to -23.5 dB), then 2.4..5.6s "yeah" surging back to -16.5 dB
    levels = [-18.0] * 60 + [-23.5] * 60 + [-16.5] * 160 + [-70.0] * 20
    active = [True] * 280 + [False] * 20
    meat_line = [Line(words=[W("meat", 0.0, 1.8, 0.85)])]
    fit_to_voicing(meat_line, active, active, fs, has_f0=True, levels_db=levels)
    assert meat_line[0].words[0].end <= 2.45
    uncov = check_uncovered_vocals(meat_line, active, levels, fs, min_gap_s=2.0)
    assert any(iss.code == "uncovered_vocals" for iss in uncov)

    # 3. Breath-delimited non-lexical outro (`Ohh, ohh, mah-mah-mah-mah, hm, hm`) locks onto breath
    #    sub-phrases, rhythmic nuclei burst, and softer hum coda without triggering runaway_word!
    outro_db = (
        [-19.0] * 50  # 0.0..1.0s: "Ohh,"
        + [-42.0] * 10  # 1.0..1.2s: breath
        + [-18.0] * 340  # 1.2..8.0s: "ohh," + 4-beat "mah-mah-mah-mah,"
        + [-45.0] * 15  # 8.0..8.3s: breath
        + [-28.0] * 130  # 8.3..10.9s: softer "hm, hm" coda
    )
    outro_act = [db > -36.0 for db in outro_db]
    outro_nuclei = [0.10, 1.25, 5.25, 5.70, 6.15, 6.60, 8.35, 9.65]
    outro_lines = [
        Line(
            words=[
                W("Ohh,", 1.3, 1.6, 0.3),
                W("ohh,", 1.6, 2.0, 0.3),
                W("mah-mah-mah-mah,", 2.0, 2.3, 0.3),
                W("hm,", 2.3, 2.5, 0.3),
                W("hm", 2.5, 2.7, 0.3),
            ],
            anchor=0.1,
        )
    ]
    align_nonlexical_lines_to_breaths(
        outro_lines,
        outro_act,
        outro_db,
        outro_nuclei,
        fs,
        duration=11.0,
        line_bounds=[(0.0, 11.0)],
    )
    ws = outro_lines[0].words
    assert ws[0].start <= 0.10 and ws[2].start == pytest.approx(5.20, abs=0.15)
    assert ws[3].start >= 8.20 and ws[4].end >= 10.70
    assert check_alignment(outro_lines) == []


def test_snap_to_onsets_pulls_late_word_start_to_vocal_attack():
    fs = 0.02
    # Sharp energy onset at frame 50 (1.00s); aligner placed word start 40ms late at 1.04s
    levels = [-70.0] * 50 + [-10.0] * 50
    active = [False] * 50 + [True] * 50
    onsets = compute_onset_strength(levels)
    lines = [Line(words=[W("sing", 1.04, 1.50, 0.85)])]
    snap_to_onsets(lines, onsets, active, fs, max_shift=0.06)
    assert lines[0].words[0].start == pytest.approx(1.00, abs=fs)


def test_calibrate_confidence_penalizes_silence_and_rewards_agreement():
    fs = 0.02
    active = [False] * 50 + [True] * 50  # 0..1s silent, 1..2s singing
    lines = [
        Line(words=[W("ghost", 0.1, 0.6, 0.97)]),  # raw CTC claimed 97% in silence!
        Line(words=[W("real", 1.1, 1.6, 0.85)]),
    ]
    matches = [
        LineMatch(line_idx=0, start=0.0, end=0.8, text_sim=0.0),
        LineMatch(line_idx=1, start=1.0, end=1.8, text_sim=1.0),
    ]
    calibrate_confidence(lines, matches, active, active, fs, has_f0=True)
    assert lines[0].words[0].confidence == 0.0
    assert lines[1].words[0].confidence >= 0.8


def test_anchors_verified_accepts_synced_lrc_and_rejects_bogus_intro_stamp():
    from deepcuts.stages.align.qwen3 import _anchors_verified

    islands = [Island(start=124.0, end=127.0), Island(start=129.0, end=132.0)]
    good_lrc = [L("In the diamond's eye", anchor=124.1), L("Shining down on me", anchor=129.2)]
    assert _anchors_verified(good_lrc, islands) is True

    bogus_lrc = [L("In the diamond's eye", anchor=0.0), L("Shining down on me", anchor=129.2)]
    assert _anchors_verified(bogus_lrc, islands) is False


def test_repair_pileups_respects_inter_line_silence_floor():
    from deepcuts.stages.align.singability import repair_pileups

    fs = 0.02
    # 0..1.0s active (line 1), 1.0..4.0s silent gap, 4.0..6.0s active (line 2)
    active = [True] * 50 + [False] * 150 + [True] * 100
    nuclei = [0.2, 4.05, 4.4, 4.9]
    lines = [
        Line(words=[W("find", 0.2, 0.95, 0.9)]),
        Line(words=[W("In", 4.05, 4.06, 0.05), W("fantasy", 4.4, 5.5, 0.9)]),
    ]
    repaired = repair_pileups(lines, active, nuclei, fs, duration=6.0)
    assert repaired == 1
    # "In" must stay at >=4.0s after the 3-second silent gap, never pulled back to 0.95s!
    assert lines[1].words[0].start >= 3.95


def test_check_alignment_flags_anchor_drift_on_synced_lrc():
    from deepcuts.evals import check_alignment

    lines = [
        Line(words=[W("a", 10.0, 11.0)], anchor=10.0),
        Line(words=[W("b", 15.0, 16.0)], anchor=15.0),
        Line(words=[W("c", 20.0, 21.0)], anchor=20.0),
        Line(words=[W("d", 25.0, 26.0)], anchor=25.0),
        Line(words=[W("e", 30.0, 31.0)], anchor=30.0),
        Line(words=[W("drifted", 41.8, 42.8)], anchor=35.0),  # +6.8s chorus steal!
        Line(words=[W("g", 45.0, 46.0)], anchor=45.0),
    ]
    issues = check_alignment(lines)
    assert any(iss.code == "anchor_drift" and iss.line_idx == 5 for iss in issues)


def test_orphan_lead_word_detected_and_repaired():
    from deepcuts.evals import check_alignment
    from deepcuts.stages.align.singability import repair_pileups

    # Reproduces "I wanted to say" / "I missed you" where CTC grabs "I" onto the tail of prev line
    lines = [
        Line(words=[W("say", 65.70, 66.18, 0.6)]),
        Line(words=[W("I", 66.18, 66.58, 0.8), W("missed", 67.72, 68.52, 0.7)]),
    ]
    issues = check_alignment(lines)
    assert any(iss.code == "orphan_lead_word" and iss.line_idx == 1 for iss in issues)

    # Active vocal islands: 65.5..66.2s, silence 66.2..67.4s, active 67.4..69.0s
    fs = 0.02
    active = [False] * int(65.5 / fs) + [True] * 35 + [False] * 60 + [True] * 100
    repaired = repair_pileups(lines, active, [67.45, 67.72], fs, duration=70.0)
    assert repaired == 1
    assert lines[1].words[0].start >= 67.20


def test_phonetic_reconciliation_prefers_official_on_homophones_and_trusts_new_words():
    from deepcuts.stages.lyrics.gemini import reconcile_verified_with_official

    official = "\n".join(
        [
            "[00:28.18] If let you in",
            "[00:54.70] I'll bite my tongue",
            "[01:01.10] Con-trol my self",
            "[01:04.20] & Return to one",
            "[01:12.00] Girls that's mean just for fun",
            "[01:23.80] Table by the door (table by the door)",
            "[01:28.00] Wallet on the ground",
            "[02:34.00] A piece of meat",
        ]
    )
    verified = "\n".join(
        [
            "[00:28.18] If I let you in",
            "[00:54.70] All bite my tongue",
            "[01:01.10] Control myself",
            "[01:04.20] And return to one",
            "[01:12.00] Girls that's mean just for funs",
            "[01:23.80] Table by the door",
            "[01:28.00] Bottle on the ground",
            "[02:34.00] A piece of meat, yeah",
            "[02:42.00] Brand new outro line sung aloud",
        ]
    )
    out = reconcile_verified_with_official(verified, official).splitlines()
    # Inserted word not in official -> trust transcription
    assert out[0] == "[00:28.18] If I let you in"
    # Phonetically identical slip ("I'll" vs "All") -> trust official
    assert out[1] == "[00:54.70] I'll bite my tongue"
    # Formatting / spelling cleanup -> keep cleaner verified form
    assert out[2] == "[01:01.10] Control myself"
    assert out[3] == "[01:04.20] And return to one"
    # Phonetically near-identical slip ("fun" vs "funs") -> trust official
    assert out[4] == "[01:12.00] Girls that's mean just for fun"
    # Deleted phantom echo -> trust transcription
    assert out[5] == "[01:23.80] Table by the door"
    # Genuinely different word ("Wallet" vs "Bottle") -> trust transcription
    assert out[6] == "[01:28.00] Bottle on the ground"
    # Added post-line ad-lib ("yeah") -> trust transcription
    assert out[7] == "[02:34.00] A piece of meat, yeah"
    # Entirely new outro line not in official -> trust transcription
    assert out[8] == "[02:42.00] Brand new outro line sung aloud"


def test_silent_stanza_chunking_merges_legato_lines_and_splits_only_in_silence():
    from deepcuts.stages.align.coarse import build_silent_stanza_chunks

    fs = 0.02
    # 0..1.0s silence, 1.0..9.0s continuous legato across L1 & L2, 9.0..10.5s silence, 10.5..14.0s L3
    n = int(16.0 / fs)
    active = [False] * n
    levels_db = [-60.0] * n
    for f in range(int(1.0 / fs), int(9.0 / fs)):
        active[f] = True
        levels_db[f] = -14.0
    for f in range(int(10.5 / fs), int(14.0 / fs)):
        active[f] = True
        levels_db[f] = -14.0

    lines = [
        L("Shall I be the one for you", anchor=1.1),
        L("Who pinches you softly but sure", anchor=5.8),  # +1.0s late LRC stamp inside legato!
        L("Wishing they would be heard", anchor=10.6),
    ]
    chunks, bounds = build_silent_stanza_chunks(lines, 0.0, active, levels_db, fs, 16.0)
    # L1 and L2 must stay in ONE joint chunk (no mid-word slice at 5.8 - 0.5 = 5.3s!), while L3 splits in the 9.0..10.5s silence
    assert len(chunks) == 2
    assert chunks[0].line_indices == [0, 1]
    assert 9.1 <= chunks[0].end <= 10.4
    assert chunks[1].line_indices == [2]
    assert chunks[1].start == chunks[0].end
    # Soft line_bounds on L2 allow >=2s early pickup before the 5.8s anchor
    assert bounds[1][0] <= 3.85


def test_tier2_late_line_onsets_and_mirex_metrics():
    from deepcuts.evals import _word_error_rate, check_late_line_onsets, score_mirex_onsets

    fs = 0.02
    n = int(20.0 / fs)
    active = [False] * n
    levels_db = [-60.0] * n
    # L1 active 1.0..4.0s; silence 4.0..5.0s; L2 sings 5.0..9.0s, but aligned late at 6.6s (+1.6s lag!)
    for f in range(int(1.0 / fs), int(4.0 / fs)):
        active[f] = True
        levels_db[f] = -12.0
    for f in range(int(5.0 / fs), int(9.0 / fs)):
        active[f] = True
        levels_db[f] = -11.0

    lines = [
        Line(words=[W("Whenever", 1.02, 2.0), W("songs", 2.0, 3.95)]),
        Line(words=[W("Wishing", 6.60, 7.2), W("heard", 7.2, 8.8)]),
    ]
    issues = check_late_line_onsets(lines, active, levels_db, fs)
    assert any(
        x.code == "late_line_onset" and x.line_idx == 1 and x.severity == "error" for x in issues
    )

    assert (
        _word_error_rate(["Wishing", "they", "would", "be", "heard"], ["would", "be", "heard"])
        == 0.4
    )
    m = score_mirex_onsets([1.02, 5.08, 10.25, 15.01], [1.00, 5.00, 10.00, 15.00])
    assert m.count == 4
    assert m.pco_100ms == 75.0
    assert m.pco_300ms == 100.0
