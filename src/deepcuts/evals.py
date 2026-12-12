"""Automated karaoke quality checks (Tier 1) and golden regression evals (Tier 3).

Catches the real failure modes that ruin a karaoke video:
  - Split lines (a single line torn across a >4 s instrumental gap)
  - Crammed lines (words compressed to impossible singing speeds, e.g. >6.5 words/s)
  - Runaway words (>6 s single word) and non-monotonic timestamps
  - Lead-in-backing stem leakage (karaoke lead/backing splitter misrouting double-tracked or
    reverbed lead vocals into backing.wav, leaking vocals back into karaoke.wav)
  - Timing regressions against hand-verified golden anchor lines (`evals/golden/*.json`)

All core check functions are pure Python and unit-tested without ffmpeg or ML models.
"""

from __future__ import annotations

import re
import statistics
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from deepcuts.models import Line, StemSet
from deepcuts.stages.align.matching import is_nonlexical_word
from deepcuts.workspace import SongDir

MEAN_VOL_RE = re.compile(r"mean_volume:\s*(-?\d+(?:\.\d+)?)\s*dB")


@dataclass(frozen=True)
class HealthIssue:
    """One structural alignment or stem-separation problem on a specific line."""

    code: Literal[
        "split_line",
        "crammed_line",
        "jagged_word",
        "runaway_word",
        "non_monotonic",
        "orphan_lead_word",
        "anchor_drift",
        "lead_in_backing",
        "uncovered_vocals",
        "late_line_onset",
        "early_line_cutoff",
        "intra_voiced_hole",
        "quiet_tail_word",
        "melisma_steal",
        "relative_squash",
        "parallel_bar_mismatch",
        "crop_wer_mismatch",
        "flat_fallback_bar",
    ]
    line_idx: int  # 0-based
    detail: str
    severity: Literal["error", "warn"] = "error"


class GoldenLine(BaseModel):
    """One hand-verified anchor line in a golden regression spec (1-based line number)."""

    line: int
    start: float
    end: float | None = None
    tol: float = 0.5
    text_contains: str | None = None


class GoldenSpec(BaseModel):
    """Golden regression spec for one real song (no audio committed; song lives in library)."""

    song: str
    """Song folder name or unique substring resolved in the user's library."""
    lines: list[GoldenLine] = Field(default_factory=list)
    max_split: int = 0
    max_crammed: int = 0
    max_jagged: int | None = 0
    max_runaway: int = 0
    max_non_monotonic: int = 0
    max_orphan_lead: int | None = None
    max_anchor_drift: int | None = None
    max_lead_leaks: int | None = None
    """Maximum allowed lead-in-backing leaks (None = report as info/warn, don't fail)."""


@dataclass
class LineCheckResult:
    line: int
    expected_start: float
    actual_start: float | None
    start_err_ms: float | None
    end_err_ms: float | None
    passed: bool
    note: str = ""


@dataclass
class EvalResult:
    spec: GoldenSpec
    song_name: str
    line_results: list[LineCheckResult] = field(default_factory=list)
    issues: list[HealthIssue] = field(default_factory=list)
    skipped: str | None = None

    @property
    def mae_ms(self) -> float | None:
        errs = [r.start_err_ms for r in self.line_results if r.start_err_ms is not None]
        return round(sum(errs) / len(errs), 1) if errs else None

    @property
    def max_err_ms(self) -> float | None:
        errs = [r.start_err_ms for r in self.line_results if r.start_err_ms is not None]
        return round(max(errs), 1) if errs else None

    @property
    def passed(self) -> bool:
        if self.skipped:
            return True
        if any(not r.passed for r in self.line_results):
            return False
        counts = {
            "split_line": sum(1 for x in self.issues if x.code == "split_line"),
            "crammed_line": sum(1 for x in self.issues if x.code == "crammed_line"),
            "jagged_word": sum(1 for x in self.issues if x.code == "jagged_word"),
            "runaway_word": sum(1 for x in self.issues if x.code == "runaway_word"),
            "non_monotonic": sum(1 for x in self.issues if x.code == "non_monotonic"),
            "orphan_lead_word": sum(1 for x in self.issues if x.code == "orphan_lead_word"),
            "anchor_drift": sum(1 for x in self.issues if x.code == "anchor_drift"),
            "lead_in_backing": sum(1 for x in self.issues if x.code == "lead_in_backing"),
        }
        if counts["split_line"] > self.spec.max_split:
            return False
        if counts["crammed_line"] > self.spec.max_crammed:
            return False
        if self.spec.max_jagged is not None and counts["jagged_word"] > self.spec.max_jagged:
            return False
        if counts["runaway_word"] > self.spec.max_runaway:
            return False
        if counts["non_monotonic"] > self.spec.max_non_monotonic:
            return False
        if (
            self.spec.max_orphan_lead is not None
            and counts["orphan_lead_word"] > self.spec.max_orphan_lead
        ):
            return False
        if (
            self.spec.max_anchor_drift is not None
            and counts["anchor_drift"] > self.spec.max_anchor_drift
        ):
            return False
        return not (
            self.spec.max_lead_leaks is not None
            and counts["lead_in_backing"] > self.spec.max_lead_leaks
        )


# ---- Tier 1: Pure alignment invariants -------------------------------------------------


def _is_parenthetical_line(line: Line) -> bool:
    txt = line.text.strip()
    return txt.startswith("(") and txt.endswith(")")


def check_alignment(
    lines: list[Line],
    *,
    max_word_gap: float = 4.0,
    max_wps: float = 6.5,
    min_median_word_dur: float = 0.10,
    max_word_dur: float = 6.0,
) -> list[HealthIssue]:
    """Check aligned lines for split lines, word cramming, runaway words, and monotonicity."""
    issues: list[HealthIssue] = []
    prev_end = -1e9
    prev_line_end: float | None = None

    for i, line in enumerate(lines):
        timed = [w for w in line.words if w.start is not None and w.end is not None]
        if not timed:
            continue

        # Orphan lead word: line's first word snapped onto previous line's tail (gap <= 60ms)
        # leaving either a >=0.55s dead gap before word 2 or a crushed word 1 + stretched word 2.
        if prev_line_end is not None and len(timed) >= 2:
            w0, w1 = timed[0], timed[1]
            lead_gap = float(w0.start) - prev_line_end  # type: ignore[arg-type]
            mid_gap = float(w1.start) - float(w0.end)  # type: ignore[arg-type]
            w0_dur = float(w0.end) - float(w0.start)  # type: ignore[arg-type]
            w1_dur = float(w1.end) - float(w1.start)  # type: ignore[arg-type]
            if lead_gap <= 0.06 and (
                mid_gap >= 0.55 or (w0_dur <= 0.14 and w1_dur >= 1.35 and mid_gap <= 0.05)
            ):
                issues.append(
                    HealthIssue(
                        "orphan_lead_word",
                        i,
                        f"first word {w0.text!r} snapped onto previous line tail "
                        f"(gap {lead_gap * 1000:.0f}ms, next gap {mid_gap:.2f}s)",
                        severity="error",
                    )
                )

        # Monotonicity across lines & words.
        non_mono = False
        for w in timed:
            if w.start < prev_end - 1e-3 or w.end < w.start - 1e-3:  # type: ignore[operator]
                non_mono = True
            prev_end = max(prev_end, float(w.end))  # type: ignore[arg-type]
        if non_mono:
            issues.append(HealthIssue("non_monotonic", i, "timestamps go backwards"))
        prev_line_end = float(timed[-1].end)  # type: ignore[arg-type]

        # Split line: gap > max_word_gap between consecutive words in the same line.
        # Pure non-lexical vocalization lines ("Ohh, ohh, mah-mah-mah-mah, hm, hm")
        # legitimately span multi-second breath pauses across an outro vamp.
        eff_gap = (
            max(max_word_gap, 8.0)
            if all(is_nonlexical_word(w.text) for w in timed)
            else max_word_gap
        )
        gaps = [
            b.start - a.end  # type: ignore[operator]
            for a, b in zip(timed, timed[1:], strict=False)
            if b.start - a.end > eff_gap  # type: ignore[operator]
        ]
        if gaps:
            issues.append(
                HealthIssue("split_line", i, f"intra-line gap of {max(gaps):.1f}s (> {eff_gap}s)")
            )

        # Runaway single word (> max_word_dur; phrase-final melisma on >=2-word bar allowed up to 10s).
        for k_w, w in enumerate(timed):
            wd = float(w.end) - float(w.start)  # type: ignore[arg-type]
            cap_w = (
                max(max_word_dur, 10.0)
                if (len(timed) >= 2 and k_w == len(timed) - 1)
                else max_word_dur
            )
            if wd > cap_w + 1e-3:
                issues.append(
                    HealthIssue("runaway_word", i, f"single word spans {wd:.1f}s (> {cap_w}s)")
                )
                break

        # Jagged / collapsed single word (< 40 ms).
        shortest = min(w.end - w.start for w in timed)  # type: ignore[operator]
        if shortest < 0.04 - 1e-6:
            issues.append(
                HealthIssue(
                    "jagged_word", i, f"word compressed to {shortest * 1000:.0f}ms (< 40ms)"
                )
            )

        # Crammed line: >= 3 words compressed to impossible singing rate.
        if len(timed) >= 3:
            span = max(1e-3, timed[-1].end - timed[0].start)  # type: ignore[operator]
            wps = len(timed) / span
            med_dur = statistics.median(w.end - w.start for w in timed)  # type: ignore[operator]
            if wps > max_wps or med_dur < min_median_word_dur - 1e-6:
                issues.append(
                    HealthIssue(
                        "crammed_line",
                        i,
                        f"{len(timed)} words in {span:.2f}s ({wps:.1f} w/s, median {med_dur * 1000:.0f}ms)",
                    )
                )

        # Flat / unaligned fallback bar: linear character interpolation (conf=0.0) or robotic
        # uniform syllable spacing (`conf <= 0.35` or syllable-rate spread < 0.12).
        from deepcuts.stages.align.prosody import flat_fallback_reason

        fb_reason = flat_fallback_reason(line)
        if fb_reason is not None:
            issues.append(HealthIssue("flat_fallback_bar", i, fb_reason, severity="error"))

    # Anchor drift: if >=6 lines carry consistent LRC anchors (>=55% and >=5 lines within 1.5s of
    # median shift), flag any line that jumped >4.0s away from its expected shifted anchor, and
    # quarantine extreme (>6.5s) multi-line collapses as errors.
    anchored_pairs = [
        (i, float(ln.start) - float(ln.anchor))
        for i, ln in enumerate(lines)
        if ln.start is not None and ln.anchor is not None and not (i == 0 and ln.anchor < 5.0)
    ]
    if len(anchored_pairs) >= 6:
        deltas = [d for _, d in anchored_pairs]
        med_d = statistics.median(deltas)
        inliers = sum(1 for d in deltas if abs(d - med_d) <= 1.5)
        if inliers >= 5 and (inliers / len(deltas)) >= 0.55:
            for i, d in anchored_pairs:
                drift = d - med_d
                if abs(drift) > 4.0:
                    sev: Literal["error", "warn"] = "error" if abs(drift) > 6.5 else "warn"
                    issues.append(
                        HealthIssue(
                            "anchor_drift",
                            i,
                            f"line start drifted {drift:+.2f}s from LRC consensus ({med_d:+.2f}s)",
                            severity=sev,
                        )
                    )

    issues.extend(check_parallel_bars(lines))
    return issues


def check_parallel_bars(lines: list[Line]) -> list[HealthIssue]:
    """Tier-1 zero-label self-consistency check across repeated/parallel chorus or verse bars."""
    from deepcuts.stages.align.prosody import find_parallel_bar_mismatches

    return [
        HealthIssue("parallel_bar_mismatch", bad_li, detail, severity="warn")
        for bad_li, _ref_li, detail, _ref_durs in find_parallel_bar_mismatches(lines)
    ]


# ---- Tier 1: Stem-leakage detection ----------------------------------------------------


def detect_lead_routing_leaks(
    lines: list[Line],
    levels_per_line: list[tuple[float, float, float] | None],
    *,
    min_vocals_db: float = -45.0,
    lead_drop_db: float = 10.0,
    backing_close_db: float = 3.0,
) -> list[HealthIssue]:
    """Flag main lyric lines where the karaoke splitter routed the lead voice into backing.wav.

    `levels_per_line[i]` is `(vocals_db, lead_db, backing_db)` for line `i`, or None.
    """
    issues: list[HealthIssue] = []
    for i, (line, lv) in enumerate(zip(lines, levels_per_line, strict=True)):
        if lv is None or _is_parenthetical_line(line):
            continue
        voc_db, lead_db, back_db = lv
        if voc_db < min_vocals_db:
            continue
        if (voc_db - lead_db) >= lead_drop_db and (voc_db - back_db) <= backing_close_db:
            issues.append(
                HealthIssue(
                    "lead_in_backing",
                    i,
                    f"lead dropped {voc_db - lead_db:.1f} dB (vocals {voc_db:.1f}, lead {lead_db:.1f}, "
                    f"backing {back_db:.1f} dB) — try `--backing remove`",
                    severity="warn",
                )
            )
    return issues


def _mean_volume_db(audio_path: Path, start: float, end: float) -> float | None:
    if end - start < 0.05 or not audio_path.exists():
        return None
    proc = subprocess.run(
        [
            "ffmpeg", "-hide_banner",
            "-ss", f"{start:.3f}", "-to", f"{end:.3f}",
            "-i", str(audio_path),
            "-af", "volumedetect", "-f", "null", "-",
        ],
        capture_output=True,
        text=True,
    )  # fmt: skip
    m = MEAN_VOL_RE.search(proc.stderr)
    return float(m.group(1)) if m else None


def check_stem_leakage(stems: StemSet, lines: list[Line]) -> list[HealthIssue]:
    """Measure vocals/lead/backing RMS across each timed line and detect lead-in-backing leaks."""
    if stems.lead is None or stems.backing is None:
        return []
    if not (stems.vocals.exists() and stems.lead.exists() and stems.backing.exists()):
        return []
    levels: list[tuple[float, float, float] | None] = []
    for line in lines:
        if line.start is None or line.end is None or _is_parenthetical_line(line):
            levels.append(None)
            continue
        v = _mean_volume_db(stems.vocals, line.start, line.end)
        ld = _mean_volume_db(stems.lead, line.start, line.end)
        bk = _mean_volume_db(stems.backing, line.start, line.end)
        levels.append(
            (v, ld, bk) if (v is not None and ld is not None and bk is not None) else None
        )
    return detect_lead_routing_leaks(lines, levels)


# ---- Tier 3: Golden regression runner --------------------------------------------------


def load_golden_specs(eval_dir: Path) -> list[GoldenSpec]:
    if not eval_dir.exists():
        return []
    return [
        GoldenSpec.model_validate_json(p.read_text(encoding="utf-8"))
        for p in sorted(eval_dir.glob("*.json"))
    ]


def evaluate_song(song: SongDir, spec: GoldenSpec, *, check_stems: bool = True) -> EvalResult:
    """Evaluate a song's alignment.json (and optionally stems) against a GoldenSpec."""
    if not song.alignment_path.exists():
        return EvalResult(spec=spec, song_name=song.name, skipped="not aligned yet")
    aln = song.load_alignment()
    issues = check_alignment(aln.lines)
    if check_stems and song.stems_path.exists():
        stems = song.load_stems()
        # Only warn on lead-in-backing if karaoke.wav is actually different from instrumental.wav
        # (i.e. backing vocals are kept in the karaoke mix).
        if stems.karaoke.exists() and stems.instrumental.exists():
            issues.extend(check_stem_leakage(stems, aln.lines))
        if stems.vocals.exists():
            issues.extend(
                _check_song_uncovered_vocals(
                    stems.vocals, aln.lines, non_vocal_spans=aln.non_vocal_spans
                )
            )

    line_results: list[LineCheckResult] = []
    for gl in spec.lines:
        idx = gl.line - 1
        if idx < 0 or idx >= len(aln.lines):
            line_results.append(
                LineCheckResult(gl.line, gl.start, None, None, None, False, "line out of range")
            )
            continue
        ln = aln.lines[idx]
        if gl.text_contains and gl.text_contains.lower() not in ln.text.lower():
            line_results.append(
                LineCheckResult(
                    gl.line,
                    gl.start,
                    ln.start,
                    None,
                    None,
                    False,
                    f"text mismatch: expected {gl.text_contains!r}, got {ln.text!r}",
                )
            )
            continue
        if ln.start is None or ln.end is None:
            line_results.append(
                LineCheckResult(gl.line, gl.start, None, None, None, False, "untimed")
            )
            continue
        s_err = abs(ln.start - gl.start)
        e_err = abs(ln.end - gl.end) if gl.end is not None else None
        ok = s_err <= gl.tol and (e_err is None or e_err <= gl.tol)
        note = (
            ""
            if ok
            else f"Δstart={ln.start - gl.start:+.2f}s"
            + (f", Δend={ln.end - gl.end:+.2f}s" if gl.end is not None else "")
        )
        line_results.append(
            LineCheckResult(
                line=gl.line,
                expected_start=gl.start,
                actual_start=ln.start,
                start_err_ms=round(s_err * 1000, 1),
                end_err_ms=round(e_err * 1000, 1) if e_err is not None else None,
                passed=ok,
                note=note,
            )
        )
    return EvalResult(spec=spec, song_name=song.name, line_results=line_results, issues=issues)


def check_uncovered_vocals(
    lines: list[Line],
    active: list[bool],
    levels_db: list[float],
    frame_s: float,
    *,
    min_gap_s: float = 2.2,
    error_gap_s: float = 3.5,
    pad_s: float = 0.25,
    non_vocal_spans: list[tuple[float, float]] | None = None,
) -> list[HealthIssue]:
    """Flag loud sung vocal stretches (`>= min_gap_s`) that have zero aligned lyric words over them
    (e.g. an un-transcribed post-line ad-lib like 'yeah' or a missing outro verse).
    Sustained shining vocal bars `>= error_gap_s` default to blocking `severity="error"`.
    """
    n = min(len(active), len(levels_db))
    if n == 0 or frame_s <= 0 or not lines:
        return []
    ranked = sorted(levels_db[:n])
    loud = ranked[min(n - 1, int(0.96 * n))]
    loud_floor = max(-28.0, loud - 12.5)

    covered = [False] * n
    pad_f = max(1, int(round(pad_s / frame_s)))
    for b0, b1 in non_vocal_spans or []:
        f0 = max(0, int(float(b0) / frame_s) - pad_f)
        f1 = min(n, int(round(float(b1) / frame_s)) + pad_f)
        for f in range(f0, f1):
            covered[f] = True
    timed_lines = [
        (i, ln.start, ln.end)
        for i, ln in enumerate(lines)
        if ln.start is not None and ln.end is not None
    ]
    for ln in lines:
        word_spans = [
            (float(w.start), float(w.end))
            for w in ln.words
            if w.start is not None and w.end is not None
        ]
        spans = (
            word_spans
            if word_spans
            else (
                [(float(ln.start), float(ln.end))]
                if ln.start is not None and ln.end is not None
                else []
            )
        )
        for s, e in spans:
            f0 = max(0, int(s / frame_s) - pad_f)
            f1 = min(n, int(round(e / frame_s)) + pad_f)
            for f in range(f0, f1):
                covered[f] = True

    max_dip = max(1, int(round(0.20 / frame_s)))
    issues: list[HealthIssue] = []
    f = 0
    while f < n:
        if covered[f] or not (active[f] and levels_db[f] >= loud_floor):
            f += 1
            continue
        run_start = f
        last_good = f
        dip = 0
        f += 1
        while f < n and not covered[f]:
            if active[f] and levels_db[f] >= loud_floor:
                last_good = f
                dip = 0
            else:
                dip += 1
                if dip > max_dip:
                    break
            f += 1
        dur = (last_good - run_start + 1) * frame_s
        if dur >= min_gap_s:
            t0 = run_start * frame_s
            t1 = (last_good + 1) * frame_s
            nearest_idx = (
                min(
                    timed_lines,
                    key=lambda item: min(abs(float(item[1]) - t0), abs(float(item[2]) - t0)),
                )[0]  # type: ignore[arg-type]
                if timed_lines
                else 0
            )
            sev: Literal["error", "warn"] = "error" if dur >= error_gap_s else "warn"
            issues.append(
                HealthIssue(
                    "uncovered_vocals",
                    nearest_idx,
                    f"{dur:.1f}s of unaligned singing at {t0:.1f}–{t1:.1f}s (missing ad-lib or verse?)",
                    severity=sev,
                )
            )
    return issues


def find_uncovered_vocal_windows(
    vocals_wav: Path,
    lines: list[Line],
    *,
    min_gap_s: float = 2.3,
    merge_within_s: float = 0.35,
    max_window_s: float = 10.0,
    non_vocal_spans: list[tuple[float, float]] | None = None,
) -> list[tuple[float, float, str, str]]:
    """Return per-island `(t0, t1, prev_line_text, next_line_text)` windows of loud uncovered singing
    (splitting multi-phrase `> max_window_s` stretches at local energy troughs) for targeted 2nd-pass
    Gemini verification.
    """
    from deepcuts.stages.align.islands import extract_vocal_features

    feats = extract_vocal_features(vocals_wav, use_vad=False, use_f0=False)
    raw_issues = check_uncovered_vocals(
        lines,
        feats.active,
        feats.levels_db,
        feats.frame_s,
        min_gap_s=min_gap_s,
        non_vocal_spans=non_vocal_spans,
    )
    spans: list[tuple[float, float]] = []
    for iss in raw_issues:
        m = re.search(r"at (\d+(?:\.\d+)?)–(\d+(?:\.\d+)?)s", iss.detail)
        if m:
            spans.append((float(m.group(1)), float(m.group(2))))

    # Also include >=2.0s post-silence pre-line vocal lags where an unlabelled phrase preceded line i.
    onset_issues = check_late_line_onsets(lines, feats.active, feats.levels_db, feats.frame_s)
    for iss in onset_issues:
        m = re.search(r"\((\d+(?:\.\d+)?)s vs (\d+(?:\.\d+)?)s\)", iss.detail)
        if m:
            a, b = float(m.group(1)), float(m.group(2))
            if b - a >= 2.0:
                spans.append((a, b))

    if not spans:
        return []
    spans.sort()
    merged: list[tuple[float, float]] = [spans[0]]
    for s, e in spans[1:]:
        ps, pe = merged[-1]
        if s <= pe + merge_within_s and (max(pe, e) - ps) <= max_window_s:
            merged[-1] = (ps, max(pe, e))
        else:
            merged.append((s, e))

    # Split any continuous >max_window_s vocal pad at its deepest local dB dip every ~7-9s
    split_spans: list[tuple[float, float]] = []
    n_f = len(feats.levels_db)
    for s, e in merged:
        cur = s
        while e - cur > max_window_s + 1.0:
            lo_f = max(0, int((cur + 5.0) / feats.frame_s))
            hi_f = min(n_f, int((cur + max_window_s) / feats.frame_s))
            if hi_f > lo_f + 2:
                dip_f = min(range(lo_f, hi_f), key=lambda f: feats.levels_db[f])
                cut = round(dip_f * feats.frame_s, 2)
            else:
                cut = round(cur + 7.5, 2)
            split_spans.append((cur, cut))
            cur = round(cut + 0.05, 2)
        split_spans.append((cur, e))

    timed_lines = [
        (float(ln.start), float(ln.end), ln.text)
        for ln in lines
        if ln.start is not None and ln.end is not None
    ]
    out: list[tuple[float, float, str, str]] = []
    for s, e in split_spans:
        prev_txt = ""
        nxt_txt = ""
        for ls, le, txt in timed_lines:
            if le <= s + 0.4:
                prev_txt = txt
            elif ls >= e - 0.4 and not nxt_txt:
                nxt_txt = txt
        out.append((round(s, 2), round(e, 2), prev_txt, nxt_txt))
    return out


def _check_song_uncovered_vocals(
    vocals_wav: Path,
    lines: list[Line],
    *,
    non_vocal_spans: list[tuple[float, float]] | None = None,
) -> list[HealthIssue]:
    from deepcuts.stages.align.islands import extract_vocal_features

    feats = extract_vocal_features(vocals_wav, use_vad=False, use_f0=False)
    issues = check_uncovered_vocals(
        lines,
        feats.active,
        feats.levels_db,
        feats.frame_s,
        non_vocal_spans=non_vocal_spans,
    )
    issues.extend(check_late_line_onsets(lines, feats.active, feats.levels_db, feats.frame_s))
    issues.extend(check_prosody_and_cutoffs(lines, feats.active, feats.levels_db, feats.frame_s))
    return issues


def check_prosody_and_cutoffs(
    lines: list[Line],
    active: list[bool],
    levels_db: list[float],
    frame_s: float,
) -> list[HealthIssue]:
    """Tier-2 zero-label intra-bar prosody, reverb-tail word, & pre-breath early-cutoff eval."""
    from deepcuts.stages.align.prosody import (
        detect_early_line_cutoffs,
        line_prosody_defects,
        vocal_floors,
    )

    n = min(len(active), len(levels_db))
    if n == 0 or frame_s <= 0 or not lines:
        return []
    lf, bf = vocal_floors(levels_db[:n])
    issues: list[HealthIssue] = []
    for i, ln in enumerate(lines):
        for code, detail in line_prosody_defects(
            ln.words, active, levels_db, frame_s, loud_floor=lf, breath_floor=bf
        ):
            sev: Literal["error", "warn"] = "warn"
            if code == "intra_voiced_hole":
                m_loud = re.search(r"\((\d+(?:\.\d+)?)s loud singing\)", detail)
                if m_loud and float(m_loud.group(1)) >= 1.0:
                    sev = "error"
            issues.append(HealthIssue(code, i, detail, severity=sev))  # type: ignore[arg-type]
    for li, _tail_end, detail in detect_early_line_cutoffs(lines, active, levels_db, frame_s):
        issues.append(HealthIssue("early_line_cutoff", li, detail, severity="error"))
    return issues


def check_late_line_onsets(
    lines: list[Line],
    active: list[bool],
    levels_db: list[float],
    frame_s: float,
    *,
    min_silence_s: float = 0.22,
    warn_lag_s: float = 0.35,
    error_lag_s: float = 0.65,
) -> list[HealthIssue]:
    """Tier-2 zero-label acoustic onset check: catches both post-silence/breath entrance lags AND
    amputated legato pickups where >=0.55s of loud singing sits uncovered right before `line.start`.
    """
    n = min(len(active), len(levels_db))
    if n == 0 or frame_s <= 0 or not lines:
        return []
    ranked = sorted(levels_db[:n])
    loud = ranked[min(n - 1, int(0.95 * n))]
    loud_floor = max(-30.0, loud - 14.0)
    breath_floor = loud_floor - 7.5
    min_sil_f = max(1, int(round(min_silence_s / frame_s)))
    min_burst_f = max(1, int(round(0.14 / frame_s)))

    issues: list[HealthIssue] = []
    prev_end = 0.0
    for i, ln in enumerate(lines):
        timed = [w for w in ln.words if w.timed]
        if not timed:
            continue
        s0 = float(timed[0].start)  # type: ignore[arg-type]
        e_last = float(timed[-1].end)  # type: ignore[arg-type]
        if all(is_nonlexical_word(w.text) for w in timed):
            prev_end = max(prev_end, e_last)
            continue

        f_prev = max(0, int(round(prev_end / frame_s)))
        f_cur = min(n, int(s0 / frame_s))
        flagged = False
        if f_cur - f_prev >= min_sil_f + min_burst_f:
            # 1) Post-silence or breath-dip entrance lag
            sil_end_f: int | None = None
            f = f_prev
            while f < f_cur:
                is_quiet = (not active[f]) or (levels_db[f] < breath_floor)
                if not is_quiet:
                    f += 1
                    continue
                r0 = f
                while f < f_cur and ((not active[f]) or (levels_db[f] < breath_floor)):
                    f += 1
                if f - r0 >= min_sil_f:
                    sil_end_f = f
            if sil_end_f is not None:
                run = 0
                attack_f: int | None = None
                for f in range(sil_end_f, f_cur):
                    if active[f] and levels_db[f] >= loud_floor:
                        run += 1
                        if run >= min_burst_f:
                            attack_f = f - run + 1
                            break
                    else:
                        run = 0
                if attack_f is not None:
                    t_attack = attack_f * frame_s
                    lag = s0 - t_attack
                    if lag >= warn_lag_s:
                        sev: Literal["error", "warn"] = "error" if lag >= error_lag_s else "warn"
                        issues.append(
                            HealthIssue(
                                "late_line_onset",
                                i,
                                f"line starts {lag:.2f}s after vocal entrance ({t_attack:.2f}s vs {s0:.2f}s)",
                                severity=sev,
                            )
                        )
                        flagged = True

        # 2) Uncovered pre-line legato singing between prev_end and s0 (e.g. chopped pickup beat)
        if not flagged and s0 - prev_end >= 0.55 and s0 - prev_end <= 2.4:
            f_lo = max(0, int((prev_end + 0.12) / frame_s))
            f_hi = min(n, int((s0 - 0.06) / frame_s))
            loud_dur = (
                sum(1 for f in range(f_lo, f_hi) if active[f] and levels_db[f] >= loud_floor)
                * frame_s
            )
            if loud_dur >= 0.50:
                sev = "error" if loud_dur >= 0.80 else "warn"
                issues.append(
                    HealthIssue(
                        "late_line_onset",
                        i,
                        f"{loud_dur:.2f}s of uncovered singing between prev line ({prev_end:.2f}s) and line start ({s0:.2f}s)",
                        severity=sev,
                    )
                )
        prev_end = max(prev_end, e_last)
    return issues


def _word_error_rate(ref_words: list[str], hyp_words: list[str]) -> float:
    if not ref_words:
        return 0.0
    r = [re.sub(r"[^a-z0-9']", "", w.lower()) for w in ref_words]
    h = [re.sub(r"[^a-z0-9']", "", w.lower()) for w in hyp_words]
    r = [w for w in r if w]
    h = [w for w in h if w]
    if not r:
        return 0.0
    dp = list(range(len(h) + 1))
    for i, rw in enumerate(r, start=1):
        prev = dp[0]
        dp[0] = i
        for j, hw in enumerate(h, start=1):
            cur = dp[j]
            cost = 0 if rw == hw else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return dp[-1] / len(r)


def check_crop_wer(
    vocals_wav: Path,
    lines: list[Line],
    *,
    transcribe_fn=None,
    max_wer: float = 0.55,
    pad_before_s: float = 0.08,
    pad_after_s: float = 0.12,
) -> list[HealthIssue]:
    """Implicit Crop-WER eval (used in Qwen3 / Whisper alignment benchmarks): crop `vocals_wav`
    strictly to each line's predicted `[start, end]`, transcribe the crop, and flag lines whose
    chopped/shifted window misses the expected words (`WER > max_wer`).
    """
    import tempfile

    if transcribe_fn is None:
        try:
            from faster_whisper import WhisperModel

            wm = WhisperModel("base", device="cpu", compute_type="int8")

            def _default_tx(wav_p: Path) -> str:
                segs, _ = wm.transcribe(str(wav_p), beam_size=1, vad_filter=False)
                return " ".join(s.text for s in segs)

            transcribe_fn = _default_tx
        except ImportError:
            return []

    issues: list[HealthIssue] = []
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        for i, ln in enumerate(lines):
            timed = [w for w in ln.words if w.timed]
            if len(timed) < 3 or all(is_nonlexical_word(w.text) for w in timed):
                continue
            s0 = max(0.0, float(timed[0].start) - pad_before_s)  # type: ignore[arg-type]
            e1 = float(timed[-1].end) + pad_after_s  # type: ignore[arg-type]
            if e1 - s0 < 0.35:
                continue
            crop_p = tmp / f"line_{i}.wav"
            subprocess.run(
                [
                    "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                    "-ss", f"{s0:.3f}", "-to", f"{e1:.3f}",
                    "-i", str(vocals_wav), "-ac", "1", "-ar", "16000", str(crop_p),
                ],
                check=True,
            )  # fmt: skip
            hyp_text = str(transcribe_fn(crop_p) or "")
            ref_words = [w.text for w in timed]
            wer = _word_error_rate(ref_words, hyp_text.split())
            if wer > max_wer:
                issues.append(
                    HealthIssue(
                        "crop_wer_mismatch",
                        i,
                        f"cropped line audio WER={wer:.0%} ({hyp_text.strip()!r} vs {' '.join(ref_words)!r})",
                        severity="warn",
                    )
                )
    return issues


@dataclass(frozen=True)
class MirexAlignmentMetrics:
    """Standard MIREX / Jamendo lyrics-to-audio alignment benchmark metrics."""

    median_ae_ms: float
    mean_ae_ms: float
    pco_100ms: float
    pco_200ms: float
    pco_300ms: float
    count: int


def score_mirex_onsets(
    pred_onsets_s: list[float],
    gt_onsets_s: list[float],
) -> MirexAlignmentMetrics:
    """Compute MIREX Median/Mean Absolute Error (ms) and % Correct Onsets @ 100/200/300ms."""
    pairs = list(zip(pred_onsets_s, gt_onsets_s, strict=True))
    if not pairs:
        return MirexAlignmentMetrics(0.0, 0.0, 100.0, 100.0, 100.0, 0)
    errs_ms = [abs(float(p) - float(g)) * 1000.0 for p, g in pairs]
    n = len(errs_ms)
    return MirexAlignmentMetrics(
        median_ae_ms=round(float(statistics.median(errs_ms)), 1),
        mean_ae_ms=round(sum(errs_ms) / n, 1),
        pco_100ms=round(100.0 * sum(1 for e in errs_ms if e <= 100.0) / n, 1),
        pco_200ms=round(100.0 * sum(1 for e in errs_ms if e <= 200.0) / n, 1),
        pco_300ms=round(100.0 * sum(1 for e in errs_ms if e <= 300.0) / n, 1),
        count=n,
    )


def ready_for_publish(lines: list[Line]) -> tuple[bool, list[HealthIssue]]:
    """Catalogue quality gate: returns `(ok, blocking_issues)` so automated batch imports never
    publish a track with split lines, crammed lines, jagged (<40ms) words, runaway (>6s) words,
    or non-monotonic timestamps without flagging it for review.
    """
    issues = check_alignment(lines)
    blocking = [x for x in issues if x.severity == "error"]
    return len(blocking) == 0, blocking


@dataclass
class WordClipMetrics:
    onset_mae_ms: float
    onset_p90_ms: float
    offset_mae_ms: float
    max_legato_freeze_s: float
    legato_stutter_gaps: int
    jagged_words: int
    word_count: int


def score_word_clip(
    lines: list[Line],
    clip_spec: dict,
    active: list[bool],
    frame_s: float,
) -> WordClipMetrics:
    """Score aligned `lines` (0-indexed matching `clip_spec['lines']`) against exact word truth."""
    onset_errs: list[float] = []
    offset_errs: list[float] = []
    max_freeze = 0.0
    stutters = 0
    jagged = 0
    n = len(active)

    for entry in clip_spec["lines"]:
        li = int(entry["line"]) - 1
        gt_words = entry["words"]
        pred_words = lines[li].words
        for (gt_txt, gs, ge), pw in zip(gt_words, pred_words, strict=True):
            assert pw.start is not None and pw.end is not None, f"untimed word {gt_txt}"
            onset_errs.append(abs(pw.start - float(gs)) * 1000.0)
            offset_errs.append(abs(pw.end - float(ge)) * 1000.0)
            if (pw.end - pw.start) < 0.06 - 1e-6:
                jagged += 1

        # Measure unintended intra-line freezes and wipe stutters during continuous active singing.
        for a, b in zip(pred_words, pred_words[1:], strict=False):
            if a.end is None or b.start is None:
                continue
            gap = b.start - a.end
            if gap <= 0.02:
                continue
            f0 = max(0, int(a.end / frame_s))
            f1 = min(n, max(f0 + 1, int(round(b.start / frame_s))))
            act_ratio = sum(1 for f in range(f0, f1) if active[f]) / max(1, f1 - f0)
            if act_ratio >= 0.75:
                max_freeze = max(max_freeze, gap)
                if gap >= 0.05:
                    stutters += 1

    ranked = sorted(onset_errs)
    p90 = ranked[min(len(ranked) - 1, int(0.9 * len(ranked)))] if ranked else 0.0
    return WordClipMetrics(
        onset_mae_ms=round(sum(onset_errs) / max(1, len(onset_errs)), 1),
        onset_p90_ms=round(p90, 1),
        offset_mae_ms=round(sum(offset_errs) / max(1, len(offset_errs)), 1),
        max_legato_freeze_s=round(max_freeze, 2),
        legato_stutter_gaps=stutters,
        jagged_words=jagged,
        word_count=len(onset_errs),
    )
