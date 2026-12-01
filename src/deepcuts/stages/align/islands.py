"""Stage 1: Neural vocal-island segmentation and F0/onset feature extraction.

Instead of feeding a 9-minute track full of instrumentals into a forced aligner, we detect the
contiguous *vocal islands* where someone is actually singing by fusing:
  1. stem energy (relative to the 95th-percentile loud level, with a hard bleed floor),
  2. neural voice activity detection (Silero VAD, when installed), and
  3. vocal fundamental-frequency (F0) voicing (SwiftF0, when installed).

Why fuse VAD + F0? Singing has sustained high vowels where speech-trained VAD can dip (F0 catches
them) and unvoiced consonants where F0 drops (VAD catches them), while instrumental bleed
(cymbals, distorted guitars, synth pads) fails both.

All segmentation and timeline-compression math is pure Python so it is unit-tested without torch.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import BaseModel

log = logging.getLogger(__name__)


class Island(BaseModel):
    """A contiguous region of singing in the vocal/lead stem (real-audio seconds)."""

    start: float
    end: float
    peak_db: float = -60.0
    voiced_ratio: float = 0.0
    vad_mean: float = 0.0

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


@dataclass
class VocalFeatures:
    """Per-frame acoustic features extracted from the alignment stem."""

    frame_s: float
    duration: float
    levels_db: list[float]
    vad_probs: list[float]
    f0_voiced: list[bool]
    onset_strength: list[float]
    active: list[bool]
    has_vad: bool = False
    has_f0: bool = False


@dataclass(frozen=True)
class _Segment:
    island_idx: int
    real_start: float
    real_end: float
    comp_start: float
    comp_end: float


@dataclass
class TimelineMap:
    """Bijective map between real song time and an active-only compressed timeline.

    Concatenating only the vocal islands (separated by `gap_s` of silence) removes long
    instrumentals completely before alignment, while preserving exact real-time recovery.
    """

    islands: list[Island]
    gap_s: float = 0.4
    _segments: list[_Segment] = field(init=False, default_factory=list)

    def __post_init__(self) -> None:
        cursor = 0.0
        segs: list[_Segment] = []
        for idx, isl in enumerate(self.islands):
            if idx > 0:
                cursor += self.gap_s
            dur = isl.duration
            segs.append(_Segment(idx, isl.start, isl.end, cursor, cursor + dur))
            cursor += dur
        self._segments = segs

    @property
    def compressed_duration(self) -> float:
        return self._segments[-1].comp_end if self._segments else 0.0

    @property
    def segments(self) -> list[_Segment]:
        return list(self._segments)

    def to_real(self, comp_t: float) -> float:
        """Map a timestamp on the compressed timeline back to real song seconds."""
        if not self._segments:
            return max(0.0, comp_t)
        for seg in self._segments:
            if comp_t <= seg.comp_end:
                offset = max(0.0, comp_t - seg.comp_start)
                return min(seg.real_end, seg.real_start + offset)
        return self._segments[-1].real_end

    def to_compressed(self, real_t: float) -> float:
        """Map a real song timestamp onto the compressed timeline (clamped to nearest island)."""
        if not self._segments:
            return max(0.0, real_t)
        for seg in self._segments:
            if real_t <= seg.real_end:
                offset = max(0.0, real_t - seg.real_start)
                return min(seg.comp_end, seg.comp_start + offset)
        return self._segments[-1].comp_end

    def island_for_real(self, real_t: float) -> int | None:
        for seg in self._segments:
            if seg.real_start <= real_t <= seg.real_end:
                return seg.island_idx
        return None


def fuse_activity(
    levels_db: list[float],
    vad_probs: list[float] | None = None,
    f0_voiced: list[bool] | None = None,
    *,
    rel_db: float = 35.0,
    floor_db: float = -55.0,
    vad_threshold: float = 0.35,
    hangover: int = 4,
) -> list[bool]:
    """Fuse energy, neural VAD, and vocal F0 voicing into a clean per-frame singing mask."""
    n = len(levels_db)
    if n == 0:
        return []
    ranked = sorted(levels_db)
    # Use the 98th percentile so sparse songs (85%+ instrumental) still calibrate to vocal loudness.
    loud = ranked[min(n - 1, math.floor(0.98 * n))]
    threshold = max(floor_db, loud - rel_db)

    has_vad = vad_probs is not None and len(vad_probs) == n
    has_f0 = f0_voiced is not None and len(f0_voiced) == n

    raw: list[bool] = [False] * n
    for i, db in enumerate(levels_db):
        if db <= threshold:
            continue
        if has_vad and has_f0:
            raw[i] = vad_probs[i] >= vad_threshold or f0_voiced[i]  # type: ignore[index]
        elif has_vad:
            raw[i] = vad_probs[i] >= vad_threshold  # type: ignore[index]
        elif has_f0:
            raw[i] = f0_voiced[i]  # type: ignore[index]
        else:
            raw[i] = True

    if hangover <= 0:
        return raw
    out = [False] * n
    last_active = -(10**9)
    for i, a in enumerate(raw):
        if a:
            last_active = i
        out[i] = i - last_active <= hangover
    next_active = 10**9
    for i in range(n - 1, -1, -1):
        if raw[i]:
            next_active = i
        out[i] = out[i] or next_active - i <= hangover
    return out


def _split_long_run(
    start_f: int,
    end_f: int,
    levels_db: list[float],
    f0_voiced: list[bool],
    max_frames: int,
    min_frames: int,
) -> list[tuple[int, int]]:
    """Recursively split an overly long vocal run at its quietest unvoiced dip."""
    if end_f - start_f <= max_frames:
        return [(start_f, end_f)]
    lo = start_f + max(min_frames, (end_f - start_f) // 4)
    hi = end_f - max(min_frames, (end_f - start_f) // 4)
    if lo >= hi:
        mid = (start_f + end_f) // 2
        return [(start_f, mid), (mid, end_f)]
    # Prefer unvoiced frames, then lowest energy, then closest to the midpoint.
    mid = (start_f + end_f) / 2.0
    best_f = min(
        range(lo, hi),
        key=lambda f: (
            1 if (f < len(f0_voiced) and f0_voiced[f]) else 0,
            levels_db[f],
            abs(f - mid) * 1e-4,
        ),
    )
    return _split_long_run(
        start_f, best_f, levels_db, f0_voiced, max_frames, min_frames
    ) + _split_long_run(best_f, end_f, levels_db, f0_voiced, max_frames, min_frames)


def detect_islands(
    active: list[bool],
    levels_db: list[float],
    vad_probs: list[float] | None,
    f0_voiced: list[bool] | None,
    frame_s: float,
    *,
    min_blip: float = 0.12,
    merge_gap: float = 1.2,
    min_dur: float = 0.25,
    pad: float = 0.15,
    max_island_dur: float = 45.0,
) -> list[Island]:
    """Turn a per-frame activity mask into clean, padded, bounded vocal islands."""
    n = len(active)
    if n == 0:
        return []
    duration = n * frame_s
    vad = vad_probs if vad_probs is not None and len(vad_probs) == n else [0.0] * n
    f0 = f0_voiced if f0_voiced is not None and len(f0_voiced) == n else [False] * n

    # 1. Extract raw True runs and drop tiny isolated bleed blips (< min_blip).
    min_blip_f = max(1, round(min_blip / frame_s))
    runs: list[tuple[int, int]] = []
    i = 0
    while i < n:
        if not active[i]:
            i += 1
            continue
        j = i
        while j < n and active[j]:
            j += 1
        if j - i >= min_blip_f:
            runs.append((i, j))
        i = j

    if not runs:
        return []

    # 2. Merge runs separated by brief singing pauses (<= merge_gap).
    merge_f = max(0, round(merge_gap / frame_s))
    merged: list[tuple[int, int]] = [runs[0]]
    for a, b in runs[1:]:
        pa, pb = merged[-1]
        if a - pb <= merge_f:
            merged[-1] = (pa, b)
        else:
            merged.append((a, b))

    # 3. Drop remaining runs shorter than min_dur, and split very long runs.
    min_dur_f = max(1, round(min_dur / frame_s))
    max_f = max(min_dur_f * 2, round(max_island_dur / frame_s))
    bounded: list[tuple[int, int]] = []
    for a, b in merged:
        if b - a < min_dur_f:
            continue
        bounded.extend(_split_long_run(a, b, levels_db, f0, max_f, min_dur_f))

    # 4. Build Island models with symmetric edge padding (clamped so neighbours don't overlap).
    islands: list[Island] = []
    for idx, (a, b) in enumerate(bounded):
        raw_s = a * frame_s
        raw_e = b * frame_s
        prev_e = bounded[idx - 1][1] * frame_s if idx > 0 else 0.0
        next_s = bounded[idx + 1][0] * frame_s if idx + 1 < len(bounded) else duration
        # Never pad past the midpoint between neighbouring islands.
        s = max(0.0, raw_s - pad, (prev_e + raw_s) / 2.0 if idx > 0 else 0.0)
        e = min(
            duration, raw_e + pad, (raw_e + next_s) / 2.0 if idx + 1 < len(bounded) else duration
        )
        seg_levels = levels_db[a:b]
        seg_f0 = f0[a:b]
        seg_vad = vad[a:b]
        islands.append(
            Island(
                start=round(s, 3),
                end=round(e, 3),
                peak_db=round(max(seg_levels) if seg_levels else -60.0, 2),
                voiced_ratio=round(sum(seg_f0) / len(seg_f0), 3) if seg_f0 else 0.0,
                vad_mean=round(sum(seg_vad) / len(seg_vad), 3) if seg_vad else 0.0,
            )
        )
    return islands


def compute_onset_strength(levels_db: list[float], floor_db: float = -60.0) -> list[float]:
    """Positive half-wave rectified energy flux (0..1) for snapping word starts to vocal onsets."""
    n = len(levels_db)
    if n == 0:
        return []
    clipped = [max(floor_db, db) for db in levels_db]
    flux = [0.0] + [max(0.0, clipped[i] - clipped[i - 1]) for i in range(1, n)]
    peak = max(flux) if flux else 0.0
    if peak <= 1e-6:
        return [0.0] * n
    return [v / peak for v in flux]


# ---- Audio / ML feature extraction (lazy imports) --------------------------------------


def _load_mono_16k(audio_path: Path) -> tuple[list[float], int]:
    """Load an audio file as 16 kHz mono float samples in [-1, 1]."""
    import array
    import subprocess

    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error",
        "-i", str(audio_path),
        "-ac", "1", "-ar", "16000", "-f", "f32le", "pipe:1",
    ]  # fmt: skip
    proc = subprocess.run(cmd, capture_output=True, check=True)
    samples = array.array("f")
    samples.frombytes(proc.stdout)
    return list(samples), 16000


def _silero_vad_probs(audio_path: Path, n_frames: int, frame_s: float) -> list[float] | None:
    """Per-frame Silero VAD speech probabilities, or None if silero-vad isn't installed."""
    try:
        from silero_vad import get_speech_timestamps, load_silero_vad, read_audio
    except ImportError:
        log.debug("silero-vad not installed; skipping neural VAD")
        return None
    try:
        model = load_silero_vad()
        wav = read_audio(str(audio_path), sampling_rate=16000)
        stamps = get_speech_timestamps(
            wav,
            model,
            sampling_rate=16000,
            threshold=0.30,
            min_speech_duration_ms=100,
            min_silence_duration_ms=150,
            return_seconds=True,
        )
    except Exception as exc:
        log.debug("silero-vad failed (%s); falling back", exc)
        return None
    probs = [0.0] * n_frames
    for seg in stamps:
        a = max(0, int(seg["start"] / frame_s))
        b = min(n_frames, int(math.ceil(seg["end"] / frame_s)))
        for f in range(a, b):
            probs[f] = 1.0
    return probs


def _swift_f0_voicing(audio_path: Path, n_frames: int, frame_s: float) -> list[bool] | None:
    """Per-frame vocal F0 voicing via SwiftF0, or None if swift-f0 isn't installed."""
    try:
        from swift_f0 import SwiftF0
    except ImportError:
        log.debug("swift-f0 not installed; skipping neural F0 voicing")
        return None
    try:
        detector = SwiftF0()
        res = detector.detect_file(str(audio_path))
    except Exception as exc:
        log.debug("swift-f0 failed (%s); falling back", exc)
        return None
    voiced = [False] * n_frames
    timestamps = getattr(res, "timestamps", ())
    flags = getattr(res, "voicing", ())
    for t, v in zip(timestamps, flags, strict=False):
        if not v:
            continue
        f = int(float(t) / frame_s)
        if 0 <= f < n_frames:
            voiced[f] = True
    return voiced


def extract_vocal_features(
    audio_path: Path,
    *,
    frame_s: float = 0.02,
    rel_db: float = 35.0,
    floor_db: float = -55.0,
    hangover_s: float = 0.08,
    use_vad: bool = True,
    use_f0: bool = True,
) -> VocalFeatures:
    """Extract RMS levels, neural VAD, vocal F0 voicing, and onset strength from a stem."""
    samples, sr = _load_mono_16k(audio_path)
    hop = max(1, round(sr * frame_s))
    n_frames = max(1, math.ceil(len(samples) / hop))
    duration = len(samples) / sr

    levels_db: list[float] = []
    for f in range(n_frames):
        chunk = samples[f * hop : (f + 1) * hop]
        if not chunk:
            levels_db.append(-100.0)
            continue
        mean_sq = sum(x * x for x in chunk) / len(chunk)
        levels_db.append(10.0 * math.log10(mean_sq + 1e-10))

    vad_probs = _silero_vad_probs(audio_path, n_frames, frame_s) if use_vad else None
    f0_voiced = _swift_f0_voicing(audio_path, n_frames, frame_s) if use_f0 else None

    hangover = max(0, round(hangover_s / frame_s))
    active = fuse_activity(
        levels_db,
        vad_probs,
        f0_voiced,
        rel_db=rel_db,
        floor_db=floor_db,
        hangover=hangover,
    )
    onset_strength = compute_onset_strength(levels_db, floor_db=floor_db)
    log.debug(
        "vocal features: %d/%d frames active (vad=%s, f0=%s)",
        sum(active),
        n_frames,
        vad_probs is not None,
        f0_voiced is not None,
    )
    return VocalFeatures(
        frame_s=frame_s,
        duration=duration,
        levels_db=levels_db,
        vad_probs=vad_probs if vad_probs is not None else [0.0] * n_frames,
        f0_voiced=f0_voiced if f0_voiced is not None else [False] * n_frames,
        onset_strength=onset_strength,
        active=active,
        has_vad=vad_probs is not None,
        has_f0=f0_voiced is not None,
    )
