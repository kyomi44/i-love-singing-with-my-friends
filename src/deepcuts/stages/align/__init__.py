"""Alignment stage: lyrics + vocal stem -> word-level timings."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

from deepcuts.config import AlignConfig, Config
from deepcuts.models import Alignment, Line, Lyrics, SongMeta, StemSet
from deepcuts.stages.align.postprocess import finalize


class Aligner(Protocol):
    name: str

    def align(
        self, audio: Path, lines: list[Line], language: str, strategy: str
    ) -> tuple[list[Line], float | None]: ...


def resolve_device(pref: str) -> str:
    if pref != "auto":
        return pref
    try:
        import torch
    except ImportError:
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"


def get_aligner(cfg: AlignConfig, device: str) -> Aligner:
    if cfg.aligner == "qwen3":
        from deepcuts.stages.align.qwen3 import Qwen3Aligner

        return Qwen3Aligner(cfg, device)
    if cfg.aligner == "whisperx":
        from deepcuts.stages.align.whisperx_aligner import WhisperXAligner

        return WhisperXAligner(cfg, device)
    from deepcuts.stages.align.ctc import CtcAligner

    return CtcAligner(cfg, device)


def _lead_gutted_by_backing(stems: StemSet) -> bool:
    """True when the karaoke lead/backing splitter routed substantial vocal energy into
    backing.wav (common on reverbed ballads, shoegaze, and group harmonies). Aligning on
    a gutted lead.wav misses soft breathy onsets by 0.4-2.0s; fall back to full vocals.wav.
    """
    if not stems.lead or not stems.backing or not stems.backing.exists():
        return False
    try:
        from deepcuts.evals import _mean_volume_db

        lead_db = _mean_volume_db(stems.lead, 0.0, 9999.0)
        back_db = _mean_volume_db(stems.backing, 0.0, 9999.0)
        if lead_db is None or back_db is None:
            return False
        return back_db >= lead_db - 4.0 and back_db > -45.0
    except Exception:
        return False


def alignment_stem(stems: StemSet, cfg: AlignConfig) -> Path:
    if cfg.stem == "lead" and stems.lead and not _lead_gutted_by_backing(stems):
        return stems.lead
    return stems.vocals


def run_alignment(meta: SongMeta, lyrics: Lyrics, stems: StemSet, cfg: Config) -> Alignment:
    stem = alignment_stem(stems, cfg.align)
    strategy = cfg.align.strategy
    if strategy not in ("global", "islands") and not lyrics.synced:
        strategy = "global"

    def _run_with(target: str) -> tuple[list[Line], float | None, str]:
        if target == "modal":
            from deepcuts.remote.client import RemoteAligner

            al: Aligner = RemoteAligner(cfg)
        elif target in ("worker", "gcp"):
            from deepcuts.remote.http_worker import HttpWorkerAligner

            al = HttpWorkerAligner(cfg, target=target)
        else:
            al = get_aligner(cfg.align, resolve_device(cfg.align.device))
        res_lines, res_off = al.align(stem, lyrics.lines, meta.language, strategy)
        return res_lines, res_off, al.name

    if cfg.compute in ("modal", "worker", "gcp", "auto"):
        from deepcuts.remote.http_worker import run_compute_chain

        lines, offset, aligner_name = run_compute_chain(
            cfg,
            {
                "modal": lambda: _run_with("modal"),
                "worker": lambda: _run_with("worker"),
                "gcp": lambda: _run_with("gcp"),
                "local": lambda: _run_with("local"),
            },
        )
    else:
        lines, offset, aligner_name = _run_with("local")
    return Alignment(
        lines=finalize(lines, cfg.align),
        aligner=aligner_name,
        stem=stem.name,
        strategy=strategy,
        lrc_offset=None if offset is None else round(offset, 3),
    )
