"""Configuration. Defaults live here; override in ./deepcuts.toml or ~/.config/deepcuts/config.toml.

See deepcuts.example.toml for a commented copy of every option.
"""

from __future__ import annotations

import os
import tomllib
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field


def expand(p: str | Path) -> Path:
    return Path(os.path.expandvars(os.path.expanduser(str(p))))


class SeparationConfig(BaseModel):
    backend: Literal["local", "mvsep"] = "local"
    vocal_model: str = "vocals_mel_band_roformer.ckpt"
    """Step 1: mix -> vocals + instrumental. Top vocal SDR in audio-separator's own benchmark;
    `audio-separator --list_models` shows alternatives (e.g. model_bs_roformer_ep_317_sdr_12.9755.ckpt)."""
    karaoke_models: list[str] = Field(
        default_factory=lambda: [
            "mel_band_roformer_karaoke_becruily.ckpt",
            "mel_band_roformer_karaoke_gabox.ckpt",
            "mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt",
        ]
    )
    """Step 2: vocals -> lead + backing. Tried in order until one loads."""
    backing: Literal["keep", "remove"] = "keep"
    """keep = harmonies/backing vocals stay in the karaoke track (how real karaoke tracks sound)."""
    auto_remove_leaking_backing: bool = True
    """When backing='keep', automatically fall back to clean instrumental.wav if the karaoke
    lead/backing splitter routed main lead vocals into backing.wav (common on reverby/double-tracked
    indie tracks)."""
    model_dir: Path = Path("~/.cache/deepcuts/models")
    overlap: int | None = 2
    """RoFormer chunk overlap. None = each model's own default, which is 8 for the becruily
    karaoke model: measured on an L4/A10, 2 cut that pass from 153 s to 27 s for a 3-minute
    song, with the stems within ~30 dB SDR of the overlap-8 result. 8 = best seams, slowest."""


class MvsepConfig(BaseModel):
    """Remote separation on mvsep.com (top of the leaderboards, needs an API token)."""

    api_token_env: str = "MVSEP_API_TOKEN"
    base_url: str = "https://mvsep.com/api"
    vocals_sep_type: int = 40  # BS Roformer (vocals, instrumental)
    vocals_add_opt1: str = "81"  # model version; run `deepcuts mvsep-algorithms roformer` for newer
    karaoke_sep_type: int = 49  # MVSep Karaoke (lead/back vocals)
    karaoke_add_opt1: str = "6"
    output_format: int = 2  # 2 = FLAC 16-bit (smaller uploads/downloads than WAV)
    poll_seconds: float = 5.0
    timeout_minutes: float = 30.0


class WorkerConfig(BaseModel):
    """Self-hosted LAN/Tailscale GPU worker (e.g. spare RTX 2080 PC running `deepcuts worker`)."""

    url: str = "http://127.0.0.1:8787"
    token_env: str = "DEEPCUTS_WORKER_TOKEN"
    timeout: float = 1200.0


class ModalConfig(BaseModel):
    """Serverless GPU on modal.com for separation + alignment (compute = "modal")."""

    gpu: str | list[str] = Field(default_factory=lambda: ["L4", "A10G", "T4"])
    """GPU type, or a priority list Modal falls back through when the first is busy (a busy L4
    queue was seen to add ~4 min to a cold start). L4 ~$0.80/h, A10G ~$1.10/h, T4 ~$0.59/h."""
    scaledown_window: int = 120
    """Seconds a GPU container stays warm after a call, so align reuses separate's container."""
    timeout: int = 1200


class LyricsConfig(BaseModel):
    sources: list[Literal["lrclib", "syncedlyrics"]] = Field(
        default_factory=lambda: ["lrclib", "syncedlyrics"]
    )
    syncedlyrics_providers: list[str] = Field(
        default_factory=lambda: ["Lrclib", "Musixmatch", "NetEase", "Megalobiz"]
    )
    duration_tolerance: float = 3.0
    """Seconds of slack when matching LRCLIB entries to your file's duration."""
    asr_fallback: bool = False
    """Transcribe the vocal stem with WhisperX when no lyrics are found anywhere."""
    asr_model: str = "large-v3"
    mode: Literal["official", "verify", "transcribe"] = "official"
    """official = published LRCLIB/syncedlyrics; verify = audio-verify published lyrics against
    vocals.wav via Gemini (fixes live variations, drops phantom echoes & fake phonetic filler);
    transcribe = transcribe directly from vocals.wav via Gemini."""
    gemini_model: str = "gemini-3.5-flash"
    gemini_api_key_env: str = "GEMINI_API_KEY"


class AlignConfig(BaseModel):
    aligner: Literal["qwen3", "ctc", "whisperx"] = "qwen3"
    stem: Literal["vocals", "lead"] = "vocals"
    """Which stem to align against. 'vocals' keeps double-tracked/reverbed lead vocals that
    karaoke lead/backing models can otherwise route to 'backing'."""
    strategy: Literal["islands", "auto", "global", "anchored"] = "islands"
    """islands: vocal-island VAD+F0 segmentation -> coarse ASR structural match -> fine chunk
    alignment -> F0/onset polishing. Legacy strategies: auto | global | anchored."""
    device: str = "auto"
    batch_size: int = 8
    ctc_model: str | None = None
    """HF model id for ctc-forced-aligner. None = MahmoudAshraf/mms-300m-1130-forced-aligner."""
    qwen3_model: str | None = None
    """HF model id for Qwen3-ForcedAligner. None = Qwen/Qwen3-ForcedAligner-0.6B."""
    use_vad: bool = True
    """Use Silero VAD (when installed) alongside energy to reject instrumental bleed."""
    use_f0: bool = True
    """Use SwiftF0 vocal pitch voicing (when installed) for island detection and note holds."""
    coarse_asr: bool = True
    """Run fast ASR on vocal islands only to match lines structurally before fine alignment."""
    coarse_asr_model: str = "large-v3-turbo"
    island_merge_gap: float = 1.2
    """Merge vocal runs separated by at most this many seconds into one singing island."""
    island_min_dur: float = 0.25
    """Drop isolated vocal blips shorter than this many seconds."""
    island_pad: float = 0.15
    """Symmetric edge padding (seconds) added around each vocal island."""
    onset_snap_ms: int = 60
    """Snap word starts toward the nearest strong vocal onset within +/- this many ms (0 = off)."""
    window_pad_before: float = 0.5
    window_pad_after: float = 0.8
    min_word_dur: float = 0.08
    max_word_dur: float = 6.0
    gap_close: float = 0.15
    """Gaps shorter than this between words in a line are closed; longer breaths pause the wipe."""
    legato_gap_close: bool = True
    """Also close intra-line gaps up to 0.6s when vocal activity stays continuous (smooth legato
    wipe without zip-stop stutter, while real breaths still pause the wipe)."""
    low_confidence: float = 0.35
    """Lines whose mean word confidence is below this are flagged in `report` and the editor."""
    low_word_confidence: float = 0.2
    """...and so are lines with any single word below this. Calibrated on a real song: lines
    with overlapping second voices scored 0.4-0.6 on average (unflagged) but had words at
    0.01-0.19, while cleanly aligned lines never had a word below 0.29."""
    silence_rel_db: float | None = 35.0
    """Vocal activity = within this many dB of the stem's loud level. Word ends are stretched
    through active audio (held notes) but never into silence. None = keep raw spans."""
    silence_hangover: float = 0.08
    """Seconds of grace around vocal activity, kept tight so reverb tails don't drag highlights."""


class DiarizeConfig(BaseModel):
    enabled: bool = False
    model: str = "pyannote/speaker-diarization-community-1"
    hf_token_env: str = "HF_TOKEN"
    num_speakers: int | None = 2
    both_ratio: float = 0.35
    """A line becomes "AB" when the 2nd singer covers at least this fraction of it."""


class RenderConfig(BaseModel):
    video: bool = True
    width: int = 1920
    height: int = 1080
    fps: int = 30
    font: str = "Arial"
    fonts_dir: Path | None = None
    font_size: int = 76
    bold: bool = True
    outline: float = 4.0
    sung_color: str = "#4FC3F7"
    unsung_color: str = "#FFFFFF"
    outline_color: str = "#000000"
    singer_colors: dict[str, str] = Field(
        default_factory=lambda: {"A": "#4FC3F7", "B": "#F48FB1", "AB": "#CE93D8"}
    )
    cover_intro: bool = True
    """Open on the cover (song folder cover.* image or video, or art embedded in the audio) with
    the title underneath, then fade into the lyrics just before the first line's countdown."""
    cover_fade: float = 1.0
    """Seconds the cover takes to fade out into the lyrics."""
    background: str = "#101014"
    """Behind the lyrics: a hex colour, an image or video path, or "cover" (the song's cover art,
    blurred and dimmed). A background.* file in the song folder (--background FILE) wins."""
    background_dim: float = 0.45
    lead_in: float = 1.2
    """Seconds a line is shown before its first word."""
    hold: float = 0.4
    countdown_gap: float = 6.0
    """Show a 3-2-1 countdown before lines that follow a gap at least this long."""
    instrumental_gap: float = 10.0
    """Show an 'Instrumental' card during breaks at least this many seconds long (0 = off)."""
    instrumental_label: str = "Instrumental"
    title_card: bool = True
    title_duration: float = 6.0
    """Fixed duration (seconds) for the opening cover/title card (shortened if lyrics start sooner)."""
    highlight_lead_ms: int = 0
    """Start every wipe this many ms early. Some singers like ~50-100 ms of warning."""
    guide_vocals: float = 0.0
    """Mix the vocal stem back in at this gain (0.1-0.2 = quiet guide for unfamiliar songs)."""
    crf: int = 20
    preset: str = "veryfast"
    audio_bitrate: str = "320k"


class Config(BaseModel):
    library: Path = Path("~/deepcuts")
    language: str = "eng"
    compute: Literal["local", "modal", "worker", "gcp", "auto"] = "local"
    """Where GPU stages run: 'local', 'modal', 'worker' (LAN/Tailscale GPU), 'gcp' (Cloud Run L4),
    or 'auto' (tries `compute_order` in sequence with automatic failover)."""
    compute_order: list[Literal["worker", "modal", "gcp", "local"]] = Field(
        default_factory=lambda: ["worker", "modal", "gcp"]
    )
    """Failover order when `compute = "auto"` (e.g. free RTX 2080 -> Modal -> GCP credits)."""
    modal: ModalConfig = Field(default_factory=ModalConfig)
    worker: WorkerConfig = Field(default_factory=WorkerConfig)
    gcp: WorkerConfig = Field(
        default_factory=lambda: WorkerConfig(url="", token_env="DEEPCUTS_GCP_TOKEN", timeout=900.0)
    )
    separation: SeparationConfig = Field(default_factory=SeparationConfig)
    mvsep: MvsepConfig = Field(default_factory=MvsepConfig)
    lyrics: LyricsConfig = Field(default_factory=LyricsConfig)
    align: AlignConfig = Field(default_factory=AlignConfig)
    diarize: DiarizeConfig = Field(default_factory=DiarizeConfig)
    render: RenderConfig = Field(default_factory=RenderConfig)

    @property
    def library_path(self) -> Path:
        return expand(self.library)


CONFIG_LOCATIONS = (Path("deepcuts.toml"), Path("~/.config/deepcuts/config.toml"))


def load_config(path: Path | None = None) -> Config:
    if path is not None:
        p = expand(path)
        if not p.exists():
            raise FileNotFoundError(f"config file not found: {p}")
        return Config.model_validate(tomllib.loads(p.read_text()))
    for candidate in CONFIG_LOCATIONS:
        p = expand(candidate)
        if p.exists():
            return Config.model_validate(tomllib.loads(p.read_text()))
    return Config()


def with_overrides(cfg: Config, **dotted: object) -> Config:
    """Return a copy with e.g. ``{"align.aligner": "whisperx"}`` applied; None values are skipped."""
    data = cfg.model_dump()
    for key, value in dotted.items():
        if value is None:
            continue
        node = data
        *parents, leaf = key.split(".")
        for part in parents:
            node = node[part]
        node[leaf] = value
    return Config.model_validate(data)
