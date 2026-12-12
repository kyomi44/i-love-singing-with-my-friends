"""Self-hosted LAN / Tailscale GPU worker (`compute = "worker"`).

Turns any spare GPU machine (e.g. an 8GB RTX 2080 Linux/Windows PC on LAN or Tailscale) into a
zero-marginal-cost stem-separation + forced-alignment server for `deepcuts`.

Protocol (pure stdlib HTTP server + `httpx` client — zero extra web framework dependencies):
  - `GET  /health`   -> `{"ok": true, "gpu": "...", "vram_gb": ...}`
  - `POST /separate` -> body: JSON `{"audio_b64": "...", "cfg": {...}}` (16-bit FLAC)
                        resp: `{"stems": {name: b64_flac}, "models": [...], "log": [...]}`
  - `POST /align`    -> body: JSON `{"stem_b64": "...", "lines": [...], "language": "...",
                                     "strategy": "...", "align_cfg": {...}}`
                        resp: `{"lines": [...], "offset": ..., "log": [...]}`
  - Optional Bearer token authentication via `DEEPCUTS_WORKER_TOKEN` (or `worker.token_env`).

VRAM discipline for 8GB GPUs (RTX 2080):
  - Before `separate` runs two 3.2GB RoFormer passes, any cached aligner weights are evicted from
    VRAM if total GPU memory is <= 10GB, then `align` reloads the 0.6B aligner cleanly.
"""

from __future__ import annotations

import base64
import contextlib
import gc
import json
import logging
import os
import subprocess
import tempfile
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import httpx

from deepcuts import audio
from deepcuts.config import Config
from deepcuts.errors import DeepcutsError
from deepcuts.models import Line, StemSet
from deepcuts.remote.client import flac_bytes, write_wav
from deepcuts.workspace import SongDir

log = logging.getLogger(__name__)

STEMS = ("vocals", "instrumental", "lead", "backing")


def _gpu_info() -> tuple[str, float]:
    try:
        import torch

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            return props.name, round(props.total_memory / (1024**3), 2)
    except Exception:
        pass
    return "cpu/mps", 0.0


def _free_gpu() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


@contextlib.contextmanager
def _captured_logs():
    notes: list[str] = []

    class _Collect(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            notes.append(record.getMessage())

    logger = logging.getLogger("deepcuts")
    handler, old_level = _Collect(level=logging.INFO), logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    try:
        yield notes
    finally:
        logger.removeHandler(handler)
        logger.setLevel(old_level)


class LocalGpuEngine:
    """Stateful single-GPU execution engine with automatic 8GB VRAM eviction."""

    def __init__(self, device: str = "auto") -> None:
        from deepcuts.stages.align import resolve_device

        self.device = resolve_device(device)
        self.gpu_name, self.vram_gb = _gpu_info()
        self._aligners: dict[tuple, object] = {}

    def _evict_aligners_if_tight_vram(self) -> None:
        if self._aligners and (0.0 < self.vram_gb <= 10.5):
            log.info(
                "8GB-class GPU (%.1f GB): evicting aligner before RoFormer separation", self.vram_gb
            )
            self._aligners.clear()
            _free_gpu()

    def separate_payload(self, payload: dict) -> dict:
        from deepcuts.stages.separate import run_separation

        self._evict_aligners_if_tight_vram()
        audio_flac = base64.b64decode(payload["audio_b64"])
        c = Config.model_validate(payload["cfg"])
        c.compute = "local"
        c.separation.backend = "local"
        if os.environ.get("DEEPCUTS_MODEL_DIR"):
            c.separation.model_dir = Path(os.environ["DEEPCUTS_MODEL_DIR"])
        t0 = time.monotonic()
        with _captured_logs() as notes, tempfile.TemporaryDirectory() as td:
            song = SongDir(Path(td) / "song").create()
            src = song.root / "source.flac"
            src.write_bytes(audio_flac)
            audio.to_wav(src, song.audio)
            stems = run_separation(song, c)
            t1 = time.monotonic()
            out = {
                name: base64.b64encode(flac_bytes(getattr(stems, name))).decode("ascii")
                for name in STEMS
                if getattr(stems, name) is not None
            }
            notes.append(
                f"on {self.gpu_name}: separation {t1 - t0:.1f}s, encode {time.monotonic() - t1:.1f}s"
            )
        _free_gpu()
        return {"stems": out, "models": stems.models, "log": notes}

    def align_payload(self, payload: dict) -> dict:
        from deepcuts.config import AlignConfig
        from deepcuts.stages.align import get_aligner

        stem_flac = base64.b64decode(payload["stem_b64"])
        cfg = AlignConfig.model_validate(payload["align_cfg"])
        key = (cfg.aligner, cfg.ctc_model, cfg.qwen3_model)
        aligner = self._aligners.get(key)
        if aligner is None:
            if len(self._aligners) >= 1 and (0.0 < self.vram_gb <= 10.5):
                self._aligners.clear()
                _free_gpu()
            aligner = self._aligners[key] = get_aligner(cfg, self.device)
        aligner.cfg = cfg  # type: ignore[attr-defined]
        lines = [Line.model_validate(x) for x in payload["lines"]]
        with _captured_logs() as notes, tempfile.TemporaryDirectory() as td:
            src = Path(td) / "stem.flac"
            src.write_bytes(stem_flac)
            wav = audio.to_wav(src, Path(td) / "stem.wav")
            out, offset = aligner.align(  # type: ignore[attr-defined]
                wav, lines, payload["language"], payload["strategy"]
            )
        _free_gpu()
        return {
            "lines": [line.model_dump(mode="json") for line in out],
            "offset": offset,
            "log": notes,
        }


def make_worker_server(
    host: str = "0.0.0.0",
    port: int = 8787,
    *,
    token: str | None = None,
    device: str = "auto",
    engine: LocalGpuEngine | None = None,
) -> HTTPServer:
    """Create a stdlib HTTPServer exposing `/health`, `/separate`, and `/align`."""
    eng = engine or LocalGpuEngine(device=device)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args) -> None:
            log.debug("worker http: " + fmt, *args)

        def _check_auth(self) -> bool:
            if not token:
                return True
            got = self.headers.get("Authorization", "")
            if got == f"Bearer {token}":
                return True
            self._send_json(401, {"error": "unauthorized"})
            return False

        def _send_json(self, code: int, obj: dict) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path.rstrip("/") in ("", "/health"):
                if not self._check_auth():
                    return
                self._send_json(
                    200,
                    {
                        "ok": True,
                        "device": eng.device,
                        "gpu": eng.gpu_name,
                        "vram_gb": eng.vram_gb,
                    },
                )
                return
            self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            if not self._check_auth():
                return
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}
            try:
                if self.path == "/separate":
                    self._send_json(200, eng.separate_payload(body))
                elif self.path == "/align":
                    self._send_json(200, eng.align_payload(body))
                else:
                    self._send_json(404, {"error": "not found"})
            except Exception as exc:
                log.exception("worker job failed")
                self._send_json(500, {"error": str(exc)})

    return HTTPServer((host, port), Handler)


# ---- Client side (`compute = "worker"` or `compute = "gcp"`) ---------------------------


def _worker_cfg(cfg: Config, target: str = "worker"):
    return cfg.gcp if target == "gcp" else cfg.worker


def _worker_headers(cfg: Config, target: str = "worker") -> dict[str, str]:
    wc = _worker_cfg(cfg, target)
    tok = os.environ.get(wc.token_env, "").strip()
    return {"Authorization": f"Bearer {tok}"} if tok else {}


def _worker_url(cfg: Config, target: str = "worker") -> str:
    env_key = "DEEPCUTS_GCP_URL" if target == "gcp" else "DEEPCUTS_WORKER_URL"
    wc = _worker_cfg(cfg, target)
    url = (os.environ.get(env_key) or wc.url or "").strip().rstrip("/")
    if not url:
        hint = (
            "https://deepcuts-gpu-worker-xxxx.a.run.app"
            if target == "gcp"
            else "http://rtx2080.local:8787"
        )
        raise DeepcutsError(
            f"compute={target!r} requires `{target}.url` in deepcuts.toml (or ${env_key}), "
            f"e.g. {hint}"
        )
    return url


def ping_worker(cfg: Config, target: str = "worker") -> dict:
    base = _worker_url(cfg, target)
    try:
        r = httpx.get(f"{base}/health", headers=_worker_headers(cfg, target), timeout=5.0)
        r.raise_for_status()
        return r.json()
    except Exception as exc:
        raise DeepcutsError(f"GPU worker ({target}) at {base} unreachable: {exc}") from exc


def run_compute_chain(cfg: Config, runners: dict[str, object]):
    """Execute a GPU stage across `cfg.compute` or `cfg.compute_order` when `compute == 'auto'`.

    Skips unconfigured/unreachable backends and falls back automatically (e.g. local RTX 2080 ->
    Modal -> GCP Cloud Run L4 credits).
    """
    order = list(cfg.compute_order) if cfg.compute == "auto" else [cfg.compute]
    errors: list[str] = []
    for target in order:
        fn = runners.get(target)
        if fn is None:
            continue
        try:
            return fn()  # type: ignore[operator]
        except Exception as exc:
            errors.append(f"{target}: {exc}")
            if len(order) > 1:
                log.warning(
                    "compute backend '%s' unavailable (%s); trying next fallback", target, exc
                )
            else:
                raise
    raise DeepcutsError("all compute backends failed: " + " | ".join(errors))


def separate(song: SongDir, cfg: Config, *, target: str = "worker") -> StemSet:
    """Run stem separation on an HTTP GPU worker (`worker` LAN/Tailscale or `gcp` Cloud Run L4)."""
    from deepcuts.stages.separate import make_karaoke

    base = _worker_url(cfg, target)
    wc = _worker_cfg(cfg, target)
    upload = flac_bytes(song.audio)
    t0 = time.monotonic()
    try:
        resp = httpx.post(
            f"{base}/separate",
            headers=_worker_headers(cfg, target),
            json={
                "audio_b64": base64.b64encode(upload).decode("ascii"),
                "cfg": cfg.model_dump(mode="json"),
            },
            timeout=wc.timeout,
        )
    except Exception as exc:
        raise DeepcutsError(f"GPU worker ({target}) /separate failed at {base}: {exc}") from exc
    if resp.status_code != 200:
        detail = resp.json().get("error", resp.text) if resp.content else f"HTTP {resp.status_code}"
        raise DeepcutsError(f"GPU worker ({target}) /separate error: {detail}")
    res = resp.json()
    log.info(
        "%s separate: %.1fs round trip (%.1f MB up)",
        target,
        time.monotonic() - t0,
        len(upload) / 1e6,
    )
    for note in res.get("log", []):
        log.debug("%s: %s", target, note)

    stems_dir = song.stems_dir
    stems_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        name: write_wav(base64.b64decode(b64), stems_dir / f"{name}.wav")
        for name, b64 in res["stems"].items()
    }
    if "vocals" not in paths or "instrumental" not in paths:
        raise DeepcutsError(f"{target} separation returned {sorted(paths)}")
    karaoke = make_karaoke(stems_dir, paths["instrumental"], paths.get("backing"), cfg)
    return StemSet(
        vocals=paths["vocals"],
        instrumental=paths["instrumental"],
        karaoke=karaoke,
        lead=paths.get("lead"),
        backing=paths.get("backing"),
        backend=target,
        models=list(res["models"]),
    )


class HttpWorkerAligner:
    """Aligner protocol executed over HTTP on a self-hosted LAN/Tailscale or GCP Cloud Run worker."""

    def __init__(self, cfg: Config, *, target: str = "worker") -> None:
        self.cfg = cfg
        self.target = target
        self.name = cfg.align.aligner

    def align(
        self, audio_path: Path, lines: list[Line], language: str, strategy: str
    ) -> tuple[list[Line], float | None]:
        base = _worker_url(self.cfg, self.target)
        wc = _worker_cfg(self.cfg, self.target)
        # Qwen3, CTC, VAD, and F0 all operate on 16kHz mono; 16kHz mono FLAC is ~4 MB for a 6-min
        # ballad (vs ~34 MB base64 for 44.1kHz stereo), staying well inside Cloud Run's 32 MB limit.
        proc = subprocess.run(
            [
                "ffmpeg", "-hide_banner", "-loglevel", "error",
                "-i", str(audio_path), "-ac", "1", "-ar", "16000", "-f", "flac", "pipe:1",
            ],
            capture_output=True,
            check=True,
        )  # fmt: skip
        upload = proc.stdout
        try:
            resp = httpx.post(
                f"{base}/align",
                headers=_worker_headers(self.cfg, self.target),
                json={
                    "stem_b64": base64.b64encode(upload).decode("ascii"),
                    "lines": [line.model_dump(mode="json") for line in lines],
                    "language": language,
                    "strategy": strategy,
                    "align_cfg": self.cfg.align.model_dump(mode="json"),
                },
                timeout=wc.timeout,
            )
        except Exception as exc:
            raise DeepcutsError(
                f"GPU worker ({self.target}) /align failed at {base}: {exc}"
            ) from exc
        if resp.status_code != 200:
            try:
                detail = resp.json().get("error", resp.text[:300])
            except ValueError:
                detail = f"HTTP {resp.status_code}: {resp.text[:200]}"
            raise DeepcutsError(f"GPU worker ({self.target}) /align error: {detail}")
        res = resp.json()
        for note in res.get("log", []):
            log.debug("%s: %s", self.target, note)
        return [Line.model_validate(x) for x in res["lines"]], res["offset"]
