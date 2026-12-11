"""deepcuts command line.

deepcuts make song.flac                     # everything, end to end
deepcuts make "https://...bandcamp..." -a "Artist" -t "Title"
deepcuts serve "title"                      # fix timing by ear in the browser
deepcuts nudge "title" --ms -120            # or just shift everything
"""

from __future__ import annotations

import importlib.util
import logging
import os
import sys
import webbrowser
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from deepcuts import __version__
from deepcuts.config import Config, load_config, with_overrides
from deepcuts.errors import DeepcutsError
from deepcuts.pipeline import STAGES, Pipeline
from deepcuts.workspace import SongDir, resolve_song

app = typer.Typer(
    name="deepcuts",
    help="Karaoke for deep cuts: any track -> separated stems + word-accurate lyrics -> video.",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_show_locals=False,
)
out = Console()
err = Console(stderr=True)

ConfigOpt = Annotated[Path | None, typer.Option("--config", "-c", help="Path to a deepcuts.toml.")]
ForceOpt = Annotated[
    list[str],
    typer.Option(
        "--force", "-f", help=f"Re-run stage(s) even if cached: {', '.join(STAGES)}, all."
    ),
]
SongArg = Annotated[str, typer.Argument(help="Song folder, or any unique part of its name.")]
ComputeOpt = Annotated[
    str | None,
    typer.Option("--compute", help="Where GPU stages run: local | modal | worker | gcp | auto."),
]


def _cfg(config: Path | None, **dotted: object) -> Config:
    return with_overrides(load_config(config), **dotted)


def _song(ref: str, cfg: Config) -> SongDir:
    try:
        return resolve_song(ref, cfg.library_path)
    except FileNotFoundError as exc:
        raise DeepcutsError(str(exc)) from exc


def _media_args(
    background: str | None, cover: Path | None
) -> tuple[str | None, dict[str, Path | None]]:
    """--background is a colour / "cover" (a setting) or a file (saved in the song folder).

    Returns (render.background override, media slots to import or clear). An explicit colour or
    "cover" clears the song's own background file, which would otherwise win.
    """
    media: dict[str, Path | None] = {}
    if cover is not None:
        media["cover"] = cover
    if background is None:
        return None, media
    if background.startswith("#") or background == "cover":
        media["background"] = None
        return background, media
    media["background"] = Path(background)
    return None, media


def _lyrics_or_die(pipe: Pipeline, song: SongDir):
    lyrics = pipe.lyrics(song)
    if lyrics is None:
        raise DeepcutsError(f"no lyrics yet: add lyrics.txt or lyrics.lrc to {song.root}")
    return lyrics


def _print_flagged(song: SongDir, cfg: Config) -> None:
    from deepcuts.stages.align.postprocess import low_confidence

    aln = song.load_alignment()
    flagged = low_confidence(aln.lines, cfg.align.low_confidence, cfg.align.low_word_confidence)
    if not flagged:
        out.print("[green]All lines aligned confidently.[/]")
        return
    table = Table(
        title=f"{len(flagged)} line(s) worth a listen", show_edge=False, header_style="bold"
    )
    table.add_column("#", justify="right")
    table.add_column("time", justify="right")
    table.add_column("conf", justify="right")
    table.add_column("line")
    for i, conf in flagged[:25]:
        line = aln.lines[i]
        table.add_row(str(i + 1), f"{line.start or 0:.2f}", f"{conf:.0%}", line.text[:70])
    out.print(table)
    out.print(f'Fix by ear: [bold]deepcuts serve "{song.name}"[/]')


@app.callback(invoke_without_command=True)
def main(
    verbose: Annotated[bool, typer.Option("--verbose", "-v", help="Debug logging.")] = False,
    version: Annotated[bool, typer.Option("--version", help="Show version and exit.")] = False,
) -> None:
    # -v is for deepcuts' own logs. Third-party DEBUG logs are noise, and some leak secrets
    # (Modal's grpc/hpack layer logs auth headers).
    logging.basicConfig(level=logging.WARNING, format="%(name)s: %(message)s")
    if verbose:
        logging.getLogger("deepcuts").setLevel(logging.DEBUG)
    if version:
        out.print(f"deepcuts {__version__}")
        raise typer.Exit()


@app.command()
def make(
    source: Annotated[str, typer.Argument(help="Audio file (flac/mp3/wav/...) or URL.")],
    artist: Annotated[str | None, typer.Option("--artist", "-a")] = None,
    title: Annotated[str | None, typer.Option("--title", "-t")] = None,
    album: Annotated[str | None, typer.Option("--album")] = None,
    lyrics: Annotated[
        Path | None, typer.Option("--lyrics", "-l", help=".lrc or .txt to use.")
    ] = None,
    lyrics_mode: Annotated[
        str | None,
        typer.Option(
            "--lyrics-mode",
            help="official | verify (Gemini audio-check) | transcribe (Gemini audio-only)",
        ),
    ] = None,
    language: Annotated[str | None, typer.Option(help="ISO 639-3, e.g. eng, fra, jpn.")] = None,
    backing: Annotated[str | None, typer.Option(help="keep | remove backing vocals.")] = None,
    separator: Annotated[str | None, typer.Option(help="local | mvsep")] = None,
    aligner: Annotated[str | None, typer.Option(help="qwen3 | ctc | whisperx")] = None,
    stem: Annotated[str | None, typer.Option(help="Align against: lead | vocals")] = None,
    diarize: Annotated[
        bool | None, typer.Option("--diarize/--no-diarize", help="Detect duet parts.")
    ] = None,
    asr: Annotated[
        bool, typer.Option("--asr", help="Transcribe if no lyrics exist anywhere.")
    ] = False,
    guide_vocals: Annotated[
        float | None, typer.Option(help="Mix vocals back in at this gain.")
    ] = None,
    background: Annotated[
        str | None,
        typer.Option(help='Behind the lyrics: #hex, "cover", or an image/video file.'),
    ] = None,
    cover: Annotated[
        Path | None,
        typer.Option(help="Intro image or video (default: the art embedded in the file)."),
    ] = None,
    no_video: Annotated[
        bool, typer.Option("--no-video", help="Only write .ass/.lrc/.json.")
    ] = False,
    compute: ComputeOpt = None,
    force: ForceOpt = [],
    config: ConfigOpt = None,
) -> None:
    """Run the whole pipeline: ingest -> lyrics -> separate -> align -> render."""
    background, media = _media_args(background, cover)
    cfg = _cfg(
        config,
        language=language,
        compute=compute,
        **{
            "separation.backing": backing,
            "separation.backend": separator,
            "align.aligner": aligner,
            "align.stem": stem,
            "diarize.enabled": diarize,
            "lyrics.asr_fallback": True if asr else None,
            "lyrics.mode": lyrics_mode,
            "render.guide_vocals": guide_vocals,
            "render.background": background,
            "render.video": False if no_video else None,
        },
    )
    result = Pipeline(cfg, force, err).make(source, artist, title, album, lyrics, media)
    out.print()
    for kind, path in result.outputs.items():
        out.print(f"  [dim]{kind:>5}[/]  {path}")
    out.print()
    _print_flagged(result.song, cfg)


@app.command("lyrics")
def lyrics_cmd(
    song: SongArg,
    file: Annotated[Path | None, typer.Option("--file", help="Use this .lrc/.txt instead.")] = None,
    mode: Annotated[
        str | None,
        typer.Option(
            "--mode", help="official | verify (Gemini audio-check) | transcribe (Gemini audio-only)"
        ),
    ] = None,
    refetch: Annotated[
        bool, typer.Option("--refetch", help="Look lyrics up again online.")
    ] = False,
    compute: ComputeOpt = None,
    config: ConfigOpt = None,
) -> None:
    """Fetch, audio-verify, transcribe, or replace a song's lyrics."""
    cfg = _cfg(config, compute=compute, **{"lyrics.mode": mode})
    sd = _song(song, cfg)
    pipe = Pipeline(cfg, ["lyrics"] if refetch else [], err)
    if cfg.lyrics.mode in ("verify", "transcribe") and file is None:
        draft = pipe.lyrics(sd) if cfg.lyrics.mode == "verify" else None
        stems = pipe.separate(sd)
        lyr = pipe.gemini_lyrics(sd, stems, draft=draft)
    else:
        lyr = pipe.lyrics(sd, file)
    if lyr is None:
        raise DeepcutsError("no lyrics found; pass --file or --mode transcribe")
    out.print(lyr.path)


@app.command()
def separate(
    song: SongArg, compute: ComputeOpt = None, force: ForceOpt = [], config: ConfigOpt = None
) -> None:
    """(Re)run stem separation."""
    cfg = _cfg(config, compute=compute)
    Pipeline(cfg, force, err).separate(_song(song, cfg))


@app.command()
def align(
    song: SongArg,
    aligner: Annotated[str | None, typer.Option(help="qwen3 | ctc | whisperx")] = None,
    stem: Annotated[str | None, typer.Option(help="lead | vocals")] = None,
    strategy: Annotated[str | None, typer.Option(help="islands | auto | global | anchored")] = None,
    compute: ComputeOpt = None,
    force: ForceOpt = [],
    config: ConfigOpt = None,
) -> None:
    """(Re)align lyrics. Re-runs automatically when you edit the lyrics file."""
    cfg = _cfg(
        config,
        compute=compute,
        **{"align.aligner": aligner, "align.stem": stem, "align.strategy": strategy},
    )
    sd = _song(song, cfg)
    pipe = Pipeline(cfg, force, err)
    pipe.align(sd, _lyrics_or_die(pipe, sd), pipe.separate(sd))
    _print_flagged(sd, cfg)


@app.command("diarize")
def diarize_cmd(song: SongArg, force: ForceOpt = [], config: ConfigOpt = None) -> None:
    """Detect which singer sings each line (duets). Enables diarization for later renders too."""
    cfg = _cfg(config, **{"diarize.enabled": True})
    sd = _song(song, cfg)
    pipe = Pipeline(cfg, force, err)
    pipe.diarize(sd, pipe.separate(sd))


@app.command()
def render(
    song: SongArg,
    guide_vocals: Annotated[
        float | None, typer.Option(help="Mix vocals back in at this gain.")
    ] = None,
    background: Annotated[
        str | None,
        typer.Option(help='Behind the lyrics: #hex, "cover", or an image/video file.'),
    ] = None,
    cover: Annotated[
        Path | None, typer.Option(help="Use this image or video as the song's intro.")
    ] = None,
    no_video: Annotated[bool, typer.Option("--no-video")] = False,
    diarize: Annotated[bool | None, typer.Option("--diarize/--no-diarize")] = None,
    force: ForceOpt = [],
    config: ConfigOpt = None,
) -> None:
    """Re-render outputs from the current alignment + overrides (no ML needed)."""
    background, media = _media_args(background, cover)
    cfg = _cfg(
        config,
        **{
            "render.guide_vocals": guide_vocals,
            "render.background": background,
            "render.video": False if no_video else None,
            "diarize.enabled": diarize,
        },
    )
    sd = _song(song, cfg)
    pipe = Pipeline(cfg, force, err)
    pipe.set_media(sd, media)
    outputs = pipe.render(sd)
    for kind, path in outputs.items():
        out.print(f"  [dim]{kind:>5}[/]  {path}")


@app.command()
def nudge(
    song: SongArg,
    ms: Annotated[int, typer.Option("--ms", help="Milliseconds to add (negative = earlier).")] = 0,
    line: Annotated[
        int | None, typer.Option("--line", help="1-based line number; omit for all.")
    ] = None,
    reset: Annotated[bool, typer.Option("--reset", help="Drop all overrides.")] = False,
    rerender: Annotated[bool, typer.Option("--render/--no-render")] = True,
    config: ConfigOpt = None,
) -> None:
    """Shift timing without re-aligning: whole song, or one line."""
    from deepcuts.models import Overrides

    cfg = _cfg(config)
    sd = _song(song, cfg)
    ov = Overrides() if reset else sd.load_overrides()
    if line is None:
        ov.global_offset_ms += ms
    else:
        idx = line - 1
        ov.line_shift_ms[idx] = ov.line_shift_ms.get(idx, 0) + ms
        if not ov.line_shift_ms[idx]:
            del ov.line_shift_ms[idx]
    sd.save_overrides(ov)
    out.print(f"global {ov.global_offset_ms:+d} ms, {len(ov.line_shift_ms)} line override(s)")
    if rerender:
        Pipeline(cfg, (), err).render(sd)


@app.command()
def report(
    song: SongArg,
    stems: Annotated[
        bool, typer.Option("--stems/--no-stems", help="Check lead/backing stem leakage.")
    ] = True,
    config: ConfigOpt = None,
) -> None:
    """List low-confidence lines plus alignment and stem-separation health checks."""
    from deepcuts.evals import check_alignment, check_stem_leakage

    cfg = _cfg(config)
    sd = _song(song, cfg)
    aln = sd.load_alignment()
    out.print(f"[bold]{sd.name}[/]  aligner={aln.aligner} strategy={aln.strategy} stem={aln.stem}")
    if aln.lrc_offset is not None:
        out.print(f"LRC anchors were {aln.lrc_offset:+.2f}s off this audio (auto-corrected)")
    issues = check_alignment(aln.lines)
    if stems and sd.stems_path.exists():
        issues.extend(check_stem_leakage(sd.load_stems(), aln.lines))
    if issues:
        htable = Table(
            title=f"{len(issues)} alignment / stem health issue(s)",
            show_edge=False,
            header_style="bold",
        )
        htable.add_column("#", justify="right")
        htable.add_column("check")
        htable.add_column("detail")
        for iss in issues[:25]:
            color = "red" if iss.severity == "error" else "yellow"
            htable.add_row(str(iss.line_idx + 1), f"[{color}]{iss.code}[/]", escape(iss.detail))
        out.print(htable)
    _print_flagged(sd, cfg)


@app.command("eval")
def eval_cmd(
    song: Annotated[
        str | None,
        typer.Argument(
            help="Optional song name/substring (evaluates golden spec or health checks)."
        ),
    ] = None,
    specs_dir: Annotated[
        Path, typer.Option("--dir", help="Directory containing golden *.json specs.")
    ] = Path("evals/golden"),
    all_library: Annotated[
        bool,
        typer.Option(
            "--all", help="Audit every aligned song in your library against strict gates."
        ),
    ] = False,
    stems: Annotated[
        bool, typer.Option("--stems/--no-stems", help="Also run stem-leakage checks.")
    ] = True,
    config: ConfigOpt = None,
) -> None:
    """Run golden regression evals (or `--all` to audit every aligned song in your library)."""
    from deepcuts.evals import GoldenSpec, evaluate_song, load_golden_specs

    cfg = _cfg(config)
    specs = load_golden_specs(specs_dir) if specs_dir.exists() else []
    if all_library:
        by_name: dict[str, GoldenSpec] = {}
        for s in specs:
            try:
                sd_m = resolve_song(s.song, cfg.library_path)
                by_name[sd_m.name] = s
            except FileNotFoundError:
                by_name[s.song] = s
        for d in sorted(p for p in cfg.library_path.glob("*/") if (p / "alignment.json").exists()):
            if d.name not in by_name:
                by_name[d.name] = GoldenSpec(song=d.name)
        specs = list(by_name.values())
    elif song is not None:
        q = song.lower()
        matched_specs = [s for s in specs if q in s.song.lower()]
        if matched_specs:
            specs = matched_specs
        else:
            sd_one = _song(song, cfg)
            specs = [GoldenSpec(song=sd_one.name)]
    if not specs:
        raise DeepcutsError(f"no golden specs found in {specs_dir}")

    table = Table(title="deepcuts golden evals", show_edge=False, header_style="bold")
    for col in ("song", "status", "anchors", "MAE", "max err", "issues"):
        table.add_column(col)

    any_failed = False
    for spec in specs:
        try:
            sd = resolve_song(spec.song, cfg.library_path)
        except FileNotFoundError:
            table.add_row(spec.song, "[dim]skip[/]", "–", "–", "–", "not in library")
            continue
        res = evaluate_song(sd, spec, check_stems=stems)
        if res.skipped:
            table.add_row(res.song_name, "[dim]skip[/]", "–", "–", "–", res.skipped)
            continue
        ok = res.passed
        if not ok:
            any_failed = True
        passed_n = sum(1 for r in res.line_results if r.passed)
        total_n = len(res.line_results)
        mae = f"{res.mae_ms:.0f} ms" if res.mae_ms is not None else "–"
        mx = f"{res.max_err_ms:.0f} ms" if res.max_err_ms is not None else "–"
        iss_summary = (
            ", ".join(f"L{x.line_idx + 1}:{x.code}" for x in res.issues[:4])
            if res.issues
            else "none"
        )
        if len(res.issues) > 4:
            iss_summary += f" (+{len(res.issues) - 4})"
        table.add_row(
            res.song_name,
            "[green]PASS[/]" if ok else "[red]FAIL[/]",
            f"{passed_n}/{total_n}",
            mae,
            mx,
            iss_summary,
        )
        for r in res.line_results:
            if not r.passed:
                err.print(f"  [red]✗[/] {res.song_name} line {r.line}: {r.note}")

    out.print(table)
    if any_failed:
        raise typer.Exit(1)


@app.command()
def inspect(
    song: SongArg,
    open_browser: Annotated[bool, typer.Option("--open/--no-open")] = True,
    config: ConfigOpt = None,
) -> None:
    """Generate an interactive vocal-waveform + word-alignment plot (`out/inspect.html`)."""
    from deepcuts.stages.render.inspect_plot import write_inspect_html

    cfg = _cfg(config)
    sd = _song(song, cfg)
    dst = write_inspect_html(sd)
    out.print(f"[green]✓[/] inspect   {dst}")
    if open_browser:
        webbrowser.open(dst.as_uri())


@app.command()
def serve(
    song: SongArg,
    port: Annotated[int, typer.Option(help="Port for the local editor.")] = 8765,
    host: Annotated[
        str, typer.Option(help="Use 0.0.0.0 to open it from a phone on your Wi-Fi.")
    ] = "127.0.0.1",
    open_browser: Annotated[bool, typer.Option("--open/--no-open")] = True,
    config: ConfigOpt = None,
) -> None:
    """Open the in-browser timing editor for a song."""
    from deepcuts.serve import serve as make_server

    cfg = _cfg(config)
    sd = _song(song, cfg)
    httpd = make_server(sd, cfg, host, port)
    url = f"http://{'localhost' if host in ('127.0.0.1', '0.0.0.0') else host}:{port}/"
    out.print(f"Timing editor for [bold]{sd.name}[/] at {url}  (Ctrl+C to stop)")
    if open_browser:
        webbrowser.open(url)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


@app.command()
def worker(
    host: Annotated[
        str, typer.Option(help="Bind address (use 0.0.0.0 for LAN / Tailscale).")
    ] = "0.0.0.0",
    port: Annotated[int, typer.Option(help="HTTP port for the GPU worker.")] = 8787,
    device: Annotated[str, typer.Option(help="auto | cuda | mps | cpu")] = "auto",
    config: ConfigOpt = None,
) -> None:
    """Run a self-hosted GPU worker daemon (e.g. on a spare RTX 2080 PC) for `--compute worker`."""
    from deepcuts.remote.http_worker import LocalGpuEngine, make_worker_server

    cfg = _cfg(config)
    tok = os.environ.get(cfg.worker.token_env, "").strip() or None
    eng = LocalGpuEngine(device=device)
    srv = make_worker_server(host, port, token=tok, device=device, engine=eng)
    auth_note = f"auth=${cfg.worker.token_env}" if tok else "no auth token (LAN mode)"
    out.print(
        f"deepcuts GPU worker listening on [bold]http://{host}:{port}[/] "
        f"({eng.gpu_name}, {eng.vram_gb:.1f} GB VRAM, device={eng.device}, {auth_note})"
    )
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


@app.command("batch")
def batch_cmd(
    inputs: Annotated[
        list[Path],
        typer.Argument(
            help="Audio files or folders of audio files (.flac/.mp3/.wav/.m4a) to process."
        ),
    ],
    compute: ComputeOpt = None,
    aligner: Annotated[str | None, typer.Option(help="qwen3 | ctc | whisperx")] = None,
    no_video: Annotated[
        bool,
        typer.Option(
            "--no-video/--video", help="Skip MP4 render (fast stem + JSON catalogue mode)."
        ),
    ] = True,
    force: ForceOpt = [],
    config: ConfigOpt = None,
) -> None:
    """Batch-import tracks through separation + alignment + strict `ready_for_publish` quality gate."""
    from deepcuts.evals import ready_for_publish

    cfg = _cfg(
        config,
        compute=compute,
        **{"align.aligner": aligner, "render.video": False if no_video else None},
    )
    exts = {".flac", ".mp3", ".wav", ".m4a", ".ogg", ".opus", ".aac"}
    files: list[Path] = []
    for p in inputs:
        if p.is_dir():
            files.extend(
                sorted(f for f in p.rglob("*") if f.is_file() and f.suffix.lower() in exts)
            )
        elif p.is_file():
            files.append(p)
    if not files:
        raise DeepcutsError("no audio files found in inputs")

    pipe = Pipeline(cfg, force, err)
    table = Table(
        title=f"batch catalogue run ({len(files)} track(s))", show_edge=False, header_style="bold"
    )
    for col in ("track", "status", "detail"):
        table.add_column(col)

    ready_n = review_n = fail_n = 0
    for idx, f in enumerate(files, 1):
        err.print(f"[dim]({idx}/{len(files)})[/] [bold]{f.name}[/]")
        try:
            res = pipe.make(str(f))
            aln = res.song.load_alignment()
            ok, blocking = ready_for_publish(aln.lines)
            if ok:
                ready_n += 1
                table.add_row(res.song.name, "[green]READY[/]", f"{len(aln.lines)} lines clean")
            else:
                review_n += 1
                summary = ", ".join(f"L{x.line_idx + 1}:{x.code}" for x in blocking[:4])
                table.add_row(res.song.name, "[yellow]QUARANTINE[/]", summary)
        except Exception as exc:
            fail_n += 1
            table.add_row(f.name, "[red]ERROR[/]", escape(str(exc))[:80])

    out.print()
    out.print(table)
    out.print(
        f"[green]{ready_n} ready[/], [yellow]{review_n} quarantined for review[/], [red]{fail_n} failed[/]"
    )


@app.command("ls")
def list_songs(config: ConfigOpt = None) -> None:
    """List songs in your library."""
    cfg = _cfg(config)
    lib = cfg.library_path
    table = Table(show_edge=False, header_style="bold")
    for col in ("song", "lyrics", "stems", "aligned", "video"):
        table.add_column(col)
    tick = lambda ok: "[green]✓[/]" if ok else "[dim]–[/]"  # noqa: E731
    for d in sorted(p for p in lib.glob("*/") if (p / "meta.json").exists()):
        sd = SongDir(d)
        video = any(sd.out_dir.glob("*.mp4"))
        table.add_row(
            sd.name,
            tick(sd.lyrics_file()),
            tick(sd.stems_path.exists()),
            tick(sd.alignment_path.exists()),
            tick(video),
        )
    out.print(table if table.row_count else f"[dim]library is empty: {lib}[/]")


@app.command()
def doctor(config: ConfigOpt = None) -> None:
    """Check system dependencies, optional extras and hardware."""
    from deepcuts import audio

    cfg = _cfg(config)
    rows: list[tuple[str, bool, str]] = []
    rows.append(("python", sys.version_info >= (3, 11), sys.version.split()[0]))
    for binary in ("ffmpeg", "ffprobe"):
        try:
            rows.append((binary, True, audio.require(binary)))
        except DeepcutsError as exc:
            rows.append((binary, False, str(exc)))
    rows.append(("ffmpeg libass", audio.has_filter("ass"), "needed to burn karaoke subtitles"))
    extras = {
        "audio_separator": "separate",
        "ctc_forced_aligner": "align",
        "whisperx": "see README",
        "pyannote.audio": "diarize",
        "yt_dlp": "download",
        "syncedlyrics": "lyrics",
    }
    for module, extra in extras.items():
        found = importlib.util.find_spec(module.split(".")[0]) is not None
        how = "see README > WhisperX" if extra == "see README" else f"uv sync --extra {extra}"
        rows.append((module, found, "installed" if found else f"optional: {how}"))
    if importlib.util.find_spec("torch"):
        from deepcuts.stages.align import resolve_device

        dev = resolve_device("auto")
        rows.append(
            ("torch device", True, dev + ("" if dev != "cpu" else " (separation will be slow)"))
        )
    for name, env in (
        ("HF token", cfg.diarize.hf_token_env),
        ("MVSEP token", cfg.mvsep.api_token_env),
    ):
        rows.append(
            (
                name,
                bool(os.environ.get(env)),
                f"${env}" + ("" if os.environ.get(env) else " not set (optional)"),
            )
        )
    if cfg.compute == "modal" or importlib.util.find_spec("modal"):
        has_modal = importlib.util.find_spec("modal") is not None
        token = Path("~/.modal.toml").expanduser().exists() or bool(
            os.environ.get("MODAL_TOKEN_ID")
        )
        gpu = cfg.modal.gpu if isinstance(cfg.modal.gpu, str) else " > ".join(cfg.modal.gpu)
        detail = f"compute = {cfg.compute}, gpu = {gpu}"
        if not has_modal:
            detail += " (uv sync --extra modal)"
        elif not token:
            detail += " (run: uv run modal token new)"
        rows.append(("modal", has_modal and token, detail))
    if cfg.compute == "worker":
        from deepcuts.remote.http_worker import ping_worker

        try:
            info = ping_worker(cfg)
            rows.append(
                (
                    "worker",
                    True,
                    f"{cfg.worker.url} -> {info.get('gpu')} ({info.get('vram_gb')} GB)",
                )
            )
        except DeepcutsError as exc:
            rows.append(("worker", False, str(exc)))
    rows.append(("library", True, str(cfg.library_path)))
    table = Table(show_edge=False, show_header=False)
    for name, ok, detail in rows:
        table.add_row("[green]✓[/]" if ok else "[yellow]·[/]", name, f"[dim]{escape(detail)}[/]")
    out.print(table)


@app.command("mvsep-algorithms")
def mvsep_algorithms(
    query: Annotated[
        str, typer.Argument(help="Filter by name, e.g. 'karaoke' or 'roformer'.")
    ] = "",
) -> None:
    """List MVSEP sep_type ids and model options (for the mvsep config section)."""
    from deepcuts.stages.separate.mvsep import list_algorithms

    for algo in list_algorithms():
        name = str(algo.get("name", ""))
        if query.lower() not in name.lower():
            continue
        out.print(f"[bold]{algo.get('render_id')}[/]  {name}")
        for fld in algo.get("algorithm_fields") or []:
            opts = fld.get("options")
            if isinstance(opts, dict):
                preview = ", ".join(f"{k}={v}" for k, v in list(opts.items())[:12])
                out.print(f"     [dim]{fld.get('name')}: {preview}[/]")


def run() -> None:
    try:
        app()
    except DeepcutsError as exc:
        err.print(f"[red]✗[/] {exc}")
        raise SystemExit(1) from None


if __name__ == "__main__":
    run()
