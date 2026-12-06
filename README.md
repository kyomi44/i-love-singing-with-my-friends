# deepcuts 🎤

**Karaoke for deep cuts.** Point it at any track you own and get a karaoke video with the vocals removed and the words highlighted *on the beat*, without waiting for Sing King to cover it.

```
deepcuts make "~/Music/Broadcast - Pendulum.flac"
```

```
✓ ingest    Broadcast — Pendulum (232s)
✓ lyrics    41 lines from lrclib:123456 (synced)
✓ separate  vocals_mel_band_roformer.ckpt, mel_band_roformer_karaoke_becruily.ckpt
✓ align     ctc/islands, LRC was +1.32s off your audio (corrected)
✓ render    Broadcast - Pendulum (karaoke).mp4
```

## Why the timing is better than YouTube karaoke

Most bad karaoke timing comes from someone tapping along by hand, or from line-level LRC files timed against a different master than the one playing. deepcuts does it differently:

1. **Separate first (with auto-leak protection).** Mel-Band RoFormer isolates `vocals.wav` + `instrumental.wav`, then a karaoke model splits `lead.wav` + `backing.wav`. Alignment always runs on `vocals.wav` so double-tracked or reverby indie vocals never vanish, and `render` automatically detects if the karaoke splitter routed main lead vocals into `backing.wav` (`lead_in_backing`) and falls back to clean `instrumental.wav`.
2. **Strip out long instrumentals before aligning.** The default `islands` strategy fuses stem energy, neural VAD (Silero VAD), and vocal pitch voicing (SwiftF0) to extract the contiguous *vocal islands* where someone is actually singing—plus acoustic **syllable nuclei** to measure the singer's actual local singing rate. Long intros and solos disappear before alignment runs.
3. **Decouple macro structure from micro word boundaries.**
   - **Macro (song → lines):** **`Qwen3-ASR-0.6B`** (singing + BGM trained, PyTorch-native; falls back to `faster-whisper`) transcribes *only* the vocal islands and matches your known lyrics via fuzzy monotonic DP. Unsynced lyrics work out of the box, and LRC timestamps act as soft hints rather than brittle hard windows.
   - **Micro (lines → words):** Each bounded singing chunk is force-aligned with **20 ms monotonic MMS CTC** (`--aligner ctc`, default for smooth frame-by-frame flow across ~1,100 languages) or **`Qwen3-ForcedAligner-0.6B`** (`--aligner qwen3`, Apache 2.0, native CJK).
4. **Enforce physical singability & lock highlights to the voice.** Collapsed zero-duration tokens and frozen-neighbor pileups are rejected before monotonicity clamping and repaired via **two-brain CTC Viterbi / syllable-nuclei DP** (adapting automatically from slow ballads to fast rap). Word starts snap to vocal onsets (±60 ms), sustained notes hold while vocal $F_0$ stays voiced, and breaths pause the wipe instead of dragging.
5. **Observe, verify, and fix fast.** `deepcuts report` runs automatic alignment & stem-leakage checks (`split_line`, `crammed_line`, `runaway_word`, `lead_in_backing`), `deepcuts inspect` renders an interactive vocal-waveform + word-box timeline (`out/inspect.html`), `deepcuts eval` checks golden regression specs, and `deepcuts serve` lets you tweak any line by ear and re-render in seconds.

> "Diarization" (who is singing when) is a different problem from timing. deepcuts uses it only for **duets**, to colour lines by singer. Timing comes from forced alignment.

## Pipeline & Alignment Architecture

```
 source.flac ─► ingest ─► lyrics ─► separate ─────────────► align ─► (diarize) ─► render
   or URL          │         │         │                      │          │           │
                audio.wav   LRCLIB   vocals + instrumental   word      singer      .mp4  .ass
                meta.json   + more   lead + backing          timings   parts       .lrc  .json
                            or ASR   karaoke = inst + backing                      inspect.html
                                     (auto-fallback to inst on lead_in_backing)
```

Inside `align` (`strategy = "islands"`):

```
 vocals.wav ──► [1. Vocal Islands]   Energy + Silero VAD + SwiftF0 + Syllable Nuclei
                      │
                      ▼
                [2. Macro Structure] Qwen3-ASR-0.6B on islands only + fuzzy monotonic DP
                      │              (turns unsynced lyrics into grounded chunks; LRC = soft prior)
                      ▼
                [3. Micro Alignment] Bounded chunks -> 20 ms monotonic CTC (or Qwen3-ForcedAligner)
                      │
                      ▼
                [4. Singability]     Reject 0ms pileups -> Two-Brain CTC / Syllable-Nuclei DP repair
                      │              -> F0 voicing holds + vocal-onset snap + calibrated confidence
                      ▼
                [5. Render & Verify] 6s title card + \kf gradient Instrumental breaks
                                     + report / inspect / eval health checks
```

Every stage caches its output in the song folder and re-runs only when its inputs or settings change. Edit `lyrics.txt` and `deepcuts align` reruns. Tweak colours and only `render` reruns.

## Quickstart

```bash
# 1. system dependency: ffmpeg built with libass (the default builds from brew and apt include it)
brew install ffmpeg            # or: sudo apt install ffmpeg

# 2. install (Python 3.11–3.13)
git clone <this repo> deepcuts && cd deepcuts
uv sync --extra separate --extra align
#   Frontier alignment stack (Qwen3-ForcedAligner + Silero VAD + SwiftF0 + faster-whisper):
#   uv sync --extra separate --extra align-qwen
#   NVIDIA GPU: also  uv pip install "audio-separator[gpu]"   (separation is ~20x faster)

# 3. check everything
uv run deepcuts doctor

# 4. go
uv run deepcuts make "~/Music/Stereolab - French Disko.flac"
uv run deepcuts make "https://artist.bandcamp.com/track/..." -a "Artist" -t "Title"   # needs --extra download
```

Songs live in `~/deepcuts/<Artist - Title>/` (configurable). Play the `.mp4` on the TV however you already play YouTube: Chromecast, Plex, a USB stick, or a browser tab.

## No GPU? Use Modal

Separation and alignment can run on a serverless GPU at [Modal](https://modal.com). Everything else (lyrics, rendering, the editor) stays on your machine, and you don't install torch locally at all:

```bash
uv sync --extra modal
uv run modal token new                 # once: log in in the browser
uv run deepcuts make song.flac --compute modal
```

Or set `compute = "modal"` in your config to make it the default (`--compute local` overrides it per command). The first run builds the container image (a few minutes) and downloads the models into a Modal Volume. After that a song costs one container start plus about a minute of GPU time. GPUs are billed per second (L4 about $0.80/h; if no L4 is free it falls back to an A10G or T4, see `[modal] gpu`), so a song costs a few cents. Nothing runs, and nothing is billed, between songs.

The container runs the same stage code from this repo's `uv.lock`, so local and remote results match.

## Sing in the terminal

`player/` is a terminal karaoke player in Rust for songs you've rendered. It plays the karaoke track and shows the lyrics with the same two-row layout, letter-by-letter wipe and 3-2-1 countdowns as the video, and draws the cover art in the terminal during the intro.

```bash
cargo install --path player          # once (Rust from https://rustup.rs)
deepcuts-sing                        # pick a song from your library
deepcuts-sing salem                  # or any unique part of its name
```

| key | action |
|---|---|
| `space` | pause / play |
| `←` `→` | seek 5 s |
| `↑` `↓` | lyrics size: 1 plain text, 2–4 big block letters (`--size 3` to start that way) |
| `[` `]` | previous / next line (with a 1.5 s run-up) |
| `v` | guide vocals on/off (the singer, quietly) |
| `+` `-` | volume |
| `,` `.` | lyrics 20 ms earlier / later, e.g. for Bluetooth latency (`--sync-ms 200` to start that way) |
| `r` / `q` | restart / back to the list |

Big lyrics are drawn with block characters, since a program can't change the terminal's font size (⌘+ / ⌘− in the terminal app still works too). A size that doesn't fit the window steps down, and a long line shrinks on its own rather than getting cut off. Size 4 needs a window about 37 rows tall.

The lyrics follow the audio's own sample clock, so they can't drift from the music. Cover art is drawn in full colour on terminals with truecolor (iTerm2, Ghostty, WezTerm, kitty), and in 256 colours elsewhere (macOS Terminal). It reads `out/timing.json`, so re-render older songs once (`deepcuts render <song> --no-video`) to add the layout data it needs.

## Fixing timing by ear & regression evals

```bash
deepcuts report  "french disko"    # low-confidence lines + split/crammed/stem-leakage health checks
deepcuts inspect "french disko"    # interactive vocal-waveform + syllable-nuclei + word-box plot
deepcuts eval                      # run golden regression specs in evals/golden/ against your library
deepcuts serve   "french disko"    # opens the timing editor in your browser
deepcuts nudge   "french disko" --ms -120            # or shift the whole song
deepcuts nudge   "french disko" --ms 80 --line 12    # ...or a single line
```

`deepcuts report` also runs automatic alignment and stem-separation health checks (`split_line`, `crammed_line`, `runaway_word`, and `lead_in_backing` when the karaoke splitter routes double-tracked lead vocals into `backing.wav`, flagging tracks where `--backing remove` gives a cleaner karaoke mix).

The editor plays the karaoke track with the same two-row layout as the video. Low-confidence lines get a red dot.

| key | action |
|---|---|
| `space` / `←` `→` | play-pause / seek 5 s |
| `↑` `↓` / `⏎` | pick a line / replay it from just before |
| `[` `]` | whole-song offset ±10 ms (`⇧` = ±50) |
| `,` `.` | selected line ±20 ms (`⇧` = ±100) |
| `T` | **tap-sync**: press as the line starts, and it snaps there |
| `V` | toggle guide vocals (hear the singer quietly) |
| `S` / `R` | save to `overrides.json` / save and re-render the video |

Corrections live in `overrides.json`, separate from the machine alignment, so re-aligning never throws away your fixes. If you prefer the wipe to start a hair early, set `render.highlight_lead_ms = 60`.

## Lyrics

Lookup order: `--lyrics FILE` → an existing `lyrics.lrc`/`lyrics.txt` in the song folder → [LRCLIB](https://lrclib.net) (free, synced) → [syncedlyrics](https://github.com/moehmeni/syncedlyrics) providers (Musixmatch, NetEase…, `--extra lyrics`) → optional `--asr` transcription of the vocal stem ([WhisperX](#whisperx)), written out for you to proof-read.

Lyrics are a plain file you can edit:

```text
[Verse 1]                 ← section headers are dropped (and start a new screen)
@A I walked down to the harbour
@B and I followed you there
@AB we both sang this one  ← duet parts are coloured per singer
(ooh, ooh)                ← parentheticals render in italics

                          ← blank line = stanza break
```

## Separation

| setting | default | notes |
|---|---|---|
| `separation.vocal_model` | `vocals_mel_band_roformer.ckpt` | best vocal SDR in audio-separator's bundled benchmark; `audio-separator --list_models` for alternatives |
| `separation.karaoke_models` | becruily → gabox → aufr33/viperx Mel-RoFormer karaoke | splits lead from backing vocals; tried in order |
| `separation.backing` | `keep` | harmonies stay in the track, like real karaoke. `remove` gives a fully dry instrumental |
| `separation.backend` | `local` | `mvsep` sends jobs to [MVSEP](https://mvsep.com), which hosts the current leaderboard models (needs `MVSEP_API_TOKEN`; `deepcuts mvsep-algorithms roformer` lists model ids) |

## Duets

Tag lines `@A` / `@B` / `@AB` in the lyrics (most reliable), or try `deepcuts make song.flac --diarize` (`--extra diarize` plus a Hugging Face token with the [community-1](https://hf.co/pyannote/speaker-diarization-community-1) terms accepted). Diarization models are trained on speech. They do fine on clearly different voices and badly on stacked harmonies, and manual tags always win.

## WhisperX

WhisperX powers the `--asr` fallback and the alternative `--aligner whisperx`. It isn't an extra because it pins an older PyTorch, which would hold the separation models back for everyone. If you want it, install it into the same env and accept the downgrade, or keep a second env. Stems are cached on disk, so a second env never re-separates:

```bash
uv pip install whisperx                    # same env (downgrades torch)
uv run --with whisperx deepcuts make song.flac --asr    # or a throwaway overlay env
```

## Outputs (`<song>/out/`)

- `<song> (karaoke).mp4`: 1080p H.264 over a colour, image or looping video (see below), optional `--guide-vocals 0.15`
- **Intro, instrumentals, and background media**: each media slot can be an image *or* a video, in any combination.
  - The intro (`--cover FILE`) opens the video with the title underneath for a fixed duration (`render.title_duration = 6.0` s, shortened if lyrics start sooner). Without one, the art embedded in the audio file is used. Turn it off with `render.cover_intro = false`.
  - Any instrumental break longer than `render.instrumental_gap` (`10.0` s by default, including long intros after the title card) displays an `Instrumental` overlay that fills left-to-right with the highlight colour (`\kf`) as the next lyrics approach.
  - The background (`--background FILE`) sits behind the lyrics for the whole song. Videos loop, their own audio is ignored, and everything is dimmed by `render.background_dim`. `--background cover` uses the cover art, blurred, and `--background '#hex'` a plain colour.
  - Files are saved in the song folder as `cover.*` / `background.*` (you can also drop them there yourself), so re-renders, including from the editor, keep them.
- `lyrics.ass`: the karaoke subtitles (`\kf` wipes), playable over the stems in mpv/VLC
- `lyrics.lrc`: enhanced LRC with word timestamps
- `timing.json`: everything, for building your own player

## Configuration

Copy `deepcuts.example.toml` to `./deepcuts.toml` or `~/.config/deepcuts/config.toml`. Most options also have CLI flags (`deepcuts make --help`).

## Project layout

```
src/deepcuts/
  cli.py              typer CLI (make, lyrics, separate, align, diarize, render, serve, nudge, report, eval, ls, doctor)
  pipeline.py         stage orchestration + caching
  evals.py            alignment & stem-leakage health checks + golden regression runner
  config.py models.py workspace.py audio.py text.py
  stages/
    ingest.py         file/URL -> audio.wav + meta.json
    lyrics/           LRCLIB client, LRC parser/writer, ASR fallback
    separate/         audio-separator (local) and MVSEP (remote) backends
    align/            vocal islands (VAD+F0), coarse ASR match, Qwen3/CTC/WhisperX aligners, F0 polish
    diarize.py        pyannote turns -> singer per line
    render/           layout, ASS karaoke, ffmpeg video
  serve.py web/       browser timing editor
evals/golden/         golden regression specs for real tracks (no audio committed)
tests/                pure-logic tests + an ffmpeg render smoke test
docs/ARCHITECTURE.md  stage contracts and design notes
CLAUDE.md             context for Claude Code sessions (decisions, gotchas, next steps)
```

```bash
uv sync --extra dev && uv run pytest && uv run ruff check
```

## Prior art and credits

- **[karaoke-gen](https://github.com/nomadkaraoke/karaoke-gen)** by Nomad Karaoke is a mature end-to-end pipeline with a similar goal, and well worth trying. deepcuts takes a different, lyrics-first approach (vocal-island forced alignment of known lyrics, coarse structural matching, a by-ear editor) and aims to stay small and hackable.
- [python-audio-separator](https://github.com/nomadkaraoke/python-audio-separator): separation models and runtime
- [Qwen3-ForcedAligner](https://github.com/QwenLM/Qwen3-ASR): singing-capable audio-language forced alignment (Apache 2.0)
- [ctc-forced-aligner](https://github.com/MahmoudAshraf97/ctc-forced-aligner): MMS forced alignment (~1,100 languages)
- [Silero VAD](https://github.com/snakers4/silero-vad), [SwiftF0](https://github.com/lars76/swift-f0), [faster-whisper](https://github.com/SYSTRAN/faster-whisper): vocal-island detection and coarse island ASR
- [LRCLIB](https://lrclib.net): community synced lyrics
- [pyannote.audio](https://github.com/pyannote/pyannote-audio), [WhisperX](https://github.com/m-bain/whisperX), [MVSEP](https://mvsep.com)

## Licences and fair play

The code is MIT. Model weights carry their own licences. Notably, the MMS aligner checkpoint is **CC BY-NC 4.0** (fine for singing with friends, not for a commercial product), whereas `Qwen3-ForcedAligner-0.6B` is **Apache 2.0**. Use audio you own, and keep the karaoke versions for private use.

## Roadmap

- [ ] Party mode: queue + full-screen player for the TV, phones as remotes (the editor's renderer is most of it)
- [ ] Key/pitch shift per singer (rubberband) without re-separating
- [ ] Syllable-level wipes for melismas (split words across sung notes using pitch onsets)
- [x] ASR cross-check that flags lines where the fetched lyrics don't match what's sung (Stage 2 coarse island ASR + calibrated confidence)
- [ ] Batch mode over a folder or playlist; CDG+MP3 export for hardware machines
- [x] Japanese/Chinese lyrics: supported natively via `--aligner qwen3` (per-character span mapping back to lyric words)

## Status

Early but working. The full pipeline (local separation backend and CTC alignment, run on Modal) has been used on a real song end to end, and the first real run shaped the alignment logic: vocal-activity fitting and stricter low-confidence flagging. A 3-minute track takes about 2 minutes from file to video. Diarization and the MVSEP backend haven't been run on real audio yet. `deepcuts -v make …` shows debug logs, including timings from the Modal container.

Known limit: lines where a second voice sings *over* the lead, written as parentheticals (`Happily (there's no use fearing…)`), are aligned as if sung one after the other, so their wipe is wrong. They're flagged in `deepcuts report`, so you can fix them in the editor. Doing it properly means aligning the parenthetical against the backing stem (the karaoke model already puts that voice there) and rendering it as a second row.
