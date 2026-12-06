"""Interactive vocal-waveform & alignment visual inspector (`deepcuts inspect <song>`).

Generates a self-contained HTML5 Canvas timeline (`<song>/out/inspect.html`) with zero external
dependencies so you can literally *see* aligned word boxes sitting on top of the vocal stem's
energy envelope, vocal islands, and detected syllable nuclei — plus click anywhere to play vocals
or karaoke with a live playhead.
"""

from __future__ import annotations

import html
import json
import os
from pathlib import Path

from deepcuts.evals import check_alignment
from deepcuts.models import Alignment, SongMeta, StemSet
from deepcuts.stages.align.islands import detect_islands, extract_vocal_features
from deepcuts.stages.align.singability import detect_syllable_nuclei, estimate_syllables
from deepcuts.workspace import SongDir


def build_inspect_payload(
    meta: SongMeta,
    aln: Alignment,
    levels_db: list[float],
    active: list[bool],
    onset_strength: list[float],
    frame_s: float,
    *,
    vocals_rel: str = "",
    karaoke_rel: str = "",
) -> dict:
    """Build the pure JSON payload consumed by the interactive waveform inspector."""
    islands = detect_islands(active, levels_db, None, None, frame_s)
    nuclei = detect_syllable_nuclei(levels_db, onset_strength, active, frame_s)
    issues = check_alignment(aln.lines)
    issue_lines = {iss.line_idx for iss in issues}

    # Normalize dB envelope into 0..1 amplitude for crisp canvas rendering (-65 dB -> 0, 0 dB -> 1).
    env = [round(max(0.0, min(1.0, (db + 65.0) / 65.0)), 3) for db in levels_db]

    lines_out = []
    for li, ln in enumerate(aln.lines):
        words_out = []
        for w in ln.words:
            if w.start is None or w.end is None:
                continue
            dur = max(1e-3, w.end - w.start)
            syl = estimate_syllables(w.text)
            words_out.append(
                {
                    "t": w.text,
                    "s": round(w.start, 3),
                    "e": round(w.end, 3),
                    "c": round(w.confidence, 3) if w.confidence is not None else None,
                    "sps": round(syl / dur, 2),
                }
            )
        lines_out.append(
            {
                "idx": li + 1,
                "text": ln.text,
                "s": round(ln.start, 3) if ln.start is not None else None,
                "e": round(ln.end, 3) if ln.end is not None else None,
                "bad": li in issue_lines,
                "words": words_out,
            }
        )

    return {
        "title": f"{meta.artist} — {meta.title}",
        "aligner": f"{aln.aligner}/{aln.strategy} ({aln.stem})",
        "duration": round(max(meta.duration, len(levels_db) * frame_s), 2),
        "frame_s": frame_s,
        "env": env,
        "islands": [[round(i.start, 3), round(i.end, 3)] for i in islands],
        "nuclei": nuclei,
        "lines": lines_out,
        "issues": [
            {"line": iss.line_idx + 1, "code": iss.code, "detail": iss.detail} for iss in issues
        ],
        "vocals_src": vocals_rel,
        "karaoke_src": karaoke_rel,
    }


def render_inspect_html(payload: dict) -> str:
    """Render a self-contained HTML5 Canvas alignment inspector."""
    title = html.escape(str(payload["title"]))
    data_json = json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>deepcuts inspect — {title}</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", sans-serif;
         background: #0d1017; color: #e6edf3; }}
  header {{ padding: 14px 20px; background: #141923; border-bottom: 1px solid #262e3d;
            display: flex; flex-wrap: wrap; gap: 14px; align-items: center; justify-content: space-between; }}
  h1 {{ margin: 0; font-size: 16px; font-weight: 600; }}
  .meta {{ font-size: 12px; color: #8b949e; }}
  .controls {{ display: flex; gap: 10px; align-items: center; font-size: 13px; }}
  button, select {{ background: #21262d; color: #e6edf3; border: 1px solid #30363d;
                    border-radius: 6px; padding: 5px 10px; cursor: pointer; font-size: 12px; }}
  button:hover {{ background: #30363d; }}
  .issues {{ padding: 8px 20px; background: #161b22; border-bottom: 1px solid #262e3d;
             display: flex; flex-wrap: wrap; gap: 6px; align-items: center; font-size: 12px; }}
  .pill {{ background: #3b1c1f; border: 1px solid #f85149; color: #ffb4ae;
           border-radius: 999px; padding: 2px 9px; cursor: pointer; }}
  .pill.ok {{ background: #122d1e; border-color: #2ea043; color: #7ee787; cursor: default; }}
  #scroll {{ width: 100%; overflow-x: auto; position: relative; background: #0d1017; }}
  canvas {{ display: block; cursor: crosshair; }}
  #tooltip {{ position: fixed; pointer-events: none; background: rgba(20,25,35,0.96);
              border: 1px solid #388bfd; border-radius: 6px; padding: 6px 9px;
              font-size: 12px; display: none; z-index: 20; white-space: nowrap; }}
  .legend {{ padding: 8px 20px; font-size: 12px; color: #8b949e; display: flex; gap: 16px; }}
  .dot {{ display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 4px; }}
</style>
</head>
<body>
<header>
  <div>
    <h1>{title}</h1>
    <div class="meta" id="meta"></div>
  </div>
  <div class="controls">
    <button id="playBtn">▶ Play</button>
    <select id="stemSel">
      <option value="vocals">Vocals stem</option>
      <option value="karaoke">Karaoke stem</option>
    </select>
    <label>Zoom <input id="zoom" type="range" min="25" max="220" value="80" /></label>
    <span id="clock" class="meta">0:00.00</span>
  </div>
</header>
<div class="issues" id="issues"></div>
<div id="scroll"><canvas id="cv" height="340"></canvas></div>
<div class="legend">
  <span><i class="dot" style="background:rgba(46,160,67,0.22)"></i>Vocal island</span>
  <span><i class="dot" style="background:#58a6ff"></i>Vocal envelope (dB)</span>
  <span><i class="dot" style="background:#f0883e"></i>Syllable nucleus</span>
  <span><i class="dot" style="background:#2ea043"></i>Word ≥65%</span>
  <span><i class="dot" style="background:#d29922"></i>Word 35–65%</span>
  <span><i class="dot" style="background:#f85149"></i>Low conf / health issue</span>
</div>
<div id="tooltip"></div>
<audio id="audio" preload="metadata"></audio>
<script>
const D = {data_json};
const cv = document.getElementById("cv");
const ctx = cv.getContext("2d");
const scrollEl = document.getElementById("scroll");
const zoomEl = document.getElementById("zoom");
const tip = document.getElementById("tooltip");
const audio = document.getElementById("audio");
const playBtn = document.getElementById("playBtn");
const stemSel = document.getElementById("stemSel");
const clockEl = document.getElementById("clock");

let pps = Number(zoomEl.value);
const H = 340, WAVE_TOP = 32, WAVE_H = 140, LINE_TOP = 185, WORD_H = 30;
let wordBoxes = [];

document.getElementById("meta").textContent =
  `${{D.aligner}} · ${{D.duration.toFixed(1)}}s · ${{D.islands.length}} vocal islands · ${{D.nuclei.length}} syllable nuclei · ${{D.lines.length}} lines`;

const issuesEl = document.getElementById("issues");
if (!D.issues.length) {{
  issuesEl.innerHTML = '<span class="pill ok">✓ 0 structural health issues</span>';
}} else {{
  issuesEl.innerHTML = '<span>Jump to issue:</span>';
  for (const iss of D.issues) {{
    const btn = document.createElement("button");
    btn.className = "pill";
    btn.textContent = `L${{iss.line}} ${{iss.code}}`;
    btn.title = iss.detail;
    btn.onclick = () => {{
      const ln = D.lines[iss.line - 1];
      if (ln && ln.s != null) {{
        scrollEl.scrollLeft = Math.max(0, ln.s * pps - 140);
        seekTo(Math.max(0, ln.s - 0.5));
      }}
    }};
    issuesEl.appendChild(btn);
  }}
}}

function setStem() {{
  const t = audio.currentTime || 0;
  const wasPlaying = !audio.paused;
  audio.src = stemSel.value === "karaoke" && D.karaoke_src ? D.karaoke_src : D.vocals_src;
  audio.currentTime = t;
  if (wasPlaying) audio.play().catch(() => {{}});
}}
stemSel.onchange = setStem;
setStem();

function fmt(t) {{
  const m = Math.floor(t / 60), s = (t % 60).toFixed(2).padStart(5, "0");
  return `${{m}}:${{s}}`;
}}

function seekTo(t) {{
  if (!audio.src) return;
  audio.currentTime = Math.max(0, Math.min(D.duration, t));
  clockEl.textContent = fmt(audio.currentTime);
  draw();
}}

playBtn.onclick = () => {{
  if (audio.paused) {{ audio.play().catch(() => {{}}); playBtn.textContent = "⏸ Pause"; }}
  else {{ audio.pause(); playBtn.textContent = "▶ Play"; }}
}};
audio.onended = () => {{ playBtn.textContent = "▶ Play"; }};

function draw() {{
  const W = Math.max(scrollEl.clientWidth, Math.ceil((D.duration + 2) * pps));
  if (cv.width !== W) cv.width = W;
  ctx.clearRect(0, 0, W, H);
  wordBoxes = [];

  // Time grid
  const step = pps >= 100 ? 1 : pps >= 50 ? 2 : 5;
  ctx.strokeStyle = "#1c2330"; ctx.fillStyle = "#6e7681"; ctx.font = "11px monospace";
  for (let t = 0; t <= D.duration; t += step) {{
    const x = t * pps;
    ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, H); ctx.stroke();
    ctx.fillText(fmt(t).slice(0, -3), x + 3, 14);
  }}

  // Vocal islands
  ctx.fillStyle = "rgba(46, 160, 67, 0.16)";
  for (const [a, b] of D.islands) {{
    ctx.fillRect(a * pps, WAVE_TOP, Math.max(1, (b - a) * pps), WAVE_H);
  }}

  // Mirrored RMS vocal envelope
  const midY = WAVE_TOP + WAVE_H / 2;
  ctx.fillStyle = "rgba(88, 166, 255, 0.72)";
  const barW = Math.max(1, D.frame_s * pps);
  for (let i = 0; i < D.env.length; i++) {{
    const a = D.env[i];
    if (a <= 0.01) continue;
    const h = a * (WAVE_H * 0.46);
    ctx.fillRect(i * D.frame_s * pps, midY - h, barW, h * 2);
  }}

  // Syllable nuclei ticks
  ctx.fillStyle = "#f0883e";
  for (const t of D.nuclei) {{
    ctx.fillRect(t * pps, WAVE_TOP, 1.5, 8);
  }}

  // Aligned lines & words (alternating 2 tracks so adjacent lines never collide)
  ctx.font = "11px -apple-system, sans-serif";
  for (const ln of D.lines) {{
    const track = (ln.idx - 1) % 2;
    const y = LINE_TOP + track * (WORD_H + 34);
    if (ln.s != null && ln.e != null) {{
      ctx.fillStyle = ln.bad ? "rgba(248,81,73,0.18)" : "rgba(255,255,255,0.04)";
      ctx.fillRect(ln.s * pps, y - 15, Math.max(2, (ln.e - ln.s) * pps), WORD_H + 18);
      ctx.fillStyle = ln.bad ? "#ff7b72" : "#8b949e";
      ctx.fillText(`L${{ln.idx}}`, ln.s * pps + 2, y - 4);
    }}
    for (const w of ln.words) {{
      const x = w.s * pps, bw = Math.max(2, (w.e - w.s) * pps);
      const col = ln.bad || (w.c != null && w.c < 0.35) || (w.e - w.s < 0.04)
        ? "#f85149" : (w.c != null && w.c < 0.65 ? "#d29922" : "#2ea043");
      ctx.fillStyle = col;
      ctx.globalAlpha = 0.85;
      ctx.fillRect(x, y, bw, WORD_H);
      ctx.globalAlpha = 1.0;
      ctx.strokeStyle = "#0d1017";
      ctx.strokeRect(x, y, bw, WORD_H);
      if (bw > 18) {{
        ctx.save();
        ctx.beginPath(); ctx.rect(x + 2, y, bw - 4, WORD_H); ctx.clip();
        ctx.fillStyle = "#ffffff";
        ctx.fillText(w.t, x + 4, y + 19);
        ctx.restore();
      }}
      wordBoxes.push({{ x, y, w: bw, h: WORD_H, word: w, line: ln.idx }});
    }}
  }}

  // Playhead
  if (audio.currentTime > 0) {{
    const px = audio.currentTime * pps;
    ctx.strokeStyle = "#ff4d6d"; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.moveTo(px, 0); ctx.lineTo(px, H); ctx.stroke();
    ctx.lineWidth = 1;
  }}
}}

cv.onclick = (ev) => {{
  const rect = cv.getBoundingClientRect();
  seekTo((ev.clientX - rect.left) / pps);
}};
cv.onmousemove = (ev) => {{
  const rect = cv.getBoundingClientRect();
  const mx = ev.clientX - rect.left, my = ev.clientY - rect.top;
  const hit = wordBoxes.find(b => mx >= b.x && mx <= b.x + b.w && my >= b.y && my <= b.y + b.h);
  if (hit) {{
    const w = hit.word, dur = ((w.e - w.s) * 1000).toFixed(0);
    tip.style.display = "block";
    tip.style.left = (ev.clientX + 12) + "px";
    tip.style.top = (ev.clientY + 12) + "px";
    tip.textContent = `L${{hit.line}} "${{w.t}}" · ${{w.s.toFixed(2)}}–${{w.e.toFixed(2)}}s (${{dur}}ms, ${{w.sps}} syl/s, conf=${{w.c ?? "?"}})`;
  }} else {{
    tip.style.display = "none";
  }}
}};
cv.onmouseleave = () => {{ tip.style.display = "none"; }};
zoomEl.oninput = () => {{ pps = Number(zoomEl.value); draw(); }};
function tick() {{
  if (!audio.paused) {{ clockEl.textContent = fmt(audio.currentTime); draw(); }}
  requestAnimationFrame(tick);
}}
draw();
tick();
</script>
</body>
</html>
"""


def write_inspect_html(song: SongDir, stems: StemSet | None = None) -> Path:
    """Extract the vocal envelope from `vocals.wav` and write `<song>/out/inspect.html`."""
    meta = song.load_meta()
    aln = song.load_alignment()
    stems = stems or song.load_stems()
    stem_path = stems.vocals if stems.vocals.exists() else song.audio
    feats = extract_vocal_features(stem_path, use_vad=False, use_f0=False)

    song.out_dir.mkdir(parents=True, exist_ok=True)
    dst = song.out_dir / "inspect.html"
    vocals_rel = os.path.relpath(stem_path, song.out_dir).replace(os.sep, "/")
    karaoke_rel = (
        os.path.relpath(stems.karaoke, song.out_dir).replace(os.sep, "/")
        if stems.karaoke.exists()
        else ""
    )
    payload = build_inspect_payload(
        meta,
        aln,
        feats.levels_db,
        feats.active,
        feats.onset_strength,
        feats.frame_s,
        vocals_rel=vocals_rel,
        karaoke_rel=karaoke_rel,
    )
    dst.write_text(render_inspect_html(payload), encoding="utf-8")
    return dst
