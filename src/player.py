"""Self-contained HTML player: audio, speaker-colored waveform, seekable highlighted transcript."""

from __future__ import annotations

import base64
import html
import io
import json

import numpy as np
import soundfile as sf

from src.audio import SAMPLE_RATE

SPEAKER_COLORS = {"A": "#1f6fd1", "B": "#1a9e4b"}
SILENCE_COLOR = "#b8bec7"
WAVEFORM_BINS = 1000


def waveform_peaks(samples: np.ndarray, bins: int = WAVEFORM_BINS) -> list[float]:
    """Max absolute amplitude per bin, scaled to [0, 1]."""
    if len(samples) == 0:
        return []
    edges = np.linspace(0, len(samples), min(bins, len(samples)) + 1, dtype=int)
    peaks = np.maximum.reduceat(np.abs(samples), edges[:-1])
    top = float(peaks.max()) or 1.0
    return [round(float(p) / top, 3) for p in peaks]


def wav_data_uri(samples: np.ndarray) -> str:
    buffer = io.BytesIO()
    sf.write(buffer, np.clip(samples, -1, 1), SAMPLE_RATE, format="WAV", subtype="PCM_16")
    return "data:audio/wav;base64," + base64.b64encode(buffer.getvalue()).decode()


def player_html(samples: np.ndarray, segments: list[dict], height: int = 520) -> str:
    rows = "".join(
        f'<div class="row" data-start="{s["start"]}" data-end="{s["end"]}">'
        f'<span class="time">{s["start"]:.1f}–{s["end"]:.1f}s</span>'
        f'<span class="badge" style="background:{SPEAKER_COLORS.get(s["speaker"], "#555")}">'
        f"Speaker {html.escape(s['speaker'])}</span>"
        f'<span class="text">{html.escape(s.get("text") or "")}</span></div>'
        for s in segments
    )
    data = {
        "peaks": waveform_peaks(samples),
        "duration": len(samples) / SAMPLE_RATE,
        "segments": [{"start": s["start"], "end": s["end"], "speaker": s["speaker"]} for s in segments],
        "colors": SPEAKER_COLORS,
        "silence": SILENCE_COLOR,
    }
    legend = "".join(
        f'<span class="badge" style="background:{color}">Speaker {name}</span>'
        for name, color in SPEAKER_COLORS.items()
    )
    transcript_height = height - 190
    rows = rows or '<div class="empty">No speech segments.</div>'
    return f"""
<div id="player">
  <audio id="audio" controls preload="auto" src="{wav_data_uri(samples)}"></audio>
  <canvas id="wave" height="110"></canvas>
  <div class="legend">{legend}<span class="hint">Click the waveform or a transcript row to seek.</span></div>
  <div id="transcript" style="height:{transcript_height}px">{rows}</div>
</div>
<style>
  body {{ margin:0; font-family: system-ui, sans-serif; color:#111; }}
  #audio {{ width:100%; }}
  #wave {{ width:100%; display:block; cursor:pointer; border:1px solid #ccc; border-radius:4px; margin:6px 0; }}
  .legend {{ font-size:13px; margin-bottom:6px; }}
  .hint {{ color:#444; margin-left:8px; }}
  #transcript {{ overflow-y:auto; border:1px solid #ccc; border-radius:4px; }}
  .row {{ display:flex; gap:10px; padding:7px 10px; border-left:5px solid transparent;
          border-bottom:1px solid #eee; cursor:pointer; align-items:baseline; }}
  .row:hover {{ background:#eef3fb; }}
  .row.active {{ background:#101820; color:#fff; border-left-color:#ff3b30; }}
  .time {{ font-variant-numeric:tabular-nums; min-width:92px; font-size:13px; }}
  .badge {{ color:#fff; border-radius:10px; padding:1px 8px; font-size:12px; white-space:nowrap; margin-right:4px; }}
  .empty {{ padding:10px; color:#444; }}
</style>
<script>
const data = {json.dumps(data)};
const audio = document.getElementById('audio');
const canvas = document.getElementById('wave');
const box = document.getElementById('transcript');
const rows = Array.from(box.querySelectorAll('.row'));
function speakerAt(t) {{
  for (const s of data.segments) if (t >= s.start && t < s.end) return s.speaker;
  return null;
}}
const binColors = data.peaks.map((_, i) => {{
  const sp = speakerAt((i + 0.5) / data.peaks.length * data.duration);
  return sp ? (data.colors[sp] || '#555') : data.silence;
}});
function draw() {{
  const w = canvas.clientWidth, h = canvas.height;
  if (canvas.width !== w) canvas.width = w;
  const ctx = canvas.getContext('2d');
  ctx.clearRect(0, 0, w, h);
  const n = data.peaks.length, mid = h / 2;
  for (let i = 0; i < n; i++) {{
    ctx.fillStyle = binColors[i];
    const amp = Math.max(1, data.peaks[i] * (mid - 4));
    ctx.fillRect(i / n * w, mid - amp, Math.max(1, w / n), 2 * amp);
  }}
  const px = audio.currentTime / Math.max(data.duration, 1e-6) * w;
  ctx.fillStyle = '#d00000';
  ctx.fillRect(px - 1, 0, 3, h);
}}
let current = -1;
function sync() {{
  const t = audio.currentTime;
  const idx = rows.findIndex(r => t >= +r.dataset.start && t < +r.dataset.end);
  if (idx !== current) {{
    if (current >= 0) rows[current].classList.remove('active');
    current = idx;
    if (idx >= 0) {{
      const row = rows[idx];
      row.classList.add('active');
      const top = row.offsetTop - box.offsetTop;
      if (top < box.scrollTop || top + row.offsetHeight > box.scrollTop + box.clientHeight)
        box.scrollTo({{top: top - box.clientHeight / 3, behavior: 'smooth'}});
    }}
  }}
  draw();
}}
function seek(t) {{ audio.currentTime = Math.min(Math.max(t, 0), data.duration); sync(); }}
canvas.addEventListener('click', e => {{
  const r = canvas.getBoundingClientRect();
  seek((e.clientX - r.left) / r.width * data.duration);
}});
rows.forEach(r => r.addEventListener('click', () => {{ seek(+r.dataset.start + 0.01); audio.play(); }}));
audio.addEventListener('timeupdate', sync);
audio.addEventListener('seeked', sync);
(function loop() {{ if (!audio.paused) sync(); requestAnimationFrame(loop); }})();
window.addEventListener('resize', draw);
draw();
</script>
"""
