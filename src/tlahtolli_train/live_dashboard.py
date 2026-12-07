"""Zero-overhead live training telemetry & interactive chart dashboard (port 40000)."""

from __future__ import annotations

import argparse
import contextlib
import http.server
import json
import re
import socketserver
import subprocess
from pathlib import Path
from urllib.parse import parse_qs, urlparse

STEP_RE = re.compile(
    r"step\s+(\d+)/(\d+)\s+\[(\w+)\]\s+\(([\d.]+)\s+ep\)\s+\|\s+"
    r"loss=([\d.]+)\s+\|\s+gn=([\d.]+)\s+\|\s+lr=([\deE.+-]+)\s+\|\s+"
    r"([\d,]+)\s+tok/s\s+\(\s*([\d.]+)\s+TF\)\s+\|\s+vram=([\d.]+)\s+GiB\s+\|\s+ETA=([\d.]+)m"
)
SFT_STEP_RE = re.compile(
    r"step\s+(\d+)/(\d+)\s+\[(\w+)\]\s+\|\s+loss=([\d.]+)\s+\|\s+gn=([\d.]+)\s+\|\s+"
    r"lr=([\deE.+-]+)\s+\|\s+([\d,]+)\s+real tok/s\s+\|\s+ETA=([\d.]+)m"
)
VAL_RE = re.compile(r"\[frontier_cpt\]\s+(?:Step-0 val|VAL step \d+):\s+(\{.*\})")
SFT_PREVAL_RE = re.compile(r"\[frontier_sft_v3\]\s+Pre-SFT val=(\{[^}]+\})")
SFT_VAL_RE = re.compile(r"\[frontier_sft_v3\]\s+VAL step (\d+):\s+val_sft=([\d.]+)")

HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>Tlahtolli Live Training Telemetry</title>
<style>
  :root {
    --bg:#0b0f17; --card:#131a26; --border:#233046; --fg:#e6edf7; --muted:#8fa1bc;
    --c1:#38bdf8; --c2:#34d399; --c3:#f59e0b; --c4:#f472b6; --c5:#a78bfa; --c6:#fb7185;
  }
  * { box-sizing:border-box; }
  body { margin:0; padding:18px; background:var(--bg); color:var(--fg); font:14px/1.45 -apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif; }
  .top { display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:12px; margin-bottom:14px; }
  h1 { margin:0; font-size:18px; letter-spacing:-0.01em; }
  .badge { display:inline-flex; align-items:center; gap:6px; padding:4px 10px; border-radius:999px; background:#102a1f; color:var(--c2); border:1px solid #1e4d37; font-size:12px; font-weight:600; }
  .dot { width:8px; height:8px; border-radius:50%; background:var(--c2); animation:pulse 1.5s infinite; }
  @keyframes pulse { 0%,100%{opacity:1} 50%{opacity:.3} }
  select { background:var(--card); color:var(--fg); border:1px solid var(--border); border-radius:8px; padding:6px 10px; font-size:13px; }
  .kpis { display:grid; grid-template-columns:repeat(auto-fit,minmax(170px,1fr)); gap:10px; margin-bottom:14px; }
  .kpi { background:var(--card); border:1px solid var(--border); border-radius:10px; padding:10px 12px; }
  .kpi .lbl { color:var(--muted); font-size:11px; text-transform:uppercase; letter-spacing:.05em; }
  .kpi .val { font-size:20px; font-weight:700; font-variant-numeric:tabular-nums; margin-top:2px; }
  .kpi .sub { color:var(--muted); font-size:11px; margin-top:2px; }
  .grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(460px,1fr)); gap:12px; margin-bottom:14px; }
  .card { background:var(--card); border:1px solid var(--border); border-radius:12px; padding:12px 14px; }
  .card h2 { margin:0 0 8px 0; font-size:13px; color:var(--muted); display:flex; justify-content:space-between; }
  svg { width:100%; height:220px; display:block; }
  .legend { display:flex; flex-wrap:wrap; gap:10px; font-size:11px; color:var(--muted); margin-top:6px; }
  .legend span { display:inline-flex; align-items:center; gap:4px; }
  .sw { width:10px; height:3px; display:inline-block; border-radius:2px; }
  pre { margin:0; max-height:220px; overflow:auto; background:#090d14; border:1px solid var(--border); border-radius:8px; padding:10px; font:11.5px/1.4 ui-monospace,SFMono-Regular,Menlo,monospace; color:#b7c6de; }
</style>
</head>
<body>
<div class="top">
  <div style="display:flex;align-items:center;gap:12px">
    <h1>Tlahtolli Frontier Training — Live B200 Telemetry</h1>
    <span class="badge"><span class="dot"></span><span id="status">LIVE · 3s</span></span>
  </div>
  <div style="display:flex;align-items:center;gap:8px">
    <label style="color:var(--muted);font-size:12px">Log:</label>
    <select id="logSel" onchange="poll()"></select>
  </div>
</div>

<div class="kpis" id="kpis"></div>

<div class="grid">
  <div class="card"><h2><span>Training Loss (Raw + EMA)</span><span id="lossLatest">—</span></h2><svg id="svgLoss" viewBox="0 0 560 220"></svg></div>
  <div class="card"><h2><span>Validation NLL — Nahuatl Buckets vs ES/EN Probes</span><span id="valLatest">—</span></h2><svg id="svgVal" viewBox="0 0 560 220"></svg><div class="legend" id="valLegend"></div></div>
  <div class="card"><h2><span>Gradient Norm &amp; WSD Learning Rate</span><span id="lrLatest">—</span></h2><svg id="svgLr" viewBox="0 0 560 220"></svg></div>
  <div class="card"><h2><span>Throughput (tok/s) &amp; End-to-End TFLOPS</span><span id="tpsLatest">—</span></h2><svg id="svgTps" viewBox="0 0 560 220"></svg></div>
</div>

<div class="card"><h2><span>Live Log Tail</span><span id="ts">—</span></h2><pre id="tail">Waiting for steps...</pre></div>

<script>
function drawChart(svgId, seriesList, opts={}) {
  const svg = document.getElementById(svgId);
  const W=560, H=220, L=52, R=16, T=12, B=26;
  const pts = seriesList.flatMap(s => s.data);
  if (!pts.length) {
    svg.innerHTML = '<text x="280" y="115" text-anchor="middle" fill="#64748b" font-size="13">Waiting for data points...</text>';
    return;
  }
  let xmin = Math.min(...pts.map(p=>p.x)), xmax = Math.max(...pts.map(p=>p.x));
  if (xmax === xmin) xmax = xmin + 1;
  let ymin = opts.ymin ?? Math.min(...pts.map(p=>p.y));
  let ymax = opts.ymax ?? Math.max(...pts.map(p=>p.y));
  if (ymax === ymin) { ymin -= 0.1; ymax += 0.1; }
  const pad = (ymax - ymin) * 0.08;
  if (opts.ymin == null) ymin -= pad;
  if (opts.ymax == null) ymax += pad;
  const sx = x => L + (x - xmin)/(xmax - xmin)*(W-L-R);
  const sy = y => H - B - (y - ymin)/(ymax - ymin)*(H-T-B);

  let html = '';
  for (let i=0; i<=4; i++) {
    const yv = ymin + (ymax - ymin)*(i/4);
    const yp = sy(yv);
    html += `<line x1="${L}" y1="${yp.toFixed(1)}" x2="${W-R}" y2="${yp.toFixed(1)}" stroke="#1e293b" stroke-width="1"/>`;
    const lbl = Math.abs(yv) < 0.01 && yv !== 0 ? yv.toExponential(1) : (Math.abs(yv) >= 1000 ? Math.round(yv).toLocaleString() : yv.toFixed(2));
    html += `<text x="${L-6}" y="${(yp+4).toFixed(1)}" text-anchor="end" fill="#8fa1bc" font-size="10">${lbl}</text>`;
  }
  for (let i=0; i<=4; i++) {
    const xv = Math.round(xmin + (xmax - xmin)*(i/4));
    const xp = sx(xv);
    html += `<text x="${xp.toFixed(1)}" y="${H-8}" text-anchor="middle" fill="#8fa1bc" font-size="10">${xv}</text>`;
  }
  if (opts.annealX && opts.annealX >= xmin && opts.annealX <= xmax) {
    const ax = sx(opts.annealX);
    html += `<rect x="${ax.toFixed(1)}" y="${T}" width="${(W-R-ax).toFixed(1)}" height="${H-T-B}" fill="rgba(52,211,153,0.08)"/>`;
    html += `<line x1="${ax.toFixed(1)}" y1="${T}" x2="${ax.toFixed(1)}" y2="${H-B}" stroke="#34d399" stroke-dasharray="4 3" stroke-width="1"/>`;
  }
  for (const s of seriesList) {
    if (!s.data.length) continue;
    const d = s.data.map((p,i)=>`${i===0?'M':'L'}${sx(p.x).toFixed(1)},${sy(p.y).toFixed(1)}`).join(' ');
    html += `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="${s.width||2}" opacity="${s.opacity||1}" ${s.dash?'stroke-dasharray="'+s.dash+'"':''}/>`;
    if (s.dots && s.data.length <= 30) {
      for (const p of s.data) {
        html += `<circle cx="${sx(p.x).toFixed(1)}" cy="${sy(p.y).toFixed(1)}" r="3.2" fill="${s.color}"/>`;
      }
    }
  }
  svg.innerHTML = html;
}

function ema(arr, alpha=0.25) {
  let e = null;
  return arr.map(p => { e = e == null ? p.y : alpha*p.y + (1-alpha)*e; return {x:p.x, y:e}; });
}

let initLogs = false;
async function poll() {
  try {
    const sel = document.getElementById('logSel');
    const q = sel.value ? ('?log=' + encodeURIComponent(sel.value)) : '';
    const r = await fetch('/api/state' + q);
    const d = await r.json();
    if (!initLogs && d.logs && d.logs.length) {
      sel.innerHTML = d.logs.map(n => `<option value="${n}" ${n===d.active_log?'selected':''}>${n}</option>`).join('');
      initLogs = true;
    }
    const g = d.gpu || {};
    const st = d.steps || [];
    const last = st[st.length - 1];
    const lastVal = (d.vals || [])[d.vals.length - 1];
    const pct = last ? (100 * last.step / Math.max(1, last.total)).toFixed(1) : '0.0';
    document.getElementById('kpis').innerHTML = [
      ['Progress', last ? `${last.step} / ${last.total}` : 'Starting…', last ? `${pct}% · ${last.phase} · ETA ${last.eta_m}m` : 'Step-0 Val / Warmup'],
      ['Train Loss', last ? last.loss.toFixed(4) : '—', last ? `gn ${last.gn.toFixed(2)} · LR ${last.lr.toExponential(2)}` : '—'],
      ['Val NAH PPL', lastVal?.nah_all_ppl ? lastVal.nah_all_ppl.toFixed(2) : '—', lastVal ? `NLL ${lastVal.nah_all_nll} · ES ${lastVal.probe_es_ppl||'—'} · EN ${lastVal.probe_en_ppl||'—'}` : 'Step-0 pending'],
      ['Throughput', last ? `${last.tok_s.toLocaleString()} tok/s` : '—', last?.tflops ? `${last.tflops.toFixed(1)} TFLOPS end-to-end` : '—'],
      ['B200 GPU', g.util != null ? `${g.util}% · ${g.power_w}W` : '—', g.mem_used_gib != null ? `${g.mem_used_gib} / ${g.mem_total_gib} GiB · ${g.temp_c}°C` : '—'],
    ].map(([l,v,s])=>`<div class="kpi"><div class="lbl">${l}</div><div class="val">${v}</div><div class="sub">${s}</div></div>`).join('');

    const annealStep = st.find(x => x.phase === 'ANNEAL' || x.phase === 'POLISH')?.step;
    const lossPts = st.map(x => ({x:x.step, y:x.loss}));
    drawChart('svgLoss', [
      {color:'#38bdf8', width:1.3, opacity:0.45, data:lossPts},
      {color:'#38bdf8', width:2.5, data:ema(lossPts, 0.25)},
    ], {annealX: annealStep});
    document.getElementById('lossLatest').textContent = last ? last.loss.toFixed(4) : '—';

    const valKeys = [
      ['nah_all_nll', 'NAH All', '#38bdf8', 2.6, ''],
      ['secular_mono_nll', 'Secular Mono', '#34d399', 1.8, ''],
      ['secular_parallel_nll', 'Secular Par', '#f59e0b', 1.8, ''],
      ['lexical_morph_nll', 'Lexical', '#a78bfa', 1.6, ''],
      ['probe_es_nll', 'ES Probe', '#f472b6', 1.8, '4 3'],
      ['probe_en_nll', 'EN Probe', '#fb7185', 1.8, '4 3'],
    ];
    const vSeries = valKeys.map(([k,lbl,c,w,dash]) => ({
      color:c, width:w, dash, dots:true,
      data:(d.vals||[]).filter(v => v[k] != null).map(v => ({x:v.step||0, y:v[k]}))
    }));
    drawChart('svgVal', vSeries, {annealX: annealStep});
    document.getElementById('valLegend').innerHTML = valKeys.map(([,lbl,c])=>`<span><i class="sw" style="background:${c}"></i>${lbl}</span>`).join('');
    document.getElementById('valLatest').textContent = lastVal ? `NAH NLL ${lastVal.nah_all_nll}` : '—';

    drawChart('svgLr', [
      {color:'#f59e0b', width:2, data:st.map(x=>({x:x.step, y:x.gn}))},
    ], {annealX: annealStep});
    document.getElementById('lrLatest').textContent = last ? `gn=${last.gn.toFixed(2)} | lr=${last.lr.toExponential(2)}` : '—';

    drawChart('svgTps', [
      {color:'#34d399', width:2.2, data:st.map(x=>({x:x.step, y:x.tok_s}))},
    ], {annealX: annealStep});
    document.getElementById('tpsLatest').textContent = last ? `${last.tok_s.toLocaleString()} tok/s` : '—';

    document.getElementById('tail').textContent = (d.tail || []).join('\n');
    document.getElementById('ts').textContent = new Date().toLocaleTimeString();
    document.getElementById('status').textContent = 'LIVE · 3s';
  } catch (e) {
    document.getElementById('status').textContent = 'RECONNECTING…';
  }
}
poll();
setInterval(poll, 3000);
</script>
</body>
</html>
"""


def get_gpu() -> dict[str, object]:
    try:
        out = (
            subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=name,utilization.gpu,memory.used,memory.total,power.draw,power.limit,temperature.gpu",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=2,
            )
            .strip()
            .splitlines()[0]
        )
        parts = [p.strip() for p in out.split(",")]
        return {
            "name": parts[0],
            "util": float(parts[1]),
            "mem_used_gib": round(float(parts[2]) / 1024.0, 1),
            "mem_total_gib": round(float(parts[3]) / 1024.0, 1),
            "power_w": round(float(parts[4]), 1),
            "power_limit_w": round(float(parts[5]), 0),
            "temp_c": float(parts[6]),
        }
    except Exception as exc:
        return {"error": str(exc)}


def parse_log(path: Path) -> dict[str, object]:
    steps: list[dict[str, object]] = []
    vals: list[dict[str, object]] = []
    if not path.exists():
        return {"steps": [], "vals": [], "tail": []}
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    for ln in lines:
        m = STEP_RE.search(ln)
        if m:
            steps.append(
                {
                    "step": int(m.group(1)),
                    "total": int(m.group(2)),
                    "phase": m.group(3),
                    "epoch": float(m.group(4)),
                    "loss": float(m.group(5)),
                    "gn": float(m.group(6)),
                    "lr": float(m.group(7)),
                    "tok_s": int(m.group(8).replace(",", "")),
                    "tflops": float(m.group(9)),
                    "vram": float(m.group(10)),
                    "eta_m": float(m.group(11)),
                }
            )
            continue
        ms = SFT_STEP_RE.search(ln)
        if ms:
            steps.append(
                {
                    "step": int(ms.group(1)),
                    "total": int(ms.group(2)),
                    "phase": ms.group(3),
                    "epoch": 0.0,
                    "loss": float(ms.group(4)),
                    "gn": float(ms.group(5)),
                    "lr": float(ms.group(6)),
                    "tok_s": int(ms.group(7).replace(",", "")),
                    "tflops": 0.0,
                    "vram": 0.0,
                    "eta_m": float(ms.group(8)),
                }
            )
            continue
        mv = VAL_RE.search(ln)
        if mv:
            with contextlib.suppress(ValueError, TypeError):
                d = json.loads(mv.group(1))
                d.setdefault("step", 0)
                vals.append(d)
            continue
        mspv = SFT_PREVAL_RE.search(ln)
        if mspv:
            with contextlib.suppress(ValueError, TypeError):
                d = json.loads(mspv.group(1))
                vals.append({"step": 0, "nah_all_nll": float(d.get("secular_mt", d.get("all", 0)))})
            continue
        msv = SFT_VAL_RE.search(ln)
        if msv:
            vals.append({"step": int(msv.group(1)), "nah_all_nll": float(msv.group(2))})
    return {"steps": steps, "vals": vals, "tail": lines[-30:]}


class _ThreadingTCPServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True


def make_handler(log_dir: Path) -> type[http.server.BaseHTTPRequestHandler]:
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            _ = (format, args)

        def do_GET(self) -> None:
            if self.path.startswith("/api/state"):
                logs = sorted(
                    [p.name for p in log_dir.glob("*.log")],
                    key=lambda n: (log_dir / n).stat().st_mtime,
                    reverse=True,
                )
                active = (
                    "exp002_stage1_wsd.log"
                    if "exp002_stage1_wsd.log" in logs
                    else (logs[0] if logs else "")
                )
                if "log=" in self.path:
                    qs = parse_qs(urlparse(self.path).query)
                    cand = Path(qs.get("log", [active])[0]).name
                    if (log_dir / cand).exists():
                        active = cand
                parsed = (
                    parse_log(log_dir / active) if active else {"steps": [], "vals": [], "tail": []}
                )
                payload = {"logs": logs, "active_log": active, "gpu": get_gpu(), **parsed}
                body = json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
            else:
                body = HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.end_headers()
                self.wfile.write(body)

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="Live training telemetry dashboard")
    parser.add_argument("--log-dir", type=Path, default=Path("/root/work/logs"))
    parser.add_argument("--port", type=int, default=40000)
    args = parser.parse_args()

    with _ThreadingTCPServer(("0.0.0.0", args.port), make_handler(args.log_dir)) as httpd:
        print(f"Live dashboard listening on 0.0.0.0:{args.port}", flush=True)
        httpd.serve_forever()


if __name__ == "__main__":
    main()
