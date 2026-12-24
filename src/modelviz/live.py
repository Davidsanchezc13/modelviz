"""Live training dashboard: serve the tracer state over HTTP with polling.

:class:`LiveDashboard` wraps a :class:`TrainingTracer` in a background
``http.server`` thread: ``GET /`` serves a page that re-fetches
``GET /data.json`` every few seconds, so loss curves, stacked weight /
gradient ridges, and per-block activation heatmaps update while training
runs. ``serve(public=True)`` additionally opens the port through ngrok
for internet access (needs the ``ngrok`` CLI or the ``pyngrok`` package;
otherwise it raises with install instructions and keeps serving locally).
"""

from __future__ import annotations

import json
import shutil
import subprocess
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

POLL_MS = 2000


def _open_tunnel(port: int, timeout: float = 25.0) -> tuple[str, Any]:
    """Open an ngrok tunnel to ``port``; return (public_url, closer).

    Prefers the ``ngrok`` CLI (via its local API), falls back to
    ``pyngrok``. Raises RuntimeError when neither is available.
    """
    closer: Any = None
    if shutil.which("ngrok") is not None:
        proc = subprocess.Popen(
            ["ngrok", "http", str(port), "--log", "stdout"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        closer = proc
        deadline = time.time() + timeout
        url = None
        while time.time() < deadline:
            try:
                with urllib.request.urlopen(
                        "http://127.0.0.1:4040/api/tunnels",
                        timeout=2) as r:
                    data = json.load(r)
                for t in data.get("tunnels", []):
                    if t.get("proto") == "https":
                        url = t.get("public_url")
                        break
                    url = url or t.get("public_url")
                if url:
                    return url, closer
            except Exception:
                pass
            if proc.poll() is not None:
                break
            time.sleep(0.5)
        try:
            proc.terminate()
        except Exception:
            pass
        raise RuntimeError("ngrok started but exposed no tunnel "
                           "(is an ngrok account configured? run "
                           "`ngrok config add-authtoken <token>` once).")
    try:
        from pyngrok import ngrok as _ngrok
    except ImportError:
        raise RuntimeError(
            "internet mode needs ngrok: install the ngrok CLI "
            "(https://ngrok.com/download) or `pip install pyngrok`, "
            "then retry with public=True.")
    listener = _ngrok.connect(port, "http")
    return listener.public_url, ("pyngrok", listener)


class LiveDashboard:
    """Serve a TrainingTracer live in a background thread."""

    def __init__(self, tracer, host: str = "127.0.0.1", port: int = 0,
                 poll_ms: int = POLL_MS):
        self.tracer = tracer
        self.host = host
        self.port = port
        self.poll_ms = poll_ms
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._note = ""
        self._tunnel = None
        self.public_url: str | None = None
        self._arch_page: str | None = None

    # -- server ------------------------------------------------------
    def start(self) -> str:
        """Start serving in a background thread. Returns the local URL.

        A requested port that is already in use falls back to an
        ephemeral one, since the printed URL carries the actual port.
        """
        if self._server is not None:
            return self.url
        tracer = self.tracer
        dashboard = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, body: bytes, ctype: str):
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                if self.path == "/data.json":
                    snap = tracer.live_snapshot()
                    self._send(json.dumps(snap).encode("utf-8"),
                               "application/json")
                elif self.path in ("/", "/index.html"):
                    self._send(_live_page(
                        tracer, dashboard.arch_section()).encode("utf-8"),
                        "text/html; charset=utf-8")
                elif self.path == "/arch":
                    self._send(dashboard.arch_page().encode("utf-8"),
                               "text/html; charset=utf-8")
                elif self.path == "/health":
                    self._send(b'{"ok": true}', "application/json")
                else:
                    self.send_response(404)
                    self.end_headers()

        try:
            self._server = ThreadingHTTPServer((self.host, self.port),
                                               _Handler)
        except OSError:
            if self.port == 0:
                raise
            self._note = (f"port {self.port} busy, fell back to ephemeral")
            self._server = ThreadingHTTPServer((self.host, 0), _Handler)
        self.port = self._server.server_address[1]
        self._thread = threading.Thread(target=self._server.serve_forever,
                                        daemon=True)
        self._thread.start()
        return self.url

    @property
    def url(self) -> str:
        """Local URL (starts the server on first access)."""
        if self._server is None:
            return self.start()
        host = self.host if self.host != "0.0.0.0" else "127.0.0.1"
        return f"http://{host}:{self.port}/"

    def arch_page(self) -> str:
        """Full interactive architecture page, built once and cached.

        Same page as :func:`visualize_html`: double-click composite
        blocks, weight histograms, tensor visualizer with per-layer
        outputs. Built from the tracer's probe batch when tracked.
        """
        if self._arch_page is None:
            from .html import HtmlReport

            try:
                self._arch_page = HtmlReport(
                    self.tracer.model,
                    example_inputs=self.tracer.probe_inputs,
                    id_prefix="arch-").build()
            except Exception as e:
                self._arch_page = (
                    "<html><body><p>architecture unavailable: "
                    f"{e}</p></body></html>")
        return self._arch_page

    def arch_section(self) -> str:
        """Architecture graph embedded in the live page (cached).

        Same content as :meth:`arch_page`, namespaced so its toolbar
        and zoom drive only its own SVG. Snapshot from server start.
        """
        import re

        page = self.arch_page()
        m = re.search(r"<body[^>]*>(.*)</body>", page, re.S)
        if not m:
            return ('<p style="color:#94a3b8">architecture unavailable</p>')
        return (f'<div id="arch-section">'
                f'<div style="padding:12px 20px">'
                f'<h3 style="margin:4px 0">Model architecture '
                f'(snapshot at server start)</h3></div>'
                f"{m.group(1)}</div>")

    def serve(self, public: bool = False) -> str:
        """Start serving; with ``public=True`` also open an ngrok tunnel.

        Returns the URL to open (public tunnel URL when requested).
        """
        local = self.start()
        if not public:
            return local
        try:
            self.public_url, self._tunnel = _open_tunnel(self.port)
        except RuntimeError as e:
            print(f"[modelviz] {e}\n[modelviz] serving locally at {local}")
            return local
        print(f"[modelviz] public URL: {self.public_url} -> {local}",
              flush=True)
        return self.public_url

    def stop(self):
        """Shut down the server and any ngrok tunnel."""
        if self._tunnel is not None:
            try:
                if isinstance(self._tunnel, tuple):
                    from pyngrok import ngrok as _ngrok
                    _ngrok.disconnect(self._tunnel[1].public_url)
                else:
                    self._tunnel.terminate()
            except Exception:
                pass
            self._tunnel = None
            self.public_url = None
        if self._server is not None:
            try:
                self._server.shutdown()
                self._server.server_close()
            except Exception:
                pass
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=5)
            self._thread = None

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *exc):
        self.stop()
        return False


def _live_page(tracer, arch_section: str = "") -> str:
    """Polling dashboard page; dynamic content arrives via /data.json."""
    import html as _html

    title = f"{type(tracer.model).__name__} live training — modelviz"
    tpl = """<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>__TITLE__</title></head>
<body style="margin:0;background:#f8fafc;font-family:sans-serif">
<div style="padding:12px 20px">
<h2 style="margin:4px 0">__TITLE__ <span id="live-dot"
style="color:#16a34a;font-size:14px">● live</span></h2>
<p style="color:#475569;margin:4px 0" id="status">connecting…</p>
<div id="config" style="display:flex;flex-wrap:wrap;gap:12px"></div>
</div>
__ARCH__
<div style="padding:12px 20px"><h3 style="margin:4px 0">Loss and eval</h3></div>
<div style="padding:0 20px 8px 20px;display:flex;flex-wrap:wrap;gap:16px">
<div style="background:white;border:1px solid #e2e8f0;border-radius:10px;padding:10px">
<svg id="loss-svg" width="520" height="220" style="max-width:100%"></svg></div>
<div style="background:white;border:1px solid #e2e8f0;border-radius:10px;padding:10px">
<svg id="eval-svg" width="520" height="220" style="max-width:100%"></svg></div>
</div>
<div style="padding:12px 20px"><h3 style="margin:4px 0">Layer activations <span id="act-sched" style="font-weight:normal;color:#64748b;font-size:12px"></span></h3>
<p style="color:#475569;margin:4px 0">How each block transforms the same input
as training progresses — cooler blues are negative, reds positive.</p></div>
<div style="padding:0 20px 20px 20px" id="acts"></div>
<div style="padding:12px 20px"><h3 style="margin:4px 0">Stacked distributions per block</h3>
<p style="color:#475569;margin:4px 0">Drag a 3D object to rotate. Oldest ridge
blue, newest red.</p></div>
<div style="padding:0 20px 20px 20px" id="ridges"></div>
<script>
const POLL = __POLL__;
function esc(s) { return String(s).replace(/&/g, '&amp;')
  .replace(/</g, '&lt;').replace(/>/g, '&gt;'); }
function lineChart(id, pts, color, label) {
  const svg = document.getElementById(id);
  if (!pts.length) { svg.innerHTML = '<text x="10" y="20" font-size="12" fill="#94a3b8">waiting for data…</text>'; return; }
  const W = 520, H = 220, pad = 34;
  const xs = pts.map(p => p[0]), ys = pts.map(p => p[1]);
  let lo = Math.min(...ys), hi = Math.max(...ys);
  if (!(hi > lo)) { hi = lo + 1; }
  const X = i => pad + (xs[i] - xs[0]) / Math.max(xs[xs.length-1] - xs[0], 1) * (W - pad - 12);
  const Y = v => H - pad + 8 - (v - lo) / (hi - lo) * (H - pad - 26);
  const poly = pts.map((p, i) => X(i).toFixed(1) + ',' + Y(p[1]).toFixed(1)).join(' ');
  svg.innerHTML = '<polyline points="' + poly + '" fill="none" stroke="' + color + '" stroke-width="2"/>'
    + '<text x="4" y="16" font-size="11">' + esc(label) + '</text>'
    + '<text x="' + (W-4) + '" y="16" font-size="11" fill="#475569" text-anchor="end">max ' + hi.toPrecision(4) + '</text>'
    + '<text x="' + (W-4) + '" y="' + (H-6) + '" font-size="11" fill="#475569" text-anchor="end">min ' + lo.toPrecision(4) + ' · n=' + pts.length + '</text>';
}
function jet(t) {
  const r = Math.min(1, Math.max(0, 1.5 - Math.abs(4*t-3)));
  const g = Math.min(1, Math.max(0, 1.5 - Math.abs(4*t-2)));
  const b = Math.min(1, Math.max(0, 1.5 - Math.abs(4*t-1)));
  return 'rgb(' + Math.round(r*255) + ',' + Math.round(g*255) + ',' + Math.round(b*255) + ')';
}
function drawRidge(canvas, D) {
  const ctx = canvas.getContext('2d'), W = canvas.width, H = canvas.height;
  const yaw = canvas._yaw ?? -0.65, pitch = canvas._pitch ?? 1.02;
  const nR = D.rows.length, nX = D.xs.length;
  const rows = D.rows.map((r, j) => ({ r, j,
    depth: (j / Math.max(nR-1,1)) * Math.sin(yaw) + 0.5 * Math.cos(yaw) }));
  rows.sort((a, b) => a.depth - b.depth);
  const S = Math.min(W,H)*0.62, cx = W/2, cy = H*0.56;
  const cY = Math.cos(yaw), sY = Math.sin(yaw), sP = Math.sin(pitch), cP = Math.cos(pitch);
  const proj = (x, y, z) => {
    const x1 = (x-0.5)*2*cY - (y-0.5)*2*sY, y1 = (x-0.5)*2*sY + (y-0.5)*2*cY;
    return [cx + x1*S, cy + (y1*sP - z*1.6*cP)*S];
  };
  ctx.clearRect(0,0,W,H);
  ctx.fillStyle = '#64748b'; ctx.font = '11px sans-serif';
  ctx.textAlign = 'left';
  const st = D.steps;
  ctx.fillText('update ' + st[0] + (nR > 1 ? ' → ' + st[st.length-1] : ''), 8, 14);
  rows.forEach(({r, j}) => {
    const y = nR > 1 ? j/(nR-1) : 0.5;
    ctx.beginPath();
    let [sx0, sy0] = proj(0, y, 0); ctx.moveTo(sx0, sy0);
    for (let i = 0; i < nX; i++) { const [sx, sy] = proj(i/(nX-1), y, r[i]); ctx.lineTo(sx, sy); }
    const [sx1, sy1] = proj(1, y, 0); ctx.lineTo(sx1, sy1); ctx.closePath();
    ctx.fillStyle = jet(j / Math.max(nR-1,1)); ctx.globalAlpha = 0.85; ctx.fill();
    ctx.globalAlpha = 1; ctx.strokeStyle = '#0f172a'; ctx.lineWidth = 1; ctx.stroke();
  });
  // axes: X = value range, Y = update, Z = peak-normalized density
  ctx.globalAlpha = 1; ctx.strokeStyle = '#475569'; ctx.lineWidth = 1.5;
  ctx.fillStyle = '#475569'; ctx.font = '10px sans-serif';
  ctx.textAlign = 'center';
  const axis = (a, b) => {
    const [x0, y0] = proj(a[0], a[1], a[2]), [x1, y1] = proj(b[0], b[1], b[2]);
    ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1, y1); ctx.stroke();
  };
  axis([0,0,0], [1,0,0]); axis([0,0,0], [0,1,0]); axis([0,0,0], [0,0,1]);
  [0, 0.25, 0.5, 0.75, 1].forEach(t => {
    const [sx, sy] = proj(t, 0, 0);
    ctx.beginPath(); ctx.moveTo(sx, sy); ctx.lineTo(sx, sy + 4); ctx.stroke();
    ctx.fillText((D.lo + t * (D.hi - D.lo)).toFixed(2), sx, sy + 15);
  });
  const midX = proj(0.5, 0, 0);
  ctx.fillText('value', midX[0], midX[1] + 27);
  const yTicks = nR > 1 ? [[0, st[0]], [0.5, st[(nR - 1) >> 1]], [1, st[nR - 1]]] : [[0.5, st[0]]];
  yTicks.forEach(([y, s]) => {
    const [sx, sy] = proj(0, y, 0);
    ctx.beginPath(); ctx.moveTo(sx, sy); ctx.lineTo(sx - 4, sy); ctx.stroke();
    ctx.fillText('upd ' + s, sx - 8, sy + 3);
  });
  const yEnd = proj(0, 1, 0);
  ctx.fillText('update', yEnd[0] - 8, yEnd[1] - 8);
  [0, 0.5, 1].forEach(z => {
    const [sx, sy] = proj(0, 0, z);
    ctx.beginPath(); ctx.moveTo(sx, sy); ctx.lineTo(sx + 4, sy); ctx.stroke();
    ctx.fillText(z === 1 ? 'peak' : ('' + z), sx + 8, sy + 3);
  });
  const zEnd = proj(0, 0, 1);
  ctx.fillText('density', zEnd[0] + 8, zEnd[1] - 6);
  canvas._D = D;
}
let ridgeDrag = null;
document.addEventListener('mousedown', e => {
  const cv = e.target && e.target.closest ? e.target.closest('canvas[data-ridge]') : null;
  if (!cv || !cv._D) return;
  ridgeDrag = [cv, e.clientX, e.clientY, cv._yaw ?? -0.65, cv._pitch ?? 1.02];
});
window.addEventListener('mouseup', () => ridgeDrag = null);
window.addEventListener('mousemove', e => {
  if (!ridgeDrag) return;
  const [cv, x0, y0, yaw0, pitch0] = ridgeDrag;
  cv._yaw = yaw0 + (e.clientX - x0) * 0.008;
  cv._pitch = Math.min(1.45, Math.max(0.15, pitch0 + (e.clientY - y0) * 0.006));
  drawRidge(cv, cv._D);
});
function coolwarm(t) {
  t = Math.min(1, Math.max(0, t));
  const b = [59,76,192], m = [245,245,245], r = [180,4,38];
  const mix = (a,c,k) => Math.round(a + (c-a)*k);
  const c = t < 0.5 ? [mix(b[0],m[0],t*2), mix(b[1],m[1],t*2), mix(b[2],m[2],t*2)]
                    : [mix(m[0],r[0],(t-0.5)*2), mix(m[1],r[1],(t-0.5)*2), mix(m[2],r[2],(t-0.5)*2)];
  return 'rgb(' + c[0] + ',' + c[1] + ',' + c[2] + ')';
}
function drawHeat(canvas, grid) {
  const h = grid.length, w = grid[0].length;
  canvas.width = Math.max(120, w*4); canvas.height = Math.max(60, h*4);
  const ctx = canvas.getContext('2d');
  const flat = grid.flat(); let lo = Math.min(...flat), hi = Math.max(...flat);
  if (!(hi > lo)) { hi = lo + 1; }
  const cw = canvas.width / w, ch = canvas.height / h;
  for (let i = 0; i < h; i++) for (let j = 0; j < w; j++) {
    ctx.fillStyle = coolwarm((grid[i][j]-lo)/(hi-lo));
    ctx.fillRect(j*cw, i*ch, cw+1, ch+1);
  }
  return [lo, hi];
}
let ridgeCache = {};
async function tick() {
  let d;
  try { d = await (await fetch('data.json')).json(); }
  catch (e) { document.getElementById('status').textContent = 'reconnecting…'; return; }
  document.getElementById('status').textContent =
    'update ' + d.updates + ' · optimizer ' + (d.optimizer || 'none')
    + ' · train pts ' + d.train_loss.length + ' · eval pts ' + d.eval_scores.length;
  document.getElementById('act-sched').textContent =
    d.activation_every > 0
      ? '(probe batch, re-captured every ' + d.activation_every + ' updates)'
      : '(probe batch — activation tracking off)';
  lineChart('loss-svg', d.train_loss, '#b91c1c', 'train loss');
  lineChart('eval-svg', d.eval_scores, '#15803d', 'eval score');
  const cfg = document.getElementById('config');
  if (!cfg.dataset.done && (Object.keys(d.hyperparams).length || Object.keys(d.options).length)) {
    cfg.dataset.done = '1';
    const card = (h, rows) => '<div style="border:1px solid #e2e8f0;border-radius:10px;padding:10px 14px;background:white;min-width:240px">'
      + '<div style="font-size:13px;font-weight:bold;margin-bottom:6px">' + esc(h) + '</div>' + rows + '</div>';
    const tab = o => '<table>' + Object.keys(o).map(k =>
      '<tr><td style="color:#64748b;font-size:12px;padding-right:10px">' + esc(k) + '</td>'
      + '<td style="font-size:12px">' + esc(o[k]) + '</td></tr>').join('') + '</table>';
    cfg.innerHTML = card('Hyperparameters', tab(d.hyperparams)) + card('Options', tab(d.options));
  }
  const acts = document.getElementById('acts');
  acts.innerHTML = '';
  Object.keys(d.activations).forEach(key => {
    const a = d.activations[key];
    const div = document.createElement('div');
    div.style.cssText = 'border:1px solid #e2e8f0;border-radius:10px;padding:10px 14px;margin:0 0 14px 0;background:white';
    div.innerHTML = '<div style="font-size:13px;font-weight:bold">' + esc(a.label) + '</div>'
      + '<div style="font-size:11px;color:#64748b;margin-bottom:6px">update ' + a.step
      + ' · output [' + a.shape.join(' × ') + '] · ' + a.snaps + ' captures</div>';
    const cv = document.createElement('canvas');
    cv.style.cssText = 'max-width:100%;image-rendering:pixelated';
    div.appendChild(cv); acts.appendChild(div);
    drawHeat(cv, a.map);
  });
  const rg = document.getElementById('ridges');
  Object.keys(d.ridges).forEach(key => {
    const b = d.ridges[key];
    ['weights','grads'].forEach(kind => {
      if (!b[kind] || !b[kind].rows.length) return;
      const id = key + '::' + kind;
      let cv = document.getElementById('rg-' + btoa(id).replace(/=/g,''));
      if (!cv) {
        const div = document.createElement('div');
        div.style.cssText = 'border:1px solid #e2e8f0;border-radius:10px;padding:10px 14px;margin:0 0 14px 0;background:white';
        div.innerHTML = '<div style="font-size:13px;font-weight:bold">' + esc(b.label) + ' — ' + kind + '</div>';
        cv = document.createElement('canvas');
        cv.id = 'rg-' + btoa(id).replace(/=/g,'');
        cv.dataset.ridge = key; cv.dataset.kind = kind;
        cv.width = 460; cv.height = 340; cv.style.cursor = 'grab';
        div.appendChild(cv); rg.appendChild(div);
      }
      drawRidge(cv, b[kind]);
    });
  });
}
tick();
setInterval(tick, POLL);
</script>
</body></html>"""
    return tpl.replace("__TITLE__", _html.escape(title)).replace(
        "__POLL__", str(tracer_poll_ms(tracer))).replace(
        "__ARCH__", arch_section)


def tracer_poll_ms(tracer) -> int:
    """Poll interval hint for the live page (dashboard default)."""
    return POLL_MS
