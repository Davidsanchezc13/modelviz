"""Interactive HTML visualization.

``visualize_html`` writes a single self-contained HTML file (no network
needed): the model drawn as a directed graph where every composite block
opens on double-click into a theory-style dock diagram below the graph
(LSTM/GRU/RNN cells, attention, transformer layers, ...). Double-click
again to collapse.
"""

from __future__ import annotations

import html as _html
import os

import torch
import torch.nn as nn

from .docks import (build_dock, build_structural_dock, dock_height,
                     dock_kind, resolve_dock, structural_height)
from .graph import (ModelGraph, _block_dist, lift_blocks, trace_model)
from .render import _layered_positions

W, H = 1000, 700


def _xy(pos, w, h, W=W, H=H):
    x, y = pos
    cx = 70 + x * (W - 140)
    cy = 60 + (1 - y) * (H - 120)
    return cx - w / 2, cy - h / 2, cx, cy


CUBES_PER_LEVEL = 8
HEAT_SIDE = 48


def _cube_svg():
    """Small isometric cube icon for one tensor slice."""
    return ('<svg width="56" height="62" viewBox="0 0 56 62">'
            '<polygon points="6,22 14,12 46,12 38,22" fill="#94a3b8" '
            'stroke="#334155"/>'
            '<polygon points="38,22 46,12 46,44 38,54" fill="#475569" '
            'stroke="#334155"/>'
            '<rect x="6" y="22" width="32" height="32" fill="#64748b" '
            'stroke="#334155" stroke-width="1.5"/></svg>')


def _heatmap_png(t2d, max_side=HEAT_SIDE):
    """Downsampled diverging PNG data-URI of a 1D/2D tensor slice."""
    import base64
    import io

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import torch.nn.functional as F

    v = t2d.detach().float()
    if v.dim() == 1:
        v = v.unsqueeze(0)
    h, w = v.shape
    th, tw = max(1, min(h, max_side)), max(1, min(w, max_side))
    small = F.adaptive_avg_pool2d(v[None], (th, tw))[0]
    a = small.tolist()
    flat = [x for row in a for x in row]
    mx = max(max(abs(x) for x in flat), 1e-12)
    fig = plt.figure(figsize=(2.2, 2.0))
    ax = fig.add_axes([0.05, 0.05, 0.9, 0.9])
    ax.axis("off")
    ax.imshow(a, cmap="coolwarm", vmin=-mx, vmax=mx,
              interpolation="nearest", aspect="auto")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=60, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    uri = ("data:image/png;base64," +
           base64.b64encode(buf.getvalue()).decode("ascii"))
    return uri, (h, w, th, tw, min(flat), max(flat))


def _tensor_nav(t, title, uid):
    """Recursive slice navigator: cubes per leading dim, heatmap at ≤2D."""
    if t.numel() == 0:
        return f'<div style="font-size:11px;color:#94a3b8">{title}: empty</div>'
    if t.dim() == 0:
        return (f'<div style="font-size:11px;color:#475569">'
                f'{_html.escape(title)} = {float(t):.3g} (scalar)</div>')
    if t.dim() <= 2:
        uri, (h, w, th, tw, lo, hi) = _heatmap_png(t)
        shape = f"{h} × {w}" if t.dim() == 2 else f"{w}"
        return (
            f'<div style="font-size:11px;color:#475569">'
            f'{_html.escape(title)} [{shape}] → heatmap '
            f'(pooled {th}×{tw}, range [{lo:.2g}, {hi:.2g}])</div>'
            f'<img src="{uri}" alt="heatmap" '
            f'style="max-width:100%;image-rendering:pixelated"/>')
    n = t.shape[0]
    shown = min(n, CUBES_PER_LEVEL)
    cubes, subs = [], []
    for i in range(shown):
        uid[0] += 1
        sid = f"tnav{uid[0]}"
        cubes.append(
            f'<div style="text-align:center;cursor:pointer" '
            f'onclick="tnavToggle(\'{sid}\')">{_cube_svg()}'
            f'<div style="font-size:11px;color:#475569">[{i}]</div></div>')
        subs.append(
            f'<div id="{sid}" style="display:none;margin:6px 0 6px 12px;'
            f'padding-left:12px;border-left:2px solid #e2e8f0">'
            f'{_tensor_nav(t[i], f"{title}[{i}]", uid)}</div>')
    more = ("" if n <= shown else
            f'<div style="font-size:11px;color:#94a3b8">'
            f'+{n - shown} more slices</div>')
    return (
        f'<div style="font-size:11px;color:#475569">'
        f'{_html.escape(title)} dim 0: {n} slices</div>'
        f'<div style="display:flex;flex-wrap:wrap;gap:10px">'
        f'{"".join(cubes)}</div>{more}{"".join(subs)}')


def _canvas_size(pos):
    """Grow the canvas with the graph so dense levels get room to breathe.

    Width follows the widest depth level, height the number of levels;
    the svg sits in a scroll container, so big graphs pan instead of
    saturating.
    """
    from collections import Counter

    ys = Counter(round(p[1], 6) for p in pos.values())
    cols = max(ys.values()) if ys else 1
    return max(W, cols * 250 + 160), max(H, len(ys) * 68 + 120)


def _short(text, n):
    text = str(text)
    if len(text) <= n:
        return text
    # Middle-truncation: the tail carries the leaf name (e.g. attention
    # Q/K/V), which right-truncation would cut off.
    tail = max(n // 3, 4)
    head = n - 1 - tail
    return text[:head] + "…" + text[-tail:]


class HtmlReport:
    """Object-oriented builder for the interactive HTML graph page.

    Holds the model plus page options; :meth:`build` returns the page as
    a string and :meth:`write` saves it to disk. The module-level
    :func:`visualize_html` is this class run with defaults.
    """

    def __init__(self, model: nn.Module,
                 title: str | None = None,
                 collapse_repeats: int | None = None,
                 example_inputs=None, id_prefix: str = ""):
        self.model = model
        self.title = title
        self.collapse_repeats = collapse_repeats
        self.example_inputs = example_inputs
        self.id_prefix = id_prefix

    def build(self) -> str:
        """Compose the full self-contained HTML page and return it."""
        return _build_html_page(self.model, self.title,
                                self.collapse_repeats, self.example_inputs,
                                self.id_prefix)

    def write(self, save_path: str = "modelviz_graph.html") -> str:
        """Write the built page to disk. Returns the absolute file path."""
        path = os.path.abspath(save_path)
        with open(path, "w", encoding="utf-8") as f:
            f.write(self.build())
        return path


def _build_html_page(model, title, collapse_repeats,
                     example_inputs, id_prefix: str = "") -> str:
    """Compose the interactive graph page (module-level worker).

    ``id_prefix`` namespaces the toolbar IDs and scopes the SVG
    selectors so the page can be embedded inside another page
    (the live dashboard embeds it with prefix ``"arch-"``).
    """
    from .internals import expand_middle

    P = id_prefix
    S = f"#{P}section " if P else ""

    base = trace_model(model, example_inputs,
                       collapse_repeats)  # simple graph + meta
    # Reconstruct composite blocks that fx flattened into dotted targets.
    lifted = lift_blocks(base, model)
    # Decide per block: fused kernels and fx-hostile blocks with a documented
    # schematic get theory docks; everything else opens its traced structure.
    resolved = {}
    grouped_ids = set(getattr(base, "groups", {}))
    for nid, mod in base.meta.items():
        if nid not in base.nodes or nid in grouped_ids:
            continue
        if nid in lifted:
            resolved[nid] = ("traced", lifted[nid],
                             dock_kind(mod) or "custom")
            continue
        mode, payload = resolve_dock(mod, example_inputs)
        if mode is None:
            continue
        if mode == "theory":
            resolved[nid] = ("theory", payload, payload)
        elif mode == "summary":
            resolved[nid] = ("summary", payload, payload)
        else:
            resolved[nid] = ("traced", payload,
                             dock_kind(mod) or "custom")
    if not resolved:
        mode, payload = resolve_dock(model, example_inputs)
        if mode == "theory":
            # The whole model is one fused or fx-hostile block (e.g. a bare
            # nn.GRU): wrap it so it gets a collapsible block of its own.
            # Anything else keeps its flat overview, which already shows
            # the input-to-output structure.
            base = ModelGraph()
            base.add_node("input", "Input", "placeholder")
            base.add_node("top", type(model).__name__, type(model).__name__)
            base.meta["top"] = model
            base.add_node("output", "Output", "output")
            base.add_edge("input", "top")
            base.add_edge("top", "output")
            resolved["top"] = ("theory", payload, payload)
    grouped = dict(getattr(base, "groups", {}))
    for gid, inner in grouped.items():
        if gid not in base.nodes:
            continue
        rep = base.meta.get(gid)
        mode, payload = resolve_dock(rep, example_inputs)
        if mode == "theory":
            # Repeated fused/theory layers share one schematic: one dock
            # covers the whole stack (e.g. 28 identical decoder layers).
            resolved[gid] = ("theory", payload, payload)
        else:
            resolved[gid] = ("traced", inner, dock_kind(rep) or "custom")
    expandable = list(resolved)
    full = trace_model(model, example_inputs, collapse_repeats)
    expand_middle(full, full.meta)
    docked_set = set(resolved)
    dock_mode_of = {nid: mode for nid, (mode, _, _) in resolved.items()}

    pos = _layered_positions(full)
    base_pos = _layered_positions(base)
    W, H = _canvas_size(base_pos)
    docks = []
    oy = H + 10
    for nid, (mode, payload, tag) in resolved.items():
        if mode == "theory":
            h = dock_height(payload, base.meta[nid])
            docks.append((nid, mode, tag, None, 30, oy))
        elif mode == "summary":
            h = dock_height(payload, base.meta[nid])
            docks.append((nid, mode, tag, None, 30, oy))
        else:
            h = structural_height(payload)
            docks.append((nid, mode, tag, payload, 30, oy))
        oy += h + 30
    inner_of = {}  # inner node id -> parent collapsed id
    for nid in expandable:
        for vid in full.nodes:
            if vid.startswith(nid + "__"):
                inner_of[vid] = nid

    def is_inner(vid):
        return vid in inner_of

    # Collapsed boxes sit on the centroid of their generic inner chain, or on
    # their overview position when they open a traced structural dock.
    col_pos = {}
    for nid in expandable:
        if dock_mode_of.get(nid) == "traced":
            col_pos[nid] = base_pos.get(nid, (0.5, 0.5))
            continue
        pts = [pos[v] for v, p in inner_of.items() if p == nid and v in pos]
        if pts:
            col_pos[nid] = (sum(p[0] for p in pts) / len(pts),
                            sum(p[1] for p in pts) / len(pts))
        else:
            col_pos[nid] = (0.5, 0.5)

    start_expanded = False
    parts = []
    node_boxes = {}  # vid -> (x, y, w, h, cx, cy) for edge endpoints

    def draw_node(vid, label, sub, fill, stroke, w, h, extra=""):
        p = pos.get(vid, (0.5, 0.5))
        x, y, cx, cy = _xy(p, w, h, W, H)
        node_boxes[vid] = (x, y, w, h, cx, cy)
        parts.append(
            f'<g class="node" {extra}>'
            f'<rect x="{x:.0f}" y="{y:.0f}" width="{w}" height="{h}" rx="8" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="1.5"/>'
            f'<text x="{cx:.0f}" y="{cy - 4:.0f}" text-anchor="middle" '
            f'font-size="12" font-family="sans-serif" fill="#0f172a">'
            f'{_html.escape(_short(label, 30))}</text>'
            f'<text x="{cx:.0f}" y="{cy + 13:.0f}" text-anchor="middle" '
            f'font-size="10" font-family="sans-serif" fill="#64748b">'
            f'{_html.escape(_short(sub, 38))}</text></g>')

    # --- nodes ---
    for nid, node in base.nodes.items():
        if nid in expandable:
            p = col_pos[nid]
            x, y, cx, cy = _xy(p, 220, 62, W, H)
            node_boxes["COL:" + nid] = (x, y, 220, 62, cx, cy)
            disp = 'style="display:none"' if start_expanded else ""
            parts.append(
                f'<g class="node block" data-nid="{nid}" {disp}>'
                f'<title>Double-click to see inside</title>'
                f'<rect x="{x:.0f}" y="{y:.0f}" width="220" height="62" rx="10" '
                f'fill="#fef3c7" stroke="#d97706" stroke-width="2"/>'
                f'<text x="{cx:.0f}" y="{cy - 6:.0f}" text-anchor="middle" '
                f'font-size="13" font-weight="bold" font-family="sans-serif" '
                f'fill="#0f172a">⧉ {_html.escape(_short(node.label, 26))}</text>'
                f'<text x="{cx:.0f}" y="{cy + 14:.0f}" text-anchor="middle" '
                f'font-size="10" font-family="sans-serif" fill="#92400e">'
                f'double-click to expand</text></g>')
        elif nid not in inner_of:
            fill = {"placeholder": "#dbeafe", "input": "#dbeafe",
                    "output": "#dcfce7"}.get(node.op, "#f1f5f9")
            sub = f"{node.params:,} params" if node.params else node.op
            draw_node(nid, node.label, sub, fill, "#334155", 210, 52)
    for vid, node in full.nodes.items():
        if vid in inner_of and inner_of[vid] not in docked_set:
            disp = "" if start_expanded else 'style="display:none"'
            draw_node(vid, node.label, "inner working", "#ffffff", "#64748b",
                      200, 46, extra=f'data-parent="{inner_of[vid]}" {disp}')

    # --- edges ---
    def line(a, b, cls, disp=""):
        if a not in node_boxes or b not in node_boxes:
            return
        _, ay, _, ah, acx, _ = node_boxes[a]
        _, by, _, _, bcx, _ = node_boxes[b]
        parts.append(
            f'<line class="{cls}" x1="{acx:.0f}" y1="{ay + ah:.0f}" '
            f'x2="{bcx:.0f}" y2="{by:.0f}" stroke="#334155" stroke-width="1.5" '
            f'marker-end="url(#arr)" {disp}/>')

    for (s, d) in full.edges:
        if is_inner(s) or is_inner(d):
            parent = inner_of.get(s, inner_of.get(d))
            if parent in docked_set:
                continue  # replaced by the docked diagram below
            disp = "" if start_expanded else 'style="display:none"'
            line(s, d, "e-exp", f'data-parent="{parent}" {disp}'.strip())
        else:
            line(s, d, "e-always")
    for (s, d) in base.edges:
        if s in expandable or d in expandable:
            other = d if s in expandable else s
            nid = s if s in expandable else d
            if other not in node_boxes:
                continue
            a, b = ("COL:" + nid, other) if s in expandable else (other, "COL:" + nid)
            disp = 'style="display:none"' if start_expanded else ""
            line(a, b, "e-col", f'data-nid="{nid}" {disp}'.strip())
    # Docked diagrams + their connector edges.
    for nid, mode, tag, inner, ox, oy in docks:
        preds = [s for s, d in base.edges if d == nid]
        succs = [d for s, d in base.edges if s == nid]
        if mode == "traced":
            dock_title = (f"{base.nodes[nid].label} — traced inner structure"
                          if nid in grouped else None)
            parts.append(build_structural_dock(nid, base.meta[nid], tag,
                                               inner, ox, oy, preds, succs,
                                               node_boxes, title=dock_title))
        else:
            parts.append(build_dock(tag, nid, base.meta[nid], ox, oy, preds,
                                   succs, node_boxes))

    # --- weight-distribution panel: one histogram card per block ---
    dist_cards = []
    for nid, node in base.nodes.items():
        if nid in grouped:
            mods = base.group_mods.get(nid, [base.meta.get(nid)])
        else:
            mods = [base.meta.get(nid)]
        dist = _block_dist(mods)
        if not dist["n"]:
            body = '<p style="font-size:11px;color:#64748b">no params</p>'
        else:
            counts = dist["counts"]
            mx = max(counts) or 1
            bw = 220 / len(counts)
            bars = []
            for i, c in enumerate(counts):
                bh = round(c / mx * 52)
                bars.append(
                    f'<rect class="hbar" x="{i * bw + 1:.1f}" '
                    f'y="{60 - bh}" width="{bw - 2:.1f}" height="{bh}" '
                    f'fill="#334155"><title>{c} weights</title></rect>')
            bars.append(
                f'<line x1="0" y1="60" x2="220" y2="60" stroke="#94a3b8" '
                f'stroke-width="1"/>')
            body = (
                f'<svg width="220" height="66" viewBox="0 0 220 66">'
                f'{"".join(bars)}</svg>'
                f'<div style="font-size:11px;color:#475569">'
                f'avg {dist["mean"]:.2g} ± {dist["std"]:.2g} · '
                f'rms {dist["rms"]:.2g}</div>'
                f'<div style="font-size:11px;color:#94a3b8">'
                f'range [{dist["lo"]:.2g}, {dist["hi"]:.2g}] · '
                f'n={dist["n"]:,}</div>')
        dist_cards.append(
            f'<div style="border:1px solid #e2e8f0;border-radius:10px;'
            f'padding:10px 12px;width:250px;background:white">'
            f'<div style="font-size:13px;font-weight:bold;color:#0f172a">'
            f'{_html.escape(_short(node.label, 28))}</div>{body}</div>')
    dist_panel = "".join(dist_cards)

    # --- tensor visualizer: model input plus one card per layer output ---
    tnav_sections = []
    if example_inputs is not None:
        from .graph import _normalize_inputs, _output_activations

        iargs, ikwargs = _normalize_inputs(example_inputs)
        named = ([(f"input[{i}]", a) for i, a in enumerate(iargs)] +
                 [(str(k), v) for k, v in ikwargs.items()])
        named = [(k, v) for k, v in named if isinstance(v, torch.Tensor)]
        tuid = [0]
        for name, t in named:
            dims = " × ".join(str(s) for s in t.shape) or "scalar"
            tnav_sections.append(
                f'<div style="border:1px solid #e2e8f0;border-radius:10px;'
                f'padding:10px 14px;margin:0 0 12px 0;background:white">'
                f'<div style="font-size:13px;font-weight:bold;'
                f'color:#0f172a;margin-bottom:6px">'
                f'{_html.escape(name)} [{dims}] · {_html.escape(str(t.dtype))}'
                f'</div>'
                f'{_tensor_nav(t.detach().cpu(), name, tuid)}</div>')
        acts = _output_activations(model, example_inputs)
        if acts:
            tnav_sections.append(
                '<div style="font-size:13px;font-weight:bold;color:#0f172a;'
                'margin:14px 0 8px 0">Per-layer outputs</div>')
            for nid, node in base.nodes.items():
                if nid in grouped:
                    mods = base.group_mods.get(nid, [base.meta.get(nid)])
                else:
                    mods = [base.meta.get(nid)]
                t = next((acts.get(id(m)) for m in mods if m is not None
                          and id(m) in acts), None)
                if t is None or not isinstance(t, torch.Tensor):
                    continue
                dims = " × ".join(str(s) for s in t.shape) or "scalar"
                tnav_sections.append(
                    f'<div style="border:1px solid #e2e8f0;border-radius:10px;'
                    f'padding:10px 14px;margin:0 0 12px 0;background:white">'
                    f'<div style="font-size:13px;font-weight:bold;'
                    f'color:#0f172a;margin-bottom:6px">'
                    f'{_html.escape(_short(node.label, 28))} output '
                    f'[{dims}] · {_html.escape(str(t.dtype))}'
                    f'</div>'
                    f'{_tensor_nav(t, node.label, tuid)}</div>')
    if tnav_sections:
        tnav_panel = "".join(tnav_sections)
    else:
        tnav_panel = ('<p style="color:#64748b">No input tensor to show — '
                      'pass <code>example_inputs</code> to visualize the '
                      'model input.</p>')

    title = title or f"{type(model).__name__} — modelviz"
    hint = ("Double-click a ⧉ block to open its inner workings below the graph "
            "(theory-style for built-in layers, auto-traced for custom blocks); "
            "double-click again to collapse. "
            "Drag the zoom slider to inspect dense graphs in detail; "
            "the canvas grows with the graph and scrolls.")
    state_js = "true" if start_expanded else "false"
    svg = "\n".join(parts)
    page = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>{_html.escape(title)}</title></head>
<body style="margin:0;background:#f8fafc;font-family:sans-serif">
<div style="padding:12px 20px">
<h2 style="margin:4px 0">{_html.escape(title)}</h2>
<p style="color:#475569;margin:4px 0">{_html.escape(hint)}</p>
<button id="{P}expAll">Expand all</button>
<button id="{P}colAll">Collapse all</button>
<label style="margin-left:16px;color:#475569">Zoom
<input type="range" id="{P}zoom" min="0.4" max="2.5" step="0.05" value="1"
style="vertical-align:middle;width:180px"></label>
<span id="{P}zoomVal">100%</span>
</div>
<div style="overflow:auto;max-height:82vh;border:1px solid #e2e8f0">
<svg width="{W}" height="{H}" viewBox="0 0 {W} {H}" style="background:white;max-width:none">
<defs><marker id="arr" markerWidth="8" markerHeight="8" refX="7" refY="4"
orient="auto"><path d="M0,0 L8,4 L0,8" fill="none" stroke="#334155"
stroke-width="1.5"/></marker></defs>
<g id="{P}zoomRoot">
{svg}
</g>
</svg>
</div>
<div style="padding:12px 20px">
<h3 style="margin:4px 0">Weight distribution per block</h3>
<p style="color:#475569;margin:4px 0">One histogram of weight values per
block (middle 99% shown, outliers folded into the edge bins), with the
weight mean ± std and RMS. Hover a bar for its count.</p>
</div>
<div style="padding:0 20px 20px 20px">
<div style="display:flex;flex-wrap:wrap;gap:12px">
{dist_panel}
</div>
</div>
<div style="padding:12px 20px">
<h3 style="margin:4px 0">Tensor visualizer: model input</h3>
<p style="color:#475569;margin:4px 0">The input tensor the graph was traced
with, followed by one card per layer output from the same probe pass.
Click a cube to fix that slice and see the next dimension; the last
two dimensions render as a heatmap of the tensor scalars (blue = negative,
red = positive). Large tensors are average-pooled for display.</p>
</div>
<div style="padding:0 20px 20px 20px">
{tnav_panel}
</div>
<script>
function tnavToggle(id) {{
  const el = document.getElementById(id);
  if (el) el.style.display = el.style.display === 'none' ? '' : 'none';
}}
const expanded = {{}};
document.querySelectorAll('{S}g.block').forEach(g => {{
  const nid = g.dataset.nid;
  expanded[nid] = {state_js};
  g.style.cursor = 'pointer';
  g.addEventListener('dblclick', () => setBlock(nid, !expanded[nid]));
}});
function setBlock(nid, exp) {{
  expanded[nid] = exp;
  document.querySelectorAll(`[data-parent="${{nid}}"]`).forEach(el => {{
    el.style.display = exp ? '' : 'none';
  }});
  document.querySelectorAll(`[data-nid="${{nid}}"]`).forEach(el => {{
    if (el.classList.contains('block')) el.style.display = exp ? 'none' : '';
    else el.style.display = exp ? 'none' : '';
  }});
  refreshHeight();
}}
const svgEl = document.querySelector('{S}svg');
const zoomRoot = document.getElementById('{P}zoomRoot');
const zoomVal = document.getElementById('{P}zoomVal');
let zoom = 1, baseH = {H};
const BASE_W = {W};
function applyZoom() {{
  zoomRoot.setAttribute('transform', 'scale(' + zoom + ')');
  svgEl.setAttribute('width', Math.round(BASE_W * zoom));
  svgEl.setAttribute('height', Math.round(baseH * zoom));
  svgEl.setAttribute('viewBox', '0 0 ' + BASE_W + ' ' + baseH);
  zoomVal.textContent = Math.round(zoom * 100) + '%';
}}
document.getElementById('{P}zoom').oninput = e => {{
  zoom = parseFloat(e.target.value);
  applyZoom();
}};
function refreshHeight() {{
  baseH = {H};
  document.querySelectorAll('{S}g.dock').forEach(g => {{
    if (g.style.display !== 'none') baseH = Math.max(baseH, +g.dataset.bottom);
  }});
  applyZoom();
}}
refreshHeight();
document.getElementById('{P}expAll').onclick = () =>
  document.querySelectorAll('{S}g.block').forEach(g => setBlock(g.dataset.nid, true));
document.getElementById('{P}colAll').onclick = () =>
  document.querySelectorAll('{S}g.block').forEach(g => setBlock(g.dataset.nid, false));
</script>
</body></html>"""
    return page


def visualize_html(model: nn.Module,
                   save_path: str = "modelviz_graph.html", title: str | None = None,
                   collapse_repeats: int | None = None,
                   example_inputs=None) -> str:
    """Write an interactive HTML graph. Returns the absolute file path.

    Composite blocks start collapsed; double-click opens a theory-style
    diagram of their inner workings docked below the graph, double-click
    again collapses it. Below the graph, a weight-distribution panel
    draws one histogram of weight values per block, with its mean ± std
    and RMS, and a tensor visualizer panel lets you click through the
    model input tensor and one card per layer output: cubes for the
    leading dimensions, a heatmap of the tensor scalars for the last
    two. A zoom slider in the toolbar
    scales the whole drawing (40%–250%) so dense graphs can be
    inspected in detail.
    ``collapse_repeats=n`` merges runs of more than ``n`` identical layers
    in a row into single blocks (off by default); each merged block opens
    its inner chain on double-click. ``example_inputs`` runs one probe
    forward pass so layers sharing an input tensor fan out in parallel
    (e.g. attention Q/K/V) instead of drawing as a chain.
    """
    return HtmlReport(model, title, collapse_repeats,
                      example_inputs).write(save_path)
