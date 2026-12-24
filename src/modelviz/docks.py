"""Theory-style dock diagrams for composite PyTorch blocks.

Each builder returns an SVG group (a detail card docked below the main
graph) plus connector edges. Double-clicking a block in the interactive HTML
view reveals its card; double-click again hides it. Layout mirrors the
textbook figures: gate boxes, Sig/tanh activations, pointwise ops and the
data flows between them.
"""

from __future__ import annotations

import html as _html

import torch.nn as nn

from .graph import _from_hierarchy, _trace_simple
from .transformer import is_hf_attention_block, is_hf_decoder_block

HEIGHTS = {
    "lstm": 400,
    "gru": 430,
    "rnn": 260,
    "enc": 400,
    "dec": 520,
    "encstack": 300,
    "decstack": 300,
    "hf_dec": 650,
}


def _mha_head_count(mod) -> int:
    for attr in ("num_heads", "num_attention_heads"):
        v = getattr(mod, attr, None)
        if isinstance(v, int) and v and not isinstance(v, bool):
            return max(1, min(v, 64))
    qp = getattr(mod, "q_proj", None)
    hd = getattr(mod, "head_dim", None)
    qo = getattr(qp, "out_features", None) if qp is not None else None
    if isinstance(qo, int) and isinstance(hd, int) and hd:
        return max(1, min(qo // hd, 64))
    return 4


def _mha_kv_heads(mod, H):
    """KV head count for GQA variants; None when unknown or equal to H."""
    kv = getattr(mod, "num_key_value_heads", None)
    if not isinstance(kv, int) or not kv:
        kp = getattr(mod, "k_proj", None)
        hd = getattr(mod, "head_dim", None)
        ko = getattr(kp, "out_features", None) if kp is not None else None
        kv = ko // hd if isinstance(ko, int) and isinstance(hd, int) and hd else None
    if isinstance(kv, int) and kv and kv != H:
        return kv
    return None


def _mha_embed_dim(mod):
    d = getattr(mod, "embed_dim", None)
    if isinstance(d, int) and d:
        return d
    for attr in ("hidden_size", "d_model"):
        d = getattr(mod, attr, None)
        if isinstance(d, int) and d:
            return d
    qp = getattr(mod, "q_proj", None)
    d = getattr(qp, "in_features", None) if qp is not None else None
    return d if isinstance(d, int) and d else "?"


def _mha_height(H):
    cols = min(H, 4)
    rows = (H + cols - 1) // cols
    grid_y = 140
    concat_y = grid_y + rows * (300 + 48) - 48 + 300 + 44
    return int(concat_y + 48 + 30 + 44 + 20)


def dock_kind(mod) -> str | None:
    """Return the dock diagram kind for ``mod``, or None for a plain box."""
    if isinstance(mod, nn.LSTM):
        return "lstm"
    if isinstance(mod, nn.GRU):
        return "gru"
    if isinstance(mod, nn.RNN):
        return "rnn"
    if isinstance(mod, nn.MultiheadAttention):
        return "mha"
    if isinstance(mod, nn.TransformerDecoderLayer):
        return "dec"
    if isinstance(mod, nn.TransformerEncoderLayer):
        return "enc"
    if isinstance(mod, nn.TransformerEncoder):
        return "encstack"
    if isinstance(mod, nn.TransformerDecoder):
        return "decstack"
    if is_hf_attention_block(mod):
        return "mha"
    if is_hf_decoder_block(mod):
        return "hf_dec"
    if any(True for _ in mod.named_children()):
        return "custom"
    return None


def dock_height(kind, mod) -> int:
    """Pixel height of a theory dock card."""
    if kind == "mha":
        return _mha_height(_mha_head_count(mod))
    return HEIGHTS[kind]


def structural_height(inner) -> int:
    """Pixel height of a traced structural dock card."""
    return 150 + max(_inner_depth(inner), 0) * 85


def build_dock(kind, nid, mod, ox, oy, preds, succs, node_boxes) -> str:
    """Build a hand-drawn theory dock (fused kernels, fx-hostile blocks)."""
    builder = {"lstm": _lstm_dock, "gru": _gru_dock, "rnn": _rnn_dock,
               "mha": _mha_dock, "enc": _enc_dock, "dec": _dec_dock,
               "encstack": _stack_dock, "decstack": _stack_dock,
               "hf_dec": _hf_dec_dock}[kind]
    return builder(nid, mod, ox, oy, preds, succs, node_boxes)


def build_structural_dock(nid, mod, kind_tag, inner, ox, oy, preds, succs,
                          node_boxes, title=None) -> str:
    """Build a dock from a traced inner graph (input-following structure)."""
    return _structural_dock(nid, mod, kind_tag, inner, ox, oy, preds, succs,
                            node_boxes, title=title)


_FUSED_KERNELS = (nn.LSTM, nn.GRU, nn.RNN)


def _has_structure(inner) -> bool:
    atoms = ("placeholder", "input", "output", "get_attr")
    interesting = [n for n in inner.nodes.values() if n.op not in atoms]
    n_mod = sum(1 for n in interesting
                if n.op not in ("call_function", "call_method"))
    return n_mod >= 1 or len(interesting) >= 2


def resolve_dock(mod, example_inputs=None):
    """Decide how a composite block's interior is rendered.

    ("theory", kind): fused kernels whose math executes as one op, so no
    input trace could reveal their insides — plus blocks fx cannot decompose
    that have a documented schematic. Textbook figure, labeled as such.
    ("traced", inner): everything reconstructible by following an input
    through the block, as a ModelGraph with in/out ports.
    None: atomic modules (no interior to show).
    """
    if isinstance(mod, nn.LSTM):
        return ("theory", "lstm")
    if isinstance(mod, nn.GRU):
        return ("theory", "gru")
    if isinstance(mod, nn.RNN):
        return ("theory", "rnn")
    if not any(True for _ in mod.named_children()):
        return (None, None)
    inner, via_fx = _inner_layout(mod, example_inputs)
    if via_fx:
        return ("traced", inner)
    kind = dock_kind(mod)
    if kind in ("mha", "enc", "dec", "hf_dec"):
        return ("theory", kind)
    if kind in ("encstack", "decstack"):
        return ("summary", kind)
    return ("traced", inner)


# --- shared pieces -----------------------------------------------------------

def _sub(base, sub, x, y, anchor="middle", size=13, fill="#0f172a"):
    return (f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" '
            f'font-family="sans-serif" fill="{fill}">{_html.escape(base)}'
            f'<tspan baseline-shift="sub" font-size="9">{_html.escape(sub)}</tspan></text>')


def _box(e, x, y, w, h, fill, stroke, main, sub=None, icon=None):
    e.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" fill="{fill}" '
             f'stroke="{stroke}" stroke-width="1.5"/>')
    if icon in ("sig", "tanh"):
        e.append(_sig_path(x + w / 2, y + 22, min(w - 68, 72), 18,
                           zero=(icon == "tanh")))
        line = main + (" " + sub[0] if sub else "")
        tail = f'<tspan baseline-shift="sub" font-size="9">{_html.escape(sub[1])}</tspan>' if sub else ""
        e.append(f'<text x="{x + w / 2}" y="{y + h - 12}" text-anchor="middle" font-size="12" '
                 f'font-family="sans-serif" fill="#0f172a">{_html.escape(line)}{tail}</text>')
        return
    e.append(f'<text x="{x + w / 2}" y="{y + h / 2 - 2}" text-anchor="middle" font-size="13" '
             f'font-weight="bold" font-family="sans-serif" fill="#0f172a">{_html.escape(main)}</text>')
    if sub is not None:
        e.append(_sub(sub[0], sub[1], x + w / 2, y + h / 2 + 15))


def _sig_path(cx, cy, w=56, h=16, stroke="#0f172a", zero=False):
    """Drawn S-curve activation icon; tanh gets a dashed zero axis."""
    x0, x1, y1, y0 = cx - w / 2, cx + w / 2, cy + h / 2, cy - h / 2
    dx = (x1 - x0) * 0.3
    e = []
    if zero:
        e.append(f'<line x1="{x0:.0f}" y1="{cy:.0f}" x2="{x1:.0f}" y2="{cy:.0f}" '
                 f'stroke="#94a3b8" stroke-width="1" stroke-dasharray="3 3"/>')
    e.append(f'<path d="M {x0:.0f} {y1:.0f} C {x0 + dx:.0f} {y1:.0f} {cx - dx:.0f} {cy:.0f} '
             f'{cx:.0f} {cy:.0f} C {cx + dx:.0f} {cy:.0f} {x1 - dx:.0f} {y0:.0f} '
             f'{x1:.0f} {y0:.0f}" fill="none" stroke="{stroke}" stroke-width="2.5" '
             f'stroke-linecap="round"/>')
    return "".join(e)


def _op(e, cx, cy, r, glyph, fill, stroke):
    e.append(f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="{fill}" stroke="{stroke}" '
             f'stroke-width="1.5"/>')
    c = r * 0.55
    if glyph == "×":
        e.append(f'<path d="M {cx - c:.1f} {cy - c:.1f} L {cx + c:.1f} {cy + c:.1f} '
                 f'M {cx - c:.1f} {cy + c:.1f} L {cx + c:.1f} {cy - c:.1f}" fill="none" '
                 f'stroke="#0f172a" stroke-width="2.5" stroke-linecap="round"/>')
    elif glyph == "+":
        e.append(f'<path d="M {cx - c:.1f} {cy:.1f} L {cx + c:.1f} {cy:.1f} '
                 f'M {cx:.1f} {cy - c:.1f} L {cx:.1f} {cy + c:.1f}" fill="none" '
                 f'stroke="#0f172a" stroke-width="2.5" stroke-linecap="round"/>')
    else:
        e.append(f'<text x="{cx}" y="{cy + 6}" text-anchor="middle" font-size="16" '
                 f'font-family="sans-serif" fill="#0f172a">{glyph}</text>')


def _wire(e, x1, y1, x2, y2, arrow=False):
    mark = ' marker-end="url(#arr)"' if arrow else ""
    e.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="#0f172a" '
             f'stroke-width="1.5"{mark}/>')


def _elbow(e, x1, y1, xm, ym, x2, y2):
    e.append(f'<line x1="{x1}" y1="{y1}" x2="{xm}" y2="{ym}" stroke="#0f172a" stroke-width="1.5"/>')
    e.append(f'<line x1="{xm}" y1="{ym}" x2="{x2}" y2="{y2}" stroke="#0f172a" '
             f'stroke-width="1.5" marker-end="url(#arr)"/>')


def _frame(e, kind, nid, oy, title, DW=940, DH=None):
    DH = DH if DH is not None else HEIGHTS[kind]
    e.append(f'<g class="dock" data-kind="{kind}" data-parent="{nid}" '
             f'data-bottom="{oy + DH + 10}" style="display:none" '
             f'transform="translate(30,{oy})">')
    e.append(f'<rect x="0" y="0" width="{DW}" height="{DH}" rx="12" fill="#ffffff" '
             f'stroke="#94a3b8" stroke-width="1.5"/>')
    e.append(f'<text x="470" y="20" text-anchor="middle" font-size="14" '
             f'font-weight="bold" font-family="sans-serif" fill="#0f172a">'
             f'{_html.escape(title)}</text>')


def _connectors(nid, preds, succs, node_boxes, ex, ey, xx, xy):
    con = []
    for p in preds:
        if p in node_boxes:
            _, py, _, ph, pcx, _ = node_boxes[p]
            con.append(
                f'<line class="e-exp" data-parent="{nid}" x1="{pcx:.0f}" y1="{py + ph:.0f}" '
                f'x2="{ex:.0f}" y2="{ey:.0f}" stroke="#334155" stroke-width="1.5" '
                f'marker-end="url(#arr)" style="display:none"/>')
    for s in succs:
        if s in node_boxes:
            _, sy, _, _, scx, _ = node_boxes[s]
            con.append(
                f'<line class="e-exp" data-parent="{nid}" x1="{xx:.0f}" y1="{xy:.0f}" '
                f'x2="{scx:.0f}" y2="{sy:.0f}" stroke="#334155" stroke-width="1.5" '
                f'marker-end="url(#arr)" style="display:none"/>')
    return con


def _cfg(mod):
    h = getattr(mod, "hidden_size", "?")
    nl = getattr(mod, "num_layers", 1)
    cfg = f"H={h}" + (f", x{nl} layers" if nl != 1 else "")
    if getattr(mod, "bidirectional", False):
        cfg += ", bidirectional"
    return cfg


# --- LSTM --------------------------------------------------------------------

def _lstm_dock(nid, mod, ox, oy, preds, succs, node_boxes):
    e = []
    _frame(e, "lstm", nid, oy, f"LSTM CELL — schematic inner architecture ({_cfg(mod)})")
    e.append('<rect x="85" y="30" width="215" height="210" rx="8" fill="none" '
             'stroke="#1d4ed8" stroke-width="1.5" stroke-dasharray="7 5"/>')
    e.append('<text x="192" y="254" text-anchor="middle" font-size="12" '
             'font-weight="bold" font-family="sans-serif" fill="#1d4ed8">Forget gate</text>')
    e.append('<rect x="300" y="30" width="310" height="210" rx="8" fill="none" '
             'stroke="#c2410c" stroke-width="1.5" stroke-dasharray="7 5"/>')
    e.append('<text x="455" y="254" text-anchor="middle" font-size="12" '
             'font-weight="bold" font-family="sans-serif" fill="#c2410c">Input gate</text>')
    e.append('<rect x="610" y="30" width="320" height="210" rx="8" fill="none" '
             'stroke="#15803d" stroke-width="1.5" stroke-dasharray="7 5"/>')
    e.append('<rect x="700" y="242" width="140" height="18" fill="#ffffff"/>')
    e.append('<text x="770" y="254" text-anchor="middle" font-size="12" '
             'font-weight="bold" font-family="sans-serif" fill="#15803d">Output gate</text>')
    # cell-state line C_{t-1} -> F(x) -> (+) -> C_t
    _wire(e, 60, 70, 183, 70)
    _op(e, 200, 70, 17, "×", "#e0f2fe", "#0369a1")
    _wire(e, 217, 70, 433, 70)
    _op(e, 450, 70, 17, "+", "#ffedd5", "#c2410c")
    _wire(e, 467, 70, 880, 70, arrow=True)
    e.append(_sub("C", "t-1", 22, 74, anchor="start"))
    e.append(_sub("C", "t", 884, 74, anchor="start"))
    # forget gate
    _box(e, 130, 160, 140, 64, "#dcfce7", "#15803d", "Sig", ("f", "t"), icon="sig")
    _wire(e, 200, 160, 200, 89, arrow=True)
    # input gate
    _box(e, 320, 160, 120, 64, "#dcfce7", "#15803d", "Sig", ("i", "t"), icon="sig")
    _box(e, 460, 160, 120, 64, "#fef9c3", "#a16207", "tanh", ("c", "t"), icon="tanh")
    _op(e, 450, 115, 15, "×", "#e0f2fe", "#0369a1")
    _elbow(e, 380, 160, 380, 115, 435, 115)
    _elbow(e, 520, 160, 520, 115, 465, 115)
    _wire(e, 450, 100, 450, 88, arrow=True)
    # output gate
    _box(e, 640, 160, 120, 64, "#fef9c3", "#a16207", "tanh", icon="tanh")
    _wire(e, 700, 70, 700, 160, arrow=True)
    _box(e, 780, 160, 120, 64, "#dcfce7", "#15803d", "Sig", ("o", "t"), icon="sig")
    _op(e, 770, 115, 15, "×", "#e0f2fe", "#0369a1")
    _elbow(e, 700, 160, 700, 115, 755, 115)
    _elbow(e, 840, 160, 840, 115, 785, 115)
    _wire(e, 770, 130, 770, 300, arrow=True)
    # bottom line: h_{t-1}, x_t in; h_t out (recurrence)
    _wire(e, 40, 300, 900, 300, arrow=True)
    e.append(_sub("x", "t", 8, 292, anchor="start", size=12))
    e.append(_sub("h", "t-1", 110, 330, size=12))
    e.append('<text x="110" y="345" text-anchor="middle" font-size="9" '
             'font-family="sans-serif" fill="#64748b">(recurrent)</text>')
    _wire(e, 110, 318, 110, 300)
    e.append(_sub("h", "t", 904, 304, anchor="start", size=12))
    for x in (200, 380, 520, 840):
        _wire(e, x, 300, x, 224, arrow=True)
    e.append('<text x="470" y="372" text-anchor="middle" font-size="11" '
             'font-family="sans-serif" fill="#64748b">Sig = sigmoid · tanh = tanh · '
             '× = pointwise multiply · + = pointwise add · → = vector flow</text>')
    e.append('</g>')
    con = _connectors(nid, preds, succs, node_boxes, ox + 40, oy + 300,
                      ox + 900, oy + 300)
    return "\n".join(e) + "\n" + "\n".join(con)


# --- GRU ---------------------------------------------------------------------

def _gru_dock(nid, mod, ox, oy, preds, succs, node_boxes):
    e = []
    _frame(e, "gru", nid, oy, f"GRU CELL — schematic inner architecture ({_cfg(mod)})")
    # input bus [x_t, h_{t-1}]
    _wire(e, 120, 70, 820, 70, arrow=True)
    e.append('<text x="120" y="60" text-anchor="start" font-size="12" '
             'font-family="sans-serif" fill="#0f172a">[</text>')
    e.append(_sub("x", "t", 128, 60, anchor="start", size=12))
    e.append('<text x="148" y="60" text-anchor="start" font-size="12" '
             'font-family="sans-serif" fill="#0f172a">,</text>')
    e.append(_sub("h", "t-1", 156, 60, anchor="start", size=12))
    e.append('<text x="186" y="60" text-anchor="start" font-size="12" '
             'font-family="sans-serif" fill="#0f172a">]</text>')
    _wire(e, 250, 70, 250, 120, arrow=True)
    _wire(e, 630, 70, 630, 120, arrow=True)
    _wire(e, 460, 70, 460, 205, arrow=True)
    # reset / update gates
    _box(e, 180, 120, 140, 64, "#dcfce7", "#15803d", "Sig", ("r", "t"), icon="sig")
    _box(e, 560, 120, 140, 64, "#dcfce7", "#15803d", "Sig", ("z", "t"), icon="sig")
    # reset-weighted history r_t (*) h_{t-1}
    _op(e, 250, 235, 15, "×", "#e0f2fe", "#0369a1")
    _wire(e, 250, 184, 250, 220, arrow=True)
    _elbow(e, 330, 70, 330, 235, 265, 235)
    _wire(e, 265, 235, 370, 235, arrow=True)
    # candidate state
    _box(e, 370, 205, 180, 64, "#fef9c3", "#a16207", "tanh", ("h~", "t"), icon="tanh")
    # blend: h_t = (1-z)(*)cand + z(*)h
    _wire(e, 460, 269, 460, 315, arrow=True)
    _op(e, 460, 330, 15, "×", "#e0f2fe", "#0369a1")
    _box(e, 560, 250, 140, 44, "#f1f5f9", "#475569", "1−z")
    _wire(e, 630, 184, 630, 250, arrow=True)
    _wire(e, 630, 294, 630, 330, arrow=True)
    _wire(e, 630, 330, 475, 330, arrow=True)
    _op(e, 770, 330, 15, "×", "#e0f2fe", "#0369a1")
    _wire(e, 700, 146, 770, 146)
    _wire(e, 770, 146, 770, 315, arrow=True)
    _wire(e, 860, 70, 860, 330, arrow=True)
    _wire(e, 860, 330, 785, 330, arrow=True)
    _op(e, 615, 372, 16, "+", "#ffedd5", "#c2410c")
    _elbow(e, 460, 345, 460, 372, 599, 372)
    _elbow(e, 770, 345, 770, 372, 631, 372)
    _wire(e, 615, 388, 615, 405, arrow=True)
    e.append(_sub("h", "t", 619, 416, anchor="start", size=12))
    e.append('</g>')
    con = _connectors(nid, preds, succs, node_boxes, ox + 120, oy + 70,
                      ox + 615, oy + 405)
    return "\n".join(e) + "\n" + "\n".join(con)


# --- vanilla RNN -------------------------------------------------------------

def _rnn_dock(nid, mod, ox, oy, preds, succs, node_boxes):
    e = []
    _frame(e, "rnn", nid, oy, f"RNN — schematic inner architecture ({_cfg(mod)}, + bias)")
    e.append(_sub("x", "t", 30, 134, anchor="start"))
    e.append(_sub("h", "t-1", 30, 194, anchor="start"))
    _wire(e, 70, 130, 300, 130)
    _wire(e, 300, 130, 300, 144, arrow=True)
    _wire(e, 70, 190, 300, 190)
    _wire(e, 300, 190, 300, 176, arrow=True)
    _op(e, 300, 160, 16, "+", "#ffedd5", "#c2410c")
    _wire(e, 316, 160, 450, 160, arrow=True)
    _box(e, 450, 134, 150, 52, "#fef9c3", "#a16207", "tanh", icon="tanh")
    _wire(e, 600, 160, 880, 160, arrow=True)
    e.append(_sub("h", "t", 884, 164, anchor="start"))
    e.append('</g>')
    con = _connectors(nid, preds, succs, node_boxes, ox + 70, oy + 130,
                      ox + 880, oy + 160)
    return "\n".join(e) + "\n" + "\n".join(con)


# --- multi-head attention ----------------------------------------------------

def _mha_dock(nid, mod, ox, oy, preds, succs, node_boxes):
    """Follow one input as it fans out over heads, then merges back.

    x splits into per-head Q_i/K_i/V_i projections; each head runs
    scores -> softmax -> attend; the head outputs merge via concat plus
    the output projection. (Drawn with Q=K=V=x; K,V may differ.)
    """
    H = _mha_head_count(mod)
    d = _mha_embed_dim(mod)
    hd = getattr(mod, "head_dim", None)
    dk = hd if isinstance(hd, int) and hd else (d // H if isinstance(d, int) else "?")
    kv = _mha_kv_heads(mod, H)
    gqa = f", GQA {H}Q/{kv}KV" if kv else ""
    e = []
    DH = _mha_height(H)
    _frame(e, "mha", nid, oy,
           f"Multi-Head Attention (schematic) — {H} heads{gqa} (d={d}, d_k={dk}), following input x",
           DW=940, DH=DH)
    e.append('<text x="470" y="38" text-anchor="middle" font-size="10" '
             'font-family="sans-serif" fill="#64748b">(shown with Q=K=V=x; '
             'K,V may differ in cross-attention)</text>')
    # the single input everything fans out from
    _box(e, 370, 48, 200, 46, "#dbeafe", "#1d4ed8", "x", ("[B,T,", "d]"))
    cols = min(H, 4)
    rows = (H + cols - 1) // cols
    bw, bh, gapx, gapy = 200, 300, 16, 48
    grid_y = 140
    pitchx, pitchy = bw + gapx, bh + gapy
    head_xy = []
    for i in range(H):
        r, c = divmod(i, cols)
        per_row = cols if r < rows - 1 else H - r * cols
        x0 = (940 - (per_row * bw + (per_row - 1) * gapx)) / 2
        head_xy.append((x0 + c * pitchx, grid_y + r * pitchy))
    # fan-out: input -> every head
    for hx, hy in head_xy:
        _wire(e, 470, 94, hx + bw / 2, hy, arrow=True)
    # one block per head, each with its own Q/K/V -> scores -> softmax -> attend
    for i, (hx, hy) in enumerate(head_xy):
        e.append(f'<rect x="{hx:.0f}" y="{hy:.0f}" width="{bw}" height="{bh}" rx="10" '
                 f'fill="#f8fafc" stroke="#64748b" stroke-width="1.5"/>')
        e.append(f'<text x="{hx + bw / 2:.0f}" y="{hy + 18:.0f}" text-anchor="middle" '
                 f'font-size="12" font-weight="bold" font-family="sans-serif" '
                 f'fill="#0f172a">Head {i}</text>')
        e.append(_sub("d", f"k={dk}", hx + bw / 2, hy + 32, size=9, fill="#64748b"))
        for j, name in enumerate("QKV"):
            mx = hx + 8 + j * 62
            _box(e, mx, hy + 40, 56, 38, "#dbeafe", "#1d4ed8", name, ("×W", ""))
            _wire(e, hx + bw / 2, hy, mx + 28, hy + 40, arrow=True)
        _box(e, hx + 25, hy + 94, 150, 40, "#fef9c3", "#a16207",
             "scores", ("QKᵀ/√d", ""))
        _wire(e, hx + 36, hy + 78, hx + 36, hy + 94, arrow=True)
        _wire(e, hx + 98, hy + 78, hx + 98, hy + 94, arrow=True)
        _box(e, hx + 25, hy + 150, 150, 40, "#fbcfe8", "#9d174d", "softmax", None)
        _wire(e, hx + 100, hy + 134, hx + 100, hy + 150, arrow=True)
        _box(e, hx + 25, hy + 206, 150, 40, "#e0f2fe", "#0369a1", "× V", None)
        _wire(e, hx + 100, hy + 190, hx + 100, hy + 206, arrow=True)
        _wire(e, hx + 168, hy + 78, hx + 190, hy + 78, arrow=True)
        _wire(e, hx + 190, hy + 78, hx + 190, hy + 226, arrow=True)
        _wire(e, hx + 190, hy + 226, hx + 175, hy + 226, arrow=True)
        e.append(f'<text x="{hx + 100:.0f}" y="{hy + 282:.0f}" text-anchor="middle" '
                 f'font-size="10" font-family="sans-serif" fill="#64748b">'
                 f'z_{i} [B,T,d_k]</text>')
        _wire(e, hx + 175, hy + 240, hx + bw, hy + 240, arrow=True)
    # merge: head outputs -> concat bus -> concat + out projection
    concat_y = grid_y + rows * pitchy - gapy + bh + 44
    bus_x = max(x + bw for x, _ in head_xy) + 24
    first_y = min(y for _, y in head_xy) + 240
    _wire(e, bus_x, first_y, bus_x, concat_y + 24, arrow=False)
    for hx, hy in head_xy:
        _wire(e, hx + bw, hy + 240, bus_x, hy + 240, arrow=False)
    _box(e, 270, concat_y, 400, 48, "#dbeafe", "#1d4ed8",
         "Concat heads + Linear out", ("[B,T,", "d]"))
    _wire(e, bus_x, concat_y + 24, 670, concat_y + 24, arrow=True)
    out_y = concat_y + 48
    _wire(e, 470, out_y, 470, out_y + 30, arrow=True)
    e.append(f'<text x="470" y="{out_y + 44:.0f}" text-anchor="middle" font-size="12" '
             f'font-family="sans-serif" fill="#64748b">output [B,T,d]</text>')
    e.append('</g>')
    con = _connectors(nid, preds, succs, node_boxes, ox + 470, oy + 48,
                      ox + 470, oy + out_y + 30)
    return "\n".join(e) + "\n" + "\n".join(con)


# --- transformer layers ------------------------------------------------------

def _attn_cfg(mod):
    """(d_model, n_heads) read off the layer's own attention module."""
    attn = getattr(mod, "self_attn", None)
    heads = getattr(attn, "num_heads", "?")
    d = getattr(attn, "embed_dim", getattr(mod, "d_model", "?"))
    return d, heads


def _ffn_label(mod):
    lin = getattr(mod, "linear1", None)
    d = getattr(lin, "in_features", getattr(mod, "d_model", "?"))
    ff = getattr(lin, "out_features", getattr(mod, "dim_feedforward", "?"))
    act = getattr(mod, "activation", "relu")
    if not isinstance(act, str):
        act = getattr(act, "__name__", type(act).__name__)
    return f"FFN {d}>{ff}>{d} ({act})"


def _column(e, cx, ys, w, h, boxes):
    for y, main, sub in boxes:
        _box(e, cx - w / 2, y, w, h, "#fef3c7", "#92400e", main, sub)
    for (a, b) in zip(ys, ys[1:]):
        _wire(e, cx, a + h, cx, b, arrow=True)


def _enc_dock(nid, mod, ox, oy, preds, succs, node_boxes):
    e = []
    d, heads = _attn_cfg(mod)
    _frame(e, "enc", nid, oy,
           f"Transformer Encoder Layer (d={d}, {heads} heads) · schematic")
    ys = [70, 150, 230, 310]
    _column(e, 470, ys, 340, 54, [
        (ys[0], "Self-attention", (f"{heads}", "heads")),
        (ys[1], "Add & Norm", None),
        (ys[2], _ffn_label(mod), None),
        (ys[3], "Add & Norm", None)])
    e.append('<text x="470" y="58" text-anchor="middle" font-size="12" '
             'font-family="sans-serif" fill="#64748b">x in</text>')
    e.append('<text x="470" y="380" text-anchor="middle" font-size="12" '
             'font-family="sans-serif" fill="#64748b">out</text>')
    e.append('</g>')
    con = _connectors(nid, preds, succs, node_boxes, ox + 470, oy + 70,
                      ox + 470, oy + 364)
    return "\n".join(e) + "\n" + "\n".join(con)


def _dec_dock(nid, mod, ox, oy, preds, succs, node_boxes):
    e = []
    d, heads = _attn_cfg(mod)
    _frame(e, "dec", nid, oy,
           f"Transformer Decoder Layer (d={d}, {heads} heads) · schematic")
    ys = [60, 132, 204, 276, 348, 420]
    _column(e, 470, ys, 340, 52, [
        (ys[0], "Masked self-attn", (f"{heads}", "heads")),
        (ys[1], "Add & Norm", None),
        (ys[2], "Cross-attention", ("K,V", "from encoder")),
        (ys[3], "Add & Norm", None),
        (ys[4], _ffn_label(mod), None),
        (ys[5], "Add & Norm", None)])
    e.append('<text x="36" y="234" text-anchor="start" font-size="12" '
             'font-family="sans-serif" fill="#64748b">enc memory</text>')
    _wire(e, 130, 230, 300, 230, arrow=True)
    e.append('<text x="470" y="48" text-anchor="middle" font-size="12" '
             'font-family="sans-serif" fill="#64748b">x in</text>')
    e.append('<text x="470" y="492" text-anchor="middle" font-size="12" '
             'font-family="sans-serif" fill="#64748b">out</text>')
    e.append('</g>')
    con = _connectors(nid, preds, succs, node_boxes, ox + 470, oy + 60,
                      ox + 470, oy + 472)
    return "\n".join(e) + "\n" + "\n".join(con)


def _hf_dec_cfg(mod):
    """Read (d_model, q_heads, kv_heads, head_dim, ffn) off an HF decoder layer."""
    attn = getattr(mod, "self_attn", getattr(mod, "attention", None))
    qp = getattr(attn, "q_proj", None) if attn is not None else None
    kp = getattr(attn, "k_proj", None) if attn is not None else None
    d = getattr(qp, "in_features", "?") if qp is not None else "?"
    hd = getattr(attn, "head_dim", "?") if attn is not None else "?"
    qh = getattr(attn, "num_heads", getattr(attn, "num_attention_heads", None))
    if not isinstance(qh, int) or not qh:
        qo = getattr(qp, "out_features", None)
        qh = qo // hd if isinstance(qo, int) and isinstance(hd, int) and hd else "?"
    kv = getattr(attn, "num_key_value_heads", None)
    if not isinstance(kv, int) or not kv:
        ko = getattr(kp, "out_features", None)
        kv = ko // hd if isinstance(ko, int) and isinstance(hd, int) and hd else "?"
    mlp = getattr(mod, "mlp", getattr(mod, "feed_forward", None))
    go = None
    if mlp is not None:
        go = getattr(mlp, "gate_proj", getattr(mlp, "w1", None))
    ff = getattr(go, "out_features", "?") if go is not None else "?"
    return d, qh, kv, hd, ff


def _hf_dec_dock(nid, mod, ox, oy, preds, succs, node_boxes):
    """Decoder-only transformer block: RMSNorm -> GQA+RoPE attn -> residual
    -> RMSNorm -> SwiGLU MLP -> residual. Mirrors the AIAYN decoder column,
    adapted for HF (Llama/Qwen/Mistral-style) blocks."""
    d, qh, kvh, hd, ff = _hf_dec_cfg(mod)
    heads = f"{qh}Q/{kvh}KV" if isinstance(qh, int) and isinstance(kvh, int) and kvh != qh else f"{qh}"
    e = []
    _frame(e, "hf_dec", nid, oy,
           f"{type(mod).__name__} — schematic inner architecture "
           f"(d={d}, {heads} heads, ff={ff})")
    ys = [70, 150, 230, 310, 390, 470, 550]
    _column(e, 470, ys, 340, 52, [
        (ys[0], "RMSNorm", (f"d={d}", "pre-norm")),
        (ys[1], "Q,K,V proj + RoPE", (heads, f"GQA d_k={hd}")),
        (ys[2], "Scores+softmax", ("causal", "mask")),
        (ys[3], "Out proj + residual", ("o_proj", f"d={d}")),
        (ys[4], "RMSNorm", (f"d={d}", "post-attn")),
        (ys[5], "SwiGLU FFN", ("gate\u00d7up", f"ff={ff}")),
        (ys[6], "+ residual → out", None),
    ])
    e.append('<text x="470" y="58" text-anchor="middle" font-size="12" '
             'font-family="sans-serif" fill="#64748b">x in</text>')
    e.append('<text x="470" y="618" text-anchor="middle" font-size="12" '
             'font-family="sans-serif" fill="#64748b">out</text>')
    e.append('</g>')
    con = _connectors(nid, preds, succs, node_boxes, ox + 470, oy + 70,
                      ox + 470, oy + 602)
    return "\n".join(e) + "\n" + "\n".join(con)


def _stack_dock(nid, mod, ox, oy, preds, succs, node_boxes):
    enc = isinstance(mod, nn.TransformerEncoder)
    kind = "encstack" if enc else "decstack"
    try:
        n = len(mod.layers)
    except TypeError:
        n = 6
    e = []
    _frame(e, kind, nid, oy,
           f"Transformer {'Encoder' if enc else 'Decoder'} ×{n}")
    labels = list(range(1, n + 1))
    if n > 6:
        labels = [1, 2, 3, "⋯", n]
        n = 5
    bw, gap, bh, y = 130, 18, 90, 110
    total = n * (bw + gap) - gap
    x0 = (940 - total) / 2
    sub = ("attn→norm→ffn→norm", None) if enc else ("m-attn→attn→ffn", None)
    for i, lab in enumerate(labels):
        x = x0 + i * (bw + gap)
        main = f"Layer {lab}" if lab != "⋯" else "⋯"
        _box(e, x, y, bw, bh, "#fef3c7", "#92400e", main,
             (sub[0], "") if lab != "⋯" else None)
        if i:
            _wire(e, x - gap, y + bh / 2, x, y + bh / 2, arrow=True)
    e.append('<text x="{}" y="{}" text-anchor="middle" font-size="12" '
             'font-family="sans-serif" fill="#64748b">x in</text>'
             .format(x0 - 34, y + bh / 2 + 4))
    e.append('<text x="{}" y="{}" text-anchor="middle" font-size="12" '
             'font-family="sans-serif" fill="#64748b">out</text>'
             .format(x0 + total + 26, y + bh / 2 + 4))
    e.append('</g>')
    con = _connectors(nid, preds, succs, node_boxes, ox + x0, oy + y + bh / 2,
                      ox + x0 + total, oy + y + bh / 2)
    return "\n".join(e) + "\n" + "\n".join(con)


# --- custom blocks: auto-traced structure ------------------------------------

def _cut(text, n=28):
    text = str(text)
    return text if len(text) <= n else text[: n - 1] + "…"


def _node_depths(inner) -> dict:
    depth = {}
    for _ in range(len(inner.nodes) + 1):
        for s, d in inner.edges:
            depth[d] = max(depth.get(d, 0), depth.get(s, 0) + 1)
    return depth


def _inner_depth(inner) -> int:
    return max(_node_depths(inner).values(), default=0)


def _pretty(label, op):
    """Human-readable label for traced nodes inside a dock card."""
    if op == "call_function" or op == "call_method":
        short = label.split(".")[-1].split(" ")[-1].strip("()<>")
        return {"add": "+", "mul": "×", "sub": "−", "truediv": "÷",
                "addbmm": "+bmm"}.get(short, short or op)
    if ": " in label:
        head, tail = label.split(": ", 1)
        if "." in tail:  # drop the lifted block prefix: show the leaf name
            return head + ": " + tail.split(".")[-1]
    return label


def _try_fx(mod):
    """Symbolic-trace one block in isolation; None when fx cannot do it."""
    try:
        import torch.fx as fx

        from .graph import _from_fx

        return _from_fx(mod, fx.symbolic_trace(mod))
    except Exception:
        return None


def _inner_layout(mod, example_inputs=None):
    """Best-effort inner graph + whether it came from input-following (fx).

    Falls back to the static child hierarchy when fx fails, is bloated, or
    yields no real structure (e.g. a lone fused op).
    """
    fxg = _try_fx(mod)
    if fxg is not None and len(fxg.nodes) <= 40 and _has_structure(fxg):
        return fxg, True
    return _from_hierarchy(mod, example_inputs), False


def _structural_dock(nid, mod, kind_tag, inner, ox, oy, preds, succs,
                      node_boxes, title=None):
    """Structural dock: a traced inner graph laid out top-to-bottom."""
    DH = 150 + max(_inner_depth(inner), 0) * 85
    head_title = title or f"{type(mod).__name__} — traced inner structure"
    head = [f'<g class="dock" data-kind="{kind_tag}" data-parent="{nid}" '
            f'data-bottom="{oy + DH + 10}" style="display:none" '
            f'transform="translate({ox},{oy})">',
            f'<rect x="0" y="0" width="940" height="{DH}" rx="12" fill="#ffffff" '
            f'stroke="#94a3b8" stroke-width="1.5"/>',
            f'<text x="470" y="20" text-anchor="middle" font-size="14" '
            f'font-weight="bold" font-family="sans-serif" fill="#0f172a">'
            f'{_html.escape(head_title)}</text>']
    # Lay the inner graph out top-to-bottom, each layer centered.
    body = []
    w, h, gap = 220, 50, 30
    depths = _node_depths(inner)
    by_depth: dict[int, list[str]] = {}
    for vid in inner.nodes:
        by_depth.setdefault(depths.get(vid, 0), []).append(vid)
    maxd = max(by_depth) if by_depth else 0
    boxes = {}
    for d, vids in by_depth.items():
        vids = sorted(vids)
        total = len(vids) * w + (len(vids) - 1) * gap
        x0 = (940 - total) / 2
        y = 80 + (d / max(maxd, 1)) * max(DH - 170, 10)
        for i, vid in enumerate(vids):
            node = inner.nodes[vid]
            x = x0 + i * (w + gap)
            boxes[vid] = (x, y)
            fill = {"placeholder": "#dbeafe", "input": "#dbeafe",
                    "output": "#dcfce7"}.get(node.op, "#f1f5f9")
            sub = f"{node.params:,} params" if node.params else node.op
            body.append(f'<rect x="{x:.0f}" y="{y:.0f}" width="{w}" height="{h}" rx="8" '
                        f'fill="{fill}" stroke="#334155" stroke-width="1.5"/>')
            body.append(f'<text x="{x + w / 2:.0f}" y="{y + 19:.0f}" text-anchor="middle" '
                        f'font-size="12" font-family="sans-serif" fill="#0f172a">'
                        f'{_html.escape(_cut(_pretty(node.label, node.op)))}</text>')
        body.append(f'<text x="{x + w / 2:.0f}" y="{y + 36:.0f}" text-anchor="middle" '
                    f'font-size="10" font-family="sans-serif" fill="#64748b">'
                    f'{_html.escape(_cut(sub, 38))}</text>')
    for s, d in inner.edges:
        if s not in boxes or d not in boxes:
            continue
        x1, y1 = boxes[s]
        x2, y2 = boxes[d]
        body.append(f'<line x1="{x1 + 220 / 2:.0f}" y1="{y1 + 50:.0f}" '
                    f'x2="{x2 + 220 / 2:.0f}" y2="{y2:.0f}" stroke="#334155" '
                    f'stroke-width="1.5" marker-end="url(#arr)"/>')
    con = _connectors(nid, preds, succs, node_boxes, ox + 40, oy + DH / 2,
                      ox + 900, oy + DH / 2)
    return "\n".join(head + body + ['</g>'] + con)
