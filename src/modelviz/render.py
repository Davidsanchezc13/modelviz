"""Draw a ModelGraph (generic DAG) or an AIAYN transformer diagram."""

from __future__ import annotations

import torch.nn as nn

from .graph import trace_model
from .transformer import describe_transformer, is_transformer_like


class FigureRenderer:
    """Object-oriented entry point for the static PNG diagram.

    Holds the model plus layout options; :meth:`render` returns the
    matplotlib Figure and :meth:`save` writes it to disk. The
    module-level :func:`visualize` is this class run with defaults.
    """

    def __init__(self, model: nn.Module, example_inputs=None,
                 layout: str = "auto", figsize=(10, 8),
                 collapse_repeats: int | None = None):
        self.model = model
        self.example_inputs = example_inputs
        self.layout = layout
        self.figsize = figsize
        self.collapse_repeats = collapse_repeats

    def resolve_layout(self) -> str:
        """Pick the concrete layout ("transformer" or "dag")."""
        if self.layout == "auto":
            return ("transformer" if is_transformer_like(self.model)
                    else "dag")
        return self.layout

    def render(self):
        """Draw the diagram and return the matplotlib Figure."""
        layout = self.resolve_layout()
        if layout == "transformer":
            fig = _draw_transformer(self.model, figsize=self.figsize)
        else:
            fig = _draw_dag(trace_model(self.model, self.example_inputs,
                                        self.collapse_repeats),
                            figsize=self.figsize)
        fig.tight_layout()
        return fig

    def save(self, save_path: str):
        """Render and write a PNG. Returns the matplotlib Figure."""
        fig = self.render()
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        return fig


def visualize(model: nn.Module, example_inputs=None, layout: str = "auto",
              save_path: str | None = None, figsize=(10, 8),
              collapse_repeats: int | None = None):
    """Visualize layers as a directed graph. Returns the matplotlib Figure.

    ``collapse_repeats=n`` merges runs of more than ``n`` identical layers
    in a row into single blocks (generic DAG layout only, off by default).
    """
    renderer = FigureRenderer(model, example_inputs, layout, figsize,
                              collapse_repeats)
    if save_path:
        return renderer.save(save_path)
    return renderer.render()


def _layered_positions(graph):
    """Depth = longest path from a source; spread nodes evenly per depth."""
    succ: dict[str, list[str]] = {n: [] for n in graph.nodes}
    pred: dict[str, list[str]] = {n: [] for n in graph.nodes}
    for s, d in graph.edges:
        if s in succ and d in succ:
            succ[s].append(d)
            pred[d].append(s)
    depth: dict[str, int] = {}
    changed = True
    while changed:
        changed = False
        for n in graph.nodes:
            d = max([depth.get(p, 0) + 1 for p in pred[n]], default=0)
            if depth.get(n, -1) != d:
                depth[n] = d
                changed = True
    by_depth: dict[int, list[str]] = {}
    for n, d in depth.items():
        by_depth.setdefault(d, []).append(n)
    pos = {}
    maxd = max(by_depth) if by_depth else 0
    for d, nodes in by_depth.items():
        for i, n in enumerate(sorted(nodes)):
            x = (i + 1) / (len(nodes) + 1)
            pos[n] = (x, 1.0 - d / max(maxd, 1) * 0.9 - 0.05)
    return pos


def _draw_dag(graph, figsize=(10, 8)):
    import matplotlib.pyplot as plt
    from collections import Counter
    from matplotlib.patches import FancyArrowPatch, Rectangle

    pos = _layered_positions(graph)
    # Grow the canvas with the graph so dense levels don't saturate.
    # (Capped: a PNG cannot scroll, the interactive page is the inspector.)
    ys = Counter(round(p[1], 6) for p in pos.values())
    cols = max(ys.values()) if ys else 1
    figsize = (min(max(figsize[0], cols * 2.0 + 2), 40),
               min(max(figsize[1], len(ys) * 0.9 + 2), 32))
    fig, ax = plt.subplots(figsize=figsize)
    ax.set_title("Model DAG")
    ax.axis("off")
    w, h = 0.22, 0.09
    for nid, node in graph.nodes.items():
        x, y = pos.get(nid, (0.5, 0.5))
        color = {"placeholder": "#dbeafe", "output": "#dcfce7"}.get(node.op, "#fef3c7")
        ax.add_patch(Rectangle((x - w / 2, y - h / 2), w, h, facecolor=color,
                               edgecolor="#334155"))
        label = node.label
        if len(label) > 26:  # middle-truncation keeps the leaf name visible
            label = label[:17] + "…" + label[-8:]
        ax.text(x, y + 0.005, label, ha="center", va="center", fontsize=7,
                wrap=True)
        if node.params:
            ax.text(x, y - 0.028, f"{node.params:,} params", ha="center",
                    va="center", fontsize=6, color="#475569")
    for s, d in graph.edges:
        if s not in pos or d not in pos:
            continue
        x1, y1 = pos[s]
        x2, y2 = pos[d]
        ax.add_patch(FancyArrowPatch((x1, y1 - h / 2), (x2, y2 + h / 2),
                                     arrowstyle="-|>", color="#334155",
                                     mutation_scale=10, linewidth=1.2,
                                     shrinkA=0, shrinkB=0))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    return fig


# --- Attention-Is-All-You-Need style diagram ---------------------------------

def _box(ax, xy, w, h, text, facecolor="#ffffff", fontsize=8):
    from matplotlib.patches import Rectangle

    x, y = xy
    ax.add_patch(Rectangle((x, y), w, h, facecolor=facecolor,
                           edgecolor="#1e293b", linewidth=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fontsize, wrap=True)


def _arrow(ax, x1, y1, x2, y2):
    from matplotlib.patches import FancyArrowPatch

    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                 color="#1e293b", mutation_scale=10,
                                 linewidth=1.2))


def _draw_transformer(model: nn.Module, figsize=(10, 8)):
    import matplotlib.pyplot as plt

    info = describe_transformer(model)
    ne, nd = info["num_encoder_layers"], info["num_decoder_layers"]
    heads, d_model, d_ff = info["num_heads"], info["d_model"], info["d_ff"]

    fig, ax = plt.subplots(figsize=figsize)
    if ne == 0:
        ax.set_title(f"Transformer decoder (Nx={nd}, heads={heads}, "
                     f"d_model={d_model}, d_ff={d_ff})")
    else:
        ax.set_title(f"Transformer (Nx={ne}, heads={heads}, "
                     f"d_model={d_model}, d_ff={d_ff})")
    ax.axis("off")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 12)

    # Single centered column for decoder-only models (e.g. GPT/Qwen-style),
    # otherwise the paper's encoder (left) + decoder (right) layout.
    solo = (ne == 0 and nd > 0)
    ex = 3.7 if solo else 1.0
    dx = 3.7 if solo else 6.4
    cx = ex + 1.3
    dxc = dx + 1.3

    # Bottom: embeddings.
    _box(ax, (ex, 0.3), 2.6, 0.9, "Input\nEmbedding", "#dbeafe")
    _box(ax, (ex, 1.5), 2.6, 0.7, "Positional\nEncoding", "#e0e7ff", fontsize=7)
    _arrow(ax, cx, 1.2, cx, 1.5)
    if not solo:
        _box(ax, (6.4, 0.3), 2.6, 0.9, "Output\nEmbedding", "#dbeafe")
        _box(ax, (6.4, 1.5), 2.6, 0.7, "Positional\nEncoding", "#e0e7ff", fontsize=7)
        _arrow(ax, 7.7, 1.2, 7.7, 1.5)

    # Encoder stack (left), decoder stack (right), like paper Fig. 1.
    enc_x, dec_x, bw = 1.0, dx, 2.6
    enc_y, dec_y = 2.6, 2.6
    bh = 1.0
    if not solo:
        _box(ax, (enc_x, enc_y), bw, bh,
             f"Multi-Head\nAttention ({heads} heads)", "#fef3c7")
        _box(ax, (enc_x, enc_y + 1.2), bw, 0.6, "Add & Norm", "#f1f5f9", fontsize=7)
        _box(ax, (enc_x, enc_y + 2.0), bw, bh,
             f"Feed Forward\n(d_ff={d_ff})", "#fef3c7")
        _box(ax, (enc_x, enc_y + 3.2), bw, 0.6, "Add & Norm", "#f1f5f9", fontsize=7)
        ax.text(enc_x + bw + 0.15, enc_y + 1.6, f"Nx{ne}", fontsize=9,
                va="center", color="#475569")
    for y1, y2 in ((2.2, 2.6), (3.6, 3.8 - 0.2), (4.6, 5.8 - 1.0)):
        pass
    if not solo:
        _arrow(ax, 2.3, 2.2, 2.3, 2.6)
        _arrow(ax, 2.3, 3.6, 2.3, 3.8)
        _arrow(ax, 2.3, 4.8, 2.3, 5.0)

    # Decoder stack. A decoder-only model has no cross-attention block, so
    # the second attention box is dropped and the column is shortened.
    if solo:
        dec_blocks = [
            ("Masked Multi-Head\nAttention", "#fde68a", 1.0),
            ("Add & Norm", "#f1f5f9", 0.6),
            (f"Feed Forward\n(d_ff={d_ff})", "#fef3c7", 1.0),
            ("Add & Norm", "#f1f5f9", 0.6),
        ]
        top_y = 7.0
    else:
        dec_blocks = [
            ("Masked Multi-Head\nAttention", "#fde68a", 1.0),
            ("Add & Norm", "#f1f5f9", 0.6),
            (f"Multi-Head\nAttention ({heads} heads)", "#fef3c7", 1.0),
            ("Add & Norm", "#f1f5f9", 0.6),
            (f"Feed Forward\n(d_ff={d_ff})", "#fef3c7", 1.0),
            ("Add & Norm", "#f1f5f9", 0.6),
        ]
        top_y = 9.2
    y = dec_y
    total_h = blocks_height(dec_blocks)
    for label, color, hh in dec_blocks:
        _box(ax, (dec_x, y), bw, hh, label, color,
             fontsize=7 if hh < 1.0 else 8)
        y += hh + 0.2
    ax.text(dec_x + bw + 0.15, dec_y + total_h / 2 - 0.2, f"Nx{nd}",
            fontsize=9, va="center", color="#475569")
    _arrow(ax, dxc, 2.2, dxc, 2.6)
    cur = 2.6
    for _, _, hh in dec_blocks:
        _arrow(ax, dxc, cur + hh, dxc, cur + hh + 0.2)
        cur += hh + 0.2
    if not solo:
        # Encoder->decoder cross attention.
        _arrow(ax, 3.6, 5.4, 6.4, 5.4)
        tx, txc = 6.4, 7.7
    else:
        tx, txc = 3.7, 5.0

    # Top: projection + softmax.
    _box(ax, (tx, top_y), 2.6, 0.8, "Linear", "#e0e7ff")
    _box(ax, (tx, top_y + 1.0), 2.6, 0.8, "Softmax", "#dcfce7")
    ax.text(txc, top_y + 2.2, "Output\nProbabilities", ha="center", fontsize=8)
    _arrow(ax, txc, top_y - 0.6, txc, top_y)
    _arrow(ax, txc, top_y + 0.8, txc, top_y + 1.0)
    _arrow(ax, txc, top_y + 1.8, txc, top_y + 2.0)
    return fig


def blocks_height(blocks):
    """Total stacked height of (label, color, height) boxes with 0.2 gaps."""
    return sum(hh for _, _, hh in blocks) + 0.2 * max(len(blocks) - 1, 0)
