"""Training-time tracing: watch weights, grads, loss, and config evolve.

:class:`TrainingTracer` wraps a model (and optionally its optimizer) and
records, after every model update, a compact sample of each block's weight
and gradient distributions, plus the train-loss / eval-score curves and the
optimizer, hyperparameter, and training-option panels. :meth:`save_report`
writes one self-contained HTML page: per block, a rotatable Web3D-style
stacked-distribution object for weights and another one for gradients
(stacked ridge lines, oldest = blue → newest = red), alongside SVG loss
and eval graphs.

Two ways to feed it updates — pick one per training run:

- automatic: ``tracer.attach(optimizer)`` patches ``optimizer.step`` so
  every update snapshots grads (pre-step, post clipping) and weights
  (post-step). Call ``tracer.record(train_loss=..., eval_score=...)``
  from the loop for the curves, then ``tracer.detach()`` to restore the
  optimizer.
- manual: call ``tracer.snapshot_weights()`` / ``snapshot_grads()`` and
  ``record()`` yourself (custom optimizers, accumulation loops, ...).
"""

from __future__ import annotations

import html as _html
import json
import os
from typing import Any

import torch
import torch.nn as nn


def _as_number(x):
    """Best-effort plain-Python number for JSON/HTML display."""
    try:
        if isinstance(x, torch.Tensor):
            x = x.detach().cpu()
            return float(x.mean()) if x.numel() != 1 else float(x)
        if isinstance(x, bool):
            return x
        return float(x)
    except Exception:
        return str(x)


class TrainingTracer:
    """Record per-block weight/gradient distributions across training.

    Blocks are the submodules that own parameters (``named_modules``
    filtered to ``parameters(recurse=False)``), so a Linear/Conv/BatchNorm
    layer is one block and containers stay out of the way. Pass
    ``track=[...]`` with qualified module names to narrow the set.
    """

    #: Display order and labels for recognised training options.
    OPTION_LABELS = (
        ("batch_size", "Batch size"),
        ("accumulation_steps", "Grad accumulation steps"),
        ("grad_clip_norm", "Grad clip norm"),
        ("grad_checkpointing", "Grad checkpointing"),
        ("quantization", "Quantization"),
        ("mixed_precision", "Mixed precision"),
        ("lr_scheduler", "LR scheduler"),
        ("seed", "Seed"),
    )

    def __init__(self, model: nn.Module, optimizer=None,
                 hyperparams: dict | None = None,
                 options: dict | None = None,
                 bins: int = 32, every_n_steps: int = 1,
                 max_snapshots: int = 200, sample_cap: int = 1500,
                 track: list[str] | None = None):
        self.model = model
        self.optimizer = optimizer
        self.hyperparams = dict(hyperparams or {})
        self.options = dict(options or {})
        self.bins = max(4, int(bins))
        self.every_n_steps = max(1, int(every_n_steps))
        self.max_snapshots = max(1, int(max_snapshots))
        self.sample_cap = max(64, int(sample_cap))
        self.blocks: list[tuple[str, nn.Module]] = self._find_blocks(track)
        self.labels = {n: f"{type(m).__name__} ({n or 'model'})"
                       for n, m in self.blocks}
        self.weight_snaps: dict[str, list[dict]] = {n: [] for n, _ in
                                                   self.blocks}
        self.grad_snaps: dict[str, list[dict]] = {n: [] for n, _ in
                                                 self.blocks}
        # Activation tracking: a fixed probe batch re-run every n updates
        # so the dashboard can show hidden states evolving through training.
        self.probe_inputs = None
        self.activation_every = 0
        self.activations: dict[str, list[dict]] = {n: [] for n, _ in
                                                  self.blocks}
        self.updates = 0  # optimizer updates seen (wrapped or manual)
        self.train_loss: list[tuple[int, float]] = []
        self.eval_scores: list[tuple[int, float]] = []
        self.lr_history: list[tuple[int, float]] = []
        self._orig_step = None
        self._attached_to = None

    # -- block discovery -------------------------------------------------
    def _find_blocks(self, track):
        found = []
        for qname, mod in self.model.named_modules():
            if sum(p.numel() for p in mod.parameters(recurse=False)) == 0:
                continue
            if track is not None and qname not in track:
                continue
            found.append((qname, mod))
        return found

    # -- sampling --------------------------------------------------------
    def _flat_sample(self, tensors):
        """Stride-sampled values plus exact mean/std over full tensors."""
        flats = [t.detach().to(torch.float32).flatten().cpu()
                 for t in tensors if t is not None]
        if not flats:
            return None
        total_n = sum(v.numel() for v in flats)
        total = sum(float(v.sum()) for v in flats)
        total_sq = sum(float(v.pow(2).sum()) for v in flats)
        mean = total / total_n
        var = max(total_sq / total_n - mean * mean, 0.0)
        cat = torch.cat(flats)
        stride = max(1, total_n // self.sample_cap)
        return {"values": [round(float(x), 5) for x in cat[::stride]],
                "mean": mean, "std": var ** 0.5, "n": total_n,
                "min": float(cat.min()), "max": float(cat.max())}

    def _block_values(self, mod, kind):
        if kind == "weights":
            return list(mod.parameters(recurse=False))
        return [p.grad for p in mod.parameters(recurse=False)
                if p.grad is not None]

    def _store(self, store, name, snap):
        rows = store[name]
        rows.append(snap)
        while len(rows) > self.max_snapshots:
            del rows[::2]  # thin oldest first: keep the full time span

    # -- capture entry points --------------------------------------------
    def snapshot_weights(self):
        """Record one weight sample per block at the current update."""
        for name, mod in self.blocks:
            snap = self._flat_sample(self._block_values(mod, "weights"))
            if snap is not None:
                snap["step"] = self.updates
                self._store(self.weight_snaps, name, snap)

    def snapshot_grads(self):
        """Record one gradient sample per block (needs backward first)."""
        for name, mod in self.blocks:
            snap = self._flat_sample(self._block_values(mod, "grads"))
            if snap is not None:
                snap["step"] = self.updates
                self._store(self.grad_snaps, name, snap)

    def track_activations(self, inputs, every_n_steps: int = 25):
        """Re-run a fixed probe batch every n updates and keep the outputs.

        ``inputs`` takes the same forms as ``example_inputs`` (tensor,
        args tuple, or kwargs dict). Each capture stores, per block, a
        pooled ≤32×32 map of the output tensor plus its shape, so the
        dashboard can show how hidden states transform through training.
        In automatic mode the capture runs inside the wrapped step; in
        manual mode call :meth:`maybe_capture_activations` each update.
        """
        self.probe_inputs = inputs
        self.activation_every = max(1, int(every_n_steps))
        self.maybe_capture_activations()
        return self

    @staticmethod
    def _activation_map(t):
        """Reduce an output tensor to a JSON-friendly ≤32×32 2D map."""
        v = t.detach().to(torch.float32).cpu()
        if v.dim() == 0:
            v = v.reshape(1, 1)
        elif v.dim() == 1:
            v = v.reshape(1, -1)
        elif v.dim() > 2:
            v = v.mean(dim=tuple(range(v.dim() - 2)))
        h, w = v.shape
        sh, sw = max(1, (h + 31) // 32), max(1, (w + 31) // 32)
        small = v[::sh, ::sw]
        return {"shape": list(t.shape),
                "map": [[round(float(x), 4) for x in row]
                        for row in small.tolist()]}

    def maybe_capture_activations(self):
        """Capture one probe forward pass if the schedule says so."""
        if (self.probe_inputs is None or self.activation_every < 1
                or self.updates % self.activation_every != 0):
            return
        from .graph import _normalize_inputs

        args, kwargs = _normalize_inputs(self.probe_inputs)
        outs: dict[int, Any] = {}
        handles = []

        def _first(o):
            if isinstance(o, torch.Tensor):
                return o
            if isinstance(o, (tuple, list)):
                for x in o:
                    f = _first(x)
                    if f is not None:
                        return f
            return None

        def _hook(mod, a, o):
            if id(mod) not in outs:
                f = _first(o)
                if f is not None:
                    outs[id(mod)] = f

        try:
            for _, m in self.model.named_modules():
                handles.append(m.register_forward_hook(_hook))
            with torch.no_grad():
                self.model(*args, **kwargs)
        except Exception:
            return
        finally:
            for h in handles:
                h.remove()
        for name, mod in self.blocks:
            if id(mod) in outs:
                snap = self._activation_map(outs[id(mod)])
                snap["step"] = self.updates
                rows = self.activations[name]
                rows.append(snap)
                while len(rows) > self.max_snapshots:
                    del rows[::2]

    def record(self, train_loss=None, eval_score=None, lr=None):
        """Append one point to the loss / eval / lr curves."""
        if train_loss is not None:
            self.train_loss.append((self.updates, float(train_loss)))
        if eval_score is not None:
            self.eval_scores.append((self.updates, float(eval_score)))
        if lr is not None:
            self.lr_history.append((self.updates, float(lr)))

    # -- automatic optimizer wrapping ------------------------------------
    def attach(self, optimizer=None):
        """Patch ``optimizer.step`` to snapshot grads+weights per update.

        Returns the optimizer, so ``tracer.attach(opt)`` can wrap
        construction inline. Idempotent per optimizer; call
        :meth:`detach` to restore the original ``step``.
        """
        opt = optimizer if optimizer is not None else self.optimizer
        if opt is None:
            raise ValueError("attach() needs an optimizer")
        if self._attached_to is opt:
            return opt
        self.detach()
        self.optimizer = opt
        self._orig_step = opt.step
        tracer = self

        def _wrapped_step(closure=None):
            clip = None
            for key in ("grad_clip_norm", "max_norm"):
                if tracer.options.get(key) not in (None, False, 0):
                    clip = float(tracer.options[key])
                    break
            if clip:
                nn.utils.clip_grad_norm_(tracer.model.parameters(), clip)
            if tracer.updates % tracer.every_n_steps == 0:
                tracer.snapshot_grads()
            out = tracer._orig_step(closure) if closure is None \
                else tracer._orig_step(closure)
            if tracer.updates % tracer.every_n_steps == 0:
                tracer.snapshot_weights()
                try:
                    lr = float(opt.param_groups[0].get("lr", float("nan")))
                    tracer.lr_history.append((tracer.updates, lr))
                except Exception:
                    pass
            tracer.updates += 1
            # Activations run on the new counter so the initial capture at
            # track_activations() time (update 0) is never duplicated.
            tracer.maybe_capture_activations()
            return out

        opt.step = _wrapped_step
        self._attached_to = opt
        return opt

    def detach(self):
        """Restore the original ``step`` on the attached optimizer."""
        if self._attached_to is not None and self._orig_step is not None:
            try:
                self._attached_to.step = self._orig_step
            except Exception:
                pass
        self._attached_to = None
        self._orig_step = None

    def live_snapshot(self, curve_cap: int = 500) -> dict:
        """JSON-safe dashboard state: curves, ridges, latest activations."""
        tl = self.train_loss[-curve_cap:]
        ev = self.eval_scores[-curve_cap:]
        lr = self.lr_history[-curve_cap:]
        ridges = {}
        for name, _ in self.blocks:
            w = _ridge_payload(self.weight_snaps[name], self.bins)
            g = _ridge_payload(self.grad_snaps[name], self.bins)
            if w is None and g is None:
                continue
            entry: dict[str, Any] = {"label": self.labels[name]}
            if w is not None:
                entry["weights"] = w
            if g is not None:
                entry["grads"] = g
            ridges[name or "model"] = entry
        acts = {}
        for name, _ in self.blocks:
            if self.activations[name]:
                last = self.activations[name][-1]
                acts[name or "model"] = {
                    "label": self.labels[name], "step": last["step"],
                    "shape": last["shape"], "map": last["map"],
                    "snaps": len(self.activations[name])}
        opt = self.optimizer
        groups = []
        if opt is not None:
            for g in opt.param_groups:
                groups.append(
                    {k: (_as_number(v) if k != "params"
                         else sum(p.numel() for p in v))
                     for k, v in g.items()})
        return {"updates": self.updates,
                "train_loss": [[s, v] for s, v in tl],
                "eval_scores": [[s, v] for s, v in ev],
                "lr_history": [[s, v] for s, v in lr],
                "activation_every": self.activation_every,
                "ridges": ridges, "activations": acts,
                "optimizer": type(opt).__name__ if opt else None,
                "param_groups": groups,
                "hyperparams": {k: str(v)
                                for k, v in self.hyperparams.items()},
                "options": {k: (str(v) if not isinstance(v, bool) else v)
                            for k, v in self.options.items()}}

    # -- report ----------------------------------------------------------
    def report(self, title: str | None = None) -> str:
        """Build the training-dashboard HTML page and return it."""
        return TrainingReport(self, title).build()

    def save_report(self, save_path: str = "modelviz_training.html",
                    title: str | None = None) -> str:
        """Write the training dashboard. Returns the absolute path."""
        path = os.path.abspath(save_path)
        with open(path, "w", encoding="utf-8") as f:
            f.write(self.report(title))
        return path


def _ridge_payload(snaps: list[dict], bins: int) -> dict | None:
    """Shared-bin, peak-normalized density rows for stacked 3D display.

    Bin edges cover the middle 99% of the pooled samples so one wild
    value cannot flatten every ridge; each snapshot row is scaled to
    peak 1 so shapes stay comparable as the distribution drifts.
    """
    rows = [s for s in snaps if s.get("values")]
    if not rows:
        return None
    pooled = torch.tensor([x for s in rows for x in s["values"]])
    q = torch.quantile(pooled, torch.tensor([0.005, 0.995]))
    lo, hi = float(q[0]), float(q[1])
    if not hi > lo:
        lo, hi = lo - 0.5, hi + 0.5
    edges = torch.linspace(lo, hi, bins + 1)
    xs = [round(float(a + b) / 2, 5)
          for a, b in zip(edges[:-1], edges[1:])]
    out_rows, steps = [], []
    for s in rows:
        v = torch.tensor(s["values"])
        idx = ((v - lo) / (hi - lo) * bins).long().clamp(0, bins - 1)
        counts = torch.bincount(idx, minlength=bins).float()
        peak = float(counts.max()) or 1.0
        out_rows.append([round(float(c) / peak, 4) for c in counts])
        steps.append(s.get("step", 0))
    return {"xs": xs, "rows": out_rows, "steps": steps,
            "lo": round(lo, 5), "hi": round(hi, 5)}


def _line_svg(points: list[tuple[int, float]], label: str, color: str,
              w: int = 520, h: int = 220) -> str:
    """Minimal SVG line chart with min/max labels (no dependencies)."""
    if not points:
        return (f'<p style="color:#94a3b8;font-size:12px">No {label} '
                f'data recorded — call tracer.record(...) in the loop.</p>')
    steps = [p[0] for p in points]
    vals = [p[1] for p in points]
    lo, hi = min(vals), max(vals)
    span = (hi - lo) or abs(hi) or 1.0
    pad = 34
    def xy(i, v):
        x = pad + (steps[i] - steps[0]) / max(steps[-1] - steps[0], 1) * (
            w - pad - 12)
        y = h - pad + 8 - (v - lo) / span * (h - pad - 26)
        return f"{x:.1f},{y:.1f}"
    poly = " ".join(xy(i, v) for i, v in enumerate(vals))
    dots = ""
    if len(points) <= 60:
        dots = "".join(
            f'<circle cx="{x.split(",")[0]}" cy="{x.split(",")[1]}" r="2.5" '
            f'fill="{color}"/>' for x in poly.split(" "))
    return (
        f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
        f'style="background:white;max-width:100%">'
        f'<polyline points="{poly}" fill="none" stroke="{color}" '
        f'stroke-width="2"/>'
        f'{dots}'
        f'<text x="4" y="16" font-size="11" fill="#0f172a">{_html.escape(label)}</text>'
        f'<text x="{w - 4}" y="16" font-size="11" fill="#475569" '
        f'text-anchor="end">max {hi:.4g}</text>'
        f'<text x="{w - 4}" y="{h - 6}" font-size="11" fill="#475569" '
        f'text-anchor="end">min {lo:.4g} · n={len(points)}</text>'
        f'</svg>')


class TrainingReport:
    """Build the self-contained training-dashboard HTML page."""

    def __init__(self, tracer: TrainingTracer, title: str | None = None):
        self.tracer = tracer
        self.title = title or (f"{type(tracer.model).__name__} training"
                               " — modelviz")

    # -- panels ------------------------------------------------------
    def _optimizer_card(self) -> str:
        t = self.tracer
        if t.optimizer is None:
            body = ('<p style="color:#94a3b8;font-size:12px">No optimizer '
                    'attached — pass one to TrainingTracer or attach().</p>')
        else:
            opt = t.optimizer
            rows = []
            for i, g in enumerate(opt.param_groups):
                items = " · ".join(
                    f"{k}={_html.escape(str(v))}"
                    for k, v in sorted(g.items()) if k != "params")
                rows.append(
                    f'<div style="font-size:12px;color:#334155;margin:3px 0">'
                    f'<b>group {i}</b> ({sum(p.numel() for p in g["params"]):,} '
                    f'params): {items}</div>')
            body = "".join(rows)
        return self._card(f"Optimizer: {type(t.optimizer).__name__}"
                          if t.optimizer is not None else "Optimizer", body)

    def _dict_card(self, heading: str, data: dict, empty_note: str) -> str:
        if not data:
            body = (f'<p style="color:#94a3b8;font-size:12px">{empty_note}</p>')
        else:
            cells = "".join(
                f'<tr><td style="padding:4px 10px 4px 0;color:#64748b;'
                f'font-size:12px">{_html.escape(str(k))}</td>'
                f'<td style="font-size:12px;color:#0f172a">'
                f'{_html.escape(str(v))}</td></tr>'
                for k, v in data.items())
            body = (f'<table style="border-collapse:collapse">{cells}</table>')
        return self._card(heading, body)

    def _options_card(self) -> str:
        t = self.tracer
        if not t.options:
            return self._card(
                "Training options",
                '<p style="color:#94a3b8;font-size:12px">No options passed — '
                'give TrainingTracer an options dict (batch size, grad '
                'accumulation steps, grad clip norm, grad checkpointing, '
                'quantization, ...).</p>')
        known = [k for k, _ in t.OPTION_LABELS if k in t.options]
        extra = [k for k in t.options if k not in dict(t.OPTION_LABELS)]
        cells = ""
        for k in known + extra:
            label = dict(t.OPTION_LABELS).get(k, k)
            v = t.options[k]
            if isinstance(v, bool):
                pill = ("ON" if v else "OFF")
                color = "#15803d" if v else "#64748b"
                val = (f'<span style="background:#f1f5f9;border:1px solid '
                       f'#e2e8f0;border-radius:8px;padding:1px 8px;color:{color};'
                       f'font-weight:bold">{pill}</span>')
            else:
                val = _html.escape(str(v))
            cells += (
                f'<tr><td style="padding:4px 10px 4px 0;color:#64748b;'
                f'font-size:12px">{_html.escape(label)}</td>'
                f'<td style="font-size:12px;color:#0f172a">{val}</td></tr>')
        return self._card("Training options",
                          f'<table style="border-collapse:collapse">{cells}</table>')

    @staticmethod
    def _card(heading: str, body: str) -> str:
        return (
            f'<div style="border:1px solid #e2e8f0;border-radius:10px;'
            f'padding:10px 14px;background:white;min-width:260px;'
            f'flex:1 1 300px">'
            f'<div style="font-size:13px;font-weight:bold;color:#0f172a;'
            f'margin-bottom:6px">{heading}</div>{body}</div>')

    # -- page --------------------------------------------------------
    def build(self) -> str:
        t = self.tracer
        payload: dict[str, dict] = {}
        sections = []
        for name, _ in t.blocks:
            w = _ridge_payload(t.weight_snaps[name], t.bins)
            g = _ridge_payload(t.grad_snaps[name], t.bins)
            if w is None and g is None:
                continue
            key = name or "model"
            payload[key] = {"label": t.labels[name]}
            if w is not None:
                payload[key]["weights"] = w
            if g is not None:
                payload[key]["grads"] = g
            stat = []
            for snap_store, tag in ((t.weight_snaps[name], "w"),
                                    (t.grad_snaps[name], "g")):
                vals = [s for s in snap_store if s.get("values")]
                if vals:
                    stat.append(
                        f'{tag}: {vals[0]["mean"]:.3g}±{vals[0]["std"]:.3g} → '
                        f'{vals[-1]["mean"]:.3g}±{vals[-1]["std"]:.3g} '
                        f'({len(vals)} snaps)')
            w_canvas = (
                '<div><div style="font-size:12px;color:#475569">'
                'weights across updates</div>'
                f'<canvas data-ridge="{key}" data-kind="weights" '
                'width="460" height="340" '
                'style="max-width:100%;cursor:grab"></canvas></div>'
            ) if w is not None else ""
            g_canvas = (
                '<div><div style="font-size:12px;color:#475569">'
                'gradients across updates</div>'
                f'<canvas data-ridge="{key}" data-kind="grads" '
                'width="460" height="340" '
                'style="max-width:100%;cursor:grab"></canvas></div>'
            ) if g is not None else ""
            sections.append(
                f'<div style="border:1px solid #e2e8f0;border-radius:10px;'
                f'padding:10px 14px;margin:0 0 14px 0;background:white">'
                f'<div style="font-size:13px;font-weight:bold;color:#0f172a">'
                f'{_html.escape(t.labels[name])}</div>'
                f'<div style="font-size:11px;color:#64748b;margin-bottom:6px">'
                f'{" · ".join(stat) if stat else "no snapshots yet"}</div>'
                f'<div style="display:flex;flex-wrap:wrap;gap:16px">'
                f'{w_canvas}{g_canvas}</div></div>')
        data_json = json.dumps(payload)
        page = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>{_html.escape(self.title)}</title></head>
<body style="margin:0;background:#f8fafc;font-family:sans-serif">
<div style="padding:12px 20px">
<h2 style="margin:4px 0">{_html.escape(self.title)}</h2>
<p style="color:#475569;margin:4px 0">Snapshots are taken after every model
update ({t.updates} updates, {sum(len(v) for v in t.weight_snaps.values())}
weight snapshots). Drag a 3D object to rotate it; scroll down for loss /
eval curves and per-block stacked distributions (oldest = blue, newest =
red).</p>
</div>
<div style="padding:0 20px 8px 20px;display:flex;flex-wrap:wrap;gap:12px">
{self._optimizer_card()}
{self._dict_card("Hyperparameters", t.hyperparams, "No hyperparameters passed — give TrainingTracer a hyperparams dict.")}
{self._options_card()}
</div>
<div style="padding:12px 20px">
<h3 style="margin:4px 0">Loss and eval</h3>
</div>
<div style="padding:0 20px 8px 20px;display:flex;flex-wrap:wrap;gap:16px">
<div style="background:white;border:1px solid #e2e8f0;border-radius:10px;padding:10px">
{_line_svg(t.train_loss, "train loss", "#b91c1c")}</div>
<div style="background:white;border:1px solid #e2e8f0;border-radius:10px;padding:10px">
{_line_svg(t.eval_scores, "eval score", "#15803d")}</div>
</div>
<div style="padding:12px 20px">
<h3 style="margin:4px 0">Stacked distributions per block</h3>
<p style="color:#475569;margin:4px 0">One ridge per snapshot (peak-normalized
density over the shared value range); the newest ridge is in front.</p>
</div>
<div style="padding:0 20px 20px 20px">
{"".join(sections) if sections else '<p style="color:#94a3b8">No snapshots yet — run updates (attach an optimizer or call snapshot_weights/snapshot_grads).</p>'}
</div>
<script type="application/json" id="ridge-data">{data_json}</script>
<script>
const RIDGE = JSON.parse(document.getElementById('ridge-data').textContent);
function jet(t) {{
  const r = Math.min(1, Math.max(0, 1.5 - Math.abs(4 * t - 3)));
  const g = Math.min(1, Math.max(0, 1.5 - Math.abs(4 * t - 2)));
  const b = Math.min(1, Math.max(0, 1.5 - Math.abs(4 * t - 1)));
  return 'rgb(' + Math.round(r * 255) + ',' + Math.round(g * 255) +
    ',' + Math.round(b * 255) + ')';
}}
function drawRidge(canvas) {{
  const key = canvas.dataset.ridge, kind = canvas.dataset.kind;
  const D = RIDGE[key] && RIDGE[key][kind];
  if (!D) return;
  const ctx = canvas.getContext('2d');
  const W = canvas.width, H = canvas.height;
  const yaw = canvas._yaw ?? -0.65, pitch = canvas._pitch ?? 1.02;
  const nR = D.rows.length, nX = D.xs.length;
  const rows = D.rows.map((r, j) => ({{ r, j,
    depth: (j / Math.max(nR - 1, 1)) * Math.sin(yaw) +
      0.5 * Math.cos(yaw) }}));
  rows.sort((a, b) => a.depth - b.depth);
  const S = Math.min(W, H) * 0.62, cx = W / 2, cy = H * 0.56;
  const cY = Math.cos(yaw), sY = Math.sin(yaw);
  const sP = Math.sin(pitch), cP = Math.cos(pitch);
  function proj(x, y, z) {{
    const x1 = (x - 0.5) * 2 * cY - (y - 0.5) * 2 * sY;
    const y1 = (x - 0.5) * 2 * sY + (y - 0.5) * 2 * cY;
    return [cx + x1 * S, cy + (y1 * sP - z * 1.6 * cP) * S];
  }}
  ctx.clearRect(0, 0, W, H);
  ctx.strokeStyle = '#cbd5e1';
  ctx.fillStyle = '#64748b';
  ctx.font = '11px sans-serif';
  ctx.textAlign = 'left';
  const st = D.steps;
  const yLab = nR > 1 ? ('update ' + st[0] + ' → ' + st[st.length - 1]) : ('update ' + st[0]);
  ctx.fillText(yLab, 8, 14);
  ctx.fillText('peak density 1.0', 8, 28);
  rows.forEach(({{
    r, j
  }}) => {{
    const y = nR > 1 ? j / (nR - 1) : 0.5;
    const col = jet(j / Math.max(nR - 1, 1));
    ctx.beginPath();
    let [sx0, sy0] = proj(0, y, 0);
    ctx.moveTo(sx0, sy0);
    for (let i = 0; i < nX; i++) {{
      const [sx, sy] = proj(i / (nX - 1), y, r[i]);
      ctx.lineTo(sx, sy);
    }}
    const [sx1, sy1] = proj(1, y, 0);
    ctx.lineTo(sx1, sy1);
    ctx.closePath();
    ctx.fillStyle = col;
    ctx.globalAlpha = 0.85;
    ctx.fill();
    ctx.globalAlpha = 1;
    ctx.strokeStyle = '#0f172a';
    ctx.lineWidth = 1;
    ctx.stroke();
  }});
  // axes: X = value range, Y = update, Z = peak-normalized density
  ctx.globalAlpha = 1;
  ctx.strokeStyle = '#475569';
  ctx.lineWidth = 1.5;
  ctx.fillStyle = '#475569';
  ctx.font = '10px sans-serif';
  ctx.textAlign = 'center';
  const axis = (a, b) => {{
    const [x0, y0] = proj(a[0], a[1], a[2]);
    const [x1, y1] = proj(b[0], b[1], b[2]);
    ctx.beginPath();
    ctx.moveTo(x0, y0);
    ctx.lineTo(x1, y1);
    ctx.stroke();
  }};
  axis([0, 0, 0], [1, 0, 0]);
  axis([0, 0, 0], [0, 1, 0]);
  axis([0, 0, 0], [0, 0, 1]);
  [0, 0.25, 0.5, 0.75, 1].forEach(t => {{
    const [sx, sy] = proj(t, 0, 0);
    ctx.beginPath();
    ctx.moveTo(sx, sy);
    ctx.lineTo(sx, sy + 4);
    ctx.stroke();
    ctx.fillText((D.lo + t * (D.hi - D.lo)).toFixed(2), sx, sy + 15);
  }});
  const midX = proj(0.5, 0, 0);
  ctx.fillText('value', midX[0], midX[1] + 27);
  const yTicks = nR > 1 ? [[0, st[0]], [0.5, st[(nR - 1) >> 1]], [1, st[nR - 1]]] : [[0.5, st[0]]];
  yTicks.forEach(([yy, ss]) => {{
    const [sx, sy] = proj(0, yy, 0);
    ctx.beginPath();
    ctx.moveTo(sx, sy);
    ctx.lineTo(sx - 4, sy);
    ctx.stroke();
    ctx.fillText('upd ' + ss, sx - 8, sy + 3);
  }});
  const yEnd = proj(0, 1, 0);
  ctx.fillText('update', yEnd[0] - 8, yEnd[1] - 8);
  [0, 0.5, 1].forEach(z => {{
    const [sx, sy] = proj(0, 0, z);
    ctx.beginPath();
    ctx.moveTo(sx, sy);
    ctx.lineTo(sx + 4, sy);
    ctx.stroke();
    ctx.fillText(z === 1 ? 'peak' : ('' + z), sx + 8, sy + 3);
  }});
  const zEnd = proj(0, 0, 1);
  ctx.fillText('density', zEnd[0] + 8, zEnd[1] - 6);
}}
document.querySelectorAll('canvas[data-ridge]').forEach(canvas => {{
  drawRidge(canvas);
  let drag = null;
  canvas.addEventListener('mousedown', e => {{
    drag = [e.clientX, e.clientY, canvas._yaw ?? -0.65, canvas._pitch ?? 1.02];
  }});
  window.addEventListener('mouseup', () => drag = null);
  window.addEventListener('mousemove', e => {{
    if (!drag) return;
    canvas._yaw = drag[2] + (e.clientX - drag[0]) * 0.008;
    canvas._pitch = Math.min(1.45,
      Math.max(0.15, drag[3] + (e.clientY - drag[1]) * 0.006));
    drawRidge(canvas);
  }});
}});
</script>
</body></html>"""
        return page

