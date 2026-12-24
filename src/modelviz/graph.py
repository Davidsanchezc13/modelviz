"""Trace a torch.nn.Module into a small directed-graph structure.

One box per submodule (composite blocks open on double-click in the
interactive HTML view).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn


@dataclass
class Node:
    id: str
    label: str
    op: str = ""
    params: int = 0
    # Set for hierarchy-expanded nodes: lift_blocks must leave them alone,
    # since regrouping would undo the explicit expansion. (lift_blocks only
    # ever regroups fx-flattened dotted targets.)
    nolift: bool = False


@dataclass
class ModelGraph:
    nodes: dict[str, Node] = field(default_factory=dict)
    edges: list[tuple[str, str]] = field(default_factory=list)
    # node id -> nn.Module for module-backed nodes; drives middle expansion.
    meta: dict[str, Any] = field(default_factory=dict)
    # group id -> inner chain subgraph for repeat-collapsed blocks.
    groups: dict[str, ModelGraph] = field(default_factory=dict)
    # group id -> member modules, so the panel can histogram the whole
    # block even after inner ids leave the graph.
    group_mods: dict[str, list] = field(default_factory=dict)

    def add_node(self, node_id: str, label: str, op: str = "", params: int = 0,
                 *, nolift: bool = False) -> str:
        if node_id not in self.nodes:
            self.nodes[node_id] = Node(node_id, label, op, params,
                                        nolift=nolift)
        return node_id

    def add_edge(self, src: str, dst: str) -> None:
        if (src, dst) not in self.edges:
            self.edges.append((src, dst))


def _module_params(mod: nn.Module) -> int:
    return sum(p.numel() for p in mod.parameters(recurse=False))


def _block_dist(mods, bins: int = 24, cap: int = 200000) -> dict:
    """Per-block weight distribution: histogram plus exact mean/std/RMS.

    Stats come from a streaming pass over every value; the histogram is
    drawn from a stride sample (capped) so giant blocks stay cheap. The
    bin range covers the middle 99% with outliers folded into the edge
    bins, so one wild weight cannot flatten the picture. Averages do
    not grow with block size, so blocks of different sizes can be
    compared; the std shows how dispersed the weights are around
    their mean.
    """
    total, total_sq, total_n = 0.0, 0.0, 0
    flats = []
    for mod in mods:
        if mod is None:
            continue
        for p in mod.parameters():
            v = p.detach().to(dtype=torch.float32).flatten()
            total += float(v.sum())
            total_sq += float(v.pow(2).sum())
            total_n += v.numel()
            flats.append(v)
    if not total_n:
        return {"counts": [], "lo": 0.0, "hi": 0.0,
                "mean": 0.0, "std": 0.0, "rms": 0.0, "n": 0}
    mean = total / total_n
    var = max(total_sq / total_n - mean * mean, 0.0)
    stride = max(1, total_n // cap)
    sample = torch.cat([v[::stride] for v in flats])
    q = torch.quantile(sample, torch.tensor([0.005, 0.995],
                                            device=sample.device))
    lo, hi = float(q[0]), float(q[1])
    if not hi > lo:
        lo, hi = lo - 0.5, hi + 0.5
    idx = ((sample - lo) / (hi - lo) * bins).long().clamp(0, bins - 1)
    counts = torch.bincount(idx, minlength=bins).tolist()
    return {"counts": counts, "lo": lo, "hi": hi, "mean": mean,
            "std": var ** 0.5, "rms": (total_sq / total_n) ** 0.5,
            "n": total_n}


class GraphTracer:
    """Object-oriented entry point for input-following graph construction.

    Holds the model plus tracing options and runs the pipeline in phases
    (simple trace, then repeat collapse), so callers can inspect or tweak
    each stage. The module-level :func:`trace_model` is this class run
    with defaults.
    """

    def __init__(self, model: nn.Module, example_inputs=None,
                 collapse_repeats: int | None = None):
        self.model = model
        self.example_inputs = example_inputs
        self.collapse_repeats = collapse_repeats
        self.graph: ModelGraph | None = None

    def trace_simple(self) -> ModelGraph:
        """Phase 1: one box per submodule (fx, hierarchy fallback)."""
        self.graph = _trace_simple(self.model, self.example_inputs)
        return self.graph

    def apply_collapse(self, graph: ModelGraph | None = None) -> ModelGraph:
        """Phase 2: merge repeated layers/rows into single blocks."""
        graph = graph if graph is not None else self.graph
        if graph is None:
            raise ValueError("call trace_simple() before apply_collapse()")
        if self.collapse_repeats:
            graph.groups = collapse_repeat_blocks(graph,
                                                  self.collapse_repeats)
            graph.groups.update(collapse_repeat_runs(graph,
                                                     self.collapse_repeats))
        return graph

    def trace(self) -> ModelGraph:
        """Run the full pipeline and return the finished graph."""
        return self.apply_collapse(self.trace_simple())


def trace_model(model: nn.Module, example_inputs=None,
                collapse_repeats: int | None = None) -> ModelGraph:
    """Build a directed graph of layers, one box per submodule.

    ``collapse_repeats=n`` merges every run of more than ``n`` repeats
    into a single block (off by default): a repeated multi-layer row
    pattern (e.g. a whole transformer layer) becomes one ``"Block ×k"``,
    then remaining runs of identical single layers become ``"<Kind> ×k"``.
    The merged layers stay inspectable: each block keeps its inner rows
    for the interactive dock view.
    When ``example_inputs`` are given, one forward pass is followed with
    hooks: layers that consumed the very same input tensor are drawn as
    parallel fan-out (e.g. attention Q/K/V) instead of a chain.
    """
    return GraphTracer(model, example_inputs, collapse_repeats).trace()


def _normalize_inputs(example_inputs):
    """Split example inputs into (args, kwargs) for a probe forward pass."""
    import torch

    if isinstance(example_inputs, torch.Tensor):
        return (example_inputs,), {}
    if isinstance(example_inputs, dict):
        return (), dict(example_inputs)
    if isinstance(example_inputs, (tuple, list)):
        return tuple(example_inputs), {}
    return (example_inputs,), {}


def _input_signatures(model: nn.Module, example_inputs) -> dict[int, tuple]:
    """Follow one input: record each module's input-tensor ids via hooks.

    Returns ``{id(module): (input tensor ids...)}`` for the first call of
    every submodule, or ``{}`` when the probe forward pass fails (the
    caller then keeps the static chain). Tensors are held alive while the
    ids are compared so reuse cannot confuse them.
    """
    import torch

    sigs: dict[int, tuple | None] = {}
    alive: list = []
    handles = []

    def _grab(a, ids, objs):
        if isinstance(a, torch.Tensor):
            alive.append(a)
            ids.append(id(a))
            objs.append(a)
        elif isinstance(a, (tuple, list)):
            for x in a:
                _grab(x, ids, objs)

    def _hook(mod, args, output):
        if id(mod) in sigs:
            return
        ids: list = []
        objs: list = []
        _grab(args, ids, objs)
        outs = output if isinstance(output, tuple) else (output,)
        if any(o is t for o in outs for t in objs):
            # Pass-through (e.g. eval-mode dropout returns its input
            # unchanged): transparent routing, not a parallel stage, so
            # keep the chain order instead of fanning out.
            sigs[id(mod)] = None
            return
        sigs[id(mod)] = tuple(ids)

    try:
        for _, m in model.named_modules():
            handles.append(m.register_forward_hook(_hook))
        args, kwargs = _normalize_inputs(example_inputs)
        with torch.no_grad():
            model(*args, **kwargs)
    except Exception:
        return {}
    finally:
        for h in handles:
            h.remove()
    return sigs


def _output_activations(model: nn.Module, example_inputs) -> dict[int, Any]:
    """Capture one output tensor per submodule from a probe forward pass.

    Returns ``{id(module): detached CPU tensor}`` for the first call of
    every submodule; tuple/list outputs keep their first tensor. Returns
    ``{}`` when the probe forward pass fails, in which case callers show
    the input tensor only.
    """
    acts: dict[int, Any] = {}
    handles = []

    def _first_tensor(out):
        if isinstance(out, torch.Tensor):
            return out
        if isinstance(out, (tuple, list)):
            for x in out:
                t = _first_tensor(x)
                if t is not None:
                    return t
        return None

    def _hook(mod, args, output):
        if id(mod) in acts:
            return
        t = _first_tensor(output)
        if t is not None:
            try:
                acts[id(mod)] = t.detach().cpu()
            except Exception:
                pass

    try:
        for _, m in model.named_modules():
            handles.append(m.register_forward_hook(_hook))
        args, kwargs = _normalize_inputs(example_inputs)
        with torch.no_grad():
            model(*args, **kwargs)
    except Exception:
        return {}
    finally:
        for h in handles:
            h.remove()
    return acts


def _fanout_parallel(graph: ModelGraph, sigs: dict[int, tuple]) -> None:
    """Rewire consecutive layers sharing one input tensor as fan-out.

    A maximal run of chain neighbours that consumed the very same input
    object is a parallel stage: each member is wired straight from the
    run's predecessor and into its successor, so the layered layout puts
    them at the same height. Mutates the graph in place.
    """
    sig = {nid: (sigs.get(id(mod)) if (mod := graph.meta.get(nid)) else None)
           for nid in graph.nodes}
    succ: dict[str, list[str]] = {}
    pred: dict[str, list[str]] = {}
    for s, d in graph.edges:
        succ.setdefault(s, []).append(d)
        pred.setdefault(d, []).append(s)
    consumed: set[str] = set()
    for nid in list(graph.nodes):
        s = sig.get(nid)
        if nid in consumed or not s:
            continue
        prev = pred.get(nid, [])
        if (len(prev) == 1 and prev[0] not in consumed
                and sig.get(prev[0]) == s):
            continue  # mid-run; the head of the run handles it
        run = [nid]
        while True:
            nxt = succ.get(run[-1], [])
            if (len(nxt) != 1 or nxt[0] in consumed
                    or len(pred.get(nxt[0], [])) != 1
                    or sig.get(nxt[0]) != s):
                break
            run.append(nxt[0])
        if len(run) < 2:
            continue
        outer_p = pred.get(run[0], [])
        outer_n = succ.get(run[-1], [])
        if not outer_p or not outer_n:
            continue
        p, n = outer_p[0], outer_n[0]
        for vid in run:
            consumed.add(vid)
        for m in run[1:]:
            graph.add_edge(p, m)
        for m in run[:-1]:
            graph.add_edge(m, n)
        inset = set(run)
        graph.edges = [(s, d) for s, d in graph.edges
                       if not (s in inset and d in inset)]


def _repeat_sig(graph: ModelGraph, nid: str):
    """Identity of a layer for repeat detection, or None if ineligible.

    Two layers repeat when they share class, options, and weight shapes.
    This includes layers with a documented theory dock: repeats merge
    into one kind-labeled block whose dock shows the shared schematic.
    Non-module nodes (ops, placeholders) never merge. Already-collapsed
    blocks stay atomic so later passes never absorb them into a
    neighbouring run.
    """
    if nid in graph.groups:
        return None
    mod = graph.meta.get(nid)
    if mod is None:
        return None
    shapes = tuple(tuple(p.shape) for p in mod.parameters(recurse=False))
    return (type(mod).__name__, mod.extra_repr(), shapes)


def _depths(graph: ModelGraph) -> dict[str, int]:
    """Longest-path depth per node (same layering the drawings use)."""
    pred: dict[str, list[str]] = {n: [] for n in graph.nodes}
    for s, d in graph.edges:
        if s in pred and d in pred:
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
    return depth


def collapse_repeat_blocks(graph: ModelGraph, n: int) -> dict[str, ModelGraph]:
    """Merge level patterns that repeat more than ``n`` times in a row.

    One depth level of the layered layout is a "row"; when a consecutive
    run of rows has a periodic structure (e.g. a whole transformer layer
    of Q/K/V fan-out plus feed-forward, repeated per layer), each period
    block becomes one ``"Block ×k"`` node wired to the run's outer
    neighbours, keeping the inner rows for the structural dock. Uniform
    single-layer runs are left to :func:`collapse_repeat_runs`, which
    names them after their layer kind. Mutates the graph in place and
    returns ``{group_id: inner graph}``.
    """
    if not n or n < 1:
        return {}

    def level_key(nids, sig):
        order = sorted(nids)
        idx = {nid: i for i, nid in enumerate(order)}
        key = tuple(sorted(sig[nid] for nid in order))
        return order, idx, key

    def boundary(a, b, eligible, by_depth, graph):
        _, ia, _ = eligible[a]
        _, ib, _ = eligible[b]
        aset, bset = set(by_depth[a]), set(by_depth[b])
        return tuple(sorted((ia[s], ib[d]) for s, d in graph.edges
                            if s in aset and d in bset))

    def units_match(run, x, y, u, eligible, by_depth, graph):
        for j in range(u):
            if eligible[run[x + j]][2] != eligible[run[y + j]][2]:
                return False
            if j < u - 1 and boundary(run[x + j], run[x + j + 1],
                                      eligible, by_depth, graph) != boundary(
                    run[y + j], run[y + j + 1], eligible, by_depth, graph):
                return False
        return True

    def uniform_singletons(run, i, u, by_depth, sig):
        kinds = set()
        for j in range(u):
            nids = by_depth[run[i + j]]
            if len(nids) != 1:
                return False
            kinds.add(sig[nids[0]])
        return len(kinds) == 1

    # Maximal runs of consecutive eligible depths.
    def eligible_runs(eligible):
        runs = []
        ds = sorted(eligible)
        start = None
        for d in ds:
            if start is None or d != prev + 1:
                if start is not None:
                    runs.append(list(range(start, prev + 1)))
                start = d
            prev = d
        if start is not None:
            runs.append(list(range(start, prev + 1)))
        return runs

    groups: dict[str, ModelGraph] = {}
    # One match per pass, then rescan from scratch: collapsing shifts
    # levels, and a late match must not starve earlier unmatched rows.
    while True:
        depth = _depths(graph)
        by_depth = {}
        for nid, d in depth.items():
            by_depth.setdefault(d, []).append(nid)
        sig = {nid: _repeat_sig(graph, nid) for nid in graph.nodes}
        eligible = {}
        for d in sorted(by_depth):
            nids = by_depth[d]
            if any(sig.get(nid) is None for nid in nids):
                continue  # placeholders and ops (incl. dead modules)
            eligible[d] = level_key(nids, sig)
        runs = eligible_runs(eligible)
        found = None  # (run, u, k, end, j)
        for run in runs:
            L = len(run)
            for u in range(1, L // (n + 1) + 1):
                # Best phase for this unit size: most repeats, then the
                # one ending nearest the run end (keeps trailing tails and
                # leading stems out of the block).
                best = None
                j = 0
                while j + (n + 1) * u <= L:
                    if not uniform_singletons(run, j, u, by_depth, sig):
                        k = 1
                        while j + (k + 1) * u <= L and units_match(
                                run, j, j + k * u, u, eligible, by_depth,
                                graph):
                            k += 1
                        if k > n and (best is None or
                                     (k, j + k * u) > (best[0], best[1])):
                            best = (k, j + k * u, j)
                    j += 1
                if best is not None:
                    found = (run,) + (u,) + best  # (run, u, k, end, j)
                    break  # smallest unit wins: one layer, not chunks
            if found is not None:
                break
        if found is None:
            break
        run, u, k, end, start = found
        members = [nid for t in range(start, end)
                   for nid in by_depth[run[t]]]
        inset = set(members)
        preds = sorted({s for s, d in graph.edges
                        if s not in inset and d in inset})
        succs = sorted({d for s, d in graph.edges
                        if s in inset and d not in inset})
        if not preds or not succs:
            break  # degenerate edge case: stop rather than spin
        gid = f"repeat_block_{len(groups)}"
        while gid in graph.nodes:
            gid += "_"
        inner = ModelGraph()
        for vid in members:
            node = graph.nodes[vid]
            inner.add_node(vid, node.label, node.op, node.params)
        for s, d in graph.edges:
            if s in inset and d in inset:
                inner.add_edge(s, d)
        inner.add_node("__in", "in", "input")
        inner.add_node("__out", "out", "output")
        for s, d in graph.edges:
            if s not in inset and d in inset:
                inner.add_edge("__in", d)
            elif s in inset and d not in inset:
                inner.add_edge(s, "__out")
        params = sum(graph.nodes[vid].params for vid in members)
        graph.add_node(gid, f"Block ×{k}",
                       graph.nodes[members[0]].op, params, nolift=True)
        graph.group_mods[gid] = [graph.meta.get(v) for v in members]
        graph.meta[gid] = graph.meta[members[0]]
        for s, d in graph.edges:
            if s not in inset and d in inset:
                graph.add_edge(s, gid)
            elif s in inset and d not in inset:
                graph.add_edge(gid, d)
        for vid in members:
            graph.nodes.pop(vid, None)
            graph.meta.pop(vid, None)
        graph.edges = [(s, d) for s, d in graph.edges
                       if s not in inset and d not in inset]
        groups[gid] = inner
    return groups


def collapse_repeat_runs(graph: ModelGraph, n: int) -> dict[str, ModelGraph]:
    """Merge maximal runs of more than ``n`` identical layers in a row.

    A run is a chain a1→a2→...→ak where every node carries the same
    repeat signature and each link is the sole edge in and out. Runs
    with ``k > n`` become one ``"<Kind> ×k"`` node (params summed,
    wired to the run's outer neighbours); the inner chain is kept with
    in/out ports so it can open as a structural dock. Mutates the graph
    in place and returns ``{group_id: inner graph}``.
    """
    if not n or n < 1:
        return {}
    succ: dict[str, list[str]] = {}
    pred: dict[str, list[str]] = {}
    for s, d in graph.edges:
        succ.setdefault(s, []).append(d)
        pred.setdefault(d, []).append(s)
    sig = {nid: _repeat_sig(graph, nid) for nid in graph.nodes}
    consumed: set[str] = set()
    groups: dict[str, ModelGraph] = {}
    for nid in list(graph.nodes):
        if nid in consumed or sig.get(nid) is None:
            continue
        prev = pred.get(nid, [])
        if (len(prev) == 1 and prev[0] not in consumed
                and sig.get(prev[0]) == sig[nid]):
            continue  # mid-run; the head of the run handles it
        run = [nid]
        while True:
            nxt = succ.get(run[-1], [])
            if (len(nxt) != 1 or nxt[0] in consumed
                    or len(pred.get(nxt[0], [])) != 1
                    or sig.get(nxt[0]) != sig[run[0]]):
                break
            run.append(nxt[0])
        if len(run) <= n:
            continue
        for vid in run:
            consumed.add(vid)
        kind = sig[run[0]][0]
        gid = f"repeat_{kind}_{len(groups)}"
        while gid in graph.nodes:
            gid += "_"
        inset = set(run)
        inner = ModelGraph()
        for vid in run:
            node = graph.nodes[vid]
            inner.add_node(vid, node.label, node.op, node.params)
        for s, d in graph.edges:
            if s in inset and d in inset:
                inner.add_edge(s, d)
        inner.add_node("__in", "in", "input")
        inner.add_node("__out", "out", "output")
        for s, d in graph.edges:
            if s not in inset and d in inset:
                inner.add_edge("__in", d)
            elif s in inset and d not in inset:
                inner.add_edge(s, "__out")
        params = sum(graph.nodes[vid].params for vid in run)
        graph.add_node(gid, f"{kind} ×{len(run)}",
                       graph.nodes[run[0]].op, params, nolift=True)
        graph.group_mods[gid] = [graph.meta.get(v) for v in run]
        graph.meta[gid] = graph.meta[run[0]]
        for s, d in graph.edges:
            if s not in inset and d in inset:
                graph.add_edge(s, gid)
            elif s in inset and d not in inset:
                graph.add_edge(gid, d)
        for vid in run:
            graph.nodes.pop(vid, None)
            graph.meta.pop(vid, None)
        graph.edges = [(s, d) for s, d in graph.edges
                       if s not in inset and d not in inset]
        groups[gid] = inner
    return groups


def _trace_simple(model: nn.Module, example_inputs=None) -> ModelGraph:
    """One box per submodule: fx trace, hierarchy fallback for dynamic models."""
    try:
        import torch.fx as fx

        traced = fx.symbolic_trace(model)
        return _from_fx(model, traced)
    except Exception:
        return _from_hierarchy(model, example_inputs)


def _from_fx(model: nn.Module, traced) -> ModelGraph:
    modules = dict(traced.named_modules())
    graph = ModelGraph()
    fx_to_viz: dict[str, str] = {}

    def _ensure(fx_name: str, label: str, op: str, params: int = 0) -> str:
        if fx_name not in fx_to_viz:
            viz_id = f"n{len(fx_to_viz)}"
            fx_to_viz[fx_name] = viz_id
            graph.add_node(viz_id, label, op, params)
        return fx_to_viz[fx_name]

    for node in traced.graph.nodes:
        if node.op == "placeholder":
            _ensure(node.name, f"Input: {node.name}", "placeholder")
        elif node.op == "output":
            out_id = _ensure(node.name, "Output", "output")
            for arg in node.args:
                for src in _flatten_args(arg):
                    if isinstance(src, str) and src in fx_to_viz:
                        graph.add_edge(fx_to_viz[src], out_id)
        elif node.op in ("call_module", "call_function", "call_method"):
            if node.op == "call_module":
                mod = modules.get(str(node.target), None)
                label = f"{type(mod).__name__}: {node.target}" if mod is not None else str(node.target)
                params = _module_params(mod) if mod is not None else 0
                op = type(mod).__name__ if mod is not None else "call_module"
            else:
                label = str(node.target)
                params = 0
                op = str(node.op)
            dst = _ensure(node.name, label, op, params)
            if node.op == "call_module" and str(node.target) in modules:
                graph.meta[dst] = modules[str(node.target)]
            for arg in node.args:
                for src in _flatten_args(arg):
                    if isinstance(src, str) and src in fx_to_viz:
                        graph.add_edge(fx_to_viz[src], dst)
        elif node.op == "get_attr":
            _ensure(node.name, str(node.target), "get_attr")
    if not graph.nodes:
        return _from_hierarchy(model)
    return graph


def _flatten_args(arg):
    """Yield fx node names referenced inside nested args."""
    try:
        import torch.fx as fx

        if isinstance(arg, fx.Node):
            yield arg.name
            return
    except Exception:
        pass
    if isinstance(arg, (tuple, list)):
        for a in arg:
            yield from _flatten_args(a)
    elif isinstance(arg, dict):
        for a in arg.values():
            yield from _flatten_args(a)


def _from_hierarchy(model: nn.Module, example_inputs=None) -> ModelGraph:
    graph = ModelGraph()
    graph.add_node("input", "Input", "placeholder")
    prev = "input"
    children = list(model.named_children())
    if not children:  # single leaf module, e.g. nn.Linear
        leaf = f"{type(model).__name__}"
        graph.add_node("layer0", leaf, type(model).__name__, _module_params(model))
        graph.meta["layer0"] = model
        graph.add_edge("input", "layer0")
        graph.add_node("output", "Output", "output")
        graph.add_edge("layer0", "output")
        return graph
    # Expand composite children recursively so every layer gets its own box
    # (e.g. a Qwen3Model unfolds to embed -> 28 decoder layers -> norm).
    # Modules with a documented theory dock stay atomic so the dock can open
    # on them instead; rotary/positional helpers are skipped outright since
    # drawing them inline would imply a residual-stream dataflow that does
    # not exist. Expanded nodes are marked nolift so lift_blocks (which only
    # ever regroups fx-flattened dotted targets) leaves this layout alone.
    state = {"prev": prev, "i": 0}

    def emit(name, mod):
        if _is_auxiliary(name):
            return
        if _expandable(mod):
            for cname, child in mod.named_children():
                emit(f"{name}.{cname}", child)
            return
        nid = f"layer{state['i']}"
        state["i"] += 1
        graph.add_node(nid, f"{type(mod).__name__}: {name}",
                       type(mod).__name__,
                       sum(p.numel() for p in mod.parameters()),
                       nolift=True)
        graph.meta[nid] = mod
        graph.add_edge(state["prev"], nid)
        state["prev"] = nid

    for name, mod in children:
        emit(name, mod)
    graph.add_node("output", "Output", "output")
    graph.add_edge(state["prev"], "output")
    if example_inputs is not None:
        sigs = _input_signatures(model, example_inputs)
        if sigs:
            _fanout_parallel(graph, sigs)
    return graph


_SKIP_HIER = ("rotary_emb", "rotary", "rope")


def _is_auxiliary(name: str) -> bool:
    """Positional helpers ride alongside the residual stream rather than
    transforming it, so drawing them inline would imply a dataflow that
    does not exist. Their role stays documented in the relevant dock."""
    leaf = name.split(".")[-1].lower()
    return leaf in _SKIP_HIER or leaf.startswith("rotary_")


_THEORY_KINDS = ("lstm", "gru", "rnn", "mha", "enc", "dec", "hf_dec",
                 "encstack", "decstack")


def _expandable(mod: nn.Module) -> bool:
    """Decide whether a fallback child is inlined instead of kept atomic.

    Pure containers always inline. Other composite modules inline only when
    they hold no parameters of their own (pure routing), *unless* they have
    a documented schematic — theory-dock blocks stay atomic so the dock can
    open on them instead. Leaves are always atomic.
    """
    if isinstance(mod, (nn.ModuleList, nn.Sequential, nn.ModuleDict)):
        return len(mod) > 0
    if not any(True for _ in mod.named_children()):
        return False
    from .docks import dock_kind  # local import: docks imports graph
    if dock_kind(mod) in _THEORY_KINDS:
        return False
    return sum(p.numel() for p in mod.parameters(recurse=False)) == 0


def lift_blocks(graph: ModelGraph, model: nn.Module) -> dict[str, ModelGraph]:
    """Reconstruct composite blocks that fx flattened into dotted targets.

    fx treats ``torch.nn.*`` modules as leaves but traces *through* plain
    containers and user modules, so a composite child (e.g. ``self.branch``
    or an ``nn.Sequential``) shows up as dotted targets (``branch.branch_a``)
    instead of one node. Group those back under a collapsible block node and
    return ``{block_id: inner graph}`` (with in/out ports) for the dock view.
    Block composition therefore always comes from the input→output trace,
    never from the static module tree.
    """
    children = dict(model.named_children())
    if not children:
        return {}
    seen: dict[int, str] = {}
    for qname, mod in model.named_modules():
        seen.setdefault(id(mod), qname)

    owned: dict[str, str] = {}  # viz node id -> top-level child name
    direct = set()  # direct-child modules: siblings, never block content
    for nid, mod in graph.meta.items():
        if getattr(graph.nodes.get(nid), "nolift", False):
            # Explicitly laid out by the hierarchy fallback: regrouping
            # would undo that layout, so leave these nodes alone.
            direct.add(nid)
            continue
        q = seen.get(id(mod), "")
        if "." in q:
            top = q.split(".")[0]
            if (top in children and (q == top or q.startswith(top + "."))):
                owned[nid] = top
        else:
            direct.add(nid)

    inputish = {vid for vid, n in graph.nodes.items()
                if n.op in ("placeholder", "input")}
    skip = (set(owned) | direct | inputish
            | {vid for vid, n in graph.nodes.items() if n.op == "output"})
    changed = True
    while changed:
        changed = False
        for vid in graph.nodes:
            if vid in owned or vid in skip:
                continue
            preds = [s for s, d in graph.edges if d == vid]
            rel = [p for p in preds if p not in inputish]
            if rel and all(p in owned for p in rel):
                tops = {owned[p] for p in rel}
                if len(tops) == 1:
                    owned[vid] = tops.pop()
                    changed = True

    result: dict[str, ModelGraph] = {}
    by_top: dict[str, list[str]] = {}
    for vid, top in owned.items():
        by_top.setdefault(top, []).append(vid)
    for top, vids in by_top.items():
        child = children[top]
        inner_nodes = set(vids)
        inner = ModelGraph()
        for vid in inner_nodes:
            node = graph.nodes[vid]
            inner.add_node(vid, node.label, node.op, node.params)
        for s, d in graph.edges:
            if s in inner_nodes and d in inner_nodes:
                inner.add_edge(s, d)
        firsts = sorted({d for s, d in graph.edges
                         if s not in inner_nodes and d in inner_nodes})
        lasts = sorted({s for s, d in graph.edges
                        if s in inner_nodes and d not in inner_nodes})
        inner.add_node("__in", "in", "input")
        inner.add_node("__out", "out", "output")
        for f in firsts:
            inner.add_edge("__in", f)
        for l in lasts:
            inner.add_edge(l, "__out")
        preds_out = sorted({s for s, d in graph.edges
                            if s not in inner_nodes and d in inner_nodes})
        succs_out = sorted({d for s, d in graph.edges
                            if s in inner_nodes and d not in inner_nodes})
        nid = f"block_{top}"
        k = 2
        while nid in graph.nodes:
            nid = f"block_{top}_{k}"
            k += 1
        graph.add_node(nid, f"{type(child).__name__}: {top}",
                       type(child).__name__, _module_params(child))
        graph.meta[nid] = child
        for p in preds_out:
            graph.add_edge(p, nid)
        for s in succs_out:
            graph.add_edge(nid, s)
        for vid in inner_nodes:
            graph.nodes.pop(vid, None)
            graph.meta.pop(vid, None)
        graph.edges = [(s, d) for s, d in graph.edges
                       if s not in inner_nodes and d not in inner_nodes]
        result[nid] = inner
    return result


def to_dot(graph: ModelGraph) -> str:
    lines = ["digraph model {"]
    for nid, node in graph.nodes.items():
        extra = f" ({node.params:,} params)" if node.params else ""
        lines.append(f'  "{nid}" [label="{node.label}{extra}"];')
    for src, dst in graph.edges:
        lines.append(f'  "{src}" -> "{dst}";')
    return "\n".join(lines)
