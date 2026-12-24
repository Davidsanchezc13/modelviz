"""Inner-workings schematics for composite PyTorch layers.

Used by the interactive HTML view: double-clicking a composite block
(LSTM/GRU/RNN gates, attention blocks, transformer layers) splices its
canonical inner structure into the graph. These are textbook schematics,
not exact op traces.
"""

from __future__ import annotations

import torch.nn as nn

from .transformer import is_hf_decoder_block


def _splice(graph, meta, nid, steps):
    """Replace node ``nid`` with a chain of ``steps`` labeled nodes."""
    preds = [s for s, d in graph.edges if d == nid]
    succs = [d for s, d in graph.edges if s == nid]
    graph.edges = [(s, d) for s, d in graph.edges if s != nid and d != nid]
    old = graph.nodes.pop(nid, None)
    meta.pop(nid, None)
    op = (old.op + "/inner") if old and old.op else "inner"
    prev = None
    for k, label in enumerate(steps):
        sub = f"{nid}__{k}"
        graph.add_node(sub, label, op=op)
        if prev is None:
            for p in preds:
                graph.add_edge(p, sub)
        else:
            graph.add_edge(prev, sub)
        prev = sub
    for s in succs:
        graph.add_edge(prev, s)


def expand_middle(graph, meta):
    """Splice textbook internals into every known composite module node."""
    for nid, mod in list(meta.items()):
        if nid not in graph.nodes:
            continue
        steps = schematic(mod)
        if steps:
            _splice(graph, meta, nid, steps)
    return graph


def schematic(mod):
    """Return middle-detail node labels for ``mod``, or None to keep it atomic."""
    if isinstance(mod, nn.LSTM):
        return _lstm(mod)
    if isinstance(mod, nn.GRU):
        return _gru(mod)
    if isinstance(mod, nn.RNN):
        return _rnn(mod)
    if isinstance(mod, nn.MultiheadAttention):
        return _mha(mod)
    if isinstance(mod, nn.TransformerDecoderLayer):
        return _decoder_layer(mod)
    if isinstance(mod, nn.TransformerEncoderLayer):
        return _encoder_layer(mod)
    if isinstance(mod, (nn.TransformerEncoder, nn.TransformerDecoder)):
        try:
            n = len(mod.layers)
        except TypeError:
            n = "?"
        kind = "Encoder" if isinstance(mod, nn.TransformerEncoder) else "Decoder"
        tail = "attn>norm>FFN>norm" if kind == "Encoder" else "m-attn>attn>FFN"
        return [f"{kind} x{n}: {tail}"]
    if is_hf_decoder_block(mod):
        return ["RMSNorm", "GQA attention + RoPE", "Out proj + residual",
                "RMSNorm", "SwiGLU FFN + residual"]
    return None


def _stacked(mod):
    return f" x{mod.num_layers}" if mod.num_layers > 1 else ""


def _lstm(mod):
    tag = f"(H={mod.hidden_size}){_stacked(mod)}"
    steps = [f"LSTM gates i,f,g,o {tag}", "Cell: f*C + i*g",
             "Hidden: o*tanh(C)"]
    if mod.bidirectional:
        steps.append("Concat fwd+bwd")
    return steps


def _gru(mod):
    tag = f"(H={mod.hidden_size}){_stacked(mod)}"
    steps = ["GRU gates: reset,update " + tag, "Candidate: tanh(Wx+r*Wh)",
             "Hidden: (1-z)*n + z*h"]
    if mod.bidirectional:
        steps.append("Concat fwd+bwd")
    return steps


def _rnn(mod):
    tag = f"(H={mod.hidden_size}){_stacked(mod)}"
    steps = ["RNN: h=tanh(Wx+Wh) " + tag]
    if mod.bidirectional:
        steps.append("Concat fwd+bwd")
    return steps


def _mha(mod):
    return ["Q,K,V projections",
            f"Scores+softmax ({mod.num_heads} heads)",
            "Weighted sum + out proj"]


def _ffn(mod):
    d = mod.d_model if hasattr(mod, "d_model") else "?"
    ff = getattr(mod, "dim_feedforward", "?")
    act = getattr(mod, "activation", "relu")
    act = act if isinstance(act, str) else type(act).__name__
    return f"FFN {d}>{ff}>{d} ({act})"


def _encoder_layer(mod):
    return ["Self-attention", "Add & Norm", _ffn(mod), "Add & Norm"]


def _decoder_layer(mod):
    return ["Masked self-attn", "Add & Norm", "Cross-attention",
            "Add & Norm", _ffn(mod), "Add & Norm"]
