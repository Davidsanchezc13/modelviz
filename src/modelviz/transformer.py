"""Transformer detection + architecture summary for the AIAYN diagram."""

from __future__ import annotations

import torch.nn as nn


def _all_submodules(model: nn.Module):
    return list(model.modules())


def _count_layers(model: nn.Module, cls_name: str) -> int:
    return sum(1 for m in model.modules() if type(m).__name__ == cls_name)


def is_hf_attention_block(mod: nn.Module) -> bool:
    """A HuggingFace-style attention block: XxxAttention with Q/K/V projections."""
    if isinstance(mod, nn.MultiheadAttention):
        return False
    if not type(mod).__name__.endswith("Attention"):
        return False
    names = {n for n, _ in mod.named_children()}
    return ("q_proj" in names and "k_proj" in names and "v_proj" in names)


def is_hf_decoder_block(mod: nn.Module) -> bool:
    """A HuggingFace-style decoder block: XxxDecoderLayer with attention + MLP."""
    if isinstance(mod, (nn.TransformerEncoderLayer, nn.TransformerDecoderLayer,
                         nn.TransformerEncoder, nn.TransformerDecoder)):
        return False
    if not type(mod).__name__.endswith("DecoderLayer"):
        return False
    names = {n for n, _ in mod.named_children()}
    has_attn = any("attn" in n or "attention" in n for n in names)
    has_mlp = any("mlp" in n or "ffn" in n or "feedforward" in n.lower()
                  for n in names)
    return has_attn and has_mlp


def is_transformer_like(model: nn.Module) -> bool:
    """Heuristic: True for nn.Transformer and encoder/decoder-style models."""
    if isinstance(model, (nn.Transformer, nn.TransformerEncoder,
                           nn.TransformerDecoder, nn.TransformerEncoderLayer,
                           nn.TransformerDecoderLayer)):
        return True
    names = {type(m).__name__ for m in _all_submodules(model)}
    if "MultiheadAttention" in names:
        return True
    if "TransformerEncoderLayer" in names or "TransformerDecoderLayer" in names:
        return True
    for m in _all_submodules(model):
        if is_hf_decoder_block(m) or is_hf_attention_block(m):
            return True
    return "transformer" in type(model).__name__.lower()


def _cfg_int(cfg, *names, default=0):
    """First positive int found under any of the attribute names."""
    for name in names:
        v = getattr(cfg, name, None) if cfg is not None else None
        if isinstance(v, int) and v and not isinstance(v, bool):
            return v
    return default


def _hf_layer_counts(model: nn.Module):
    """(encoder_layers, decoder_layers) from stacked Xxx{En,De}coderLayer blocks."""
    enc = dec = 0
    seen = set()
    for mod in model.modules():
        for child in mod.children():
            if (isinstance(child, nn.ModuleList) and id(child) not in seen
                    and len(child) > 0):
                seen.add(id(child))
                t = type(child[0]).__name__
                if t.endswith("DecoderLayer") and not t.startswith("Transformer"):
                    dec += len(child)
                elif t.endswith("EncoderLayer") and not t.startswith("Transformer"):
                    enc += len(child)
    return enc, dec


def describe_transformer(model: nn.Module) -> dict:
    """Summarize encoder/decoder depth, heads, d_model and d_ff."""
    enc = _count_layers(model, "TransformerEncoderLayer")
    dec = _count_layers(model, "TransformerDecoderLayer")

    # Encoder/decoder containers: nn.TransformerEncoder has .layers (ModuleList).
    for attr in ("encoder", "decoder"):
        stack = getattr(model, attr, None)
        layers = getattr(stack, "layers", None) if stack is not None else None
        if layers is not None and enc == 0 and dec == 0:
            try:
                n = len(layers)
            except TypeError:
                n = 0
            if attr == "encoder":
                enc = n
            else:
                dec = n

    # Custom stacks named e.g. self.enc_layers / self.layers of blocks holding attention.
    if enc == 0 and dec == 0:
        blocks = [m for m in model.modules()
                  if any(type(s).__name__ == "MultiheadAttention" for s in m.modules())
                  and m is not model]
        # Split heuristically: first half encoder, rest decoder when names suggest it.
        if blocks:
            enc_names = [b for b in blocks if "dec" not in type(b).__name__.lower()]
            enc = len(enc_names) or len(blocks) // 2 or 1
            dec = len(blocks) - enc

    # HuggingFace-style stacks (Llama/Qwen/Mistral/...): ModuleLists of
    # XxxDecoderLayer blocks, missed by the torch-specific counts above.
    # Track the find so decoder-only models keep enc == 0 below instead of
    # falling back to the generic guess.
    hf_found = False
    if enc == 0 and dec == 0:
        enc, dec = _hf_layer_counts(model)
        hf_found = bool(enc or dec)

    # Config first (exact when the model carries one), legacy scans after.
    cfg = getattr(model, "config", None)
    heads = _cfg_int(cfg, "num_attention_heads", "n_head")
    kv_heads = _cfg_int(cfg, "num_key_value_heads")
    d_model = _cfg_int(cfg, "hidden_size", "n_embd", "d_model")
    d_ff = _cfg_int(cfg, "intermediate_size", "n_inner")
    if not heads:
        for m in model.modules():
            if isinstance(m, nn.MultiheadAttention):
                heads = m.num_heads
                if not d_model:
                    d_model = m.embed_dim
                break
    if heads == 0:  # custom attention: look for num_heads / n_head attrs
        for m in model.modules():
            for attr in ("num_heads", "n_head", "n_heads"):
                if hasattr(m, attr):
                    try:
                        heads = int(getattr(m, attr))
                        break
                    except (TypeError, ValueError):
                        pass
            if heads:
                break

    if not d_ff:
        for m in model.modules():
            if isinstance(m, nn.Linear) and m.out_features > d_ff:
                # Feed-forward expansion is the widest linear layer (usually 4x d_model).
                d_ff = m.out_features
    if d_model == 0:
        for m in model.modules():
            if isinstance(m, nn.Embedding):
                d_model = m.embedding_dim
                break
            if isinstance(m, nn.Linear):
                d_model = m.in_features
                break

    return {
        "num_encoder_layers": enc if (enc or hf_found) else 6,
        "num_decoder_layers": dec if (dec or hf_found) else (6 if enc else 0),
        "num_heads": heads or 8,
        "num_kv_heads": kv_heads or heads or 8,
        "d_model": d_model or 512,
        "d_ff": d_ff or 2048,
        "encoder_decoder": bool(enc and dec),
    }
