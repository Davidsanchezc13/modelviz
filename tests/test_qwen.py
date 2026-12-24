"""Qwen/HF decoder-only transformer support: detection, summary, drawing."""
import matplotlib

matplotlib.use("Agg")

import pytest

transformers = pytest.importorskip("transformers")

from modelviz import (describe_transformer, is_transformer_like, to_dot,
                      trace_model, visualize, visualize_html)


def _tiny_qwen():
    from transformers import Qwen3Config, Qwen3ForCausalLM

    cfg = Qwen3Config(hidden_size=64, intermediate_size=128,
                      num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=2, vocab_size=256, head_dim=16)
    return Qwen3ForCausalLM(cfg).eval()


def test_qwen_is_transformer_like():
    assert is_transformer_like(_tiny_qwen())


def test_mlp_is_not_transformer_like():
    import torch.nn as nn

    assert not is_transformer_like(nn.Sequential(nn.Linear(8, 4)))


def test_describe_qwen_counts():
    info = describe_transformer(_tiny_qwen())
    assert info["num_decoder_layers"] == 2
    assert info["num_encoder_layers"] == 0
    assert info["num_heads"] == 4
    assert info["d_model"] == 64
    assert info["d_ff"] == 128


def test_trace_qwen_has_per_layer_nodes():
    g = trace_model(_tiny_qwen())
    labels = [n.label for n in g.nodes.values()]
    assert any("layers.0" in label for label in labels)
    assert any("layers.1" in label for label in labels)
    assert any("lm_head" in label for label in labels)
    assert len(g.edges) >= len(g.nodes) - 1
    assert to_dot(g).startswith("digraph")


def test_visualize_qwen_decoder_diagram(tmp_path):
    fig = visualize(_tiny_qwen(), save_path=str(tmp_path / "qwen.png"))
    assert (tmp_path / "qwen.png").exists()
    assert fig.axes[0].get_title().startswith("Transformer decoder")


def test_qwen_collapsed_stack_shares_one_dock(tmp_path):
    g = trace_model(_tiny_qwen(), collapse_repeats=1)
    blocks = [n for n in g.nodes.values() if n.label == "Qwen3DecoderLayer ×2"]
    assert len(blocks) == 1
    page_path = visualize_html(_tiny_qwen(), collapse_repeats=1,
                               save_path=str(tmp_path / "qwen_c.html"))
    with open(page_path, encoding="utf-8") as f:
        page = f.read()
    assert "Qwen3DecoderLayer ×2" in page
    assert 'data-kind="hf_dec"' in page
    assert "GQA" in page


def test_qwen_html_has_decoder_docks(tmp_path):
    page_path = visualize_html(
        _tiny_qwen(), save_path=str(tmp_path / "qwen.html"))
    with open(page_path, encoding="utf-8") as f:
        page = f.read()
    assert 'data-kind="hf_dec"' in page
    for marker in ("RMSNorm", "Q,K,V proj", "RoPE", "SwiGLU",
                   "GQA", "residual"):
        assert marker in page, marker
