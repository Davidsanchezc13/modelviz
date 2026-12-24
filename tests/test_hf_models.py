"""Resilience suite: small real HF models from different families.

- openai-community/gpt2 (~500MB): decoder-only GPT-2 blocks, Conv1D linears.
- google-t5/t5-small (~240MB): encoder-decoder T5 stacks, no-bias norms.
- distilbert-base-uncased (~260MB): encoder-only DistilBERT stack.

All take the generic DAG path (no theory schematics for these families);
each test downloads once (cached afterwards) and skips cleanly when the
hub is unreachable, so offline CI stays green.
"""
import matplotlib

matplotlib.use("Agg")

import pytest
import torch

transformers = pytest.importorskip("transformers")


def _load(repo, cls_name, extra_inputs=None):
    from transformers import AutoModel, AutoTokenizer

    try:
        tok = AutoTokenizer.from_pretrained(repo, trust_remote_code=False)
        batch = tok(["hello world", "second sentence"], padding=True,
                    return_tensors="pt")
    except Exception:
        tok = None
        batch = {"input_ids": torch.randint(0, 100, (2, 8)),
                 "attention_mask": torch.ones(2, 8, dtype=torch.long)}
    try:
        model = AutoModel.from_pretrained(repo, trust_remote_code=False)
    except Exception as e:
        pytest.skip(f"hub download unavailable: {e}")
    assert type(model).__name__ == cls_name, type(model).__name__
    model.eval()
    if extra_inputs:
        batch.update(extra_inputs)
    return tok, model, batch


def _viz(tmp_path, model, name):
    import os

    from modelviz import trace_model, visualize, visualize_html

    g = trace_model(model)
    labels = [n.label for n in g.nodes.values()]
    assert len(g.nodes) >= 4, labels
    png = str(tmp_path / f"{name}.png")
    fig = visualize(model, save_path=png)
    assert os.path.exists(png), png
    html_path = visualize_html(model, save_path=str(tmp_path / f"{name}.html"))
    with open(html_path, encoding="utf-8") as f:
        page = f.read()
    assert "<svg" in page
    return labels, fig.axes[0].get_title(), page


def test_gpt2_end_to_end(tmp_path):
    _, model, batch = _load("openai-community/gpt2", "GPT2Model")
    with torch.no_grad():
        out = model(**{k: v for k, v in batch.items()
                       if k in ("input_ids", "attention_mask")})
    assert out.last_hidden_state.shape[0] == 2
    labels, title, _ = _viz(tmp_path, model, "gpt2")
    assert any("h.0" in label or "h.11" in label for label in labels), labels[:5]
    assert title.startswith("Model DAG"), title


def test_gpt2_blocks_collapse():
    from modelviz import trace_model

    _, model, _ = _load("openai-community/gpt2", "GPT2Model")
    g = trace_model(model, collapse_repeats=1)
    blocks = [n for n in g.nodes.values() if n.label == "Block ×12"]
    assert len(blocks) == 1  # the 12 decoder blocks collapse into one


def test_t5_blocks_collapse():
    import torch

    from modelviz import trace_model

    _, model, _ = _load("google-t5/t5-small", "T5Model",
                        extra_inputs={"decoder_input_ids":
                                      torch.randint(0, 100, (2, 4))})
    batch = {"input_ids": torch.randint(0, 50, (2, 8)),
             "decoder_input_ids": torch.randint(0, 50, (2, 4))}
    g = trace_model(model, example_inputs=batch, collapse_repeats=1)
    blocks = [n for n in g.nodes.values() if n.label == "Block ×5"]
    # encoder layers 1-5 and decoder layers 1-5 (layer 0 of each stack
    # hosts the relative-position bias, so it stays explicit)
    assert len(blocks) == 2, [n.label for n in g.nodes.values()]
    assert len(g.nodes) < 60


def test_t5_end_to_end(tmp_path):
    dec = {"decoder_input_ids": torch.randint(0, 100, (2, 4))}
    _, model, batch = _load("google-t5/t5-small", "T5Model",
                            extra_inputs=dec)
    assert set(batch) >= {"input_ids", "decoder_input_ids"}
    with torch.no_grad():
        out = model(input_ids=batch["input_ids"],
                    decoder_input_ids=batch["decoder_input_ids"])
    assert out.last_hidden_state.shape[0] == 2
    labels, _, _ = _viz(tmp_path, model, "t5")
    joined = "\n".join(labels)
    assert "encoder" in joined and "decoder" in joined, labels[:6]


def test_distilbert_end_to_end(tmp_path):
    _, model, batch = _load("distilbert-base-uncased", "DistilBertModel")
    with torch.no_grad():
        out = model(**{k: v for k, v in batch.items()
                       if k in ("input_ids", "attention_mask")})
    assert out.last_hidden_state.shape[0] == 2
    labels, _, _ = _viz(tmp_path, model, "distilbert")
    assert any("transformer.layer" in label for label in labels), labels[:6]
