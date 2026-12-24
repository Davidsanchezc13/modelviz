"""End-to-end test on a real tiny HF embedding model.

Uses sentence-transformers/all-MiniLM-L6-v2 (~90MB, 6-layer BERT encoder).
Skips gracefully when the hub cannot be reached, so offline CI stays green.
"""
import matplotlib

matplotlib.use("Agg")

import pytest
import torch

transformers = pytest.importorskip("transformers")

MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"


def _load_or_skip():
    try:
        from transformers import AutoModel, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=False)
        model = AutoModel.from_pretrained(MODEL_ID, trust_remote_code=False)
    except Exception as e:  # no network / hub blocked
        pytest.skip(f"hub download unavailable: {e}")
    return tok, model.eval()


def _viz(tmp_path, name):
    from modelviz import visualize, visualize_html

    tok, model = _load_or_skip()
    with torch.no_grad():
        out = model(**tok(["hello world", "visualize me"],
                          padding=True, return_tensors="pt"))
    assert out.last_hidden_state.shape[0] == 2
    png = str(tmp_path / f"{name}.png")
    visualize(model, save_path=png)
    import os
    assert os.path.exists(png)
    html_path = visualize_html(model, save_path=str(tmp_path / f"{name}.html"))
    with open(html_path, encoding="utf-8") as f:
        page = f.read()
    assert "<svg" in page
    return model, page


def test_minilm_end_to_end(tmp_path):
    _, page = _viz(tmp_path, "minilm")
    # Encoder stack shows up as an expandable custom block with per-layer nodes.
    assert "data-kind=\"custom\"" in page or "encoder" in page.lower()


def test_minilm_qkv_fan_out_with_inputs():
    from modelviz import trace_model
    from modelviz.render import _layered_positions

    tok, model = _load_or_skip()
    batch = tok(["hello world", "second sentence"], padding=True,
                return_tensors="pt")
    g = trace_model(model, example_inputs=dict(batch))
    pos = _layered_positions(g)
    by_pred: dict[str, list] = {}
    for s, d in g.edges:
        by_pred.setdefault(s, []).append(d)
    trios = [ds for ds in by_pred.values()
             if len(ds) >= 3 and all(g.nodes[x].op == "Linear" for x in ds)]
    assert trios, "no Q/K/V-style fan-out detected"
    for t in trios:
        assert len({pos[x][1] for x in t}) == 1  # same height


def test_minilm_layer_blocks_collapse():
    from modelviz import trace_model

    tok, model = _load_or_skip()
    batch = tok(["hello world", "second sentence"], padding=True,
                return_tensors="pt")
    g = trace_model(model, example_inputs=dict(batch), collapse_repeats=1)
    blocks = [n for n in g.nodes.values() if n.label == "Block ×6"]
    assert len(blocks) == 1  # the 6 encoder layers collapse into one block
    inner = g.groups[blocks[0].id]
    labels = [n.label for n in inner.nodes.values()]
    assert any("query" in l for l in labels)
    assert any("value" in l for l in labels)


def test_minilm_trace_has_layers(tmp_path):
    from modelviz import trace_model

    tok, model = _load_or_skip()
    g = trace_model(model)
    labels = [n.label for n in g.nodes.values()]
    assert len(g.nodes) >= 4, labels
    assert any("layers" in label or "layer" in label.lower() for label in labels), labels
