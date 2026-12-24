"""TrainingTracer: per-update weight/grad snapshots plus dashboard page."""
import json
import re

import pytest
import torch
import torch.nn as nn

from modelviz import (FigureRenderer, GraphTracer, HtmlReport, TrainingTracer,
                      trace_model)


def _tiny_mlp():
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 3))


def _train(tr, opt, steps=6, record_eval=True):
    crit = nn.CrossEntropyLoss()
    for step in range(steps):
        x = torch.randn(16, 8)
        y = torch.randint(0, 3, (16,))
        opt.zero_grad()
        loss = crit(tr.model(x), y)
        loss.backward()
        opt.step()
        tr.record(train_loss=loss.detach())
        if record_eval and step % 2 == 1:
            tr.record(eval_score=0.5 + step * 0.01)


def test_tracer_auto_mode_snapshots_weights_and_grads():
    model = _tiny_mlp()
    opt = torch.optim.SGD(model.parameters(), lr=1e-2)
    tr = TrainingTracer(model)
    tr.attach(opt)
    before = [p.detach().clone() for p in model.parameters()]
    _train(tr, opt)
    tr.detach()
    assert tr.updates == 6
    assert set(tr.weight_snaps) == {"0", "2"}
    assert all(len(v) == 6 for v in tr.weight_snaps.values())
    assert all(len(v) == 6 for v in tr.grad_snaps.values())
    # grads are real (nonempty samples) and weights actually moved
    assert all(s["values"] for v in tr.grad_snaps.values() for s in v)
    after = [p.detach() for p in model.parameters()]
    assert any(not torch.equal(a, b) for a, b in zip(before, after))
    assert len(tr.train_loss) == 6 and len(tr.eval_scores) == 3
    assert len(tr.lr_history) == 6


def test_block_dist_matches_across_devices():
    from modelviz.graph import _block_dist

    mod = torch.nn.Linear(8, 4)
    cpu = _block_dist([mod])
    assert cpu["n"] == 8 * 4 + 4
    if torch.cuda.is_available():
        g = _block_dist([mod.to("cuda")])
        assert g["n"] == cpu["n"]
        assert abs(g["mean"] - cpu["mean"]) < 1e-5


def test_tracer_every_n_steps_and_detach_restores_step():
    model = _tiny_mlp()
    opt = torch.optim.SGD(model.parameters(), lr=1e-2)
    orig_step = opt.step
    tr = TrainingTracer(model, every_n_steps=2)
    tr.attach(opt)
    assert opt.step is not orig_step
    _train(tr, opt, steps=5, record_eval=False)
    tr.detach()
    assert opt.step is orig_step or opt.step == orig_step
    assert tr.updates == 5
    assert all(len(v) == 3 for v in tr.weight_snaps.values())  # steps 0,2,4


def test_tracer_manual_mode_and_options_clipping():
    model = _tiny_mlp()
    opt = torch.optim.SGD(model.parameters(), lr=1e-2)
    tr = TrainingTracer(model, options={"grad_clip_norm": 0.01})
    tr.attach(opt)
    _train(tr, opt, steps=2, record_eval=False)
    tr.detach()
    assert tr.updates == 2
    # manual snapshots on top of the automatic ones
    tr.snapshot_weights()
    tr.snapshot_grads()  # grads persist after step: still recorded
    assert all(len(v) == 3 for v in tr.weight_snaps.values())
    tr2 = TrainingTracer(model)
    assert tr2.optimizer is None
    page = tr2.report()
    assert "No optimizer attached" in page
    assert "No snapshots yet" in page


def test_qwen_style_causal_lm_tracing():
    transformers = pytest.importorskip("transformers")
    import json

    from test_qwen import _tiny_qwen

    torch.manual_seed(0)
    model = _tiny_qwen().train()
    model.config.use_cache = False
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    track = ["model.embed_tokens",
             "model.layers.1.self_attn.q_proj", "lm_head"]
    tr = TrainingTracer(model, every_n_steps=1, track=track)
    batch = {"input_ids": torch.randint(0, 256, (2, 8)),
             "attention_mask": torch.ones(2, 8, dtype=torch.long)}
    tr.track_activations(dict(batch), every_n_steps=1)
    tr.attach(opt)
    crit = torch.nn.CrossEntropyLoss()
    for _ in range(3):
        opt.zero_grad()
        out = model(**batch)
        loss = crit(out.logits[:, :-1].reshape(-1, out.logits.size(-1)),
                    batch["input_ids"][:, 1:].reshape(-1))
        loss.backward()
        opt.step()
        tr.record(train_loss=loss.detach())
    tr.detach()
    assert tr.updates == 3
    assert set(tr.weight_snaps) == set(track)
    assert all(len(v) == 3 for v in tr.weight_snaps.values())
    assert all(len(v) == 4 for v in tr.activations.values())  # step 0 + 3
    snap = tr.live_snapshot()
    assert snap["activation_every"] == 1
    json.dumps(snap)
    assert set(snap["ridges"]) == set(track)


def test_training_report_panels_and_ridge_data(tmp_path):
    model = _tiny_mlp()
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    tr = TrainingTracer(
        model,
        hyperparams={"lr": 1e-2, "epochs": 2},
        options={"batch_size": 16, "accumulation_steps": 2,
                 "grad_checkpointing": False, "quantization": "none",
                 "mixed_precision": True},
    )
    tr.attach(opt)
    _train(tr, opt)
    tr.detach()
    page = tr.report()
    for needle in ("Optimizer: Adam", "Hyperparameters", "Training options",
                   "Batch size", "Grad accumulation steps",
                   "Grad checkpointing", "Quantization", "Mixed precision",
                   "train loss", "eval score", "Stacked distributions",
                   "weights across updates", "gradients across updates",
                   "Linear (0)", "data-ridge="):
        assert needle in page, needle
    payload = json.loads(re.search(
        r'<script type="application/json" id="ridge-data">(.*?)</script>',
        page, re.S).group(1))
    assert set(payload) == {"0", "2"}
    for block in payload.values():
        for kind in ("weights", "grads"):
            assert len(block[kind]["rows"]) == 6
            assert len(block[kind]["xs"]) == 32
            assert max(max(r) for r in block[kind]["rows"]) == 1.0
    path = tr.save_report(str(tmp_path / "training.html"))
    with open(path, encoding="utf-8") as f:
        assert "Stacked distributions" in f.read()


def test_oo_wrappers_match_functional_api(tmp_path):
    model = _tiny_mlp()
    ref = trace_model(model)
    got = GraphTracer(model).trace()
    assert (sorted(n.label for n in ref.nodes.values()) ==
            sorted(n.label for n in got.nodes.values()))
    assert "<svg" in HtmlReport(model).build()
    HtmlReport(model).write(str(tmp_path / "oo.html"))
    fig = FigureRenderer(model).render()
    assert fig.axes[0].get_title() == "Model DAG"
