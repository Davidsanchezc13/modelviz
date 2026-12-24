"""Demo: train a tiny classifier with TrainingTracer, save the dashboard.

Run from the repo root with the venv python:
    .venv/Scripts/python.exe examples/training_demo.py

Writes examples/outputs/training_report.html: optimizer + hyperparameter +
options panels, loss/eval curves, and per-block 3D stacked weight and
gradient distributions (drag to rotate).
"""
import os

import torch
import torch.nn as nn

from modelviz import TrainingTracer

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")


def make_data(n, seed):
    g = torch.Generator().manual_seed(seed)
    centers = torch.tensor([[-2.0, 0.0], [2.0, 0.0], [0.0, 2.5]])
    y = torch.randint(0, 3, (n,), generator=g)
    x = centers[y] + 0.8 * torch.randn(n, 2, generator=g)
    return x, y


def main():
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(2, 16), nn.ReLU(),
                          nn.Linear(16, 16), nn.ReLU(), nn.Linear(16, 3))
    opt = torch.optim.Adam(model.parameters(), lr=5e-3, weight_decay=1e-4)
    tracer = TrainingTracer(
        model,
        hyperparams={"optimizer": "Adam", "lr": 5e-3, "weight_decay": 1e-4,
                     "epochs": 12, "loss": "CrossEntropy",
                     "hidden": [16, 16]},
        options={"batch_size": 32, "accumulation_steps": 1,
                 "grad_clip_norm": 1.0, "grad_checkpointing": False,
                 "quantization": "none", "mixed_precision": False,
                 "lr_scheduler": "none", "seed": 0},
    )
    tracer.attach(opt)
    crit = nn.CrossEntropyLoss()
    x_tr, y_tr = make_data(384, seed=0)
    x_ev, y_ev = make_data(120, seed=1)
    for epoch in range(12):
        perm = torch.randperm(len(x_tr))
        for i in range(0, len(x_tr), 32):
            b = perm[i:i + 32]
            opt.zero_grad()
            loss = crit(model(x_tr[b]), y_tr[b])
            loss.backward()
            opt.step()
            tracer.record(train_loss=loss.detach())
        with torch.no_grad():
            acc = (model(x_ev).argmax(1) == y_ev).float().mean().item()
        tracer.record(eval_score=acc)
        print(f"epoch {epoch}: eval acc {acc:.3f}", flush=True)
    tracer.detach()
    path = tracer.save_report(os.path.join(OUT, "training_report.html"),
                              title="TinyMLP training — modelviz")
    print("wrote", path, flush=True)


if __name__ == "__main__":
    main()
