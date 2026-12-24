"""Cats-vs-dogs CNN trained live under the modelviz dashboard.

Data: CIFAR-10 cats (label 3) vs dogs (label 5) via HuggingFace `datasets`
(~170MB download once, then cached). Any torch CNN works — the point is
the live URL, not the model.

Local mode (default): prints a localhost URL whose page refreshes every
2s with loss/eval curves, stacked weight/gradient ridges, and per-block
activation heatmaps re-captured every `--activation-every` updates from
a fixed probe batch.

Internet mode: `--public` opens the same page through ngrok (needs the
`ngrok` CLI or `pip install pyngrok`; without either it keeps serving
locally and says so).

Run from the repo root with the venv python:
    .venv/Scripts/python.exe examples/pet_demo.py
    .venv/Scripts/python.exe examples/pet_demo.py --public --epochs 10
"""
import argparse
import os

import torch
import torch.nn as nn

from modelviz import LiveDashboard, TrainingTracer, visualize_html

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")


class PetCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, 3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
        self.conv3 = nn.Conv2d(32, 64, 3, padding=1)
        self.pool = nn.MaxPool2d(2)
        self.fc1 = nn.Linear(64 * 4 * 4, 64)
        self.fc2 = nn.Linear(64, 2)

    def forward(self, x):
        x = self.pool(torch.relu(self.conv1(x)))
        x = self.pool(torch.relu(self.conv2(x)))
        x = self.pool(torch.relu(self.conv3(x)))
        x = x.flatten(1)
        return self.fc2(torch.relu(self.fc1(x)))


def load_pets(train_n, eval_n):
    try:
        from datasets import load_dataset
    except ImportError:
        raise SystemExit("pet demo needs `pip install datasets`")
    print("loading CIFAR-10 cats/dogs (downloads once, then cached)…",
          flush=True)
    keep = {"train": train_n, "test": eval_n}
    out = {}
    for split in ("train", "test"):
        ds = load_dataset("uoft-cs/cifar10", split=split)
        ds = ds.filter(lambda r: r["label"] in (3, 5))
        ds = ds.shuffle(seed=0).select(range(min(keep[split], len(ds))))
        xs, ys = [], []
        for r in ds:
            img = r["img"]
            arr = torch.from_numpy(
                __import__("numpy").array(img)).float().permute(2, 0, 1)
            xs.append(arr / 255.0)
            ys.append(0 if r["label"] == 3 else 1)
        x = torch.stack(xs).sub_(0.5).div_(0.5)
        ncats = sum(1 for y in ys if y == 0)
        out[split] = (x, torch.tensor(ys))
        print(f"  {split}: {x.shape} ({ncats} cats)", flush=True)
    return out["train"], out["test"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--train-n", type=int, default=4000)
    ap.add_argument("--eval-n", type=int, default=1000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--port", type=int, default=8734)
    ap.add_argument("--device", default="auto",
                    help="'auto' (cuda when available), 'cpu', or 'cuda'")
    ap.add_argument("--public", action="store_true",
                    help="expose the dashboard via ngrok")
    ap.add_argument("--activation-every", type=int, default=10)
    args = ap.parse_args(argv)

    (x_tr, y_tr), (x_ev, y_ev) = load_pets(args.train_n, args.eval_n)
    device = (torch.device("cuda") if args.device == "auto"
              and torch.cuda.is_available()
              else torch.device(args.device if args.device != "auto"
                                else "cpu"))
    print("device:", device, flush=True)
    torch.manual_seed(0)
    model = PetCNN().to(device)
    x_tr, y_tr = x_tr.to(device), y_tr.to(device)
    x_ev, y_ev = x_ev.to(device), y_ev.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=2e-3, weight_decay=1e-4)
    tracer = TrainingTracer(
        model,
        hyperparams={"optimizer": "Adam", "lr": 2e-3, "weight_decay": 1e-4,
                     "epochs": args.epochs, "loss": "CrossEntropy",
                     "batch_size": args.batch},
        options={"batch_size": args.batch, "accumulation_steps": 1,
                 "grad_clip_norm": 1.0, "grad_checkpointing": False,
                 "quantization": "none", "mixed_precision": False,
                 "lr_scheduler": "none", "seed": 0},
    )
    probe = x_ev[:8]  # fixed cats/dogs mix for activation tracking
    tracer.track_activations(probe, every_n_steps=args.activation_every)

    dashboard = LiveDashboard(tracer, port=args.port)
    url = dashboard.serve(public=args.public)
    print(f"\nopen {url}  (refreshes every 2s; Ctrl+C stops)\n", flush=True)
    # A static architecture snapshot alongside the live dashboard.
    visualize_html(model, example_inputs=probe,
                   save_path=os.path.join(OUT, "pet_graph.html"))

    tracer.attach(opt)
    crit = nn.CrossEntropyLoss()
    try:
        for epoch in range(args.epochs):
            perm = torch.randperm(len(x_tr))
            for i in range(0, len(x_tr), args.batch):
                b = perm[i:i + args.batch]
                opt.zero_grad()
                loss = crit(model(x_tr[b]), y_tr[b])
                loss.backward()
                opt.step()
                tracer.record(train_loss=loss.detach())
            with torch.no_grad():
                acc = (model(x_ev).argmax(1) == y_ev).float().mean().item()
            tracer.record(eval_score=acc)
            print(f"epoch {epoch}: eval acc {acc:.3f} "
                  f"(update {tracer.updates})", flush=True)
    except KeyboardInterrupt:
        print("stopped early — saving what was captured", flush=True)
    finally:
        tracer.detach()
        path = tracer.save_report(
            os.path.join(OUT, "pet_training_report.html"),
            title="PetCNN cats-vs-dogs — modelviz")
        print("static report:", path, flush=True)
        print(f"dashboard still live at {dashboard.url} — Ctrl+C to stop",
              flush=True)
        try:
            while True:
                __import__("time").sleep(3600)
        except KeyboardInterrupt:
            pass
        dashboard.stop()


if __name__ == "__main__":
    main()
