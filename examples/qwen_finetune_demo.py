"""Demo: fine-tune Qwen3-0.6B (causal LM) under the modelviz dashboard.

Slow enough to watch training advance: every optimizer update snapshots
per-block weight/gradient distributions, the probe batch re-captures
activations every `--activation-every` updates, and the live page
refreshes loss, ridges (now with x/y/z axes), and activation heatmaps.

Uses only cached Hugging Face weights (HF_HUB_OFFLINE=1). The corpus is
a tiny inline instruction set so no dataset download is needed.

Run from the repo root with the venv python:
    .venv/Scripts/python.exe examples/qwen_finetune_demo.py
    .venv/Scripts/python.exe examples/qwen_finetune_demo.py --public
"""
import argparse
import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch

from modelviz import LiveDashboard, TrainingTracer

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
MODEL_ID = "Qwen/Qwen3-0.6B"

# Tiny inline instruction corpus: prompt -> completion pairs.
PAIRS = [
    ("The capital of France is", " Paris."),
    ("The capital of Japan is", " Tokyo."),
    ("Two plus two equals", " four."),
    ("The largest planet is", " Jupiter."),
    ("Water boils at", " 100 degrees Celsius."),
    ("The chemical symbol for gold is", " Au."),
    ("Shakespeare wrote", " Hamlet."),
    ("The speed of light is", " 299792458 metres per second."),
    ("Photosynthesis produces", " oxygen."),
    ("The currency of the UK is", " the pound sterling."),
    ("Mount Everest lies in", " the Himalayas."),
    ("The human heart has", " four chambers."),
]


def build_batch(tokenizer, pairs, device):
    texts = [p + c for p, c in pairs]
    b = tokenizer(texts, padding=True, truncation=True, max_length=64,
                  return_tensors="pt")
    input_ids = b["input_ids"].to(device)
    labels = input_ids.clone()
    labels[b["attention_mask"].to(device) == 0] = -100
    return {"input_ids": input_ids,
            "attention_mask": b["attention_mask"].to(device)}, labels


def pick_blocks(model):
    """A readable spread: embed, early/mid/late attention+MLP, norm, head."""
    layers = model.model.layers
    n = len(layers)
    names = ["model.embed_tokens", "model.norm", "lm_head"]
    for i in sorted({0, n // 2, n - 1}):
        names.append(f"model.layers.{i}.self_attn.q_proj")
    names.append(f"model.layers.{n - 1}.mlp.down_proj")
    have = {n for n, _ in model.named_modules()}
    return [x for x in names if x in have]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--port", type=int, default=8735)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--public", action="store_true")
    ap.add_argument("--activation-every", type=int, default=5)
    ap.add_argument("--every", type=int, default=1)
    args = ap.parse_args(argv)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = (torch.device("cuda") if args.device == "auto"
              and torch.cuda.is_available()
              else torch.device(args.device if args.device != "auto"
                                else "cpu"))
    print("device:", device, flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=False)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, trust_remote_code=False).to(device).train()
    model.config.use_cache = False

    opt = torch.optim.AdamW(model.parameters(), lr=5e-5)
    track = pick_blocks(model)
    print("tracked blocks:", track, flush=True)
    tracer = TrainingTracer(
        model, every_n_steps=args.every, track=track,
        hyperparams={"optimizer": "AdamW", "lr": 5e-5, "epochs": args.epochs,
                     "batch_size": args.batch, "loss": "CrossEntropy",
                     "model": MODEL_ID},
        options={"batch_size": args.batch, "accumulation_steps": 1,
                 "grad_clip_norm": 1.0, "grad_checkpointing": False,
                 "quantization": "none", "mixed_precision": False,
                 "lr_scheduler": "none", "seed": 0},
    )
    probe_inputs, _ = build_batch(tokenizer, PAIRS[:2], device)
    tracer.track_activations(probe_inputs,
                             every_n_steps=args.activation_every)
    dashboard = LiveDashboard(tracer, port=args.port)
    url = dashboard.serve(public=args.public)
    print(f"\nopen {url}  (refreshes every 2s; Ctrl+C stops)\n", flush=True)

    crit = torch.nn.CrossEntropyLoss()
    tracer.attach(opt)
    try:
        for epoch in range(args.epochs):
            perm = torch.randperm(len(PAIRS))
            for i in range(0, len(PAIRS), args.batch):
                chunk = [PAIRS[j] for j in perm[i:i + args.batch].tolist()]
                batch, labels = build_batch(tokenizer, chunk, device)
                opt.zero_grad()
                out = model(**batch)
                loss = crit(out.logits[:, :-1].reshape(-1, out.logits.size(-1)),
                            labels[:, 1:].reshape(-1))
                loss.backward()
                opt.step()
                tracer.record(train_loss=loss.detach())
            with torch.no_grad():
                ev_batch, ev_labels = build_batch(
                    tokenizer, PAIRS[-4:], device)
                ev = model(**ev_batch)
                ev_loss = crit(ev.logits[:, :-1].reshape(-1, ev.logits.size(-1)),
                               ev_labels[:, 1:].reshape(-1)).item()
            tracer.record(eval_score=-ev_loss)  # higher is better
            print(f"epoch {epoch}: eval loss {ev_loss:.3f} "
                  f"(update {tracer.updates})", flush=True)
    except KeyboardInterrupt:
        print("stopped early — saving what was captured", flush=True)
    finally:
        tracer.detach()
        path = tracer.save_report(
            os.path.join(OUT, "qwen_finetune_report.html"),
            title="Qwen3-0.6B fine-tune — modelviz")
        print("static report:", path, flush=True)
        print(f"dashboard still live at {dashboard.url} — Ctrl+C stops",
              flush=True)
        try:
            while True:
                __import__("time").sleep(3600)
        except KeyboardInterrupt:
            pass
        dashboard.stop()


if __name__ == "__main__":
    main()
