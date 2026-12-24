"""Regenerate every interactive demo HTML in examples/outputs/.

Run from the repo root with the venv python:
    .venv/Scripts/python.exe examples/regen_outputs.py

Uses only cached Hugging Face weights (HF_HUB_OFFLINE=1), so it works
without network. Every page is traced with ``example_inputs``, which is
what fills the tensor visualizer's model-input card and the per-layer
output cards.
"""
import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch
import torch.nn as nn

from modelviz import visualize_html

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")


def save(page, name):
    path = os.path.join(OUT, name)
    print("wrote", page, flush=True)


def main():
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(OUT), "..", "tests"))
    from test_architectures import CustomBranchedNet, GRUTagger, LSTMTagger, TinyCNN

    torch.manual_seed(0)
    ids = torch.randint(0, 32, (2, 6))

    save(visualize_html(LSTMTagger().eval(), example_inputs=ids,
                        save_path=os.path.join(OUT, "lstm_interactive.html")),
         "lstm_interactive.html")
    save(visualize_html(GRUTagger().eval(), example_inputs=ids,
                        save_path=os.path.join(OUT, "gru_interactive.html")),
         "gru_interactive.html")
    save(visualize_html(CustomBranchedNet().eval(),
                        example_inputs=torch.randn(2, 8),
                        save_path=os.path.join(OUT, "custom_interactive.html")),
         "custom_interactive.html")
    save(visualize_html(nn.MultiheadAttention(32, 4, batch_first=True).eval(),
                        example_inputs=(torch.randn(2, 4, 32),
                                        torch.randn(2, 4, 32),
                                        torch.randn(2, 4, 32)),
                        save_path=os.path.join(OUT, "mha_interactive.html")),
         "mha_interactive.html")
    enc_layer = nn.TransformerEncoderLayer(32, 4, dim_feedforward=64,
                                           batch_first=True)
    save(visualize_html(nn.TransformerEncoder(enc_layer, num_layers=2).eval(),
                        example_inputs=torch.randn(2, 4, 32),
                        save_path=os.path.join(OUT, "transformer_interactive.html")),
         "transformer_interactive.html")
    save(visualize_html(TinyCNN().eval(),
                        example_inputs=torch.randn(2, 3, 32, 32),
                        save_path=os.path.join(OUT, "cnn_interactive.html")),
         "cnn_interactive.html")

    from transformers import AutoModel, AutoTokenizer

    def batch_for(repo, extra=None):
        try:
            tok = AutoTokenizer.from_pretrained(repo, trust_remote_code=False)
            b = tok(["hello world", "second sentence"], padding=True,
                    return_tensors="pt")
            return {k: v for k, v in b.items()
                    if k in ("input_ids", "attention_mask")}
        except Exception:
            b = {"input_ids": torch.randint(0, 100, (2, 8)),
                 "attention_mask": torch.ones(2, 8, dtype=torch.long)}
            if extra:
                b.update(extra)
            return b

    hf = [
        ("Qwen/Qwen3-0.6B", "qwen", None),
        ("sentence-transformers/all-MiniLM-L6-v2", "minilm", None),
        ("openai-community/gpt2", "gpt2", None),
        ("google-t5/t5-small", "t5-small",
         {"decoder_input_ids": torch.randint(0, 100, (2, 4))}),
        ("distilbert-base-uncased", "distilbert", None),
    ]
    for repo, name, extra in hf:
        model = AutoModel.from_pretrained(repo,
                                          trust_remote_code=False).eval()
        batch = batch_for(repo, extra)
        if extra:
            batch.update(extra)
        save(visualize_html(model, example_inputs=dict(batch),
                             save_path=os.path.join(OUT, f"{name}_interactive.html")),
             f"{name}_interactive.html")
        save(visualize_html(model, example_inputs=dict(batch),
                             collapse_repeats=1,
                             save_path=os.path.join(OUT, f"{name}_collapsed_interactive.html")),
             f"{name}_collapsed_interactive.html")
    # legacy duplicate name kept from the earlier demo set
    import shutil
    shutil.copy(os.path.join(OUT, "distilbert_interactive.html"),
                os.path.join(OUT, "distilbert-base-uncased_interactive.html"))
    print("wrote distilbert-base-uncased_interactive.html (copy)", flush=True)


if __name__ == "__main__":
    main()
