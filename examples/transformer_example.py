"""AIAYN-style demo: small encoder-decoder transformer."""

import torch
import torch.nn as nn

from modelviz import visualize


class DemoTransformer(nn.Module):
    def __init__(self, vocab=64, d_model=32, nhead=4, nlayers=2):
        super().__init__()
        layer = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward=64,
                                           batch_first=True)
        dec_layer = nn.TransformerDecoderLayer(d_model, nhead,
                                               dim_feedforward=64,
                                               batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, nlayers)
        self.decoder = nn.TransformerDecoder(dec_layer, nlayers)
        self.embed = nn.Embedding(vocab, d_model)
        self.proj = nn.Linear(d_model, vocab)

    def forward(self, src, tgt):
        return self.proj(self.decoder(self.encoder(self.embed(src)),
                                      self.encoder(self.embed(tgt))))


if __name__ == "__main__":
    import matplotlib

    matplotlib.use("Agg")
    model = DemoTransformer()
    fig = visualize(model, save_path="transformer.png")
    print("saved transformer.png")

    mlp = nn.Sequential(nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, 10))
    visualize(mlp, save_path="mlp.png")
    print("saved mlp.png")
