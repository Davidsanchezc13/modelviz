import matplotlib

matplotlib.use("Agg")

import torch
import torch.nn as nn

from modelviz import (describe_transformer, is_transformer_like, to_dot,
                      trace_model, visualize)


class LSTMTagger(nn.Module):
    def __init__(self, vocab=32, emb=16, hidden=24, tags=5):
        super().__init__()
        self.embed = nn.Embedding(vocab, emb)
        self.lstm = nn.LSTM(emb, hidden, batch_first=True)
        self.head = nn.Linear(hidden, tags)

    def forward(self, x):
        h, _ = self.lstm(self.embed(x))
        return self.head(h[:, -1])


class GRUTagger(nn.Module):
    def __init__(self, vocab=32, emb=16, hidden=24, tags=5):
        super().__init__()
        self.embed = nn.Embedding(vocab, emb)
        self.gru = nn.GRU(emb, hidden, batch_first=True)
        self.head = nn.Linear(hidden, tags)

    def forward(self, x):
        h, _ = self.gru(self.embed(x))
        return self.head(h[:, -1])


class CustomBranchedNet(nn.Module):
    """Two parallel branches merged with an add (residual-style)."""

    def __init__(self):
        super().__init__()
        self.branch_a = nn.Linear(8, 8)
        self.branch_b = nn.Linear(8, 8)
        self.head = nn.Linear(8, 4)

    def forward(self, x):
        return self.head(self.branch_a(x) + self.branch_b(x))


class WideNet(nn.Module):
    """Five parallel linears: forces a wide depth level (scroll test)."""

    def __init__(self):
        super().__init__()
        for i in range(5):
            setattr(self, f"a{i}", nn.Linear(8, 8))
        self.head = nn.Linear(8, 4)

    def forward(self, x):
        return self.head(self.a0(x) + self.a1(x) + self.a2(x) +
                         self.a3(x) + self.a4(x))


class DiamondNet(nn.Module):
    """Three Q/K/V-style diamonds in a row (subgraph repeat test).

    The data-dependent branch defeats fx symbolic tracing, so hooks on a
    probe input reveal three identical fan-out diamonds in the fallback.
    """

    def __init__(self):
        super().__init__()
        for name in ["t1", "t2", "t3", "m1", "u1", "u2", "u3",
                     "m2", "v1", "v2", "v3", "m3"]:
            setattr(self, name, nn.Linear(8, 8))

    def forward(self, x):
        if x.sum() > 0:
            m = self.m1(self.t1(x) + self.t2(x) + self.t3(x))
            n = self.m2(self.u1(m) + self.u2(m) + self.u3(m))
            return self.m3(self.v1(n) + self.v2(n) + self.v3(n))
        m = self.m1(self.t3(x) + self.t2(x) + self.t1(x))
        n = self.m2(self.u3(m) + self.u2(m) + self.u1(m))
        return self.m3(self.v3(n) + self.v2(n) + self.v1(n))


class TinyCNN(nn.Module):
    """Image model: a 4D [B, C, H, W] input exercises the full cube drill."""

    def __init__(self):
        super().__init__()
        self.conv1 = torch.nn.Conv2d(3, 8, 3, padding=1)
        self.conv2 = torch.nn.Conv2d(8, 16, 3, padding=1)
        self.pool = torch.nn.AdaptiveAvgPool2d(1)
        self.head = torch.nn.Linear(16, 10)

    def forward(self, x):
        x = torch.relu(self.conv1(x))
        x = torch.relu(self.conv2(x))
        return self.head(self.pool(x).flatten(1))


class FanOutNet(nn.Module):
    """Q/K/V-style fan-out: three linears consume the same input tensor.

    The data-dependent branch defeats fx symbolic tracing, so this model
    exercises the hierarchy fallback path.
    """

    def __init__(self):
        super().__init__()
        self.q = nn.Linear(8, 8)
        self.k = nn.Linear(8, 8)
        self.v = nn.Linear(8, 8)
        self.out = nn.Linear(8, 4)

    def forward(self, x):
        if x.sum() > 0:
            a, b, c = self.q(x), self.k(x), self.v(x)
        else:
            a, b, c = self.v(x), self.k(x), self.q(x)
        return self.out(a + b + c)


def _assert_dag_sane(model, name):
    g = trace_model(model)
    assert len(g.nodes) >= 3, f"{name}: expected >=3 nodes, got {len(g.nodes)}"
    assert len(g.edges) >= 2, f"{name}: expected >=2 edges, got {len(g.edges)}"
    dot = to_dot(g)
    assert dot.startswith("digraph"), f"{name}: DOT export broken"
    return g


def test_mlp_traces_and_draws(tmp_path):
    model = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 4))
    assert not is_transformer_like(model)
    _assert_dag_sane(model, "mlp")
    fig = visualize(model, layout="dag", save_path=str(tmp_path / "mlp.png"))
    assert (tmp_path / "mlp.png").exists()
    assert fig.axes[0].get_title() == "Model DAG"


def test_lstm_traces_and_draws(tmp_path):
    model = LSTMTagger()
    model.eval()
    assert not is_transformer_like(model)
    _assert_dag_sane(model, "lstm")
    fig = visualize(model, layout="dag", save_path=str(tmp_path / "lstm.png"))
    assert (tmp_path / "lstm.png").exists()
    assert fig.axes[0].get_title() == "Model DAG"


def test_gru_traces_and_draws(tmp_path):
    model = GRUTagger()
    model.eval()
    assert not is_transformer_like(model)
    _assert_dag_sane(model, "gru")
    fig = visualize(model, layout="dag", save_path=str(tmp_path / "gru.png"))
    assert (tmp_path / "gru.png").exists()
    assert fig.axes[0].get_title() == "Model DAG"


def test_transformer_renders_aiaayn_style(tmp_path):
    model = nn.Transformer(d_model=32, nhead=4, num_encoder_layers=2,
                           num_decoder_layers=2, dim_feedforward=64,
                           batch_first=True)
    model.eval()
    assert is_transformer_like(model)
    info = describe_transformer(model)
    assert info["num_encoder_layers"] == 2
    assert info["num_decoder_layers"] == 2
    assert info["num_heads"] == 4
    fig = visualize(model, save_path=str(tmp_path / "transformer.png"))  # auto
    assert (tmp_path / "transformer.png").exists()
    assert "Transformer" in fig.axes[0].get_title()


def test_custom_branched_arch_keeps_branching(tmp_path):
    model = CustomBranchedNet()
    g = _assert_dag_sane(model, "custom")
    indegree: dict[str, int] = {n: 0 for n in g.nodes}
    for _, dst in g.edges:
        indegree[dst] += 1
    assert max(indegree.values()) >= 2, (
        f"custom: expected a merge node with >=2 inputs, got {indegree}")
    fig = visualize(model, layout="dag",
                    save_path=str(tmp_path / "custom.png"))
    assert (tmp_path / "custom.png").exists()
