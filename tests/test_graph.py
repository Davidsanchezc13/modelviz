import torch.nn as nn

from modelviz import (describe_transformer, is_transformer_like, to_dot,
                      trace_model, visualize)


def test_mlp_trace_has_dag_edges():
    model = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 4))
    g = trace_model(model)
    assert len(g.nodes) >= 3
    assert len(g.edges) >= 2
    assert "digraph" in to_dot(g)


def test_transformer_detected_and_labeled():
    enc = nn.TransformerEncoderLayer(32, 4, dim_feedforward=64, batch_first=True)
    model = nn.TransformerEncoder(enc, num_layers=2)
    assert is_transformer_like(model)
    info = describe_transformer(model)
    assert info["num_encoder_layers"] == 2
    assert info["num_heads"] == 4


def test_collapse_repeats_merges_identical_run():
    model = nn.Sequential(*[nn.Linear(8, 8) for _ in range(6)])
    g = trace_model(model, collapse_repeats=2)
    blocks = [n for n in g.nodes.values() if "×" in n.label]
    assert len(blocks) == 1
    assert blocks[0].label == "Linear ×6"
    assert blocks[0].params == 6 * (8 * 8 + 8)
    assert len(g.nodes) == 3  # input, collapsed block, output
    inner = g.groups[blocks[0].id]
    assert len(inner.nodes) == 8  # 6 layers + in/out ports
    assert [n.label for n in inner.nodes.values()].count("Linear: 0") == 1


def test_collapse_repeats_threshold_is_strict():
    model = nn.Sequential(*[nn.Linear(8, 8) for _ in range(6)])
    assert len(trace_model(model, collapse_repeats=6).nodes) == 8
    assert len(trace_model(model, collapse_repeats=5).nodes) == 3
    assert len(trace_model(model).nodes) == 8  # off by default


def test_collapse_blocks_alternating_pattern():
    layers = []
    for _ in range(3):
        layers += [nn.Linear(8, 8), nn.Linear(8, 4)]
    g = trace_model(nn.Sequential(*layers), collapse_repeats=1)
    blocks = [n for n in g.nodes.values() if n.label == "Block ×3"]
    assert len(blocks) == 1  # the [8x8, 8x4] row repeats 3 times
    assert not any(n.label.startswith("Linear ×") for n in g.nodes.values())
    inner = g.groups[blocks[0].id]
    assert len(inner.nodes) == 8  # 6 layers + in/out ports


def test_collapse_blocks_repeated_diamond_rows():
    import torch

    from test_architectures import DiamondNet

    g = trace_model(DiamondNet(), example_inputs=torch.randn(2, 8),
                    collapse_repeats=1)
    blocks = [n for n in g.nodes.values() if n.label == "Block ×3"]
    assert len(blocks) == 1
    inner = g.groups[blocks[0].id]
    assert len(inner.nodes) == 14  # 12 layers + in/out ports


def test_collapse_repeats_merges_theory_stacks():
    class ThreeGRU(nn.Module):
        """Three identical GRU cells; the branch defeats fx (as in FanOutNet)
        so this exercises the hierarchy fallback path."""

        def __init__(self):
            super().__init__()
            self.cells = nn.ModuleList([nn.GRU(8, 8) for _ in range(3)])

        def forward(self, x, h):
            if x.sum() > 0:
                for cell in self.cells:
                    x, h = cell(x, h)
            else:
                for cell in reversed(list(self.cells)):
                    x, h = cell(x, h)
            return x, h

    g = trace_model(ThreeGRU(), collapse_repeats=1)
    blocks = [n for n in g.nodes.values() if n.label == "GRU ×3"]
    assert len(blocks) == 1  # repeated fused layers share one schematic
    assert sum(1 for n in g.nodes.values() if n.op == "GRU") == 1  # the block
    inner = g.groups[blocks[0].id]
    assert len(inner.nodes) == 5  # 3 cells + in/out ports


def test_parallel_layers_fan_out_with_inputs():
    import torch

    from modelviz.render import _layered_positions
    from test_architectures import FanOutNet

    g = trace_model(FanOutNet(), example_inputs=torch.randn(2, 8))
    trio = [nid for nid, n in g.nodes.items()
            if n.label in ("Linear: q", "Linear: k", "Linear: v")]
    assert len(trio) == 3
    pos = _layered_positions(g)
    assert len({pos[t][1] for t in trio}) == 1  # same height
    assert {s for t in trio for s, d in g.edges if d == t} == {"input"}
    out = next(nid for nid, n in g.nodes.items() if n.label == "Linear: out")
    assert {d for t in trio for s, d in g.edges if s == t} == {out}


def test_parallel_layers_stay_chained_without_inputs():
    from test_architectures import FanOutNet

    g = trace_model(FanOutNet())
    by_label = {n.label: nid for nid, n in g.nodes.items()}
    q, k, v = by_label["Linear: q"], by_label["Linear: k"], by_label["Linear: v"]
    assert (q, k) in g.edges and (k, v) in g.edges  # static chain kept


def test_block_dist_stats_are_averages_not_totals():
    import torch

    from modelviz.graph import _block_dist

    small = torch.nn.Linear(4, 4, bias=False)
    big = torch.nn.Linear(100, 100, bias=False)
    with torch.no_grad():
        small.weight.fill_(2.0)
        big.weight.fill_(2.0)
    for mod in (small, big):
        d = _block_dist([mod])
        assert (d["mean"], d["std"], d["rms"]) == (2.0, 0.0, 2.0)
        assert d["n"] == mod.weight.numel()
        assert sum(d["counts"]) == d["n"]  # every weight lands in a bin
    mixed = torch.nn.Linear(2, 1, bias=False)
    with torch.no_grad():
        mixed.weight.fill_(0.0)
        mixed.weight[0, 0] = 3.0
        mixed.weight[0, 1] = 5.0
    d = _block_dist([mixed])
    assert abs(d["mean"] - 4.0) < 1e-6
    assert abs(d["std"] - 1.0) < 1e-6
    assert abs(d["rms"] - 17 ** 0.5) < 1e-6  # sqrt((9 + 25) / 2)


def test_visualize_wide_graph_grows_figure(tmp_path):
    import matplotlib

    matplotlib.use("Agg")

    from test_architectures import WideNet

    fig = visualize(WideNet(), save_path=str(tmp_path / "wide.png"))
    assert fig.get_size_inches()[0] > 10  # canvas grew past the default


def test_visualize_returns_figure(tmp_path):
    import matplotlib

    matplotlib.use("Agg")
    model = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 4))
    fig = visualize(model, save_path=str(tmp_path / "mlp.png"))
    assert (tmp_path / "mlp.png").exists()
