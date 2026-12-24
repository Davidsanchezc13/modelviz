import torch.nn as nn

from modelviz import visualize_html

from test_architectures import CustomBranchedNet, LSTMTagger


def _read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def test_html_lstm_dock_matches_theory_figure(tmp_path):
    path = visualize_html(LSTMTagger().eval(),
                          save_path=str(tmp_path / "lstm.html"))
    page = _read(path)
    assert "<svg" in page and "dblclick" in page
    # Collapsed overview: one LSTM block with an expand hint ...
    assert "double-click to expand" in page
    # ... and a hidden theory-style cell diagram embedded for the toggle:
    # three gate groups, Sig/tanh activations, pointwise ops, C/h flows.
    assert 'data-kind="lstm"' in page
    assert "LSTM CELL" in page
    assert "Forget gate" in page and "Input gate" in page
    assert "Output gate" in page
    assert "pointwise multiply" in page and "pointwise add" in page
    assert ">C<tspan" in page  # C_{t-1} / C_t subscript labels
    assert ">h<tspan" in page  # h_{t-1} / h_t subscript labels
    assert 'style="display:none"' in page  # dock starts hidden
    assert "data-bottom" in page  # canvas grows when the dock opens
    # elemental ops are drawn icons, not text glyphs
    assert 'stroke-linecap="round"' in page  # stroked ×/+/curves
    assert ">×</text>" not in page and ">+</text>" not in page
    # output-gate x: both inputs arrive on their own axes, h_t leaves
    # downward (no shared straight wire that reads as a bypass)
    assert 'x1="770" y1="130" x2="770" y2="300"' in page
    assert 'x="899"' not in page
    # tanh(C_t) taps straight off the C_t line (the add's result), no gap
    assert 'x1="700" y1="70" x2="700" y2="160"' in page
    # embedding output feeds x_t (line start); h_{t-1} joins as recurrence
    assert "(recurrent)" in page


def test_html_zoom_slider_present_and_wired(tmp_path):
    model = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 4))
    page = _read(visualize_html(model, save_path=str(tmp_path / "z.html")))
    assert 'id="zoom"' in page and 'id="zoomVal"' in page
    assert 'id="zoomRoot"' in page  # all drawing sits in the scaled group
    assert "applyZoom" in page and "scale(" in page
    # slider drives zoom, expand/collapse recomputes the scaled canvas
    assert 'getElementById(\'zoom\').oninput' in page
    assert "refreshHeight" in page


def test_html_collapsed_repeat_opens_chain_dock(tmp_path):
    model = nn.Sequential(*[nn.Linear(8, 8) for _ in range(4)])
    page = _read(visualize_html(model, collapse_repeats=1,
                                save_path=str(tmp_path / "rep.html")))
    assert "Linear ×4" in page  # one block for the whole run
    assert "Linear ×4 — traced inner structure" in page
    assert 'data-kind="custom"' in page  # plain layers open traced docks
    assert "double-click to expand" in page


def test_html_parallel_trio_fans_out_from_one_source(tmp_path):
    import re
    from collections import Counter

    import torch

    from test_architectures import FanOutNet

    page = _read(visualize_html(FanOutNet(), example_inputs=torch.randn(2, 8),
                                save_path=str(tmp_path / "fan.html")))
    lines = re.findall(r'<line[^>]*x1="(\d+)" y1="(\d+)"[^>]*'
                       r'x2="(\d+)" y2="(\d+)"', page)
    assert lines, "no edges drawn"
    starts = Counter((x1, y1) for x1, y1, _, _ in lines)
    assert max(starts.values()) >= 3  # one source feeds q, k and v


def test_html_long_labels_keep_leaf_name():
    from modelviz.html import _short

    assert _short("Linear: encoder.layer.0.attention.self.query", 30).endswith(
        "self.query")
    assert _short("short label", 30) == "short label"


def test_html_wide_graph_gets_scrollable_canvas(tmp_path):
    import re

    from test_architectures import WideNet

    page = _read(visualize_html(WideNet(), save_path=str(tmp_path / "wide.html")))
    assert "overflow:auto" in page  # scroll container around the drawing
    m = re.search(r'viewBox="0 0 (\d+)', page)
    assert m and int(m.group(1)) > 1000  # canvas grew past the old fixed size


def test_html_weight_distribution_panel(tmp_path):
    model = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 4))
    page = _read(visualize_html(model, save_path=str(tmp_path / "wn.html")))
    assert "Weight distribution per block" in page
    assert "±" in page  # each card shows its weight mean ± std
    assert "rms" in page  # and the RMS magnitude
    assert page.count('class="hbar"') >= 2 * 24  # histogram bars per block
    assert "no params" in page  # input/output boxes have no weights


def test_tensor_nav_nests_cubes_then_heatmap():
    import base64
    import re

    import torch

    from modelviz.html import _tensor_nav

    conv = torch.nn.Conv2d(3, 8, 3)  # [8, 3, 3, 3]: cubes, cubes, heatmap
    page = _tensor_nav(conv.weight.detach(), "w", [0])
    assert page.count("tnavToggle") == 8 + 8 * 3  # dim-0 + dim-1 cubes
    assert "data:image/png;base64" in page
    lin = torch.nn.Linear(16, 4)
    page2 = _tensor_nav(lin.weight.detach(), "w", [0])
    assert "tnavToggle" not in page2  # 2D goes straight to heatmap
    m = re.search(r"data:image/png;base64,([A-Za-z0-9+/=]+)", page2)
    assert m and base64.b64decode(m.group(1))[:8] == b"\x89PNG\r\n\x1a\n"


def test_html_tensor_visualizer_nested_image_input(tmp_path):
    import torch

    from test_architectures import TinyCNN

    torch.manual_seed(0)
    page = _read(visualize_html(
        TinyCNN().eval(), example_inputs=torch.randn(2, 3, 32, 32),
        save_path=str(tmp_path / "cnn.html")))
    assert "input[0] [2 × 3 × 32 × 32]" in page
    # 2 batch cubes, each opening 3 channel cubes, each a heatmap, plus the
    # per-layer output cards below the input card
    assert "Per-layer outputs" in page
    assert page.count('onclick="tnavToggle') >= 2 + 2 * 3
    assert page.count("data:image/png;base64") >= 2 * 3


def test_html_tensor_visualizer_panel(tmp_path):
    import torch

    model = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 4))
    page = _read(visualize_html(
        model, example_inputs=torch.randn(2, 8),
        save_path=str(tmp_path / "tn.html")))
    assert "Tensor visualizer: model input" in page
    assert "input[0] [2 × 8]" in page
    assert "data:image/png;base64" in page  # heatmap of the last dims
    bare = _read(visualize_html(model, save_path=str(tmp_path / "tn0.html")))
    assert "example_inputs" in bare  # guidance note without probe inputs


def test_html_report_id_prefix_namespaces_for_embedding():
    from modelviz.html import HtmlReport

    model = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 4))
    plain = HtmlReport(model).build()
    assert 'id="zoom"' in plain and "getElementById('zoom')" in plain
    namespaced = HtmlReport(model, id_prefix="arch-").build()
    for needle in ('id="arch-zoom"', "getElementById('arch-zoom')",
                   '#arch-section svg', '#arch-section g.block'):
        assert needle in namespaced, needle
    assert 'id="zoom"' not in namespaced  # no unprefixed toolbar id left


def test_html_tensor_visualizer_per_layer_outputs(tmp_path):
    import torch

    from test_architectures import TinyCNN

    torch.manual_seed(0)
    model = TinyCNN().eval()
    page = _read(visualize_html(
        model, example_inputs=torch.randn(2, 3, 32, 32),
        save_path=str(tmp_path / "cnn_layer.html")))
    assert "Per-layer outputs" in page
    # every traced layer gets its own output card with a heatmap
    assert page.count(" output [") >= 3
    assert page.count("data:image/png;base64") > 2 * 3


def test_html_mlp_has_no_expandable_blocks(tmp_path):
    model = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 4))
    page = _read(visualize_html(model, save_path=str(tmp_path / "m.html")))
    assert "dblclick" in page  # page machinery present ...
    assert "double-click to expand" not in page  # ... but nothing to open


def test_html_plain_container_reconstructs_from_trace(tmp_path):
    """An nn.Sequential child is traced through, so it lifts into a block."""

    class SeqWrap(nn.Module):
        def __init__(self):
            super().__init__()
            self.seq = nn.Sequential(nn.Linear(8, 8), nn.ReLU(),
                                     nn.Linear(8, 4))
            self.head = nn.Linear(4, 2)

        def forward(self, x):
            return self.head(self.seq(x))

    page = _read(visualize_html(SeqWrap().eval(),
                               save_path=str(tmp_path / "seq.html")))
    assert 'data-kind="custom"' in page
    assert "Sequential — traced inner structure" in page
    # the block overview stays compact: one box for the whole Sequential
    assert "Sequential: seq" in page


def test_resolve_dock_policy():
    """Fused kernels get theory; everything traceable gets propagation."""
    import torch.nn as nn

    from modelviz.docks import resolve_dock

    assert resolve_dock(nn.LSTM(8, 16)) == ("theory", "lstm")
    assert resolve_dock(nn.GRU(8, 16)) == ("theory", "gru")
    assert resolve_dock(nn.RNN(8, 16)) == ("theory", "rnn")
    assert resolve_dock(nn.Linear(8, 4))[0] is None
    mode, inner = resolve_dock(CustomBranchedNet())
    assert mode == "traced"
    assert any("branch_a" in n.label for n in inner.nodes.values())
    # fx-hostile here: symbolic trace raises, so documented schematics apply
    assert resolve_dock(nn.MultiheadAttention(32, 4)) == ("theory", "mha")
    tel = nn.TransformerEncoderLayer(32, 4, dim_feedforward=64,
                                     batch_first=True)
    assert resolve_dock(tel) == ("theory", "enc")
    enc = nn.TransformerEncoder(tel, num_layers=2)
    mode, payload = resolve_dock(enc)
    assert mode == "summary" and payload == "encstack"


def test_html_plain_container_reconstructs_from_trace(tmp_path):
    """An nn.Sequential child is traced through, so it lifts into a block."""

    class SeqWrap(nn.Module):
        def __init__(self):
            super().__init__()
            self.seq = nn.Sequential(nn.Linear(8, 8), nn.ReLU(),
                                     nn.Linear(8, 4))
            self.head = nn.Linear(4, 2)

        def forward(self, x):
            return self.head(self.seq(x))

    page = _read(visualize_html(SeqWrap().eval(),
                               save_path=str(tmp_path / "seq.html")))
    assert 'data-kind="custom"' in page
    assert "Sequential — traced inner structure" in page
    # the block overview stays compact: one box for the whole Sequential
    assert "Sequential: seq" in page


def test_html_custom_branch_survives(tmp_path):
    page = _read(visualize_html(CustomBranchedNet().eval(),
                               save_path=str(tmp_path / "c.html")))
    assert "branch_a" in page and "branch_b" in page


class OuterNet(nn.Module):
    """Custom block nested inside another model."""

    def __init__(self):
        super().__init__()
        self.branch = CustomBranchedNet()
        self.head = nn.Linear(4, 2)

    def forward(self, x):
        return self.head(self.branch(x))


def test_html_custom_block_gets_structural_dock(tmp_path):
    page = _read(visualize_html(OuterNet().eval(),
                               save_path=str(tmp_path / "outer.html")))
    assert 'data-kind="custom"' in page
    assert "CustomBranchedNet — traced inner structure" in page
    # the dock re-traces the block: both branches and their merge show up
    assert "branch_a" in page and "branch_b" in page
    assert 'style="display:none"' in page  # dock starts hidden


def test_html_gru_dock_matches_theory(tmp_path):
    from test_architectures import GRUTagger

    page = _read(visualize_html(GRUTagger().eval(),
                               save_path=str(tmp_path / "gru.html")))
    assert 'data-kind="gru"' in page
    assert "GRU CELL" in page
    assert "1−z" in page


def test_html_bare_blocks_get_docks(tmp_path):
    import torch.nn as nn

    cases = {"rnn": nn.RNN(8, 16), "mha": nn.MultiheadAttention(32, 4)}
    for kind, model in cases.items():
        page = _read(visualize_html(model.eval(),
                                   save_path=str(tmp_path / f"{kind}.html")))
        assert f'data-kind="{kind}"' in page


def test_every_dock_kind_renders():
    import torch.nn as nn

    from modelviz.docks import (build_dock, dock_height, dock_kind,
                                resolve_dock)

    enc_layer = nn.TransformerEncoderLayer(32, 4, dim_feedforward=64,
                                           batch_first=True)
    dec_layer = nn.TransformerDecoderLayer(32, 4, dim_feedforward=64,
                                           batch_first=True)
    mods = {
        "gru": nn.GRU(8, 16),
        "rnn": nn.RNN(8, 16),
        "mha": nn.MultiheadAttention(32, 4),
        "enc": enc_layer,
        "dec": dec_layer,
        "encstack": nn.TransformerEncoder(enc_layer, num_layers=2),
        "decstack": nn.TransformerDecoder(dec_layer, num_layers=2),
    }
    markers = {"gru": "GRU CELL", "rnn": "RNN — schematic",
               "mha": "Multi-Head Attention", "enc": "Encoder Layer",
               "dec": "Decoder Layer", "encstack": "Encoder ×2",
               "decstack": "Decoder ×2"}
    for kind, mod in mods.items():
        assert dock_kind(mod) == kind
        assert dock_height(kind, mod) > 0
        svg = build_dock(kind, "n0", mod, 30, 710, ["p"], ["s"],
                         {"p": (0, 0, 10, 10, 5, 5),
                          "s": (0, 900, 10, 10, 5, 905)})
        assert f'data-kind="{kind}"' in svg
        assert markers[kind] in svg
        assert "e-exp" in svg  # connector edges for both neighbours
    # the MHA dock follows one input: fan-out, a block per head, merge
    mha_svg = build_dock("mha", "n0", mods["mha"], 30, 710, ["p"], ["s"],
                         {"p": (0, 0, 10, 10, 5, 5),
                          "s": (0, 900, 10, 10, 5, 905)})
    for h in range(4):
        assert f"Head {h}" in mha_svg
    assert "Concat heads" in mha_svg and "z_0" in mha_svg
    # config values are read off the real submodules, never placeholders
    assert "d=32" in build_dock("enc", "n0", enc_layer, 30, 710, [], [], {})
    assert "4 heads" in build_dock("dec", "n0", dec_layer, 30, 710, [], [], {})
    assert "FFN 32&gt;64&gt;32 (relu)" in build_dock("enc", "n0", enc_layer, 30, 710, [], [], {})
