"""Live dashboard + activation tracking: captures, endpoint, ngrok fallback."""
import json
import urllib.request

import pytest
import torch
import torch.nn as nn

from modelviz import LiveDashboard, TrainingTracer
from modelviz.live import _open_tunnel


def _tiny_cnn():
    torch.manual_seed(0)
    return nn.Sequential(nn.Conv2d(3, 4, 3, padding=1), nn.ReLU(),
                         nn.AdaptiveAvgPool2d(4), nn.Flatten(),
                         nn.Linear(4 * 4 * 4, 2))


def _train(tr, opt, steps=5):
    crit = nn.CrossEntropyLoss()
    for _ in range(steps):
        x = torch.randn(8, 3, 8, 8)
        y = torch.randint(0, 2, (8,))
        opt.zero_grad()
        loss = crit(tr.model(x), y)
        loss.backward()
        opt.step()
        tr.record(train_loss=loss.detach())


def test_activation_capture_every_n_steps():
    model = _tiny_cnn()
    opt = torch.optim.SGD(model.parameters(), lr=1e-2)
    tr = TrainingTracer(model, max_snapshots=50)
    probe = torch.randn(4, 3, 8, 8)
    tr.track_activations(probe, every_n_steps=2)
    tr.attach(opt)
    _train(tr, opt)
    tr.detach()
    assert tr.updates == 5
    for name, snaps in tr.activations.items():
        assert [s["step"] for s in snaps] == [0, 2, 4], name
        for s in snaps:
            h, w = len(s["map"]), len(s["map"][0])
            assert h <= 32 and w <= 32
            assert len(s["shape"]) in (2, 4)
    json.dumps(tr.live_snapshot())  # payload must be JSON-safe


def test_manual_activation_capture():
    model = _tiny_cnn()
    tr = TrainingTracer(model)
    tr.track_activations(torch.randn(2, 3, 8, 8), every_n_steps=1)
    assert all(len(v) == 1 for v in tr.activations.values())  # step 0
    tr.updates = 1
    tr.maybe_capture_activations()
    assert all(len(v) == 2 for v in tr.activations.values())


def test_live_dashboard_serves_snapshot():
    model = _tiny_cnn()
    opt = torch.optim.SGD(model.parameters(), lr=1e-2)
    tr = TrainingTracer(model, hyperparams={"lr": 1e-2},
                        options={"batch_size": 8})
    tr.track_activations(torch.randn(2, 3, 8, 8), every_n_steps=10)
    tr.attach(opt)
    _train(tr, opt, steps=3)
    with LiveDashboard(tr, port=0) as dash:
        base = dash.url
        assert base.startswith("http://127.0.0.1:")
        with urllib.request.urlopen(base + "health", timeout=5) as r:
            assert json.load(r) == {"ok": True}
        with urllib.request.urlopen(base + "data.json", timeout=5) as r:
            d = json.load(r)
        assert d["updates"] == 3
        assert len(d["train_loss"]) == 3
        assert set(d["activations"])  # step-0 capture present
        assert d["optimizer"] == "SGD"
        assert d["activation_every"] == 10  # tensor viewer refresh schedule
        with urllib.request.urlopen(base, timeout=5) as r:
            page = r.read().decode("utf-8")
        assert "data.json" in page and "drawHeat" in page
    tr.detach()


def test_arch_route_serves_interactive_graph():
    import urllib.request

    model = _tiny_cnn()
    tr = TrainingTracer(model)
    tr.track_activations(torch.randn(2, 3, 8, 8), every_n_steps=10)
    dash = LiveDashboard(tr, port=0)
    try:
        dash.start()
        with urllib.request.urlopen(dash.url + "arch", timeout=60) as r:
            page = r.read().decode("utf-8")
        assert "Tensor visualizer" in page  # probe batch -> per-layer cards
        assert "dblclick" in page
        # index embeds the same architecture section, namespaced
        with urllib.request.urlopen(dash.url, timeout=60) as r:
            index = r.read().decode("utf-8")
        assert "Model architecture" in index
        assert 'id="arch-zoom"' in index
        assert "Tensor visualizer" in index
    finally:
        dash.stop()


def test_busy_port_falls_back_to_ephemeral(monkeypatch):
    import urllib.request

    import modelviz.live as live

    real = live.ThreadingHTTPServer
    seen = []

    class FlakyServer:
        def __init__(self, *a, **k):
            seen.append(a[0][1])
            if len(seen) == 1:
                raise OSError(98, "Address already in use")
            self._srv = real(*a, **k)

        def __getattr__(self, name):
            return getattr(self.__dict__["_srv"], name)

    monkeypatch.setattr(live, "ThreadingHTTPServer", FlakyServer)
    tr = TrainingTracer(_tiny_cnn())
    dash = LiveDashboard(tr, port=8734)
    try:
        url = dash.start()
        assert seen == [8734, 0]
        assert f"127.0.0.1:{dash.port}" in url
        with urllib.request.urlopen(url + "health", timeout=5) as r:
            assert json.load(r) == {"ok": True}
    finally:
        dash.stop()


def test_live_page_delegates_ridge_drag():
    # Ridge canvases are created by later polls, so drag handling must
    # be document-level (not bound to canvases present at load), and
    # each canvas must carry its data-ridge key for the lookup.
    from modelviz.live import _live_page

    page = _live_page(TrainingTracer(_tiny_cnn()))
    assert "document.addEventListener('mousedown'" in page
    assert "closest('canvas[data-ridge]')" in page
    assert "cv.dataset.ridge = key" in page
    for needle in ("'value'", "'update'", "'density'", "'peak'",
                   "act-sched", "activation_every"):
        assert needle in page, needle


def test_ngrok_missing_raises_with_hint(monkeypatch):
    import modelviz.live as live

    monkeypatch.setattr(live.shutil, "which", lambda *a, **k: None)
    monkeypatch.setitem(__import__("sys").modules, "pyngrok", None)
    with pytest.raises(RuntimeError, match="ngrok"):
        _open_tunnel(8734, timeout=0.1)


def _write_pyngrok_stub(tmp_path):
    (tmp_path / "pyngrok.py").write_text(
        "calls = []\n"
        "class _Tunnel:\n"
        "    public_url = 'https://fake-123.ngrok-free.app'\n"
        "class _Ngrok:\n"
        "    @staticmethod\n"
        "    def connect(port, proto):\n"
        "        calls.append(('connect', port, proto))\n"
        "        return _Tunnel()\n"
        "    @staticmethod\n"
        "    def disconnect(url):\n"
        "        calls.append(('disconnect', url))\n"
        "ngrok = _Ngrok()\n")


def test_public_mode_via_pyngrok_stub(monkeypatch, tmp_path):
    import sys

    import modelviz.live as live

    _write_pyngrok_stub(tmp_path)
    monkeypatch.setattr(live.shutil, "which", lambda *a, **k: None)
    monkeypatch.delitem(sys.modules, "pyngrok", raising=False)
    monkeypatch.syspath_prepend(str(tmp_path))
    url, closer = _open_tunnel(8734)
    assert url == "https://fake-123.ngrok-free.app"
    assert closer[0] == "pyngrok"

    import pyngrok

    model = _tiny_cnn()
    tr = TrainingTracer(model)
    dash = LiveDashboard(tr, port=0)
    try:
        public = dash.serve(public=True)
        assert public == "https://fake-123.ngrok-free.app"
        assert dash.public_url == public
    finally:
        dash.stop()
    assert ("disconnect", public) in pyngrok.calls


def test_public_mode_without_backend_serves_locally(monkeypatch):
    import modelviz.live as live

    monkeypatch.setattr(live.shutil, "which", lambda *a, **k: None)
    monkeypatch.setitem(__import__("sys").modules, "pyngrok", None)
    tr = TrainingTracer(_tiny_cnn())
    dash = LiveDashboard(tr, port=0)
    try:
        url = dash.serve(public=True)  # hint printed, local URL returned
        assert url.startswith("http://127.0.0.1:")
    finally:
        dash.stop()
