"""The optional ONNX Runtime query encoder: real export when onnxruntime is installed, fakes for every fallback."""

import importlib.util
import sys
import types

import numpy as np
import pytest
import torch

from vocalocate_demo import ort
from vocalocate_demo.model import DualEncoder
from vocalocate_demo.train import TrainConfig

HAS_ORT = importlib.util.find_spec("onnxruntime") is not None


def _model(encoder="cnn"):
    torch.manual_seed(0)
    return DualEncoder(n_mels=32, dim=16, width=4, frames=48, encoder=encoder, pretrained=None, shared=True).eval()


@pytest.mark.skipif(not HAS_ORT, reason="onnxruntime not installed")
def test_real_export_matches_torch_and_is_cached(tmp_path):
    model, tcfg = _model("mobilenetv3"), TrainConfig(frames=48)  # the app's encoder, random weights
    enc = ort.query_encoder(model, tcfg, "v1", tmp_path)
    assert isinstance(enc, ort.OrtQueryEncoder) and enc.path.parent == tmp_path
    x = np.random.default_rng(1).standard_normal((3, 32, 48)).astype(np.float32)
    with torch.no_grad():
        ref = model.embed_imitation(torch.from_numpy(x)).numpy()
    got = enc(x)
    assert got.shape == ref.shape and np.allclose(got, ref, atol=1e-5)  # a batch, not just one recording
    mtime = enc.path.stat().st_mtime_ns
    assert ort.query_encoder(model, tcfg, "v1", tmp_path).path.stat().st_mtime_ns == mtime  # not re-exported


class _FakeSession:
    def __init__(self, path, opts, providers):
        self.scale = float(open(path).read() or 1)

    def get_inputs(self):
        return [types.SimpleNamespace(name="mel")]

    def run(self, _, feeds):
        x = feeds["mel"]
        return [self.scale * self.model.embed_imitation(torch.from_numpy(x)).detach().numpy()]


@pytest.fixture
def fake_ort(monkeypatch):
    """A stand-in onnxruntime whose session runs the torch model (scaled, to fake a bad export)."""
    mod = types.SimpleNamespace(
        SessionOptions=lambda: types.SimpleNamespace(add_session_config_entry=lambda key, value: None),
        GraphOptimizationLevel=types.SimpleNamespace(ORT_ENABLE_ALL=99),
        InferenceSession=_FakeSession,
    )
    monkeypatch.setitem(sys.modules, "onnxruntime", mod)
    real_find = importlib.util.find_spec
    monkeypatch.setattr(ort.importlib.util, "find_spec",
                        lambda name, *a: object() if name == "onnxruntime" else real_find(name, *a))
    return mod


def test_fallbacks_keep_torch(tmp_path, monkeypatch, fake_ort):
    model, tcfg = _model(), TrainConfig(frames=48)
    assert ort.query_encoder(model, tcfg, "cnn", tmp_path) is None  # only the MobileNetV3 encoder is exported
    model.hparams["encoder"] = "mobilenetv3"
    _FakeSession.model = model

    def export(m, n_mels, frames, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(scale)
        return path

    monkeypatch.setattr(ort, "export_imitation", export)
    scale = "1"
    enc = ort.query_encoder(model, tcfg, "good", tmp_path)
    assert enc is not None and enc.input == "mel"
    assert ort.query_encoder(model, tcfg, "good", tmp_path, check=False) is not None
    scale = "-1"  # an export that flips the embedding fails the agreement check and is deleted
    assert ort.query_encoder(model, tcfg, "bad", tmp_path) is None
    assert len(list(tmp_path.glob("*.onnx"))) == 1
    monkeypatch.setenv("VOCALOCATE_ORT", "0")
    assert ort.query_encoder(model, tcfg, "good", tmp_path) is None
    monkeypatch.delenv("VOCALOCATE_ORT")
    meta = types.SimpleNamespace(type="meta")
    monkeypatch.setattr(model, "parameters", lambda: iter([types.SimpleNamespace(device=meta)]))
    assert ort.query_encoder(model, tcfg, "good", tmp_path) is None  # not on the CPU


def test_no_onnxruntime(tmp_path, monkeypatch):
    real_find = importlib.util.find_spec
    monkeypatch.setattr(ort.importlib.util, "find_spec",
                        lambda name, *a: None if name == "onnxruntime" else real_find(name, *a))
    assert ort.query_encoder(_model(), TrainConfig(frames=48), "v", tmp_path) is None


def test_export_guard(monkeypatch):
    monkeypatch.setitem(sys.modules, "onnx", types.SimpleNamespace(load_model_from_string=lambda b: b))
    assert isinstance(ort._export_guard(), type(ort.nullcontext()))  # the real onnx: nothing patched
    for absent in (None, types.SimpleNamespace()):  # not installed, or a stray `onnx` folder on sys.path
        monkeypatch.setitem(sys.modules, "onnx", absent)
        with ort._export_guard():
            from torch.onnx._internal.torchscript_exporter import onnx_proto_utils

            assert onnx_proto_utils._add_onnxscript_fn(b"x", {}) == b"x"
    monkeypatch.setitem(sys.modules, "torch.onnx._internal.torchscript_exporter", None)
    assert isinstance(ort._export_guard(), type(ort.nullcontext()))  # unknown torch layout


@pytest.mark.skipif(not HAS_ORT, reason="onnxruntime not installed")
def test_an_unexportable_model_falls_back_to_torch(tmp_path, caplog, monkeypatch):
    # The small CNN pools to a size that depends on the input, which the TorchScript exporter rejects.
    model = _model("cnn")
    model.hparams["encoder"] = "mobilenetv3"
    assert ort.query_encoder(model, TrainConfig(frames=48), "cnn", tmp_path) is None
    assert "using PyTorch" in caplog.text and not list(tmp_path.glob("*"))


def test_export_writes_atomically_without_onnxruntime(tmp_path, monkeypatch):
    # Runs where onnxruntime and onnx are absent (CI): the exporter is faked, the file handling is real.
    seen = {}

    def export(module, args, path, **kw):
        seen.update(shape=tuple(args[0].shape), training=module.training, **kw)
        open(path, "wb").write(b"onnx")

    monkeypatch.setattr(torch.onnx, "export", export)
    out = ort.export_imitation(_model(), 32, 48, tmp_path / "cache" / "m.onnx")
    assert out.read_bytes() == b"onnx" and [p.name for p in out.parent.iterdir()] == ["m.onnx"]
    assert seen["shape"] == (1, 32, 48) and not seen["training"] and seen["input_names"] == ["mel"]
    assert seen["dynamic_axes"]["mel"] == {0: "batch"} and seen["dynamo"] is False


def test_retrained_weights_under_the_same_version_are_re_exported(tmp_path, monkeypatch, fake_ort):
    # model_version names the recipe, not the weights: a retrained checkpoint must not reuse the old export.
    model, tcfg = _model(), TrainConfig(frames=48)
    model.hparams["encoder"] = "mobilenetv3"
    _FakeSession.model = model
    exported = []

    def export(m, n_mels, frames, path):
        exported.append(path.name)
        path.write_text("1")
        return path

    monkeypatch.setattr(ort, "export_imitation", export)
    assert ort.query_encoder(model, tcfg, "v", tmp_path) is not None
    assert ort.query_encoder(model, tcfg, "v", tmp_path) is not None and len(exported) == 1  # cached
    with torch.no_grad():
        next(model.imitation.parameters()).add_(1.0)
    assert ort.query_encoder(model, tcfg, "v", tmp_path) is not None
    assert len(exported) == 2 and exported[0] != exported[1]


def test_a_failed_export_leaves_no_temp_file(tmp_path, monkeypatch):
    def export(module, args, path, **kw):
        open(path, "wb").write(b"half")
        raise RuntimeError("exporter crashed")

    monkeypatch.setattr(torch.onnx, "export", export)
    with pytest.raises(RuntimeError, match="crashed"):
        ort.export_imitation(_model(), 32, 48, tmp_path / "m.onnx")
    assert list(tmp_path.iterdir()) == []
