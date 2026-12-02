"""ONNX Runtime for the query (imitation) encoder on the CPU: same embeddings, about 4x faster per query.

The query path runs the imitation tower once per search on a (1, n_mels, frames) log-mel. On the
desktop app's default CPU, PyTorch eager takes ~27 ms (p50) for the MobileNetV3 tower; ONNX Runtime with
full graph optimisation (conv+BN+activation fusion, no per-op Python dispatch) takes ~5.6 ms, with
cosine 1.000000 against torch and the same top-10 for every QVIM DEV query (this export:
results/latency/query_encoder/app_export_gate.json; the variant study: demo/results/latency/
query_encoder). Dynamic int8 quantisation was rejected: torch's changed the top-10 of 44% of queries
(its Linear layers are MobileNet's squeeze-excitation gates, which are on the embedding path).

The tower is exported once per model (version and weights) and cached next to the lake (<cache>/<hash>.onnx), so
an app restart only builds the ORT session (~0.2 s). Everything here is optional: without
onnxruntime, on a GPU, or if the export fails for any reason, the app keeps the PyTorch tower.
Library (SFX) embedding stays in PyTorch: it is batched, off the query path and runs at index time.
"""

from __future__ import annotations

import hashlib
import importlib.util
import logging
import os
from contextlib import nullcontext
from pathlib import Path
from unittest import mock

import numpy as np

log = logging.getLogger(__name__)


class OrtQueryEncoder:
    """Callable: (B, n_mels, frames) float32 array -> (B, dim) unit embeddings, run by ONNX Runtime."""

    def __init__(self, path: Path):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        # ORT's intra-op threads spin-wait after each run by default. That costs this ~10 ms forward
        # nothing, but starves PyTorch in the same process: the first CLAP text forward after a few
        # voice queries took ~580 ms instead of ~60 ms (the first text hint), so they sleep instead.
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.path = Path(path)
        self.session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        self.input = self.session.get_inputs()[0].name

    def __call__(self, mel: np.ndarray) -> np.ndarray:
        out = self.session.run(None, {self.input: np.ascontiguousarray(mel, dtype=np.float32)})[0]
        # EfficientAT squeezes its pooled features, which the trace records for batch 1: a batch of B comes
        # back as (1, B, dim) with the right values. The app queries one recording at a time; reshape anyway.
        return out.reshape(len(mel), -1)


def _export_guard():
    """torch's TorchScript exporter imports the `onnx` package only to inline custom onnxscript functions.

    Our towers have none, so without `onnx` installed that step can safely return the serialized model
    unchanged; with the real `onnx` installed nothing is patched. (Checked by its API, not by import
    alone: any folder named `onnx` on sys.path imports as an empty namespace package.)
    """
    try:
        import onnx

        if hasattr(onnx, "load_model_from_string"):
            return nullcontext()
    except ImportError:
        pass
    try:
        from torch.onnx._internal.torchscript_exporter import onnx_proto_utils
    except ImportError:  # another torch layout: try the export as is (a failure falls back to torch)
        return nullcontext()
    return mock.patch.object(onnx_proto_utils, "_add_onnxscript_fn", lambda model_bytes, custom_opsets: model_bytes)


def export_imitation(model, n_mels: int, frames: int, path: Path) -> Path:
    """Export the imitation tower (batch axis dynamic) to `path`, written atomically."""
    import torch

    tower = model.imitation.eval()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    try:
        with _export_guard(), torch.no_grad():
            torch.onnx.export(tower, (torch.zeros(1, n_mels, frames),), str(tmp), input_names=["mel"],
                              output_names=["embedding"], dynamic_axes={"mel": {0: "batch"}, "embedding": {0: "batch"}},
                              opset_version=17, dynamo=False)
        os.replace(tmp, path)
    except BaseException:  # a failed export must not leave a half-written file in the cache folder
        tmp.unlink(missing_ok=True)
        raise
    return path


def weights_digest(module) -> str:
    """SHA-256 of a module's parameters and buffers. `model_version` names a training recipe, not its
    weights, so a retrained checkpoint imported under the same version must not reuse the old export."""
    h = hashlib.sha256()
    for key, value in module.state_dict().items():
        h.update(key.encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def query_encoder(model, tcfg, version: str, cache: Path, check: bool = True):
    """An OrtQueryEncoder for `model`'s imitation tower, or None to keep PyTorch.

    None when onnxruntime is missing, the model is not on the CPU or not the MobileNetV3 encoder (the one
    measured; the demo CNN's input-dependent pooling does not export), VOCALOCATE_ORT=0, or the export
    or the agreement check fails (logged). The check embeds one random log-mel with both and requires
    cosine > 0.9999, so a bad export can never change rankings silently.
    """
    import torch

    if os.environ.get("VOCALOCATE_ORT", "1") == "0" or importlib.util.find_spec("onnxruntime") is None:
        return None
    if next(model.parameters()).device.type != "cpu" or model.hparams.get("encoder") != "mobilenetv3":
        return None
    n_mels = model.hparams["n_mels"]
    key = f"{version}|{weights_digest(model.imitation)}|{torch.__version__}|{n_mels}x{tcfg.frames}"
    name = hashlib.sha256(key.encode()).hexdigest()[:16]
    path = Path(cache) / f"{name}.onnx"
    try:
        if not path.exists():
            export_imitation(model, n_mels, tcfg.frames, path)
        enc = OrtQueryEncoder(path)
        if check:
            x = np.random.default_rng(0).standard_normal((1, n_mels, tcfg.frames)).astype(np.float32)
            with torch.no_grad():
                ref = model.embed_imitation(torch.from_numpy(x)).numpy()[0]
            got = enc(x)[0]
            cos = float(got @ ref / (np.linalg.norm(got) * np.linalg.norm(ref) + 1e-12))
            if cos < 0.9999:
                raise ValueError(f"ONNX and PyTorch embeddings disagree (cosine {cos:.6f})")
        return enc
    except Exception:
        log.warning("ONNX Runtime query encoder unavailable for %s; using PyTorch", version, exc_info=True)
        path.unlink(missing_ok=True)
        return None
