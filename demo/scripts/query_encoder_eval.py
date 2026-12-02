"""CPU inference options for the VocaLocate imitation (query) encoder: latency and quality gate.

Why this exists
---------------
At search time the desktop app embeds exactly one recorded imitation per query
(`search.embed_query`: clean -> log-mel -> `fit_frames` -> `model.embed_imitation`
under `torch.no_grad`, batch 1, on CPU for most users). The SFX library is
embedded once and cached, so the query encoder forward is the only model call on
the interactive path. This script measures whether a cheaper CPU runtime for that
single forward is worth adopting, and whether it changes the ranking a user sees.

What it measures
----------------
1. Baseline torch fp32 on CPU, batch 1, `torch.no_grad` (what the app does) vs
   `torch.inference_mode`, sweeping `torch.set_num_threads` over 1, 2, 4, 8 and the
   process default (14 on the dev laptop). p50/p95/mean over 100 runs after 10
   warm-ups, plus the cold first forward right after `train.load`.
2. A "features only" torch wrapper. EfficientAT's `_forward_impl` always runs the
   AudioSet MLP classifier (960 -> 1280 -> 527) and throws the logits away; the
   embedding is the pooled conv features. The wrapper runs `net.features`, average
   pool, flatten, L2 norm: numerically the same embedding, minus the dead head and
   the batch-1 `squeeze()`/`unsqueeze()` dance. It is also what gets exported to
   ONNX, so the ONNX column is not credited with dead-code removal that torch
   could do too.
3. ONNX Runtime (CPUExecutionProvider, ORT_ENABLE_ALL) on the legacy TorchScript
   exporter (`dynamo=False`, which needs no `onnx`/`onnxscript` package), input
   "mel" with a dynamic batch axis, sweeping intra_op_num_threads. Plus
   `onnxruntime.quantization.quantize_dynamic` (int8) if it runs without `onnx`.
4. torch dynamic int8 (`quantize_dynamic` on nn.Linear). MobileNetV3 is almost all
   conv; its Linear layers are the tiny squeeze-excitation MLPs in the embedding
   path plus the dead classifier head, so no speed-up is expected, but the SE
   quantisation does perturb the embedding. Measured for completeness.
5. Quality gate per variant: embed the qvim_dev test imitations with the variant,
   embed the test candidate SFX with the ORIGINAL torch fp32 sfx tower (the cached
   library index stays torch), and report MRR / R@1 / R@5 (`evaluate.rank_metrics`),
   mean and min cosine vs torch query embeddings, and the share of queries whose
   ordered top-10 is identical to torch's.
6. Optional GPU column: the same torch fp32 forward on cuda, batch 1, with
   `torch.cuda.synchronize`.

Every timing sweep runs twice (other jobs may share the CPU, and the laptop's
hybrid P/E-core CPU drifts with turbo and heat); both passes are kept and any cell
whose p50 differs by more than 20% between passes is flagged. Within a thread
count the torch variants are interleaved run by run, so torch-vs-torch comparisons
at the same thread count stay fair even when absolute numbers drift; ORT runs in
its own block right after (interleaving it with torch makes the two thread pools
fight each other).

Finding that shaped the export: the legacy exporter only needs `onnx` for a
post-processing step (`_add_onnxscript_fn`) that is a no-op for this model, so the
script stubs that one function and checks ORT's output against torch.

Read-only with respect to the data: the warehouse is opened read_only by
`data.load_dataset`, nothing is written into the lake, and the .onnx files go to a
scratch directory, not the repo. Results (small JSON + markdown, no embeddings) go
to demo/results/latency/query_encoder/.

Usage (Windows):
    set PYTHONPATH=demo\\src;pipeline
    python demo\\scripts\\query_encoder_eval.py --model ...\\shared.pt --lake ...\\runs_vim\\lake \\
        --onnx-dir <scratch>\\onnx --out demo\\results\\latency\\query_encoder
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import platform
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from vocalocate_demo.data import fit_frames, load_dataset
from vocalocate_demo.evaluate import rank_metrics
from vocalocate_demo.train import embed, load
from vocalocate_pipeline.config import PipelineConfig

WARMUP, RUNS = 10, 100


class FeaturesOnly(nn.Module):
    """Imitation tower without EfficientAT's unused AudioSet classifier: same embedding, less work."""

    def __init__(self, mobilenet_encoder: nn.Module):
        super().__init__()
        self.features = mobilenet_encoder.net.features

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        x = self.features(mel.unsqueeze(1))
        return F.normalize(F.adaptive_avg_pool2d(x, 1).flatten(1), dim=-1)


def stats(ms: list[float]) -> dict:
    a = np.asarray(ms)
    return {"p50": float(np.percentile(a, 50)), "p95": float(np.percentile(a, 95)), "mean": float(a.mean()),
            "min": float(a.min())}


def time_fn(fn, warmup: int = WARMUP, runs: int = RUNS, sync=None) -> dict:
    for _ in range(warmup):
        fn()
    out = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        if sync:
            sync()
        out.append((time.perf_counter() - t0) * 1e3)
    return stats(out)


def time_interleaved(fns: dict, warmup: int = WARMUP, runs: int = RUNS) -> dict:
    """Round-robin the variants run by run, so CPU contention, turbo and thermal drift hit them all alike."""
    for _ in range(warmup):
        for fn in fns.values():
            fn()
    out: dict[str, list[float]] = {k: [] for k in fns}
    for _ in range(runs):
        for k, fn in fns.items():
            t0 = time.perf_counter()
            fn()
            out[k].append((time.perf_counter() - t0) * 1e3)
    return {k: stats(v) for k, v in out.items()}


def torch_runner(module: nn.Module, x: torch.Tensor, mode: str):
    ctx = torch.inference_mode if mode == "inference_mode" else torch.no_grad

    def run():
        with ctx():
            return module(x)

    return run


def batched(fn, mels: np.ndarray, bs: int = 64) -> np.ndarray:
    return np.concatenate([fn(mels[i : i + bs]) for i in range(0, len(mels), bs)])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--lake", type=Path, required=True)
    ap.add_argument("--onnx-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--threads", default="1,2,4,8")
    ap.add_argument("--no-gpu", action="store_true")
    args = ap.parse_args()

    default_threads = torch.get_num_threads()
    threads = sorted({int(t) for t in args.threads.split(",")} | {default_threads})
    notes: list[str] = []

    # ---- load + cold first forward (no_grad, default threads: the app's path) --------------------
    t0 = time.perf_counter()
    model, tcfg, _ = load(args.model, device="cpu")
    load_ms = (time.perf_counter() - t0) * 1e3
    cfg = PipelineConfig(lake_root=args.lake)
    ds = load_dataset(cfg, ["qvim_dev"])
    pairs = ds.split_pairs("test")
    cands = ds.split_candidates("test")
    index = {cid: i for i, cid in enumerate(cands.clip_id)}
    pairs = pairs[pairs.reference_clip_id.isin(index)].reset_index(drop=True)
    q_ids = list(pairs.imitation_clip_id)
    mels = np.stack([fit_frames(ds.mel(i), tcfg.frames) for i in q_ids]).astype(np.float32)
    x1 = torch.from_numpy(mels[:1].copy())
    tower = model.imitation

    t0 = time.perf_counter()
    with torch.no_grad():
        tower(x1)
    cold = {"torch_fp32_no_grad_first_forward_ms": (time.perf_counter() - t0) * 1e3, "model_load_ms": load_ms}
    t0 = time.perf_counter()
    with torch.no_grad():
        tower(x1)
    cold["torch_fp32_second_forward_ms"] = (time.perf_counter() - t0) * 1e3

    feat = FeaturesOnly(tower).eval()
    with torch.no_grad():
        ref1 = tower(x1)
        diff = float((feat(x1) - ref1).abs().max())
    notes.append(f"features-only vs full tower max abs diff on one query: {diff:.2e}")

    # ---- torch dynamic int8 -----------------------------------------------------------------------
    q8 = None
    try:
        from torch.ao.quantization import quantize_dynamic

        q8 = quantize_dynamic(copy.deepcopy(tower), {nn.Linear}, dtype=torch.qint8).eval()
        n_feat = sum(isinstance(m, nn.Linear) for m in tower.net.features.modules())
        n_head = sum(isinstance(m, nn.Linear) for m in tower.net.classifier.modules())
        notes.append(f"torch quantize_dynamic: {n_feat + n_head} nn.Linear layers quantised: {n_feat} in the "
                     f"embedding path (squeeze-excitation), {n_head} in the unused classifier head")
    except Exception as e:  # noqa: BLE001
        notes.append(f"torch quantize_dynamic failed: {type(e).__name__}: {e}")

    # ---- ONNX export + ORT ------------------------------------------------------------------------
    onnx_info: dict = {}
    ort_sessions: dict[str, dict] = {}
    try:
        import onnxruntime as ort

        onnx_info["ort_version"] = ort.__version__
        args.onnx_dir.mkdir(parents=True, exist_ok=True)
        fp32_path = args.onnx_dir / "imitation_fp32.onnx"
        export_cmd = (
            'torch.onnx.export(FeaturesOnly(model.imitation).eval(), (x1,), path, '  # x1: one real test mel (1, 128, frames)
            'input_names=["mel"], output_names=["embedding"], '
            'dynamic_axes={"mel": {0: "batch"}, "embedding": {0: "batch"}}, opset_version=17, dynamo=False)'
        )
        # The legacy exporter builds the ModelProto bytes in C++, then calls _add_onnxscript_fn,
        # which imports `onnx` only to splice in custom onnxscript functions. This model has none,
        # so the step is a pass-through; without the `onnx` package it raises instead. Stubbing it
        # to return the bytes unchanged lets the export run with no extra install. The ORT output
        # is checked against torch below (max abs diff), so a broken file would show.
        from torch.onnx._internal.torchscript_exporter import onnx_proto_utils

        onnx_proto_utils._add_onnxscript_fn = lambda model_bytes, custom_opsets: model_bytes
        onnx_info["export_note"] = ("legacy exporter needs `onnx` only in _add_onnxscript_fn (a no-op for this "
                                    "model); stubbed to return the serialised bytes unchanged")
        try:
            t0 = time.perf_counter()
            torch.onnx.export(
                feat, (x1,), str(fp32_path), input_names=["mel"], output_names=["embedding"],
                dynamic_axes={"mel": {0: "batch"}, "embedding": {0: "batch"}}, opset_version=17, dynamo=False,
            )
            onnx_info.update(export_ok=True, export_cmd=export_cmd, export_s=time.perf_counter() - t0,
                             fp32_bytes=fp32_path.stat().st_size)
        except Exception as e:  # noqa: BLE001
            onnx_info.update(export_ok=False, export_error=f"{type(e).__name__}: {e}",
                             export_traceback=traceback.format_exc()[-3000:])
        if onnx_info.get("export_ok"):
            files = {"ort_fp32": fp32_path}
            try:
                from onnxruntime.quantization import QuantType, quantize_dynamic as ort_qd

                int8_path = args.onnx_dir / "imitation_int8_dynamic.onnx"
                ort_qd(str(fp32_path), str(int8_path), weight_type=QuantType.QInt8)
                files["ort_int8_dynamic"] = int8_path
                onnx_info["int8_ok"] = True
            except Exception as e:  # noqa: BLE001
                onnx_info.update(int8_ok=False, int8_error=f"{type(e).__name__}: {e}")

            def make_session(path: Path, n: int):
                so = ort.SessionOptions()
                so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                so.intra_op_num_threads = n
                so.inter_op_num_threads = 1
                so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
                return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])

            for name, path in files.items():
                t0 = time.perf_counter()
                s = make_session(path, default_threads)
                t1 = time.perf_counter()
                y = s.run(None, {"mel": mels[:1]})[0]
                cold[f"{name}_session_create_ms"] = (t1 - t0) * 1e3
                cold[f"{name}_first_run_ms"] = (time.perf_counter() - t1) * 1e3
                y4 = s.run(None, {"mel": mels[:4]})[0]
                with torch.no_grad():
                    r4 = tower(torch.from_numpy(mels[:4].copy())).numpy()
                onnx_info[f"{name}_batch1_max_abs_diff_vs_torch"] = float(np.abs(y.reshape(1, -1) - r4[:1]).max())
                onnx_info[f"{name}_batch4_max_abs_diff_vs_torch"] = float(np.abs(y4.reshape(4, -1) - r4).max())
                onnx_info[f"{name}_output_shapes"] = [list(y.shape), list(y4.shape)]
                ort_sessions[name] = {n: (s if n == default_threads else make_session(path, n)) for n in threads}
    except Exception as e:  # noqa: BLE001
        onnx_info.update(error=f"{type(e).__name__}: {e}")

    # ---- latency sweeps (two passes) --------------------------------------------------------------
    torch_variants = {
        "torch_fp32 (no_grad, app path)": (tower, "no_grad"),
        "torch_fp32 (inference_mode)": (tower, "inference_mode"),
        "torch_fp32 features-only (no_grad)": (feat, "no_grad"),
    }
    if q8 is not None:
        torch_variants["torch_int8_dynamic_linear (no_grad)"] = (q8, "no_grad")
    x1np = mels[:1]
    latency: dict[str, dict[int, list[dict]]] = {}
    # Variants are interleaved run by run within each thread count (time_interleaved), so a comparison
    # between variants at one thread count is fair even when the machine's speed drifts. Comparisons
    # across thread counts or passes are not protected that way; that is what the second pass checks.
    for p in range(2):
        for n in threads:
            torch.set_num_threads(n)
            # torch and ORT are timed in separate blocks, never interleaved with each other: after a
            # run both keep their worker threads spinning for a while, so alternating a 14-thread
            # torch call with a 14-thread ORT call oversubscribes the 20 logical CPUs and inflated
            # torch's p50 about 2x (and its p95 up to 10x) in a trial run.
            torch_fns = {name: torch_runner(mod, x1, mode) for name, (mod, mode) in torch_variants.items()}
            ort_fns = {name: (lambda s=by_n[n]: s.run(None, {"mel": x1np})) for name, by_n in ort_sessions.items()}
            for fns in (torch_fns, ort_fns):
                for name, st in (time_interleaved(fns) if fns else {}).items():
                    latency.setdefault(name, {}).setdefault(n, []).append(st)
            print(f"pass {p + 1} threads {n} done", flush=True)
    torch.set_num_threads(default_threads)

    gpu = None
    if not args.no_gpu and torch.cuda.is_available():
        try:
            g = copy.deepcopy(tower).to("cuda").eval()
            xg = x1.to("cuda")
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.no_grad():
                g(xg)
            torch.cuda.synchronize()
            cold["cuda_fp32_first_forward_ms"] = (time.perf_counter() - t0) * 1e3
            gpu = {"device": torch.cuda.get_device_name(0),
                   "passes": [time_fn(torch_runner(g, xg, "no_grad"), sync=torch.cuda.synchronize) for _ in range(2)],
                   "note": "input already on device; excludes host-to-device copy of the mel and device-to-host copy of the embedding"}
        except Exception as e:  # noqa: BLE001
            gpu = {"error": f"{type(e).__name__}: {e}"}

    # ---- quality gate -----------------------------------------------------------------------------
    meta = ds.meta()
    c = embed(model, ds, list(cands.clip_id), "sfx", tcfg)  # library index stays torch fp32
    target = np.array([index[r] for r in pairs.reference_clip_id])
    cmeta = [meta[cid] for cid in cands.clip_id]

    def torch_embed(mod):
        def f(b):
            with torch.no_grad():
                return mod(torch.from_numpy(b)).numpy()

        return f

    embedders = {"torch_fp32 (reference)": torch_embed(tower), "torch_fp32 features-only": torch_embed(feat)}
    if q8 is not None:
        embedders["torch_int8_dynamic_linear"] = torch_embed(q8)
    for name, by_n in ort_sessions.items():
        s = by_n[default_threads]
        embedders[name] = lambda b, s=s: s.run(None, {"mel": b})[0].reshape(len(b), -1)

    q_ref = None
    top_ref = None
    quality = {}
    for name, fn in embedders.items():
        q = batched(fn, mels).astype(np.float32)
        q = q / np.linalg.norm(q, axis=1, keepdims=True)
        sims = q @ c.T
        top = np.argsort(-sims, axis=1, kind="stable")[:, :10]
        if q_ref is None:
            q_ref, top_ref = q, top
        cos = (q * q_ref).sum(1)
        m = rank_metrics(q, c, target, cmeta)
        quality[name] = {
            "mrr": m["mrr"], "recall@1": m["recall@1"], "recall@5": m["recall@5"],
            "cos_mean": float(cos.mean()), "cos_min": float(cos.min()),
            "top10_identical_frac": float((top == top_ref).all(1).mean()),
            "top10_same_set_frac": float(np.mean([set(a) == set(b) for a, b in zip(top, top_ref)])),
            "top1_identical_frac": float((top[:, 0] == top_ref[:, 0]).mean()),
        }

    # ---- write ------------------------------------------------------------------------------------
    try:
        import psutil  # optional

        phys = psutil.cpu_count(logical=False)
    except Exception:  # noqa: BLE001
        phys = None
    machine = {
        "platform": platform.platform(), "processor": platform.processor(), "python": sys.version.split()[0],
        "cpu_count_logical": os.cpu_count(), "cpu_count_physical": phys, "torch": torch.__version__,
        "torch_default_threads": default_threads, "torch_interop_threads": torch.get_num_interop_threads(),
        "onnxruntime": onnx_info.get("ort_version"), "threads_swept": threads,
        "model": str(args.model), "frames": tcfg.frames, "n_test_queries": len(q_ids),
        "n_test_candidates": len(cands), "warmup": WARMUP, "runs": RUNS,
    }
    lat_out = {}
    flags = []
    for name, by_n in latency.items():
        lat_out[name] = {}
        for n, passes in by_n.items():
            a, b = passes[0]["p50"], passes[1]["p50"]
            disagree = abs(a - b) / min(a, b) > 0.20
            if disagree:
                flags.append(f"{name} @ {n} threads: pass p50 {a:.2f} vs {b:.2f} ms")
            lat_out[name][str(n)] = {"pass1": passes[0], "pass2": passes[1], "passes_disagree_gt20pct": disagree}
    result = {"machine": machine, "cold": cold, "latency_ms_batch1": lat_out, "gpu": gpu, "onnx": onnx_info,
              "quality": quality, "notes": notes, "pass_disagreements": flags}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "results.json").write_text(json.dumps(result, indent=2))

    lines = ["# Query (imitation) encoder: CPU inference options", "",
             f"{machine['processor']} | {machine['cpu_count_logical']} logical CPUs | torch {machine['torch']} "
             f"(default {default_threads} threads) | onnxruntime {machine['onnxruntime']} | batch 1, "
             f"input (1, 128, {tcfg.frames}) | {WARMUP} warm-ups + {RUNS} runs, two passes", "",
             "## Latency, p50 / p95 ms (pass 1 ; pass 2)", "",
             "| variant | " + " | ".join(f"{n} thr" for n in threads) + " |",
             "|---|" + "---|" * len(threads)]
    for name, by_n in lat_out.items():
        cells = []
        for n in threads:
            d = by_n[str(n)]
            cells.append(f"{d['pass1']['p50']:.1f}/{d['pass1']['p95']:.1f} ; {d['pass2']['p50']:.1f}/{d['pass2']['p95']:.1f}"
                         + (" (!)" if d["passes_disagree_gt20pct"] else ""))
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    if gpu and "passes" in gpu:
        lines += ["", f"GPU ({gpu['device']}) torch fp32 batch 1 p50/p95: "
                  + " ; ".join(f"{p['p50']:.2f}/{p['p95']:.2f}" for p in gpu["passes"]) + " ms"]
    lines += ["", "## Cold", ""] + [f"- {k}: {v:.1f} ms" for k, v in cold.items()]
    lines += ["", "## Quality (qvim_dev test; candidates embedded with torch fp32 sfx tower)", "",
              "| variant | MRR | R@1 | R@5 | cos mean | cos min | top-10 identical | top-10 same set |",
              "|---|---|---|---|---|---|---|---|"]
    for name, qd in quality.items():
        lines.append(f"| {name} | {qd['mrr']:.4f} | {qd['recall@1']:.4f} | {qd['recall@5']:.4f} | {qd['cos_mean']:.6f} | "
                     f"{qd['cos_min']:.6f} | {qd['top10_identical_frac']:.3f} | {qd['top10_same_set_frac']:.3f} |")
    lines += ["", "## Notes", ""] + [f"- {n}" for n in notes]
    if onnx_info:
        lines += [f"- ONNX export ok: {onnx_info.get('export_ok')}; int8 ok: {onnx_info.get('int8_ok')}"]
        for k in ("export_error", "int8_error", "error"):
            if k in onnx_info:
                lines.append(f"- {k}: `{onnx_info[k]}`")
    if flags:
        lines += ["- passes disagreeing by >20% (p50): " + "; ".join(flags)]
    (args.out / "results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
