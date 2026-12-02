"""Search latency benchmark: `vocalocate-demo latency`.

People compare a search box with Spotlight, so we measure the query path the app actually runs
(`AppState.search`, and the HTTP handler around it) rather than a model forward in isolation. Each
search reports per-stage milliseconds in its `timings` field (search.lap); this module drives the
app through the scenarios a user hits and summarises them as p50/p95/p99/mean:

* cold voice: the first query after the model is loaded (one sample per process; first forwards
  pay for allocator and kernel set-up),
* warm voice: a new recording each time (the query-embedding cache is cleared before every call),
* first hint: the first text hint on a freshly indexed library, which may have to CLAP-embed the
  whole library,
* new hint: the typing path, same recording and a different hint string each time,
* repeated hint: the same recording and hint again (every cache hits),
* HTTP: warm voice and repeated hint through the real handler (JSON + base64 + loopback socket),
* load: N concurrent HTTP clients (default 1, 4, 8) sending warm voice searches back to back, for
  throughput (QPS) and how the latency percentiles degrade under load. Every request is a recording
  no search has seen (one sample nudged), so it pays the full decode/clean/log-mel/encode path.

Library sizes beyond the real library are synthetic: the real library's SFX vectors (and CLAP audio
vectors) are tiled, jittered by small Gaussian noise and re-normalised, so they are distinct (no
mass ties in top-k) but realistic in norm and spread. The synthetic clips are registered in the
scratch lake and warehouse like a real library, so the text path reads Parquet and queries the
warehouse exactly as for a real one; only the audio is not re-embedded (its CLAP vectors are cached).
Everything is written to a scratch lake, never to the lake the models came from.
"""

from __future__ import annotations

import base64
import io
import json
import logging
import os
import platform
import shutil
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

import numpy as np

from vocalocate_pipeline.config import PipelineConfig

log = logging.getLogger(__name__)

# Display order of the stages (anything else a search reports is appended after these).
STAGES = ("write_tmp", "decode", "clean", "log_mel", "encode", "warehouse", "clap_audio", "text_embed",
          "text_score", "rank", "annotate", "total")
DEFAULT_HINTS = ("metallic", "wooden", "short", "long", "high-pitched", "low-pitched", "distant", "electronic",
                 "dog barking", "glass breaking", "door knock", "water running")


def summarize(samples: list[float]) -> dict:
    """n, mean and p50/p95/p99 (numpy's linear interpolation) of a list of milliseconds."""
    x = np.asarray(samples, dtype=np.float64)
    p50, p95, p99 = np.percentile(x, [50, 95, 99])
    return {"n": int(x.size), "mean": float(x.mean()), "p50": float(p50), "p95": float(p95), "p99": float(p99),
            "min": float(x.min()), "max": float(x.max())}


def jittered_tile(x: np.ndarray, n: int, rng: np.random.Generator, noise: float = 0.01) -> np.ndarray:
    """n unit rows made by cycling through x's rows, adding N(0, noise²) per value and re-normalising."""
    rows = x[np.arange(n) % len(x)] + noise * rng.standard_normal((n, x.shape[1]))
    return (rows / np.linalg.norm(rows, axis=1, keepdims=True)).astype(np.float32)


class _Recorder:
    """Collects the `timings` of each search per scenario."""

    def __init__(self):
        self.scenarios: dict[str, dict] = {}

    def add(self, scenario: str, size: int, timings: dict) -> None:
        s = self.scenarios.setdefault(scenario, {"library_size": size, "samples": []})
        s["samples"].append(timings)

    def summary(self) -> dict:
        out = {}
        for name, s in self.scenarios.items():
            stages = [k for k in STAGES if any(k in t for t in s["samples"])]
            stages += sorted({k for t in s["samples"] for k in t} - set(stages))
            # A stage a cache skipped counts as 0 ms, so the stage means add up to the total's mean.
            out[name] = {"library_size": s["library_size"],
                         "stages": {k: summarize([t.get(k, 0.0) for t in s["samples"]]) for k in stages}}
        return out


def _git_sha() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=10,
                             cwd=Path(__file__).parent)
        return out.stdout.strip() or None
    except OSError:
        return None


def synthetic_library(state, base: str, model_name: str, n: int, rng: np.random.Generator) -> str:
    """Register an n-clip library tiled from library `base` (see the module docstring). Returns its name."""
    import duckdb
    import pyarrow as pa

    from vocalocate_pipeline.lake import Lake
    from vocalocate_pipeline.schemas import to_table

    from .app import Library
    from .search import LibraryIndex

    real = state.libraries[base].indexes[model_name]
    m, name = len(real.clip_ids), f"synthetic_{n}"
    ids = [f"{real.clip_ids[i % m]}~{i // m}" for i in range(n)]
    paths = [str(Path(real.paths[i % m]).with_name(f"{Path(real.paths[i % m]).stem}~{i // m}.wav")) for i in range(n)]
    idx = LibraryIndex(clip_ids=ids, paths=paths, projects=[real.projects[i % m] for i in range(n)],
                       vectors=jittered_tile(real.vectors, n, rng), n_embedded=0)
    if state.clap is not None:
        lake = Lake(state.cfg.lake_root)
        clap = lake.read("embeddings", f"library_{base}__clap")
        by_id = {r["clip_id"]: r["vector"] for r in clap.to_pylist()}
        audio = jittered_tile(np.array([by_id[c] for c in real.clip_ids], np.float32), n, rng)
        lake.write("embeddings", f"library_{name}__clap", to_table("embeddings", [
            {"clip_id": cid, "source": f"library_{name}", "model_version": state.clap.version, "tower": "clap_audio",
             "vector": vec.tolist()} for cid, vec in zip(ids, audio)]))
        with state.wh_lock:
            con = duckdb.connect(str(state.cfg.warehouse_path))
            try:
                clean = dict(con.execute("SELECT clip_id, clean_path FROM clips WHERE source = ?",
                                         [f"library_{base}"]).fetchall())
                rows = pa.table({"clip_id": ids, "source": [f"library_{name}"] * n, "status": ["ok"] * n,
                                 "clean_path": [clean[real.clip_ids[i % m]] for i in range(n)]})
                con.register("synthetic_rows", rows)
                con.execute("DELETE FROM clips WHERE source = ?", [f"library_{name}"])
                con.execute("INSERT INTO clips BY NAME SELECT * FROM synthetic_rows")
            finally:
                con.close()
    lib = Library(name=name, roots=[], state="ready", indexes={model_name: idx})
    state.libraries[name] = lib
    return name


def _variant(audio: bytes, i: int) -> bytes:
    """The recording with its first sample nudged by 1e-4*(i+1): a new query-cache key, the same sound."""
    import soundfile as sf

    x, sr = sf.read(io.BytesIO(audio), dtype="float32", always_2d=True)
    x[0, 0] += 1e-4 * (i + 1)
    buf = io.BytesIO()
    sf.write(buf, x, sr, format="WAV", subtype="FLOAT")
    return buf.getvalue()


def load_test(base: str, library: str, model: str, audio: list[bytes], levels: tuple[int, ...], requests: int,
              k: int = 10) -> dict:
    """For each concurrency level, `requests` warm voice searches from that many client threads at once.

    Bodies are built before the clock starts. QPS is requests / wall time; the percentiles are per-request
    client-side round trips. The server is a ThreadingHTTPServer, so concurrent searches share the CPU
    (and the encoder's thread pool) rather than queueing.
    """
    out = {}
    for c in levels:
        bodies = [json.dumps({"library": library, "model": model, "k": k, "audio": base64.b64encode(
            _variant(audio[i % len(audio)], 1000 * c + i)).decode()}).encode() for i in range(requests)]
        todo, lat, guard = iter(bodies), [], threading.Lock()

        def client():
            while True:
                with guard:
                    body = next(todo, None)
                if body is None:
                    return
                req = urllib.request.Request(base + "/api/search", data=body,
                                             headers={"Content-Type": "application/json"})
                t0 = time.perf_counter()
                with urllib.request.urlopen(req, timeout=600) as r:
                    r.read()
                ms = 1000 * (time.perf_counter() - t0)
                with guard:
                    lat.append(ms)

        threads = [threading.Thread(target=client) for _ in range(c)]
        t0 = time.perf_counter()
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        wall = time.perf_counter() - t0
        out[str(c)] = {"concurrency": c, "requests": requests, "qps": requests / wall, **summarize(lat)}
    return out


def _http_search(base: str, body: dict) -> tuple[float, dict]:
    req = urllib.request.Request(base + "/api/search", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=600) as r:
        out = json.loads(r.read())
    return 1000 * (time.perf_counter() - t0), out


def run_latency(cfg: PipelineConfig, roots: list[Path], queries: list[Path], model_path: Path, *,
                sizes: tuple[int, ...] = (1_000, 10_000, 100_000), repeats: int = 30, size_repeats: int = 10, k: int = 10,
                concurrency: tuple[int, ...] = (1, 4, 8), load_requests: int = 48,
                clap_factory=None, device: str = "cpu", hints: tuple[str, ...] = DEFAULT_HINTS, http: bool = True,
                seed: int = 0) -> dict:
    """Index `roots` into cfg's (scratch) lake with the checkpoint at `model_path`, then time every scenario.

    The checkpoint is copied to <lake>/models/latency/<stem>.pt (its stem must be an app model name, e.g.
    shared.pt), so the app loads that one model only. `clap_factory()` builds the CLAP scorer (None:
    voice only). `size_repeats` is per synthetic size: before the in-memory CLAP matrices, one new hint
    on a 100k-clip library re-read and rewrote ~200 MB of Parquet. Returns a JSON-able dict; see write_results for the tables.
    """
    import torch

    from .app import AppState, Library, load_engine, serve

    rng = np.random.default_rng(seed)
    audio = [Path(q).read_bytes() for q in queries]
    if not audio:
        raise ValueError("no query recordings given")
    models = cfg.lake_root / "models" / "latency"
    models.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(model_path, models / model_path.name)
    t0 = time.perf_counter()
    load_engine()
    meta = {"engine_import_ms": 1000 * (time.perf_counter() - t0)}
    state = AppState(cfg, "latency", models=models, text_auto=False)
    state.device = device
    name = model_path.stem
    t0 = time.perf_counter()
    state.model(name)
    meta["model_load_ms"] = 1000 * (time.perf_counter() - t0)
    rec = _Recorder()
    load: dict = {}

    lib = Library(name="real", roots=[str(Path(r).resolve()) for r in roots])
    state.libraries[lib.name] = lib
    t0 = time.perf_counter()
    state._index(lib)
    if lib.state != "ready":
        raise RuntimeError(f"indexing failed: {lib.message}")
    n_real = len(lib.indexes[name].clip_ids)
    meta["index_sec"] = time.perf_counter() - t0
    if clap_factory is not None:
        t0 = time.perf_counter()
        state.clap, state.text_state = clap_factory(), "ready"
        meta["clap_load_ms"] = 1000 * (time.perf_counter() - t0)
        meta["clap_cached_before_first_hint"] = (cfg.lake_root / "gold").exists() and any(
            (cfg.lake_root / "gold").rglob("library_real__clap*"))
        # Index-time CLAP precompute, as the app runs it when CLAP finishes loading (AppState.warm_text). The
        # BEFORE baseline (git cda5d70) had no precompute, so its first hint embedded the library instead.
        t0 = time.perf_counter()
        state.warm_text(lib)
        meta["clap_precompute_ms"] = 1000 * (time.perf_counter() - t0)

    def search(library, i, text="", scenario=None, size=None, clear=True):
        if clear:
            state.query_cache.clear()
        out = state.search(library, name, audio[i % len(audio)], text, k)
        if scenario:
            rec.add(scenario, size, out["timings"])
        return out

    search("real", 0, scenario="cold voice", size=n_real)
    for r in range(repeats):
        search("real", r + 1, scenario="warm voice", size=n_real)
    if state.clap is not None:
        search("real", 0, hints[0], scenario="first hint", size=n_real, clear=False)
        for r in range(repeats):
            search("real", 0, f"{hints[(r + 1) % len(hints)]} {r}", scenario="new hint", size=n_real, clear=False)
            search("real", 0, hints[0], scenario="repeated hint", size=n_real, clear=False)

    if http:
        server = serve(state, "127.0.0.1", 0)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{server.server_address[1]}"
        try:
            for r in range(repeats):
                state.query_cache.clear()
                b64 = base64.b64encode(audio[r % len(audio)]).decode()
                ms, out = _http_search(base, {"library": "real", "model": name, "audio": b64, "k": k})
                rec.add("HTTP warm voice", n_real, {**out["timings"], "http_round_trip": ms})
                if state.clap is not None:
                    ms, out = _http_search(base, {"library": "real", "model": name, "audio": b64, "k": k,
                                                  "text": hints[0]})
                    rec.add("HTTP repeated hint", n_real, {**out["timings"], "http_round_trip": ms})
            load = load_test(base, "real", name, audio, concurrency, load_requests, k)
        finally:
            server.shutdown()
            server.server_close()

    for n in sizes:
        t0 = time.perf_counter()
        syn = synthetic_library(state, "real", name, n, rng)
        built = {"build_ms": 1000 * (time.perf_counter() - t0)}
        if state.clap is not None:
            t0 = time.perf_counter()
            state.warm_text(state.libraries[syn])
            built["clap_precompute_ms"] = 1000 * (time.perf_counter() - t0)
        meta.setdefault("synthetic", {})[str(n)] = built
        search(syn, 0, clear=False)  # the query embedding is cached from here on: these rows time ranking
        for r in range(size_repeats):
            search(syn, 0, scenario=f"voice, {n:,} clips", size=n, clear=False)
            if state.clap is not None:
                search(syn, 0, f"{hints[(r + 1) % len(hints)]} {r}", scenario=f"new hint, {n:,} clips", size=n,
                       clear=False)
                search(syn, 0, hints[0], scenario=f"repeated hint, {n:,} clips", size=n, clear=False)
        del state.libraries[syn]

    meta.update({
        "git": _git_sha(), "device": device, "torch_threads": torch.get_num_threads(), "cpu_count": os.cpu_count(),
        "platform": platform.platform(), "processor": platform.processor(), "torch": torch.__version__,
        "model": "/".join(Path(model_path).parts[-4:]), "model_version": state.model(name)[2], "library_clips": n_real,
        "queries": len(audio), "repeats": repeats, "size_repeats": size_repeats,
        "load_requests": load_requests, "k": k, "clap": getattr(state.clap, "version", None),
    })
    return {"meta": meta, "scenarios": rec.summary(), **({"load": load} if http else {})}


def to_markdown(res: dict) -> str:
    """Two tables: end-to-end total per scenario, then p50 per stage (stages a scenario never ran are blank)."""
    meta, sc = res["meta"], res["scenarios"]
    lines = [f"Device {meta['device']}, {meta['torch_threads']} torch threads, {meta['cpu_count']} logical CPUs, "
             f"git {meta['git']}, model {meta['model_version']}, real library {meta['library_clips']:,} clips, "
             f"{meta['queries']} query recordings, {meta['repeats']} repeats, k={meta['k']}.", "",
             "Libraries marked synthetic are the real library's vectors tiled and jittered (not real audio).", "",
             "| scenario | library | n | p50 ms | p95 ms | p99 ms | mean ms |", "|---|---|---|---|---|---|---|"]
    synthetic = {int(n) for n in meta.get("synthetic", {})}
    for name, s in sc.items():
        t = s["stages"].get("http_round_trip", s["stages"]["total"])
        size = f"{s['library_size']:,}" + (" (synthetic)" if s["library_size"] in synthetic else "")
        lines.append(f"| {name} | {size} | {t['n']} | {t['p50']:.1f} | {t['p95']:.1f} | "
                     f"{t['p99']:.1f} | {t['mean']:.1f} |")
    stages = [k for k in (*STAGES, "http_round_trip") if any(k in s["stages"] for s in sc.values())]
    lines += ["", "p50 ms per stage (`total` is the server-side search; `http_round_trip` adds the handler, JSON, "
              "base64 and the socket):", "", "| scenario | " + " | ".join(stages) + " |",
              "|---|" + "---|" * len(stages)]
    for name, s in sc.items():
        cells = [f"{s['stages'][k]['p50']:.2f}" if k in s["stages"] else "" for k in stages]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    if res.get("load"):
        lines += ["", "Load: concurrent HTTP clients sending warm voice searches (a new recording each), "
                  "client-side round trip:", "", "| clients | requests | QPS | p50 ms | p95 ms | p99 ms | mean ms |",
                  "|---|---|---|---|---|---|---|"]
        for r in res["load"].values():
            lines.append(f"| {r['concurrency']} | {r['requests']} | {r['qps']:.1f} | {r['p50']:.1f} | {r['p95']:.1f} | "
                         f"{r['p99']:.1f} | {r['mean']:.1f} |")
    keys = ("engine_import_ms", "model_load_ms", "index_sec", "clap_load_ms", "clap_precompute_ms")
    lines += ["", "One-off costs: " + ", ".join(f"{k} {meta[k]:.1f}" for k in keys if k in meta) + "."]
    for n, b in meta.get("synthetic", {}).items():
        lines.append(f"Synthetic {int(n):,}-clip library: " + ", ".join(f"{k} {v:.1f}" for k, v in b.items()) + ".")
    return "\n".join(lines) + "\n"


def write_results(res: dict, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "latency.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    (out / "latency.md").write_text(to_markdown(res), encoding="utf-8")
