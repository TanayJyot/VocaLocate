"""Evaluate text-only search and the LLM query-rewriting workflow on human-written queries (ESC-50, CAPTDURE).

Usage (from demo/, PYTHONPATH pointing at demo/src and pipeline):

    python scripts/eval_text_agent.py plans  --models rules,qwen0.5b-cpu,qwen1.5b-cpu,qwen3b-cuda
    python scripts/eval_text_agent.py eval   --models rules,qwen0.5b-cpu,qwen1.5b-cpu,qwen3b-cuda
    python scripts/eval_text_agent.py latency

`plans` asks each planner for a plan per query and caches the plans (JSON, in --cache); `eval`
scores every retrieval variant from cached CLAP embeddings and plans and writes the tables to
demo/results/text_agent/; `latency` times the planners one query at a time and the two app
stages end to end. Queries are always human-written: the 50 ESC-50 class labels and the CAPTDURE
test captions written by crowd workers (in Japanese; the English translations shipped with the
dataset are used). LLMs only rewrite them; they never write queries.

Reproduce every table in demo/results/text_agent/:

    python scripts/eval_text_agent.py plans  --models rules,qwen0.5b-cuda,qwen1.5b-cuda,qwen3b-cuda
    python scripts/eval_text_agent.py plans  --models qwen1.5b-cuda --full

The CPU planners (qwen0.5b-cpu, qwen1.5b-cpu) were planned for ESC-50 only (the fp32-vs-fp16 check):
`plans` for them would also plan the 1,000-caption CAPTDURE subset, which takes hours on a CPU and
adds rows the committed tables do not have; the committed cache holds only their ESC-50 plans.
    python scripts/eval_text_agent.py eval   --models rules,qwen0.5b-cpu,qwen1.5b-cpu,qwen0.5b-cuda,qwen1.5b-cuda,qwen3b-cuda
    python scripts/eval_text_agent.py latency --models rules,qwen0.5b-cuda,qwen1.5b-cuda,qwen3b-cuda,qwen0.5b-cpu,qwen1.5b-cpu

Nothing in the lake is modified: CAPTDURE's CLAP audio embeddings are read from the existing
`captdure__clap` parquet part, and ESC-50's are computed once and cached in --cache.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np

from vocalocate_demo.evaluate import score_metrics
from vocalocate_demo.data import SFXMeta
from vocalocate_demo.query_agent import LocalBackend, QueryPlan, rules_plan, tokens
from vocalocate_demo.textsearch import LexicalIndex, doc_tokens, lexical_list, rank_lists, rrf

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "demo" / "results" / "text_agent"
# Inputs (read only): set with --esc50 / --lake. The lake is a real-data run with CAPTDURE ingested.
ESC = Path.home() / "data" / "ESC-50" / "ESC-50-master"
LAKE = Path.home() / "vocalocate-gpu" / "runs_real" / "lake"
CLAP_VERSION = "clap:laion/clap-htsat-unfused"

PLANNERS = {
    "rules": None,
    "qwen0.5b-cpu": ("Qwen/Qwen2.5-0.5B-Instruct", "cpu"),
    "qwen1.5b-cpu": ("Qwen/Qwen2.5-1.5B-Instruct", "cpu"),
    "qwen0.5b-cuda": ("Qwen/Qwen2.5-0.5B-Instruct", "cuda"),
    "qwen1.5b-cuda": ("Qwen/Qwen2.5-1.5B-Instruct", "cuda"),
    "qwen3b-cuda": ("Qwen/Qwen2.5-3B-Instruct", "cuda"),
}
SEED, N_SUB, N_BOOT = 0, 1000, 2000


# -- data ------------------------------------------------------------------------------------------
def esc50():
    rows = list(csv.DictReader(open(ESC / "meta" / "esc50.csv", newline="", encoding="utf-8")))
    paths = [str(ESC / "audio" / r["filename"]) for r in rows]
    cats = [r["category"] for r in rows]
    labels = sorted(set(cats))
    return paths, cats, labels, [lab.replace("_", " ") for lab in labels]


def captdure():
    import duckdb
    import pyarrow.parquet as pq

    con = duckdb.connect(str(LAKE / "warehouse" / "vocalocate.duckdb"), read_only=True)
    try:
        cands = con.execute(
            "SELECT c.clip_id, c.category, c.tags, c.recording_id, k.source_key FROM v_sfx_candidates c "
            "JOIN clips k USING (clip_id) WHERE c.source = 'captdure' AND c.split = 'test' ORDER BY c.clip_id").df()
        caps = con.execute(
            "SELECT caption, target_clip_id, category FROM v_captions WHERE source = 'captdure' AND split = 'test' "
            "AND language = 'en' ORDER BY caption_id").df()
    finally:
        con.close()
    t = pq.read_table(LAKE / "gold" / "tables" / "embeddings" / "captdure__clap.parquet").to_pylist()
    vec = {r["clip_id"]: r["vector"] for r in t if r["model_version"] == CLAP_VERSION}
    index = {c: i for i, c in enumerate(cands.clip_id)}
    caps = caps[caps.target_clip_id.isin(index)].reset_index(drop=True)
    audio = np.array([vec[c] for c in cands.clip_id], dtype=np.float32)
    meta = [SFXMeta(r.category, frozenset(r.tags if r.tags is not None else ()), r.recording_id)
            for r in cands.itertuples()]
    target = np.array([index[c] for c in caps.target_clip_id])
    return list(caps.caption), target, audio, meta, list(cands.source_key), cands.category.to_numpy()


def clap(device):
    from vocalocate_demo.text import ClapScorer

    return ClapScorer(device=device)


def esc_audio(cache: Path, scorer=None) -> np.ndarray:
    f = cache / "esc50_clap_audio.npy"
    if not f.exists():
        paths = esc50()[0]
        f.parent.mkdir(parents=True, exist_ok=True)
        np.save(f, (scorer or clap("cuda")).embed_audio(paths))
    return np.load(f)


# -- plans -----------------------------------------------------------------------------------------
def subsample(n_total: int) -> np.ndarray:
    return np.sort(np.random.default_rng(SEED).choice(n_total, size=min(N_SUB, n_total), replace=False))


def plan_file(cache: Path, planner: str, dataset: str) -> Path:
    return cache / f"plans_{dataset}_{planner}.json"


def make_plans(cache: Path, planner: str, queries: dict[str, list[str]], batch: int) -> None:
    for dataset, qs in queries.items():
        f = plan_file(cache, planner, dataset)
        if f.exists():
            continue
        t0, failed = time.time(), 0
        if PLANNERS[planner] is None:
            plans = [rules_plan(q).to_dict() for q in qs]
        else:
            name, device = PLANNERS[planner]
            be = LocalBackend(name, device)
            plans = []
            for i in range(0, len(qs), batch):
                for q, p in zip(qs[i : i + batch], be.plan_many(qs[i : i + batch])):
                    failed += p is None
                    plans.append((p or rules_plan(q)).to_dict())  # the app's fallback
                print(f"  {planner} {dataset}: {len(plans)}/{len(qs)} ({time.time() - t0:.0f} s)", flush=True)
        f.write_text(json.dumps({"planner": planner, "queries": qs, "plans": plans, "invalid_after_retry": failed,
                                 "sec": round(time.time() - t0, 1)}, indent=1), encoding="utf-8")
        print(f"{planner} {dataset}: {len(qs)} plans, {failed} fell back to rules, {time.time() - t0:.0f} s", flush=True)


def load_plans(cache: Path, planner: str, dataset: str, queries: list[str]) -> tuple[list[QueryPlan], int]:
    d = json.loads(plan_file(cache, planner, dataset).read_text(encoding="utf-8"))
    if d["queries"] != list(queries):  # a stale cache must never be scored against other queries
        raise ValueError(f"{plan_file(cache, planner, dataset)} was made for other queries; delete it and re-plan")
    return [QueryPlan(**p) for p in d["plans"]], d["invalid_after_retry"]


# -- retrieval variants ----------------------------------------------------------------------------
def znorm(s):
    s = np.where(np.isfinite(s), s, np.nan)
    return (s - np.nanmean(s)) / (np.nanstd(s) + 1e-9)


class Scorer:
    """CLAP text embeddings computed once per distinct text (batched), then dot products."""

    def __init__(self, model, audio: np.ndarray):
        self.model, self.audio, self.vecs = model, audio, {}

    def warm(self, texts):
        new = sorted({t for t in texts if t not in self.vecs})
        for i in range(0, len(new), 256):
            for t, v in zip(new[i : i + 256], self.model.embed_text(new[i : i + 256])):
                self.vecs[t] = v

    def __call__(self, text):
        if text not in self.vecs:
            self.warm([text])
        return self.audio @ self.vecs[text]


def variant_scores(kind: str, sc: Scorer, lex, query: str, plan: QueryPlan | None) -> np.ndarray:
    n = sc.audio.shape[0]
    if kind == "clap":
        return sc(query)
    if kind == "template":
        return sc(f"the sound of a {query}")
    if kind == "lexical":
        return lexical_list(lex, tokens(query) + (plan.keywords if plan else []))
    if kind == "stage1":  # the app's instant stage
        return rrf([(x["scores"], x["weight"]) for x in rank_lists(lex, sc, query, None)], n)
    if kind == "captions-rrf":  # plan captions only, no raw query
        return rrf([(sc(c), 1.0) for c in plan.captions], n)
    if kind == "multi-rrf":  # raw query + plan captions, CLAP only
        return rrf([(sc(t), 1.0) for t in dict.fromkeys([query, *plan.captions])], n)
    if kind == "multi-rrf-raw":  # ablation: the raw query weighs as much as all captions together
        caps = [c for c in plan.captions if c != query]
        return rrf([(sc(query), max(1.0, len(caps)))] + [(sc(c), 1.0) for c in caps], n)
    if kind == "multi-z":  # ablation: same lists, mean of per-query z-scored cosines instead of RRF
        return np.mean([znorm(sc(t)) for t in dict.fromkeys([query, *plan.captions])], axis=0)
    if kind == "refined":  # the app's refined stage: CLAP lists + lexical with keywords + negatives
        return rrf([(x["scores"], x["weight"]) for x in rank_lists(lex, sc, query, plan)], n)
    raise ValueError(kind)


def score_matrix(kind, sc, lex, queries, plans):
    rng = np.random.default_rng(SEED)
    m = np.stack([variant_scores(kind, sc, lex, q, p) for q, p in zip(queries, plans or [None] * len(queries))])
    m = np.where(np.isfinite(m), m, np.nanmin(np.where(np.isfinite(m), m, np.nan)) - 1)
    # Random tie-breaking (lexical-only lists tie on every non-matching file): no optimistic ranks.
    return m + rng.uniform(0, 1e-9, size=m.shape) * (np.abs(m).max() + 1e-12)


# -- metrics ---------------------------------------------------------------------------------------
def multi_rel_metrics(sims: np.ndarray, rel: np.ndarray) -> dict[str, np.ndarray]:
    """Per-query AP, hit@1/5/10, P@10, nDCG@10 (binary) for multi-relevant targets (ESC-50 classes)."""
    order = np.argsort(-sims, axis=1)
    r = np.take_along_axis(rel, order, axis=1).astype(np.float64)
    hits = np.cumsum(r, axis=1)
    ranks = np.arange(1, r.shape[1] + 1)
    ap = (r * hits / ranks).sum(axis=1) / r.sum(axis=1)
    disc = 1 / np.log2(np.arange(2, 12))
    ndcg = (r[:, :10] @ disc) / np.array([disc[: int(min(10, k))].sum() for k in r.sum(axis=1)])
    return {"map": ap, "recall@1": (hits[:, 0] > 0) * 1.0, "recall@5": (hits[:, 4] > 0) * 1.0,
            "recall@10": (hits[:, 9] > 0) * 1.0, "p@10": hits[:, 9] / 10, "ndcg@10": ndcg}


def exact_rr(sims, target):
    t = sims[np.arange(len(sims)), target]
    rank = 1 + (sims > t[:, None]).sum(axis=1)
    return {"mrr": 1.0 / rank, "recall@10": (rank <= 10) * 1.0, "recall@1": (rank <= 1) * 1.0}


def boot_ci(x: np.ndarray, base: np.ndarray | None = None) -> tuple[float, float, float]:
    """Mean (or paired mean difference vs base) and its 95% percentile-bootstrap CI over queries."""
    d = x - base if base is not None else x
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(d), size=(N_BOOT, len(d)))
    means = d[idx].mean(axis=1)
    return float(d.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def fmt_ci(t):
    return f"{t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}]"


# -- the evaluation --------------------------------------------------------------------------------
VARIANTS_ESC = [("clap", None), ("template", None), ("multi-rrf", "plan"), ("multi-rrf-raw", "plan"), ("multi-z", "plan"),
                ("captions-rrf", "plan")]
VARIANTS_CAP = [("clap", None), ("lexical", None), ("stage1", None), ("multi-rrf", "plan"), ("multi-rrf-raw", "plan"),
                ("multi-z", "plan"),
                ("captions-rrf", "plan"), ("lexical", "plan"), ("refined", "plan")]
LABEL = {"clap": "raw query -> CLAP", "template": '"the sound of a {q}" -> CLAP', "lexical": "file-name BM25",
         "stage1": "stage 1: CLAP(raw) + BM25(raw), RRF", "multi-rrf": "raw + plan captions, CLAP, RRF",
         "multi-z": "raw + plan captions, CLAP, mean z-score",
         "multi-rrf-raw": "raw (weight = #captions) + plan captions, CLAP, RRF", "captions-rrf": "plan captions only, CLAP, RRF",
         "refined": "refined: CLAP(raw+captions) + BM25(raw+keywords) - negatives, RRF"}


def run_eval(cache: Path, planners: list[str]) -> dict:
    model = clap("cuda")
    out = {"esc50": [], "captdure_full": [], "captdure_sub": [], "plan_failures": {}, "z_vs_rrf": []}
    keep = {}  # (dataset, planner, kind) -> per-query main metric, for the paired fusion ablation
    lines = []

    # ESC-50: 50 labels x 2000 clips, each label's 40 clips relevant. File names are "1-100032-A-0.wav"
    # (fold, freesound id, take, class id): no words, so file-name search is meaningless and skipped.
    paths, cats, labels, queries = esc50()
    sc = Scorer(model, esc_audio(cache, model))
    rel = np.array([[c == lab for c in cats] for lab in labels])
    base = None
    for planner in [None, *planners]:
        plans = None
        if planner and not plan_file(cache, planner, "esc50").exists():
            continue
        if planner:
            plans, failed = load_plans(cache, planner, "esc50", queries)
            out["plan_failures"][f"esc50/{planner}"] = failed
        for kind, needs in VARIANTS_ESC:
            if (needs is None) != (planner is None):
                continue
            m = multi_rel_metrics(score_matrix(kind, sc, None, queries, plans), rel)
            keep[("esc50", planner, kind)] = m["map"]
            if base is None:
                base = m
            row = {"variant": LABEL[kind], "planner": planner or "-",
                   **{k: float(v.mean()) for k, v in m.items()},
                   "map_ci": boot_ci(m["map"]), "map_diff_vs_raw": boot_ci(m["map"], base["map"]),
                   "ndcg_diff_vs_raw": boot_ci(m["ndcg@10"], base["ndcg@10"])}
            out["esc50"].append(row)

    # CAPTDURE: 4,902 captions x 1,044 clips; exact target. Same metrics as `benchmark-text`.
    caps, target, audio, meta, keys, cats = captdure()
    sc = Scorer(model, audio)
    sc.warm(caps)
    lex = LexicalIndex([doc_tokens(k) for k in keys])
    sub = subsample(len(caps))
    for split, rows_idx in (("captdure_full", np.arange(len(caps))), ("captdure_sub", sub)):
        qs, tg = [caps[i] for i in rows_idx], target[rows_idx]
        base = None
        for planner in [None, *planners]:
            if planner and not plan_file(cache, planner, split).exists():
                continue
            plans = None
            if planner:
                all_plans, failed = load_plans(cache, planner, split, qs)
                plans = all_plans
                out["plan_failures"][f"{split}/{planner}"] = failed
            for kind, needs in VARIANTS_CAP:
                if (needs is None) != (planner is None):
                    continue
                sims = score_matrix(kind, sc, lex, qs, plans)
                agg = score_metrics(sims, tg, meta)
                agg["class_recall@1"] = float(np.mean(cats[sims.argmax(axis=1)] == cats[tg]))
                per = exact_rr(sims, tg)
                keep[(split, planner, kind)] = per["mrr"]
                if base is None:
                    base = per
                out[split].append({"variant": LABEL[kind] + (" + plan keywords" if kind == "lexical" and planner else ""),
                                   "planner": planner or "-", **agg,
                                   "mrr_ci": boot_ci(per["mrr"]), "mrr_diff_vs_raw": boot_ci(per["mrr"], base["mrr"]),
                                   "r10_diff_vs_raw": boot_ci(per["recall@10"], base["recall@10"])})
    # Ablation: score fusion (mean z-score) minus RRF over the same CLAP lists, paired per query.
    for (ds, planner, kind), v in keep.items():
        if kind == "multi-z":
            out["z_vs_rrf"].append({"dataset": ds, "planner": planner, "metric": "mAP" if ds == "esc50" else "MRR",
                                    "diff": boot_ci(v, keep[(ds, planner, "multi-rrf")])})
    # Same weights, fp32 on CPU vs fp16 on GPU, greedy decoding: how often is the plan identical?
    for small in ("qwen0.5b", "qwen1.5b"):
        a, b = plan_file(cache, f"{small}-cpu", "esc50"), plan_file(cache, f"{small}-cuda", "esc50")
        if a.exists() and b.exists():
            pa, pb = (json.loads(f.read_text(encoding="utf-8"))["plans"] for f in (a, b))
            out["plan_failures"][f"esc50 identical plans {small} cpu-fp32 vs cuda-fp16"] = f"{sum(x == y for x, y in zip(pa, pb))}/{len(pa)}"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    write_markdown(out)
    return out


def write_markdown(out: dict) -> None:
    L = ["# Text-only search and the LLM query-rewriting workflow: evaluation", "",
         "Generated by `demo/scripts/eval_text_agent.py eval`. CLAP = laion/clap-htsat-unfused (frozen). "
         "Queries are human-written (ESC-50 class labels; CAPTDURE crowd captions, the dataset's English translations). 95% CIs: percentile "
         f"bootstrap over queries, {N_BOOT} resamples, seed {SEED}; differences are paired vs the raw-query CLAP row.", ""]
    L += ["## ESC-50 zero-shot text-to-audio (50 label queries x 2,000 clips, 40 relevant each)", "",
          "R@K = at least one relevant clip in the top K. File names encode class ids, not words, so file-name "
          "search does not apply here.", "",
          "| variant | planner | mAP [95% CI] | R@1 | R@5 | R@10 | P@10 | nDCG@10 | mAP diff vs raw [95% CI] |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in out["esc50"]:
        L.append(f"| {r['variant']} | {r['planner']} | {r['map']:.3f} [{r['map_ci'][1]:.3f}, {r['map_ci'][2]:.3f}] | "
                 f"{r['recall@1']:.2f} | {r['recall@5']:.2f} | {r['recall@10']:.2f} | {r['p@10']:.3f} | "
                 f"{r['ndcg@10']:.3f} | {fmt_ci(r['map_diff_vs_raw']) if r['planner'] != '-' or r['variant'] != LABEL['clap'] else '-'} |")
    for split, title in (("captdure_full", "CAPTDURE, all 4,902 test captions x 1,044 clips"),
                         ("captdure_sub", f"CAPTDURE, fixed random subset of {N_SUB} captions (every planner)")):
        if not out[split]:
            continue
        L += ["", f"## {title}", "",
              "Exact-target metrics as in `vocalocate-demo benchmark-text` (our local run: runs_real/bench_text_captdure.txt, not in the repo). "
              "CAPTDURE file names (`microwave/microwave_01_008.wav`) name the class, so file-name search can "
              "only find the class, never the exact take.", "",
              "| variant | planner | MRR [95% CI] | R@1 | R@5 | R@10 | fine MRR | nDCG@10 | class R@1 | MRR diff vs raw [95% CI] |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for r in out[split]:
            L.append(f"| {r['variant']} | {r['planner']} | {r['mrr']:.3f} [{r['mrr_ci'][1]:.3f}, {r['mrr_ci'][2]:.3f}] | "
                     f"{r['recall@1']:.3f} | {r['recall@5']:.3f} | {r['recall@10']:.3f} | {r['fine_mrr']:.3f} | "
                     f"{r['ndcg@10']:.3f} | {r['class_recall@1']:.3f} | {fmt_ci(r['mrr_diff_vs_raw'])} |")
    L += ["", "## Ablation: score fusion (mean z-score) vs RRF, same CLAP lists (raw + plan captions)", "",
          "| dataset | planner | metric | z-score minus RRF [95% CI] |", "|---|---|---|---|"]
    L += [f"| {r['dataset']} | {r['planner']} | {r['metric']} | {fmt_ci(r['diff'])} |" for r in out["z_vs_rrf"]]
    L += ["", "Plans that were still invalid after one retry (replaced by the rules plan, as the app does): " +
          ", ".join(f"{k}: {v}" for k, v in out["plan_failures"].items()), ""]
    (OUT / "results.md").write_text("\n".join(L), encoding="utf-8")


# -- latency ---------------------------------------------------------------------------------------
def pct(xs, q):
    return float(np.percentile(xs, q))


def run_latency(planners: list[str], n: int = 30) -> dict:
    """Plan latency one query at a time (as the app calls it), and stage-1 vs refined end to end
    on the CAPTDURE library (1,044 clips) with CLAP on the CPU, the app's default device."""
    import torch

    caps, target, audio, meta, keys, cats = captdure()
    qs = [caps[i] for i in subsample(len(caps))[:n]]
    esc_q = esc50()[3][:n]
    res = {"n_queries": n, "plan": {}, "end_to_end": {}}
    for planner in planners:
        if PLANNERS[planner] is None:
            ms = []
            for q in qs + esc_q:
                t0 = time.perf_counter()
                rules_plan(q)
                ms.append(1000 * (time.perf_counter() - t0))
        else:
            name, device = PLANNERS[planner]
            be = LocalBackend(name, device)
            t0 = time.perf_counter()
            be._load()
            load = time.perf_counter() - t0
            try:
                be.plan("a dog barking", None, 60)  # warm-up (kernels, caches); its plan is not timed
            except ValueError:
                pass
            ms = []
            for q in qs + esc_q:
                t0 = time.perf_counter()
                try:
                    be.plan(q, None, 60)
                except ValueError:
                    pass
                if device == "cuda":
                    torch.cuda.synchronize()
                ms.append(1000 * (time.perf_counter() - t0))
            del be
            if device == "cuda":
                torch.cuda.empty_cache()
        res["plan"][planner] = {"p50_ms": pct(ms, 50), "p95_ms": pct(ms, 95), "mean_ms": statistics.mean(ms),
                                **({"load_s": round(load, 1)} if PLANNERS[planner] else {})}
        print(planner, res["plan"][planner], flush=True)

    torch.set_num_threads(max(1, torch.get_num_threads()))
    model = clap("cpu")
    lex = LexicalIndex([doc_tokens(k) for k in keys])
    n_clips = audio.shape[0]
    model.embed_text(["warm up"])
    stage1, refined = [], []
    for q in qs + esc_q:
        t0 = time.perf_counter()
        v = model.embed_text([q])[0]
        sc = {q: audio @ v}
        rrf([(x["scores"], x["weight"]) for x in rank_lists(lex, lambda t: sc[t], q, None)], n_clips)
        stage1.append(1000 * (time.perf_counter() - t0))
        plan = rules_plan(q)
        t0 = time.perf_counter()
        texts = list(dict.fromkeys([*plan.captions, *[f"the sound of {x}" for x in plan.negative]]))
        sc.update(zip(texts, (audio @ e for e in model.embed_text(texts))))
        rrf([(x["scores"], x["weight"]) for x in rank_lists(lex, lambda t: sc[t], q, plan)], n_clips)
        refined.append(1000 * (time.perf_counter() - t0))
    res["end_to_end"] = {
        "library_clips": n_clips, "clap_device": "cpu",
        "stage1_p50_ms": pct(stage1, 50), "stage1_p95_ms": pct(stage1, 95),
        "refine_retrieval_p50_ms": pct(refined, 50), "refine_retrieval_p95_ms": pct(refined, 95),
        "note": "refined end to end = plan latency of the backend + refine retrieval (captions embedded in one batch)",
    }
    print(res["end_to_end"], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "latency.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    L = ["# Latency", "", f"{n} CAPTDURE captions + {n} ESC-50 labels, one query at a time, after a warm-up call. "
         "CPU: 20-thread laptop CPU; GPU: RTX 3070 Ti Laptop (8 GB), fp16.", "",
         "| planner | p50 ms | p95 ms | model load s | refined end to end p50 ms (plan + retrieval) |", "|---|---|---|---|---|"]
    e = res["end_to_end"]
    for p, r in res["plan"].items():
        L.append(f"| {p} | {r['p50_ms']:.1f} | {r['p95_ms']:.1f} | {r.get('load_s', '-')} | "
                 f"{r['p50_ms'] + e['refine_retrieval_p50_ms']:.0f} |")
    L += ["", f"Stage 1 (instant) end to end on {e['library_clips']} clips, CLAP text encoder on CPU: "
          f"p50 {e['stage1_p50_ms']:.1f} ms, p95 {e['stage1_p95_ms']:.1f} ms. Refine retrieval alone (captions "
          f"embedded + fusion): p50 {e['refine_retrieval_p50_ms']:.1f} ms, p95 {e['refine_retrieval_p95_ms']:.1f} ms.", ""]
    (OUT / "latency.md").write_text("\n".join(L), encoding="utf-8")
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("command", choices=("plans", "eval", "latency"))
    ap.add_argument("--models", default="rules,qwen0.5b-cpu,qwen1.5b-cpu,qwen3b-cuda")
    ap.add_argument("--cache", type=Path, default=ROOT.parent / "vl-agent-eval-cache")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--full", action="store_true", help="plans: also plan all 4,902 CAPTDURE captions")
    ap.add_argument("--esc50", type=Path, default=ESC, help="the ESC-50-master folder (meta/ and audio/)")
    ap.add_argument("--lake", type=Path, default=LAKE, help="a lake with CAPTDURE ingested and CLAP-embedded")
    args = ap.parse_args(argv)
    globals().update(ESC=args.esc50, LAKE=args.lake)
    planners = [m for m in args.models.split(",") if m]
    args.cache.mkdir(parents=True, exist_ok=True)
    if args.command == "plans":
        caps = captdure()[0]
        queries = {"esc50": esc50()[3], "captdure_sub": [caps[i] for i in subsample(len(caps))]}
        for p in planners:
            q = dict(queries)
            if args.full or p == "rules":
                q["captdure_full"] = caps
            make_plans(args.cache, p, q, args.batch)
    elif args.command == "eval":
        run_eval(args.cache, planners)
    else:
        run_latency(planners)


if __name__ == "__main__":
    sys.exit(main())
