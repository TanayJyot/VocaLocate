"""Error bars for the retrieval benchmarks: paired bootstrap confidence intervals over queries.

The inputs are per-query rank files written by `vocalocate-demo benchmark --ranks-out` and
`benchmark-onnx --ranks-out`: one row per query (query_id, target_id) and one column per model
holding the rank of the query's target (1 = top). A model trained with several seeds has one
column per seed, named <model>@<seed>.

MRR and Recall@K are means over queries of a per-query score (1/rank, rank <= K), so the
difference between two models on the same queries is the mean of per-query differences. The
paired bootstrap resamples queries with replacement (10,000 times, fixed seed) and reads the 95%
interval off the 2.5th and 97.5th percentiles of the resampled mean difference.

Seed-aware version: a model with several seed columns is first averaged over its seeds per query,
then queries are resampled. The interval therefore covers query sampling, given these trained
seeds; the spread between seeds is reported separately as mean ± std (population std, as in
`summarize`). With `by_target` the resampling unit is the target sound (all of its imitations
together) instead of the single query, since the ~1,000 queries of a QVIM set share ~100 targets.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

METRICS = ("mrr", "recall@1", "recall@5", "recall@10")

# The comparisons asked of the QVIM results (difference = A - B). Names without "@" average the seeds.
QVIM_COMPARISONS = (
    ("shared encoder vs two towers (Greif et al.)", "shared", "greif"),
    ("shared vs the winners' released model (ONNX)", "shared", "winners_onnx"),
    ("the app's checkpoint (shared, seed 492) vs the winners' ONNX", "shared@492", "winners_onnx"),
    ("our rebuild of the winners' method (C, paper-exact) vs their ONNX", "excluded_same", "winners_onnx"),
    ("C, paper-exact (excluded_same) vs shared", "excluded_same", "shared"),
    ("C, related-sound variant (excluded) vs shared", "excluded", "shared"),
    ("A, retrieval-driven (re-mined) vs shared", "retrieval", "shared"),
    ("B, metadata-guided vs shared", "metadata", "shared"),
    ("random-negative control vs shared", "random", "shared"),
    ("augmentation: C vs C without augmentation", "excluded_same", "excluded_same_noaug"),
)
SELECTIONS = {"val": "epoch kept on validation", "bench": "epoch kept on QVIM DEV (winners' protocol)"}
# Columns of the original per_seed.md (runs_vim) holding each benchmark's MRR, by checkpoint selection.
ORIGINAL_COLUMNS = {("qvim_dev", "val"): 3, ("qvim_eval", "val"): 4, ("qvim_dev", "bench"): 6, ("qvim_eval", "bench"): 7}


def load_ranks(paths: list[Path]) -> pd.DataFrame:
    """Join rank files on query_id. Every file must hold the same queries with the same targets."""
    out = None
    for path in paths:
        df = pd.read_csv(path, dtype={"query_id": str, "target_id": str})
        if out is None:
            out = df
            continue
        if set(df.query_id) != set(out.query_id):
            raise ValueError(f"{path} does not hold the same queries as {paths[0]}")
        clash = (set(df.columns) & set(out.columns)) - {"query_id", "target_id"}
        if clash:
            raise ValueError(f"{path} repeats model columns {sorted(clash)}")
        out = out.merge(df, on="query_id", suffixes=("", "_other"))
        if (out.target_id != out.target_id_other).any():
            raise ValueError(f"{path} gives some queries a different target")
        out = out.drop(columns="target_id_other")
    if out is None:
        raise ValueError("no rank files given")
    return out


def model_columns(df: pd.DataFrame, name: str) -> list[str]:
    """The rank columns of a model: the column `name` itself, else every `name@<seed>` column."""
    if name in df.columns:
        return [name]
    cols = [c for c in df.columns if c.startswith(f"{name}@")]
    if not cols:
        raise KeyError(f"no rank column for {name!r}")
    return cols


def models(df: pd.DataFrame) -> list[str]:
    """Model names in column order, seeds folded together."""
    out: list[str] = []
    for c in df.columns[2:]:
        name = c.split("@")[0]
        if name not in out:
            out.append(name)
    return out


def per_query(ranks: np.ndarray, metric: str) -> np.ndarray:
    """Per-query score whose mean is the metric: 1/rank for MRR, rank <= K for recall@K."""
    ranks = np.asarray(ranks, dtype=float)
    if metric == "mrr":
        return 1.0 / ranks
    match = re.fullmatch(r"recall@(\d+)", metric)
    if not match:
        raise ValueError(f"unknown metric {metric!r}; use mrr or recall@K")
    return (ranks <= int(match.group(1))).astype(float)


def seed_values(df: pd.DataFrame, name: str, metric: str) -> np.ndarray:
    """The metric of each seed column of a model."""
    return np.array([per_query(df[c].to_numpy(), metric).mean() for c in model_columns(df, name)])


def paired_bootstrap(diff: np.ndarray, clusters: np.ndarray | None = None, n_resamples: int = 10_000,
                     seed: int = 0, chunk: int = 500) -> dict[str, float]:
    """95% percentile interval and two-sided p-value for the mean of per-query differences.

    Resamples queries with replacement, or whole clusters (e.g. all queries of one target) when
    `clusters` is given; the resampled statistic is then the pooled mean over the drawn clusters.
    p is the share of resampled means at least as far from the observed mean as the observed mean
    is from zero (the bootstrap distribution shifted to the null), with the usual +1 correction.
    """
    diff = np.asarray(diff, dtype=float)
    codes = np.arange(len(diff)) if clusters is None else np.unique(clusters, return_inverse=True)[1]
    sums = np.bincount(codes, weights=diff)
    counts = np.bincount(codes).astype(float)
    k = len(sums)
    rng = np.random.default_rng(seed)
    stats = np.empty(n_resamples)
    for start in range(0, n_resamples, chunk):
        idx = rng.integers(0, k, size=(min(chunk, n_resamples - start), k))
        stats[start : start + len(idx)] = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
    delta = float(diff.mean())
    lo, hi = np.percentile(stats, [2.5, 97.5])
    p = (1 + int(np.sum(np.abs(stats - delta) >= abs(delta)))) / (n_resamples + 1)
    return {"delta": delta, "ci_lo": float(lo), "ci_hi": float(hi), "p": float(p)}


def compare(df: pd.DataFrame, a: str, b: str, metrics: list[str] | tuple[str, ...] = METRICS,
            n_resamples: int = 10_000, seed: int = 0, by_target: bool = False) -> list[dict]:
    """A - B per metric: seed means, the seed-averaged difference, and its paired bootstrap CI."""
    cols_a, cols_b = model_columns(df, a), model_columns(df, b)
    clusters = df.target_id.to_numpy() if by_target else None
    rows = []
    for metric in metrics:
        qa = per_query(df[cols_a].to_numpy(), metric).mean(axis=1)
        qb = per_query(df[cols_b].to_numpy(), metric).mean(axis=1)
        res = paired_bootstrap(qa - qb, clusters, n_resamples, seed)
        rows.append({"metric": metric, "a": a, "b": b, "n_queries": len(df), "a_seeds": len(cols_a),
                     "b_seeds": len(cols_b), "a_mean": float(qa.mean()), "b_mean": float(qb.mean()), **res,
                     "significant": bool(res["ci_lo"] > 0 or res["ci_hi"] < 0)})
    return rows


def _signed(x: float) -> str:
    return f"{x:+.3f}"


def _p(p: float) -> str:
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def _ci(row: dict) -> str:
    return f"{_signed(row['delta'])} [{_signed(row['ci_lo'])}, {_signed(row['ci_hi'])}]"


def format_comparison(rows: list[dict], a: str, b: str) -> str:
    """Plain-text table for the `compare` command."""
    first = rows[0]
    lines = [f"{a} ({first['a_seeds']} seed(s)) - {b} ({first['b_seeds']} seed(s)), {first['n_queries']} paired "
             "queries, 95% paired bootstrap CI",
             f"{'metric':<10} {'A':>6} {'B':>6} {'A - B [95% CI]':>26} {'p':>7}"]
    for r in rows:
        lines.append(f"{r['metric']:<10} {r['a_mean']:>6.3f} {r['b_mean']:>6.3f} {_ci(r):>26} {_p(r['p']):>7}"
                     + ("  *" if r["significant"] else ""))
    lines.append("* the interval excludes 0")
    return "\n".join(lines)


def parse_per_seed(text: str) -> dict[tuple[str, str], dict[str, float]]:
    """The original runs' per_seed.md table: {(bench, selection): {"<variant>@<seed>": MRR}}."""
    out: dict[tuple[str, str], dict[str, float]] = {key: {} for key in ORIGINAL_COLUMNS}
    for line in text.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) < 8 or not cells[0].isdigit():
            continue
        for key, col in ORIGINAL_COLUMNS.items():
            out[key][f"{cells[1]}@{cells[0]}"] = float(cells[col])
    return out


def recipe_metrics(run_dirs: list[Path]) -> pd.DataFrame:
    """Full-precision benchmark metrics of recipe runs, from each recipe-<seed>/<name>.json.

    One row per run, benchmark and checkpoint selection ("val" = epoch kept on validation, "bench" =
    epoch kept on the selection benchmark). Other JSON files in the folders (results.json,
    text.json) are skipped.
    """
    rows = []
    for d in map(Path, run_dirs):
        for f in sorted(d.glob("*.json")):
            res = json.loads(f.read_text(encoding="utf-8"))
            if "kept_epoch" not in res or "benchmark" not in res:
                continue
            seed = int(res["model_version"].rsplit("-", 1)[1])
            for sel, key in (("val", "benchmark"), ("bench", "benchmark_selected_on_benchmark")):
                block = res.get(key, {})
                for bench, m in block.items():
                    if bench == "kept_epoch":
                        continue
                    kept = res["kept_epoch"] if sel == "val" else block["kept_epoch"]
                    rows.append({"benchmark": bench, "selection": sel, "model": f.stem, "seed": seed,
                                 "kept_epoch": kept, **m})
    return pd.DataFrame(rows)


def load_original(path: Path) -> dict[tuple[str, str], dict[str, float]]:
    """Original MRRs as {(bench, selection): {"<model>@<seed>": MRR}}, from per_seed.md or a recipe-metrics CSV."""
    path = Path(path)
    if path.suffix != ".csv":
        return parse_per_seed(path.read_text(encoding="utf-8"))
    out: dict[tuple[str, str], dict[str, float]] = {}
    for r in pd.read_csv(path).itertuples():
        out.setdefault((r.benchmark, r.selection), {})[f"{r.model}@{r.seed}"] = float(r.mrr)
    return out


def _mean_std(v: np.ndarray) -> str:
    return f"{v.mean():.3f} ± {v.std():.3f}" if len(v) > 1 else f"{v.mean():.3f}"


def significance_report(ranks_dir: Path, out: Path, original: Path | None = None, n_resamples: int = 10_000,
                        seed: int = 0, comparisons: tuple = QVIM_COMPARISONS) -> list[Path]:
    """Write the QVIM result tables from ranks_<bench>_<val|bench>.csv (+ ranks_<bench>_onnx.csv) files.

    Writes per_seed.csv, models.csv, comparisons.csv, reproduction.csv (with `original`) and
    results.md into `out`; returns their paths.
    """
    ranks_dir, out = Path(ranks_dir), Path(out)
    files = sorted(ranks_dir.glob("ranks_*_*.csv"))
    keys = []
    for f in files:
        bench, sel = f.stem[len("ranks_"):].rsplit("_", 1)
        if sel in SELECTIONS:
            keys.append((bench, sel))
    if not keys:
        raise FileNotFoundError(f"no ranks_<bench>_<val|bench>.csv files in {ranks_dir}")
    orig = load_original(original) if original else None

    seed_rows, model_rows, comp_rows, repro_rows = [], [], [], []
    frames = {}
    for bench, sel in keys:
        paths = [ranks_dir / f"ranks_{bench}_{sel}.csv"]
        if (ranks_dir / f"ranks_{bench}_onnx.csv").exists():
            paths.append(ranks_dir / f"ranks_{bench}_onnx.csv")
        df = frames[(bench, sel)] = load_ranks(paths)
        for col in df.columns[2:]:
            name, _, s = col.partition("@")
            seed_rows.append({"benchmark": bench, "selection": sel, "model": name, "seed": s or None,
                              **{m: float(per_query(df[col].to_numpy(), m).mean()) for m in METRICS}})
            ref = orig.get((bench, sel), {}) if orig is not None else {}
            if col in ref:
                mine = seed_rows[-1]["mrr"]
                repro_rows.append({"benchmark": bench, "selection": sel, "model": name, "seed": s,
                                   "original_mrr": ref[col], "rescored_mrr": mine, "diff": mine - ref[col]})
        for name in models(df):
            row = {"benchmark": bench, "selection": sel, "model": name, "n_seeds": len(model_columns(df, name)),
                   "n_queries": len(df)}
            for m in METRICS:
                v = seed_values(df, name, m)
                row[f"{m}_mean"], row[f"{m}_std"] = float(v.mean()), float(v.std())
            model_rows.append(row)
        for label, a, b in comparisons:
            try:
                q = compare(df, a, b, METRICS, n_resamples, seed)
                t = compare(df, a, b, METRICS, n_resamples, seed, by_target=True)
            except KeyError:
                continue
            for rq, rt in zip(q, t):
                comp_rows.append({"benchmark": bench, "selection": sel, "comparison": label, **rq,
                                  "target_ci_lo": rt["ci_lo"], "target_ci_hi": rt["ci_hi"], "target_p": rt["p"],
                                  "target_significant": rt["significant"]})

    out.mkdir(parents=True, exist_ok=True)
    written = []
    tables = {"per_seed.csv": seed_rows, "models.csv": model_rows, "comparisons.csv": comp_rows}
    if orig is not None:
        tables["reproduction.csv"] = repro_rows
    for fname, rows in tables.items():
        pd.DataFrame(rows).to_csv(out / fname, index=False, float_format="%.6f", lineterminator="\n")
        written.append(out / fname)
    (out / "results.md").write_text(_markdown(frames, comp_rows, repro_rows, n_resamples, seed,
                                              Path(original).name if original else ""), encoding="utf-8")
    written.append(out / "results.md")
    return written


def _markdown(frames: dict, comp_rows: list[dict], repro_rows: list[dict], n_resamples: int, seed: int,
              original: str) -> str:
    lines = [
        "# QVIM DEV and EVAL: re-scored results with confidence intervals",
        "",
        "Generated by `vocalocate-demo significance-report` from the per-query rank files in `ranks/`.",
        "",
        "* Mean ± std over seeds (population std, as in `summarize`); n = seeds trained per model.",
        f"* Differences are A - B, averaged over seeds per query, with a 95% paired bootstrap interval "
        f"({n_resamples:,} resamples of the queries, seed {seed}). \"by target\" resamples target sounds "
        "(every imitation of a sound together) instead, which allows for queries of one sound being correlated.",
        "* **bold** = the query-level interval excludes 0. Intervals are not corrected for the number of "
        "comparisons, and they cover query sampling given these trained seeds, not retraining.",
        "",
    ]
    benches = sorted({b for b, _ in frames})
    for bench in benches:
        sels = [s for s in SELECTIONS if (bench, s) in frames]
        lines += [f"## {bench}", ""]
        for sel in sels:
            df = frames[(bench, sel)]
            lines += [f"### Models, {SELECTIONS[sel]} ({len(df)} queries)", "",
                      "| model | n | MRR | R@1 | R@5 | R@10 |", "| --- | ---: | ---: | ---: | ---: | ---: |"]
            for name in models(df):
                cells = [_mean_std(seed_values(df, name, m)) for m in METRICS]
                lines.append(f"| `{name}` | {len(model_columns(df, name))} | " + " | ".join(cells) + " |")
            lines.append("")
            rows = [r for r in comp_rows if r["benchmark"] == bench and r["selection"] == sel]
            if rows:
                lines += [f"### Paired comparisons, {SELECTIONS[sel]}", "",
                          "| A - B | Δ MRR [95% CI] | p | by target | Δ R@1 [95% CI] | Δ R@5 [95% CI] |",
                          "| --- | ---: | ---: | ---: | ---: | ---: |"]
                by = {(r["comparison"], r["metric"]): r for r in rows}
                for label in dict.fromkeys(r["comparison"] for r in rows):
                    mrr, r1, r5 = by[(label, "mrr")], by[(label, "recall@1")], by[(label, "recall@5")]

                    def cell(r: dict) -> str:
                        return f"**{_ci(r)}**" if r["significant"] else _ci(r)

                    target = f"[{_signed(mrr['target_ci_lo'])}, {_signed(mrr['target_ci_hi'])}]"
                    lines.append(f"| {label} (`{mrr['a']}` - `{mrr['b']}`) | {cell(mrr)} | {_p(mrr['p'])} | {target} | "
                                 f"{cell(r1)} | {cell(r5)} |")
                lines.append("")
    if repro_rows:
        lines += [f"## Reproduction check against the original runs (`original/{original}`)", "",
                  "MRR, mean over seeds. A per_seed.md reference is rounded to 3 decimals (differences up to "
                  "±0.0005 are rounding alone); a recipe-metrics CSV is full precision.", "",
                  "| benchmark | selection | model | original mean | re-scored mean | difference | max abs per-seed diff |",
                  "| --- | --- | --- | ---: | ---: | ---: | ---: |"]
        frame = pd.DataFrame(repro_rows)
        for (bench, sel, name), g in frame.groupby(["benchmark", "selection", "model"], sort=False):
            lines.append(f"| {bench} | {sel} | `{name}` | {g.original_mrr.mean():.4f} | {g.rescored_mrr.mean():.4f} | "
                         f"{g['diff'].mean():+.4f} | {g['diff'].abs().max():.4f} |")
        lines.append("")
    return "\n".join(lines)
