"""Summarize the fusion_calibration (#76) QVIM runs across seeds.

Reads results/fusion_calibration_qvim/runs/seed-*/<hint>_{validation,evaluation}.json written by
scripts/run_qvim_calibration.sh, removes machine-specific path prefixes from them (--scrub), and
writes summary.json and results.md beside them.

    python scripts/summarize_qvim_calibration.py --dir results/fusion_calibration_qvim \
        [--scrub C:\\Users\\me=<HOME> ...]
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

CONDITIONS = ("class", "class_filename", "acoustic", "literal_acoustic", "combined")
METHODS = ("voice_only", "text_only", "equal_weight", "selected")
METRICS = ("mrr", "recall@1", "recall@10", "category_precision@20", "top1_category_accuracy", "within_category_mrr")
DIFFS = ("selected_minus_voice_only", "selected_minus_text_only", "selected_minus_equal_weight")


def scrub(path: Path, pairs: list[tuple[str, str]]) -> dict:
    """Replace absolute path prefixes (in their JSON-escaped and '/' forms) and reload the report."""
    text = path.read_text(encoding="utf-8")
    for old, new in pairs:
        for form in (json.dumps(old)[1:-1], old.replace("\\", "/")):
            text = text.replace(form, new)
    path.write_text(text, encoding="utf-8")
    return json.loads(text)


def mean(xs: list[float]) -> float:
    return float(statistics.fmean(xs))


def summarize(root: Path, pairs: list[tuple[str, str]]) -> dict:
    seeds = sorted(p.name for p in (root / "runs").glob("seed-*"))
    out = {"seeds": seeds, "conditions": {}}
    for cond in CONDITIONS:
        vals, evs = [], []
        for seed in seeds:
            v, e = root / "runs" / seed / f"{cond}_validation.json", root / "runs" / seed / f"{cond}_evaluation.json"
            if v.is_file() and e.is_file():
                vals.append(scrub(v, pairs))
                evs.append(scrub(e, pairs))
        if not evs:
            continue
        methods = {m: {k: mean([(ev["selected"] if m == "selected" else ev["baselines"][m])[k] for ev in evs])
                       for k in METRICS} for m in METHODS}
        diffs = {}
        for d in DIFFS:
            per_seed = {k: [ev["paired_group_bootstrap_95ci"][d][k] for ev in evs] for k in ("mrr", "within_category_mrr", "category_precision@20")}
            diffs[d] = {k: {"mean_difference": mean([x["mean_difference"] for x in xs]),
                            "seeds_ci_above_0": sum(x["ci95_low"] > 0 for x in xs),
                            "seeds_ci_below_0": sum(x["ci95_high"] < 0 for x in xs),
                            "per_seed": xs} for k, xs in per_seed.items()}
        out["conditions"][cond] = {
            "alpha_per_seed": [v["selected_alpha"] for v in vals],
            "dev_mrr_selected": mean([v["diagnostics"]["selected"]["mrr"] for v in vals]),
            "eval_n_queries": evs[0]["n_queries_scored"], "eval_n_candidates": evs[0]["n_candidates"],
            "eval": methods, "eval_differences": diffs,
        }
    return out


def markdown(s: dict) -> str:
    n = len(s["seeds"])
    f = lambda x: f"{x:.3f}"
    sig = lambda d: f"{d['mean_difference']:+.3f} ({d['seeds_ci_above_0']}/{n})" if d["mean_difference"] >= 0 else \
        f"{d['mean_difference']:+.3f} ({d['seeds_ci_below_0']}/{n} below 0)"
    first = next(iter(s["conditions"].values()))
    lines = [f"# fusion_calibration (#76) on QVIM: α chosen on DEV, reported on EVAL",
             "",
             f"Shared VimSketch model, seeds {', '.join(x.removeprefix('seed-') for x in s['seeds'])}; each seed is "
             f"calibrated on its own and the table averages them. EVAL: {first['eval_n_queries']} imitations, "
             f"{first['eval_n_candidates']} reference sounds. α grid step 0.01.",
             "",
             "## Exact-recording MRR on EVAL",
             "",
             "| Hint | α per seed (DEV) | Voice | Text | α = 0.5 | Selected α | Selected − voice | Selected − text |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for cond, c in s["conditions"].items():
        e, d = c["eval"], c["eval_differences"]
        row = (f"| `{cond}` | {', '.join(f'{a:.2f}' for a in c['alpha_per_seed'])} | {f(e['voice_only']['mrr'])} | "
               f"{f(e['text_only']['mrr'])} | {f(e['equal_weight']['mrr'])} | **{f(e['selected']['mrr'])}** | "
               f"{sig(d['selected_minus_voice_only']['mrr'])} | {sig(d['selected_minus_text_only']['mrr'])} |")
        lines.append(row)
    lines += ["",
              f"Differences are the mean over seeds of #76's paired bootstrap (resampling whole target sounds); "
              f"(k/{n}) counts the seeds whose 95% interval lies above 0.",
              "",
              "## What each branch contributes (EVAL, #76's diagnostics)",
              "",
              "Category precision@20: share of the 20 shown results in the target's QVIM class. Within-category "
              "MRR: rank of the exact recording among the sounds of its own class.",
              "",
              "| Hint | Cat. prec@20 voice / text / selected | Top-1 category voice / text / selected | Within-cat MRR voice / text / selected | Within-cat: selected − text |",
              "| --- | --- | --- | --- | ---: |"]
    for cond, c in s["conditions"].items():
        e, d = c["eval"], c["eval_differences"]
        trio = lambda k: " / ".join(f(e[m][k]) for m in ("voice_only", "text_only", "selected"))
        lines.append(f"| `{cond}` | {trio('category_precision@20')} | {trio('top1_category_accuracy')} | "
                     f"{trio('within_category_mrr')} | {sig(d['selected_minus_text_only']['within_category_mrr'])} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dir", default="results/fusion_calibration_qvim")
    ap.add_argument("--scrub", nargs="*", default=[], help="PREFIX=TOKEN pairs replaced in the run reports")
    args = ap.parse_args(argv)
    pairs = [tuple(p.split("=", 1)) for p in args.scrub]
    root = Path(args.dir)
    s = summarize(root, pairs)
    (root / "summary.json").write_text(json.dumps(s, indent=2), encoding="utf-8")
    (root / "results.md").write_text(markdown(s), encoding="utf-8")
    print((root / "results.md").read_text(encoding="utf-8"))
    return s


if __name__ == "__main__":
    main()
