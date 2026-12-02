"""Model promotion gate: score a candidate checkpoint, and copy it to the app's models only if it passes.

    python -m vocalocate_demo.promote CHECKPOINT --lake LAKE --target MODELS --date YYYY-MM-DD

This is the "CD: model serving" step of the MLOps pipeline. It turns the model-choice rule in
demo/README.md ("Choosing the app's model") into a check that runs the same way every time:

1. The checkpoint must be chosen on validation. `<name>.benchsel.pt` files (and any model_version
   "...-selected-on-<benchmark>") kept the epoch that scored best on the benchmark itself, so their
   benchmark score is not a fair test. They are refused.
2. It is scored on the benchmark's test split (QVIM DEV by default) with the evaluation code that
   produced the README's tables (evaluate.evaluate_split). Nothing is trained or tuned on it.
   QVIM EVAL stays untouched for the final report.
3. Its MRR must reach the threshold. The default on QVIM DEV is the challenge's own MobileNetV3
   baseline (0.273, published).
4. If the target already holds a promoted model of the same name scored on the same benchmark
   (its model_card.json), the candidate may not be worse by more than the README's tie margin
   (0.01 MRR, about 1,000 queries). Within the margin it is a tie and passes; breaking a tie on
   practical grounds stays a human decision, as in the README.

A model that passes is copied to the target (a local folder or an s3:// prefix, through the
pipeline's sync helper) as `<name>.pt`, with a `model_card.json` and a `fusion.json` beside it.
The card (and the fusion weights) are also written to --record-dir whether or not it passes, so a
failed gate leaves a record. The exit code is 0 when the model is promoted and 1 when it is not.

fusion.json holds the text-hint weight alpha the app reads. alpha is tuned on a validation split with
text hints (fusion.tune_alpha, via experiment.run_text_branch) when --alpha-source names a source
that has some; otherwise alpha = 0.5 is recorded explicitly with the reason.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict
from pathlib import Path

from vocalocate_pipeline.config import load_config
from vocalocate_pipeline.sync import _resolve, sync

from . import train as T
from .data import load_dataset
from .evaluate import evaluate_split
from .experiment import QVIM_DEV_PUBLISHED, run_text_branch

QVIM_DEV_THRESHOLD = QVIM_DEV_PUBLISHED["QVIM challenge MobileNetV3 baseline (trained on VimSketch)"]
TIE_MARGIN = 0.01  # demo/README.md: a gap under about 0.01 MRR counts as a tie
DEFAULT_ALPHA = 0.5  # what the app uses when a model has no fusion.json entry
CARD, FUSION = "model_card.json", "fusion.json"
METRIC = "mrr"


def git_commit(override: str | None = None) -> str:
    if override:
        return override
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parent,
                             capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def decide(metrics: dict, threshold: float, previous: dict | None, model_version: str,
           checkpoint_name: str, tie_margin: float = TIE_MARGIN) -> dict:
    """The gate's checks on a scored model. `previous` is the current promoted card (same benchmark) or None."""
    score = metrics.get(METRIC, 0.0)
    checks = []
    benchsel = checkpoint_name.endswith(".benchsel.pt") or "-selected-on-" in model_version
    checks.append({"check": "checkpoint chosen on validation, not on the benchmark", "passed": not benchsel,
                   "detail": model_version})
    n = int(metrics.get("n_queries", 0))
    checks.append({"check": "benchmark has queries", "passed": n > 0, "detail": f"{n} queries"})
    checks.append({"check": f"{METRIC} >= threshold", "passed": score >= threshold,
                   "detail": f"{score:.4f} vs {threshold:.4f}"})
    comparison = "none"
    if previous is not None:
        prev = previous["metrics"][METRIC]
        gap = score - prev
        comparison = "better" if gap >= tie_margin else "worse" if gap <= -tie_margin else "tie"
        checks.append({"check": f"not worse than the promoted model by {tie_margin} or more",
                       "passed": comparison != "worse",
                       "detail": f"{score:.4f} vs {prev:.4f} ({previous['model_version']}): {comparison}"})
    return {
        "metric": METRIC,
        "threshold": threshold,
        "tie_margin": tie_margin,
        "previous": None if previous is None else {"model_version": previous["model_version"],
                                                    METRIC: previous["metrics"][METRIC]},
        "comparison": comparison,
        "checks": checks,
        "passed": all(c["passed"] for c in checks),
    }


def choose_fusion(cfg, name: str, model, tcfg, source: str | None, clap_factory) -> dict:
    """alpha for `name`, tuned on `source`'s validation hints when it has any; else 0.5 with the reason."""
    def fallback(why: str) -> dict:
        return {"alpha": DEFAULT_ALPHA, "tuned": False,
                "note": f"{why}; alpha = {DEFAULT_ALPHA} is the app's default, recorded explicitly"}

    if not source:
        return fallback("no --alpha-source given (no validation split with text hints to tune on)")
    ds = load_dataset(cfg, [source])
    if not ds.hints:
        return fallback(f"source '{source}' has no text hints in the warehouse, so alpha cannot be tuned")
    res = run_text_branch(cfg, source, ds, {name: model}, tcfg, clap_factory())
    hit = res["models"].get(name)
    if hit is None:
        return fallback(f"source '{source}' has no validation and test imitations with hints")
    return {"alpha": hit["alpha"], "tuned": True, "clap": res["clap"], "source": source,
            "n_queries": res["n_queries"], "val_curve": hit["val_curve"],
            "test_mrr": {k: v["mrr"] for k, v in hit["test"].items()},
            "note": f"alpha chosen by validation MRR on '{source}' (fusion.tune_alpha); test scored once"}


def _set_newer(staged: Path, fs, remote: str) -> None:
    """Give a staged file an mtime past the target's copy, so sync() replaces it (it skips older sources)."""
    info = fs.get_file_info(remote)
    now = time.time_ns()
    if info.mtime_ns is not None:
        now = max(now, info.mtime_ns + 2_000_000_000)
    os.utime(staged, ns=(now, now))


def promote(checkpoint: Path, cfg, target: str, date: str, bench: str = "qvim_dev",
            threshold: float = QVIM_DEV_THRESHOLD, name: str | None = None, trained_on: str | None = None,
            record_dir: Path | None = None, alpha_source: str | None = None, clap_factory=None,
            device: str = "auto", commit: str | None = None, s3=None) -> dict:
    """Score `checkpoint` on `bench`, gate it, and copy it to `target` if it passes. Returns the model card."""
    checkpoint = Path(checkpoint)
    name = name or checkpoint.name.split(".")[0]
    model, tcfg, ckpt = T.load(checkpoint, device)
    version = ckpt.get("model_version", checkpoint.stem)
    metrics = evaluate_split(model, load_dataset(cfg, [bench]), "test", tcfg)

    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        sync(target, stage, only=[CARD, FUSION], s3=s3)  # the currently promoted card and alpha, if any
        old = json.loads((stage / CARD).read_text(encoding="utf-8")) if (stage / CARD).exists() else None
        same = old is not None and old.get("name") == name and old.get("dataset", {}).get("benchmark") == bench
        gate = decide(metrics, threshold, old if same else None, version, checkpoint.name)
        fusion = choose_fusion(cfg, name, model, tcfg, alpha_source, clap_factory)
        train = {k: v for k, v in asdict(tcfg).items() if k != "device"}
        card = {
            "name": name,
            "model_version": version,
            "checkpoint": {"file": f"{name}.pt", "source_file": checkpoint.name, "sha256": sha256(checkpoint)},
            "git_commit": git_commit(commit),
            "date": date,
            "seed": train.get("seed"),
            "training_recipe": {"recipe": ckpt.get("recipe"), "train": train},
            "dataset": {"trained_on": trained_on, "benchmark": bench, "split": "test",
                        "n_queries": metrics.get("n_queries", 0), "n_candidates": metrics.get("n_candidates", 0)},
            "metrics": metrics,
            "gate": gate,
            "fusion": fusion,
        }
        alphas = json.loads((stage / FUSION).read_text(encoding="utf-8")) if (stage / FUSION).exists() else {}
        fusion_file = {**alphas, "alpha": {**alphas.get("alpha", {}), name: fusion["alpha"]},
                       "notes": {**alphas.get("notes", {}), name: fusion["note"]}}
        if "clap" in fusion:
            fusion_file["clap"] = fusion["clap"]
        if record_dir is not None:
            record_dir.mkdir(parents=True, exist_ok=True)
            (record_dir / CARD).write_text(json.dumps(card, indent=2) + "\n", encoding="utf-8")
            (record_dir / FUSION).write_text(json.dumps(fusion_file, indent=2) + "\n", encoding="utf-8")
        if not gate["passed"]:
            return card
        fs, base, _ = _resolve(target, s3)
        shutil.copyfile(checkpoint, stage / f"{name}.pt")
        (stage / CARD).write_text(json.dumps(card, indent=2) + "\n", encoding="utf-8")
        (stage / FUSION).write_text(json.dumps(fusion_file, indent=2) + "\n", encoding="utf-8")
        files = [f"{name}.pt", CARD, FUSION]
        for f in files:
            _set_newer(stage / f, fs, f"{base}/{f}")
        copied = sync(stage, target, only=files, s3=s3).copied
        if copied != len(files):
            raise RuntimeError(f"promotion copied {copied} of {len(files)} files to {target}")
    return card


def _parser() -> argparse.ArgumentParser:
    from .cli import _clap_args

    p = argparse.ArgumentParser(prog="python -m vocalocate_demo.promote", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint", type=Path, help="candidate <name>.pt (validation-chosen)")
    p.add_argument("--lake", type=Path, required=True, help="lake whose warehouse holds the benchmark")
    p.add_argument("--config", type=Path, help="pipeline TOML (default: the bundled configs/demo.toml)")
    p.add_argument("--target", required=True, help="models folder to promote into: a local path or s3://bucket/prefix")
    p.add_argument("--date", required=True, help="promotion date written to the card (passed in, for reproducibility)")
    p.add_argument("--on", default="qvim_dev", help="benchmark source already in the lake (scored on its test split)")
    p.add_argument("--threshold", type=float,
                   help=f"minimum {METRIC} (default on qvim_dev: {QVIM_DEV_THRESHOLD}, the challenge baseline)")
    p.add_argument("--name", help="model name in the app (default: the checkpoint's file name, e.g. shared)")
    p.add_argument("--trained-on", help="training source, recorded in the card (e.g. vimsketch)")
    p.add_argument("--record-dir", type=Path, help="also write model_card.json and fusion.json here, pass or fail")
    p.add_argument("--alpha-source", help="source with text hints whose validation split tunes alpha (default: none)")
    p.add_argument("--git-commit", help="commit to record (default: git rev-parse HEAD)")
    p.add_argument("--device", default="auto")
    _clap_args(p)
    return p


def main(argv: list[str] | None = None) -> int:
    from .cli import _clap, _default_config

    p = _parser()
    args = p.parse_args(argv)
    threshold = args.threshold
    if threshold is None:
        if args.on != "qvim_dev":
            p.error("--threshold is required for a benchmark other than qvim_dev")
        threshold = QVIM_DEV_THRESHOLD
    cfg = load_config(_default_config(args), lake_root=args.lake)
    card = promote(args.checkpoint, cfg, args.target, args.date, bench=args.on, threshold=threshold, name=args.name,
                   trained_on=args.trained_on, record_dir=args.record_dir, alpha_source=args.alpha_source,
                   clap_factory=lambda: _clap(args), device=args.device, commit=args.git_commit)
    g = card["gate"]
    print(f"{card['model_version']} on {args.on}: {METRIC} {card['metrics'].get(METRIC, 0.0):.4f} "
          f"({card['dataset']['n_queries']} queries), threshold {g['threshold']:.3f}, "
          f"vs promoted: {g['comparison']}; alpha = {card['fusion']['alpha']} ({'tuned' if card['fusion']['tuned'] else 'default'})")
    for c in g["checks"]:
        print(f"  [{'pass' if c['passed'] else 'FAIL'}] {c['check']}: {c['detail']}")
    print(f"PROMOTED to {args.target}" if g["passed"] else "NOT PROMOTED")
    return 0 if g["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
