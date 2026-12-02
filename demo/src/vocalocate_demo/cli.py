"""Command-line entry point: `vocalocate-demo <command>`.

    run       everything, on synthetic data: pipeline, baseline, both mining approaches, evaluation, search
    generate  write the synthetic dataset only
    train     baseline + mining + fine-tuning + evaluation on a source already in the lake
    search    index a folder and search it with a recorded imitation
    summarize average results over several seeds
    fetch-models  download the pretrained MobileNetV3 and CLAP weights
    benchmark score trained models on the QVIM DEV set (or any other source's test split)
    benchmark-text  score the CLAP text branch on a captioned held-out set (CAPTDURE)
    benchmark-onnx  score an exported ONNX embedding model (e.g. the QVIM 2025 winner's) on a benchmark
    compare   paired bootstrap confidence interval for the difference between two models (per-query ranks)
    significance-report  the QVIM result tables with confidence intervals, from per-query rank files
    recipe    the QVIM 2025 winning recipe on a source, one run per negative source (A, B, C, controls)
    recipe-text  the text-hint test on saved recipe models
    app       the VocaLocate web app: index folders, record an imitation, search, preview, drag out
    serve     the desktop app's backend, headless, from the per-user data dir (what `vocalocate` starts)
    latency   time the app's search path per stage (p50/p95/p99, cold vs warm, by library size)
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from vocalocate_pipeline.config import load_config

from .mining import MiningConfig
from .train import TrainConfig

MODELS = ("baseline", "random", "retrieval", "metadata")
RECIPE_ORDER = ("greif", "shared", "excluded", "excluded_noaug", "retrieval", "metadata", "random")
# The VimSketch replication: C exactly as the paper samples it, plus our related-sound variant.
VIMSKETCH_ORDER = ("greif", "shared", "excluded_same", "excluded_same_noaug", "excluded", "retrieval", "metadata",
                   "random")
# Same-class negatives on VimSketch + the Fine-grained Vocal Imitation Set (+ the VIS extras).
FINEGRAINED_ORDER = ("shared", "same_class", "same_class_extras", "random")
ALL_RECIPES = ("greif", "shared", "excluded_same", "excluded_same_noaug", "excluded", "excluded_noaug", "retrieval",
               "metadata", "random", "same_class", "same_class_extras")


def _train_args(p: argparse.ArgumentParser) -> None:
    d = TrainConfig()
    p.add_argument("--epochs", type=int, default=d.epochs, help="baseline epochs")
    p.add_argument("--ft-epochs", type=int, default=d.ft_epochs, help="fine-tuning epochs per strategy")
    p.add_argument("--batch-size", type=int, default=d.batch_size)
    p.add_argument("--frames", type=int, default=d.frames, help="log-mel frames per clip (10 ms each)")
    p.add_argument("--device", default="auto", help="auto, cpu, cuda or mps")
    p.add_argument("--seed", type=int, default=d.seed, help="training and mining seed")
    p.add_argument("--encoder", choices=("cnn", "mobilenetv3"), default=d.encoder,
                   help="cnn: small CNN from scratch; mobilenetv3: AudioSet-pretrained EfficientAT mn10_as")
    p.add_argument("--pretrained", default=d.pretrained,
                   help="EfficientAT weights for --encoder mobilenetv3 ('none' = random init)")
    p.add_argument("--lr", type=float, help="baseline learning rate (default: 1e-3 cnn, 3e-4 mobilenetv3)")
    p.add_argument("--ft-lr", type=float, help="fine-tuning learning rate (default: 1e-4 cnn, 5e-5 mobilenetv3)")
    m = MiningConfig()
    p.add_argument("--top-k", type=int, default=m.top_k, help="retrieval-driven: candidates per query")
    p.add_argument("--band", type=float, default=m.band, help="semi-hard band below the positive score")
    p.add_argument("--n-neg", type=int, default=m.n_neg, help="negatives kept per imitation")
    p.add_argument("--sweep", action="store_true", help="tune band / near-duplicate cutoff per strategy on validation")
    _clap_args(p)
    p.add_argument("--text-branch", action="store_true",
                   help="also score text hints with CLAP and fuse them with each voice model (α tuned on validation)")


def _clap_args(p: argparse.ArgumentParser) -> None:
    from .text import DEFAULT_CLAP

    p.add_argument("--clap-model", default=DEFAULT_CLAP, help="Hugging Face CLAP model for the text branch")
    p.add_argument("--clap-backend", choices=("hf", "fake"), default="hf", help="fake: offline stand-in for tests")


def _clap(args):
    from .text import ClapScorer

    return ClapScorer(args.clap_model, device=getattr(args, "device", "auto"), backend=args.clap_backend)


def _configs(args) -> tuple[TrainConfig, MiningConfig]:
    tcfg = TrainConfig(
        epochs=args.epochs, ft_epochs=args.ft_epochs, batch_size=args.batch_size, frames=args.frames,
        device=args.device, seed=args.seed, encoder=args.encoder,
        pretrained=None if str(args.pretrained).lower() == "none" else args.pretrained,
    )
    mobilenet = args.encoder == "mobilenetv3"
    tcfg.lr = args.lr if args.lr is not None else (3e-4 if mobilenet else tcfg.lr)
    tcfg.ft_lr = args.ft_lr if args.ft_lr is not None else (5e-5 if mobilenet else tcfg.ft_lr)
    return tcfg, MiningConfig(top_k=args.top_k, band=args.band, n_neg=args.n_neg, seed=args.seed)


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="vocalocate-demo", description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--config", type=Path, help="pipeline TOML (default: the bundled configs/demo.toml)")
    p.add_argument("--lake", type=Path, help="lake root; overrides the config file")
    p.add_argument("--workers", type=int, help="pipeline worker processes")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="command", required=True)

    r = sub.add_parser("run", help="full demo on synthetic data")
    r.add_argument("--workdir", type=Path, default=Path("demo_out"))
    r.add_argument("--small", action="store_true", help="tiny dataset, for a quick check")
    _train_args(r)

    g = sub.add_parser("generate", help="write the synthetic dataset")
    g.add_argument("--out", type=Path, required=True)
    g.add_argument("--small", action="store_true")

    t = sub.add_parser("train", help="train and compare all models on a source in the lake")
    t.add_argument("--source", default="sfx_meta", help="pipeline source with imitation/reference pairs")
    _train_args(t)

    bm = sub.add_parser("benchmark", help="score trained models on another source's test split, e.g. the QVIM DEV set")
    bm.add_argument("--source", default="sfx_meta", help="the source the models were trained on")
    bm.add_argument("--on", default="qvim_dev", help="benchmark source already in the lake")
    bm.add_argument("--device", default="auto")
    bm.add_argument("--models", help="comma-separated model names (default: baseline,random,retrieval,metadata; "
                                     "with --runs, every recipe name)")
    bm.add_argument("--runs", type=Path, nargs="+",
                    help="recipe-<seed> folders to score instead of lake/models/<source> (models become name@seed)")
    bm.add_argument("--checkpoint", choices=("val", "bench"), default="val",
                    help="with --runs: val = <name>.pt (epoch kept on validation), bench = <name>.benchsel.pt")
    bm.add_argument("--ranks-out", type=Path, help="write every query's target rank to this CSV (for `compare`)")

    bo = sub.add_parser("benchmark-onnx", help="score a waveform-in ONNX embedding model on a benchmark's test split")
    bo.add_argument("--model", type=Path, required=True, help="ONNX file, e.g. thatsoundslikeme's model_v1.onnx")
    bo.add_argument("--on", default="qvim_dev", help="benchmark source already in the lake")
    bo.add_argument("--sample-rate", type=int, default=16_000, help="input rate the model expects")
    bo.add_argument("--label", default="onnx")
    bo.add_argument("--ranks-out", type=Path, help="write every query's target rank to this CSV (for `compare`)")
    bo.add_argument("--out-dir", type=Path, help="folder for the JSON report (default: <lake>/benchmarks)")

    cp = sub.add_parser("compare", help="paired bootstrap CI of the metric difference between two models, per query")
    cp.add_argument("ranks", type=Path, nargs="+", help="per-query rank CSVs from benchmark/benchmark-onnx --ranks-out")
    cp.add_argument("--a", required=True, help="model A: a column name, or a name whose name@seed columns are averaged")
    cp.add_argument("--b", required=True, help="model B (the difference is A - B)")
    cp.add_argument("--metrics", default="mrr,recall@1,recall@5,recall@10")
    cp.add_argument("--resamples", type=int, default=10_000)
    cp.add_argument("--seed", type=int, default=0, help="bootstrap random seed")
    cp.add_argument("--by-target", action="store_true",
                    help="resample target sounds (all of a sound's imitations together) instead of single queries")

    sr = sub.add_parser("significance-report",
                        help="mean ± std over seeds and paired-bootstrap CIs for the QVIM comparisons, from rank CSVs")
    sr.add_argument("ranks_dir", type=Path, help="folder of ranks_<bench>_<val|bench|onnx>.csv files")
    sr.add_argument("--out", type=Path, required=True, help="folder for the markdown and CSV tables")
    sr.add_argument("--original", type=Path,
                    help="original MRRs to check the re-scored ones against: per_seed.md or a recipe-metrics CSV")
    sr.add_argument("--resamples", type=int, default=10_000)
    sr.add_argument("--seed", type=int, default=0, help="bootstrap random seed")

    rm = sub.add_parser("recipe-metrics", help="benchmark metrics of recipe runs (<name>.json files) as one CSV")
    rm.add_argument("runs", type=Path, nargs="+", help="recipe-<seed> folders")
    rm.add_argument("--out", type=Path, required=True, help="CSV to write")

    rp = sub.add_parser("recipe", help="train the QVIM 2025 winning recipe with each negative source, one seed")
    rp.add_argument("--source", default="vis",
                    help="training source, or several joined by '+' (e.g. vimsketch+fgvis+vis_extras)")
    rp.add_argument("--models", default=",".join(RECIPE_ORDER),
                    help="comma-separated recipe names: " + ", ".join(ALL_RECIPES)
                    + f" (VimSketch replication: {','.join(VIMSKETCH_ORDER)};"
                    + f" fine-grained: {','.join(FINEGRAINED_ORDER)})")
    rp.add_argument("--oversample", default="",
                    help="repeat a source's train pairs each epoch, e.g. fgvis=4 (applies to every recipe)")
    rp.add_argument("--no-results-file", action="store_true",
                    help="write only the per-run <name>.json files (for parallel jobs; collect with a later run)")
    rp.add_argument("--preload", action="store_true",
                    help="read every feature file up front, in parallel (for a network volume)")
    rp.add_argument("--recipe-epochs", type=int, help="override the 30 training epochs (e.g. for a smoke test)")
    rp.add_argument("--n-cands", type=int, help="override candidates scored per anchor per step (default 2)")
    rp.add_argument("--no-amp", action="store_true", help="disable mixed precision on CUDA")
    rp.add_argument("--bench", default="qvim_dev", help="also score each model on this source's test split ('' = none)")
    rp.add_argument("--extra-bench", default="",
                    help="comma-separated sources scored only at the end, on both kept checkpoints (e.g. qvim_eval)")
    _train_args(rp)

    rt = sub.add_parser("recipe-text", help="run the text-hint test on saved recipe models (one recipe-<seed> folder each)")
    rt.add_argument("runs", type=Path, nargs="+", help="recipe-<seed> folders holding <name>.pt checkpoints")
    rt.add_argument("--source", default="vis", help="source the models were trained on (its hints and candidates)")
    rt.add_argument("--models", default=",".join(ALL_RECIPES), help="comma-separated recipe names to score")
    rt.add_argument("--device", default="auto")
    _clap_args(rt)

    bt = sub.add_parser("benchmark-text", help="score the CLAP text branch on captions, e.g. CAPTDURE (text-to-audio)")
    bt.add_argument("--on", default="captdure", help="captioned source already in the lake")
    bt.add_argument("--device", default="auto")
    _clap_args(bt)

    fm = sub.add_parser("fetch-models", help="download the pretrained MobileNetV3 (EfficientAT) and CLAP weights")
    fm.add_argument("--pretrained", default=TrainConfig().pretrained, help="EfficientAT model name")
    _clap_args(fm)

    ap = sub.add_parser("app", help="start the VocaLocate web app (record, search, preview, drag out)")
    ap.add_argument("--workdir", type=Path, help="a demo run folder: uses its lake, indexes its library/, offers its queries/")
    ap.add_argument("--source", default="sfx_meta", help="which trained models to use (lake/models/<source>)")
    ap.add_argument("--root", type=Path, action="append", help="library folder to index at start (repeatable)")
    ap.add_argument("--name", default="default", help="library name for --root")
    ap.add_argument("--models", type=Path,
                    help="folder of trained .pt files (default lake/models/<source>); e.g. a recipe run such as "
                         "lake/models/vimsketch/recipe-492, whose shared model is then the default")
    ap.add_argument("--text", action="store_true", help="enable CLAP text hints")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    _clap_args(ap)

    sv = sub.add_parser("serve", help="run the desktop app's backend headless from the data dir (no other flags needed)")
    sv.add_argument("--home", type=Path, help="data dir (default: VOCALOCATE_HOME or the per-user app data dir)")
    sv.add_argument("--port", type=int, help="first port to try (default 8765, else the next free one)")

    sm = sub.add_parser("summarize", help="average several runs' results.json (mean ± std over seeds)")
    sm.add_argument("runs", type=Path, nargs="+", help="workdirs or results.json files")
    sm.add_argument("--out", type=Path, help="also write the table to this file")

    la = sub.add_parser("latency", help="time the app's search path per stage, cold vs warm, at several library sizes")
    la.add_argument("--library", type=Path, action="append", required=True, help="SFX folder to index (repeatable)")
    la.add_argument("--queries", type=Path, required=True, help="folder of imitation recordings (searched recursively)")
    la.add_argument("--n-queries", type=int, default=20, help="how many recordings to cycle through")
    la.add_argument("--model", type=Path, required=True, help="checkpoint named after an app model, e.g. shared.pt")
    la.add_argument("--workdir", type=Path, default=Path("latency_out"),
                    help="scratch lake for the index (use a fresh one for a true first-hint number)")
    la.add_argument("--sizes", default="1000,10000,100000", help="synthetic library sizes (comma-separated)")
    la.add_argument("--repeats", type=int, default=30, help="samples per warm scenario")
    la.add_argument("--size-repeats", type=int, default=10, help="samples per scenario at each synthetic size")
    la.add_argument("-k", type=int, default=10)
    la.add_argument("--device", default="cpu", help="cpu (the desktop default) or cuda")
    la.add_argument("--text", action="store_true", help="also time CLAP text hints")
    la.add_argument("--no-http", action="store_true", help="skip the HTTP round-trip and load scenarios")
    la.add_argument("--concurrency", default="1,4,8", help="concurrent HTTP clients for the load test (comma-separated)")
    la.add_argument("--load-requests", type=int, default=48, help="warm voice searches per concurrency level")
    la.add_argument("--out", type=Path, help="write latency.json and latency.md here")
    _clap_args(la)

    s = sub.add_parser("search", help="search a folder of SFX with a vocal imitation")
    s.add_argument("--root", type=Path, action="append", required=True, help="library folder (repeatable)")
    s.add_argument("--name", default="default", help="library name")
    s.add_argument("--query", type=Path, action="append", required=True, help="imitation WAV (repeatable)")
    s.add_argument("--model", choices=MODELS + ("all",), default="all")
    s.add_argument("--source", default="sfx_meta", help="which trained models to use (lake/models/<source>)")
    s.add_argument("-k", type=int, default=5)
    s.add_argument("--json", action="store_true", help="print JSON instead of a table")
    s.add_argument("--text", help='optional text hint, e.g. "metallic short" (uses CLAP; α from training)')
    s.add_argument("--alpha", type=float, help="voice weight for --text (default: the α tuned on validation)")
    _clap_args(s)
    return p


def _default_config(args) -> Path | None:
    if args.config:
        return args.config
    # In a source checkout, demo/configs/demo.toml is the one developers edit. An installed copy has no
    # such file and uses the bundled one (the settings the checkpoints were trained with).
    here = Path(__file__).resolve().parents[2] / "configs" / "demo.toml"
    if here.exists():
        return here
    packaged = Path(__file__).resolve().parent / "configs" / "demo.toml"
    return packaged if packaged.exists() else None


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "serve":
        from .desktop import serve_main

        return serve_main(args.home, args.port)
    # Reports contain characters like "−" and "Δ"; Windows consoles and redirects default to cp1252.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(asctime)s %(message)s")
    lake = args.lake
    if args.command in ("run", "app", "latency") and lake is None and getattr(args, "workdir", None):
        lake = args.workdir / "lake"
    cfg = load_config(_default_config(args), lake_root=lake, workers=args.workers)

    if args.command == "generate":
        from .synth import generate

        kwargs = dict(recordings_per_category=4, distractors_per_category=1, imitations_per_reference=4)
        print(generate(args.out, **(kwargs if args.small else {})))
    elif args.command == "run":
        from .demo_flow import run_demo

        tcfg, mcfg = _configs(args)
        if args.small and args.epochs == TrainConfig().epochs:
            tcfg.epochs, tcfg.ft_epochs = 6, 3
        clap = _clap(args) if args.text_branch else None
        run_demo(args.workdir, cfg, tcfg, mcfg, small=args.small, sweep=args.sweep, clap=clap)
        print((args.workdir / "report.md").read_text(encoding="utf-8"))
    elif args.command == "train":
        from .experiment import run_experiment
        from .report import write_report

        tcfg, mcfg = _configs(args)
        clap = _clap(args) if args.text_branch else None
        results = run_experiment(cfg, args.source, tcfg, mcfg, sweep=args.sweep, clap=clap)
        out = cfg.lake_root / "models" / args.source / "report.md"
        write_report(results, out)
        print(out.read_text(encoding="utf-8"))
    elif args.command == "app":
        from .app import AppState, serve

        examples = args.workdir / "queries" if args.workdir else None
        state = AppState(cfg, args.source, clap=_clap(args) if args.text else None, examples=examples,
                         models=args.models)
        state.start()  # preload models in the background; boot.state reaches "ready"
        if args.workdir and (args.workdir / "library").is_dir():
            state.add_library("demo", [str(args.workdir / "library")])
        if args.root:
            state.add_library(args.name, [str(r) for r in args.root])
        server = serve(state, args.host, args.port)
        print(f"VocaLocate is running at http://{args.host}:{args.port}  (Ctrl+C to stop)")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
    elif args.command == "benchmark":
        from .experiment import MODEL_NAMES, run_benchmark

        if args.models:
            names = tuple(n.strip() for n in args.models.split(",") if n.strip())
        else:
            names = ALL_RECIPES if args.runs else MODELS
        out = run_benchmark(cfg, args.source, args.on, names=names, device=args.device, runs=args.runs,
                            checkpoint=args.checkpoint, ranks_out=args.ranks_out)
        print(f"Models trained on {args.source}, scored on the {args.on} test split (each imitation ranks every reference)")
        print(f"{'model':<55} {'MRR':>6} {'R@1':>6} {'R@5':>6} {'n':>5}")
        for name, m in out["models"].items():
            print(f"{MODEL_NAMES.get(name, name):<55} {m['mrr']:>6.3f} {m['recall@1']:>6.3f} {m['recall@5']:>6.3f} {m['n_queries']:>5}")
        for label, mrr in out.get("published_mrr", {}).items():
            print(f"{'published: ' + label:<55} {mrr:>6.3f}")
    elif args.command == "benchmark-onnx":
        from .experiment import run_onnx_benchmark

        out = run_onnx_benchmark(cfg, args.model, args.on, sr=args.sample_rate, label=args.label,
                                 ranks_out=args.ranks_out, out_dir=args.out_dir)
        m = out["metrics"]
        print(f"{args.model} ({args.sample_rate} Hz) on the {args.on} test split, {m['n_queries']} queries, "
              f"providers {out['providers']}")
        print(f"MRR {m['mrr']:.3f}  R@1 {m['recall@1']:.3f}  R@5 {m['recall@5']:.3f}  "
              f"fine MRR {m['fine_mrr']:.3f}  nDCG@10 {m['ndcg@10']:.3f}")
        for label, mrr in (out.get("published_mrr") or {}).items():
            print(f"published: {label}: {mrr:.3f}")
    elif args.command == "compare":
        from .stats import compare, format_comparison, load_ranks

        rows = compare(load_ranks(args.ranks), args.a, args.b, [m.strip() for m in args.metrics.split(",")],
                       n_resamples=args.resamples, seed=args.seed, by_target=args.by_target)
        print(format_comparison(rows, args.a, args.b))
    elif args.command == "significance-report":
        from .stats import significance_report

        for path in significance_report(args.ranks_dir, args.out, original=args.original,
                                        n_resamples=args.resamples, seed=args.seed):
            print(path)
    elif args.command == "recipe-metrics":
        from .stats import recipe_metrics

        df = recipe_metrics(args.runs)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(args.out, index=False, lineterminator="\n")
        print(f"{len(df)} rows -> {args.out}")
    elif args.command == "recipe":
        from .recipe import RECIPE_NAMES, run_recipe_suite

        tcfg, _ = _configs(args)
        overrides = {}
        if args.recipe_epochs:
            overrides["epochs"] = args.recipe_epochs
        if args.n_cands:
            overrides["n_cands"] = args.n_cands
        if args.no_amp:
            overrides["amp"] = False
        if args.oversample:
            overrides["oversample"] = args.oversample
        names = [n.strip() for n in args.models.split(",") if n.strip()]
        res = run_recipe_suite(cfg, args.source, tcfg, names, bench=args.bench or None, overrides=overrides,
                               write_results=not args.no_results_file, preload=args.preload,
                               extra_benches=tuple(b.strip() for b in args.extra_bench.split(",") if b.strip()))
        print(f"Recipe runs on {args.source}, seed {tcfg.seed} (test split{', ' + args.bench if args.bench else ''})")
        for name, m in res["models"].items():
            b = m.get("benchmark", {}).get(args.bench, {}).get("mrr") if args.bench else None
            bs = m.get("benchmark_selected_on_benchmark", {})
            test = (f"MRR {m['test']['mrr']:.3f}  fine {m['test']['fine_mrr']:.3f}" if m["test"]["n_queries"]
                    else "no test split")
            print(f"{RECIPE_NAMES[name]:<72} {test}" + (f"  {args.bench} {b:.3f}" if b is not None else "")
                  + f"  kept epoch {m['kept_epoch']}"
                  + (f"  ({args.bench}-selected: epoch {bs['kept_epoch']}, {bs[args.bench]['mrr']:.3f})" if bs else ""))
    elif args.command == "recipe-text":
        import numpy as np

        from .experiment import run_recipe_text_branch
        from .recipe import RECIPE_NAMES

        names = [n.strip() for n in args.models.split(",") if n.strip()]
        res = run_recipe_text_branch(cfg, args.source, args.runs, _clap(args), names, device=args.device)
        rows: dict[str, list[dict]] = {}
        for r in res.values():
            for name, m in r.get("models", {}).items():
                rows.setdefault(name, []).append(m)
        n = next(iter(res.values()))["n_queries"]
        print(f"Text hint on {args.source}, {len(res)} seed(s), {n.get('test', 0)} test imitations with a hint; "
              "test MRR, mean over seeds")
        print(f"{'model':<72} {'voice':>6} {'text':>6} {'both':>6} {'gain':>7}  alpha")
        for name, ms in rows.items():
            mean = {k: float(np.mean([m["test"][k]["mrr"] for m in ms])) for k in ("voice", "text", "fused")}
            print(f"{RECIPE_NAMES.get(name, name):<72} {mean['voice']:>6.3f} {mean['text']:>6.3f} {mean['fused']:>6.3f} "
                  f"{mean['fused'] - mean['voice']:>+7.3f}  {','.join(str(m['alpha']) for m in ms)}")
    elif args.command == "benchmark-text":
        from .experiment import run_text_benchmark

        out = run_text_benchmark(cfg, _clap(args), args.on)
        m, r = out["metrics"], out["random"]
        print(f"CLAP text branch ({out['model_version']}) on {args.on}: {m['n_queries']} captions rank "
              f"{out['n_clips']} clips of {out['n_classes']} classes")
        print(f"{'':<16} {'MRR':>6} {'R@1':>6} {'R@5':>6} {'R@10':>6} {'fine MRR':>9} {'nDCG@10':>8} {'class R@1':>10}")
        print(f"{'CLAP (frozen)':<16} {m['mrr']:>6.3f} {m['recall@1']:>6.3f} {m['recall@5']:>6.3f} {m['recall@10']:>6.3f} "
              f"{m['fine_mrr']:>9.3f} {m['ndcg@10']:>8.3f} {m['class_recall@1']:>10.3f}")
        print(f"{'random ranking':<16} {r['mrr']:>6.3f} {r['recall@1']:>6.3f} {'':>6} {r['recall@10']:>6.3f}")
        print("per class (MRR):", ", ".join(f"{c} {v['mrr']:.3f}" for c, v in out["per_class"].items()))
    elif args.command == "latency":
        from .latency import run_latency, to_markdown, write_results

        exts = {".wav", ".flac", ".mp3", ".ogg", ".aif", ".aiff"}
        found = sorted(p for p in args.queries.rglob("*") if p.suffix.lower() in exts)
        queries = found[:: max(1, len(found) // max(args.n_queries, 1))][: args.n_queries]  # spread over the folders
        res = run_latency(cfg, args.library, queries, args.model, sizes=tuple(int(n) for n in args.sizes.split(",") if n),
                          repeats=args.repeats, size_repeats=args.size_repeats, k=args.k, device=args.device,
                          concurrency=tuple(int(n) for n in args.concurrency.split(",") if n),
                          load_requests=args.load_requests,
                          clap_factory=(lambda: _clap(args)) if args.text else None, http=not args.no_http)
        if args.out:
            write_results(res, args.out)
        print(to_markdown(res))
    elif args.command == "fetch-models":
        import torch

        from .model import MobileNetEncoder
        from .text import ClapScorer

        enc = MobileNetEncoder(pretrained=args.pretrained)
        print(f"MobileNetV3 {args.pretrained}: {sum(p.numel() for p in enc.parameters()) / 1e6:.1f}M parameters, "
              f"embedding {tuple(enc(torch.zeros(1, 128, 256)).shape)}")
        clap = ClapScorer(args.clap_model, backend="hf", device="cpu")
        t = clap.embed_text(["metallic", "a dog barking"])
        print(f"CLAP {args.clap_model}: text embedding {t.shape}, cos(metallic, dog) = {float(t[0] @ t[1]):.3f}")
    elif args.command == "summarize":
        from .summarize import summarize

        text = summarize(args.runs)
        if args.out:
            args.out.write_text(text, encoding="utf-8")
        print(text)
    elif args.command == "search":  # pragma: no branch  (argparse requires a known subcommand, so no else)
        from . import train as T
        from .experiment import model_dir
        from .search import embed_query, index_library, search, text_scores

        names = [n for n in MODELS if n != "random"] if args.model == "all" else [args.model]
        clap = _clap(args) if args.text else None
        fusion_path = model_dir(cfg, args.source) / "fusion.json"
        alphas = json.loads(fusion_path.read_text(encoding="utf-8"))["alpha"] if fusion_path.exists() else {}
        report, scanned = {}, False
        for name in names:
            ckpt_path = model_dir(cfg, args.source) / f"{name}.pt"
            if not ckpt_path.exists():
                raise SystemExit(f"no trained model at {ckpt_path}; run `vocalocate-demo run` or `train` first")
            model, tcfg, ckpt = T.load(ckpt_path)
            idx = index_library(cfg, args.root, args.name, model, tcfg, ckpt["model_version"], scan=not scanned)
            scanned = True
            text = text_scores(cfg, args.name, idx, args.text, clap) if clap else None
            alpha = args.alpha if args.alpha is not None else alphas.get(name, 0.5)
            report[name] = {
                str(q): search(idx, embed_query(q, model, tcfg, cfg), args.k, text=text, alpha=alpha)
                for q in args.query
            }
        if args.json:
            print(json.dumps(report, indent=2))
        else:
            for q in args.query:
                print(f"\nQuery: {q}" + (f'  + text "{args.text}"' if args.text else ""))
                for name in names:
                    print(f"  [{name}]")
                    for hit in report[name][str(q)]:
                        print(f"    {hit['rank']}. {hit['score']:.3f}  {hit['path']}  ({hit['project'] or '-'})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
