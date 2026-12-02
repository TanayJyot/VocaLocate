"""Per-query rank files, paired bootstrap CIs and the QVIM significance report (all offline)."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from vocalocate_demo import evaluate, experiment, stats
from vocalocate_demo import train as T
from vocalocate_demo.cli import ALL_RECIPES, main
from vocalocate_demo.data import SFXMeta
from vocalocate_demo.evaluate import score_metrics, target_ranks
from vocalocate_pipeline.config import PipelineConfig


def _ranks(path: Path, columns: dict, n: int = 6, targets=None) -> Path:
    df = pd.DataFrame({"query_id": [f"q{i}" for i in range(n)],
                       "target_id": targets or [f"t{i % 3}" for i in range(n)], **columns})
    df.to_csv(path, index=False)
    return path


def test_target_ranks_count_ties_in_the_targets_favour_and_match_the_metrics():
    sims = np.array([[0.9, 0.5, 0.5], [0.2, 0.2, 0.7], [0.1, 0.3, 0.2]])
    target = np.array([1, 0, 1])
    ranks = target_ranks(sims, target)
    assert ranks.tolist() == [2, 2, 1]
    meta = [SFXMeta("c", frozenset(), None)] * 3
    m = score_metrics(sims, target, meta)
    assert m["mrr"] == pytest.approx(np.mean(1 / ranks))
    assert m["recall@1"] == pytest.approx(stats.per_query(ranks, "recall@1").mean())


def test_per_query_scores_and_unknown_metric():
    np.testing.assert_allclose(stats.per_query([1, 2, 4], "mrr"), [1, 0.5, 0.25])
    np.testing.assert_array_equal(stats.per_query([1, 5, 6], "recall@5"), [1, 1, 0])
    with pytest.raises(ValueError, match="unknown metric"):
        stats.per_query([1], "ndcg@10")


def test_load_ranks_joins_files_on_query_id_and_rejects_mismatches(tmp_path):
    a = _ranks(tmp_path / "a.csv", {"shared@490": [1, 2, 3, 1, 1, 2], "shared@491": [1, 1, 1, 2, 2, 2]})
    # Same queries in another order: the join is on query_id, not on row position.
    b = pd.read_csv(a).iloc[::-1][["query_id", "target_id"]].assign(winners_onnx=[6, 5, 4, 3, 2, 1])
    b.to_csv(tmp_path / "b.csv", index=False)
    df = stats.load_ranks([a, tmp_path / "b.csv"])
    assert df.set_index("query_id").loc["q0", "winners_onnx"] == 1
    assert stats.models(df) == ["shared", "winners_onnx"]
    assert stats.model_columns(df, "shared") == ["shared@490", "shared@491"]
    assert stats.model_columns(df, "shared@491") == ["shared@491"]
    with pytest.raises(KeyError, match="greif"):
        stats.model_columns(df, "greif")
    np.testing.assert_allclose(stats.seed_values(df, "shared", "recall@1"), [0.5, 0.5])

    with pytest.raises(ValueError, match="same queries"):
        stats.load_ranks([a, _ranks(tmp_path / "c.csv", {"x": [1] * 5}, n=5)])
    with pytest.raises(ValueError, match="repeats model columns"):
        stats.load_ranks([a, _ranks(tmp_path / "d.csv", {"shared@490": [1] * 6})])
    with pytest.raises(ValueError, match="different target"):
        stats.load_ranks([a, _ranks(tmp_path / "e.csv", {"y": [1] * 6}, targets=["z"] * 6)])
    with pytest.raises(ValueError, match="no rank files"):
        stats.load_ranks([])


def test_paired_bootstrap_interval_p_value_and_clusters():
    const = stats.paired_bootstrap(np.full(50, 0.1), n_resamples=200)
    assert const["delta"] == pytest.approx(0.1)
    assert const["ci_lo"] == pytest.approx(0.1) and const["ci_hi"] == pytest.approx(0.1)
    assert const["p"] == pytest.approx(1 / 201)

    zero = stats.paired_bootstrap(np.array([1.0, -1.0] * 20), n_resamples=300, chunk=128)
    assert zero["delta"] == 0 and zero["p"] == 1.0 and zero["ci_lo"] < 0 < zero["ci_hi"]

    rng = np.random.default_rng(1)
    diff = rng.normal(0.05, 0.3, 120)
    plain = stats.paired_bootstrap(diff, n_resamples=500, seed=3)
    singletons = stats.paired_bootstrap(diff, clusters=np.arange(120), n_resamples=500, seed=3)
    assert plain == singletons  # one query per cluster is the plain query bootstrap
    # Clustered queries that move together widen the interval.
    clustered = stats.paired_bootstrap(np.repeat(diff[:12], 10), clusters=np.repeat(np.arange(12), 10),
                                       n_resamples=500, seed=3)
    flat = stats.paired_bootstrap(np.repeat(diff[:12], 10), n_resamples=500, seed=3)
    assert clustered["ci_hi"] - clustered["ci_lo"] > flat["ci_hi"] - flat["ci_lo"]


def test_compare_averages_seeds_per_query_and_formats_a_table(tmp_path):
    n = 40
    df = pd.DataFrame({"query_id": [f"q{i}" for i in range(n)], "target_id": [f"t{i % 4}" for i in range(n)],
                       "good@1": [1] * n, "good@2": [1] * (n - 1) + [3], "bad": [2] * n})
    rows = stats.compare(df, "good", "bad", ["mrr", "recall@5"], n_resamples=300)
    mrr, r5 = rows
    assert (mrr["a_seeds"], mrr["b_seeds"], mrr["n_queries"]) == (2, 1, n)
    assert mrr["a_mean"] == pytest.approx(((n - 1) * 1 + (1 + 1 / 3) / 2) / n)
    assert mrr["significant"] and not r5["significant"]
    by_target = stats.compare(df, "good", "bad", ["mrr"], n_resamples=300, by_target=True)
    assert by_target[0]["delta"] == pytest.approx(mrr["delta"])
    text = stats.format_comparison(rows, "good", "bad")
    assert "good (2 seed(s)) - bad (1 seed(s)), 40 paired queries" in text
    assert "<0.001" not in text  # 300 resamples: p >= 1/301
    assert text.count("  *") == 1 and "1.000" in text


def test_parse_per_seed_reads_the_original_table():
    text = ("| seed | variant | kept | dev | eval | bkept | bdev | beval | e | s |\n"
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|\n"
            "| 490 | shared | 9 | 0.291 | 0.341 | 10 | 0.296 | 0.333 | 30 | 23.7 |\n"
            "short | row\n")
    out = stats.parse_per_seed(text)
    assert out[("qvim_dev", "val")] == {"shared@490": 0.291}
    assert out[("qvim_eval", "bench")] == {"shared@490": 0.333}


def _report_inputs(tmp_path: Path) -> tuple[Path, Path]:
    ranks = tmp_path / "ranks"
    ranks.mkdir()
    rng = np.random.default_rng(0)
    n = 30
    tgt = [f"t{i % 5}" for i in range(n)]
    cols = {f"{m}@{s}": rng.integers(1, 4 if m == "shared" else 8, n) for m in ("shared", "greif") for s in (490, 492)}
    _ranks(ranks / "ranks_qvim_eval_val.csv", cols, n, tgt)
    _ranks(ranks / "ranks_qvim_eval_bench.csv", cols, n, tgt)
    _ranks(ranks / "ranks_qvim_eval_onnx.csv", {"winners_onnx": rng.integers(1, 8, n)}, n, tgt)
    # A benchmark with only models that no comparison names, and no ONNX file.
    _ranks(ranks / "ranks_qvim_dev_val.csv", {"random@490": rng.integers(1, 8, n)}, n, tgt)
    original = tmp_path / "per_seed.md"
    shared = stats.per_query(cols["shared@490"], "mrr").mean()
    original.write_text(f"| 490 | shared | 9 | 0.1 | {shared:.3f} | 10 | 0.2 | 0.3 | 30 | 23.7 |\n"
                        "| 491 | metadata | 9 | 0.1 | 0.2 | 10 | 0.2 | 0.3 | 30 | 23.7 |\n", encoding="utf-8")
    return ranks, original


def test_significance_report_writes_tables_with_intervals_and_the_reproduction_check(tmp_path):
    ranks, original = _report_inputs(tmp_path)
    out = tmp_path / "out"
    written = stats.significance_report(ranks, out, original=original, n_resamples=200)
    assert [p.name for p in written] == ["per_seed.csv", "models.csv", "comparisons.csv", "reproduction.csv",
                                         "results.md"]

    comp = pd.read_csv(out / "comparisons.csv")
    assert set(comp.comparison) == {stats.QVIM_COMPARISONS[0][0], stats.QVIM_COMPARISONS[1][0],
                                    stats.QVIM_COMPARISONS[2][0]}
    assert set(comp.benchmark) == {"qvim_eval"} and set(comp.selection) == {"val", "bench"}
    shipped = comp[(comp.a == "shared@492") & (comp.metric == "mrr")].iloc[0]
    assert shipped.a_seeds == 1 and shipped.b == "winners_onnx"

    models = pd.read_csv(out / "models.csv")
    onnx = models[(models.model == "winners_onnx") & (models.selection == "val")].iloc[0]
    assert onnx.n_seeds == 1 and onnx.mrr_std == 0
    repro = pd.read_csv(out / "reproduction.csv")
    assert repro[["benchmark", "selection", "model"]].values.tolist() == [["qvim_eval", "bench", "shared"],
                                                                           ["qvim_eval", "val", "shared"]]
    assert abs(repro["diff"].iloc[1]) <= 0.0005

    md = (out / "results.md").read_text(encoding="utf-8")
    assert "## qvim_dev" in md and "## qvim_eval" in md
    assert "Paired comparisons, epoch kept on validation" in md
    assert "| `winners_onnx` | 1 |" in md
    assert "Reproduction check" in md
    assert md.count("Paired comparisons") == 2  # none for qvim_dev: no compared model is there


def test_significance_report_without_original_or_matching_rows(tmp_path):
    ranks, _ = _report_inputs(tmp_path)
    written = stats.significance_report(ranks, tmp_path / "plain", n_resamples=50)
    assert "reproduction.csv" not in [p.name for p in written]
    other = tmp_path / "other.md"
    other.write_text("| 499 | nothing | 1 | 0.1 | 0.2 | 1 | 0.1 | 0.2 | 30 | 1 |\n", encoding="utf-8")
    stats.significance_report(ranks, tmp_path / "nomatch", original=other, n_resamples=50)
    assert "Reproduction check" not in (tmp_path / "nomatch" / "results.md").read_text(encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="no ranks_"):
        stats.significance_report(tmp_path / "plain", tmp_path / "x")


def test_compare_and_significance_report_commands(tmp_path, capsys):
    ranks, original = _report_inputs(tmp_path)
    assert main(["compare", str(ranks / "ranks_qvim_eval_val.csv"), str(ranks / "ranks_qvim_eval_onnx.csv"),
                 "--a", "shared", "--b", "winners_onnx", "--metrics", "mrr", "--resamples", "100", "--by-target"]) == 0
    assert "shared (2 seed(s)) - winners_onnx (1 seed(s))" in capsys.readouterr().out

    out = tmp_path / "report"
    assert main(["significance-report", str(ranks), "--out", str(out), "--original", str(original),
                 "--resamples", "100"]) == 0
    assert str(out / "results.md") in capsys.readouterr().out


class _Model:
    pass


def test_benchmark_scores_recipe_runs_and_writes_one_rank_file(tmp_path, monkeypatch):
    cfg = PipelineConfig(lake_root=tmp_path / "lake")
    runs = [tmp_path / "recipe-490", tmp_path / "recipe-491"]
    for d in runs:
        d.mkdir()
        (d / "shared.benchsel.pt").write_bytes(b"")
    (runs[0] / "greif.benchsel.pt").write_bytes(b"")  # seed 491 has no greif: skipped
    monkeypatch.setattr(experiment, "load_dataset", Mock(return_value="ds"))
    loaded = []

    def load(path, device):
        loaded.append(Path(path).name)
        seed = int(Path(path).parent.name.split("-")[1])
        return _Model(), SimpleNamespace(seed=seed), {"model_version": f"v-{seed}"}

    monkeypatch.setattr(T, "load", load)
    ranks = pd.DataFrame({"query_id": ["q1", "q2"], "target_id": ["a", "b"], "rank": [1, 3]})
    monkeypatch.setattr(evaluate, "rank_split", Mock(return_value=({"mrr": 0.5, "n_queries": 2}, ranks)))

    out_csv = tmp_path / "out" / "ranks_qvim_eval_bench.csv"
    res = experiment.run_benchmark(cfg, "vimsketch", "qvim_eval", names=("shared", "greif"), device="cpu",
                                   runs=runs, checkpoint="bench", ranks_out=out_csv)
    assert list(res["models"]) == ["shared@490", "greif@490", "shared@491"]
    assert set(loaded) == {"shared.benchsel.pt", "greif.benchsel.pt"}
    written = pd.read_csv(out_csv)
    assert list(written.columns) == ["query_id", "target_id", "shared@490", "greif@490", "shared@491"]
    assert not (cfg.lake_root / "models").exists()  # nothing is written next to the run folders

    # No checkpoint found: no rank file.
    empty = tmp_path / "none.csv"
    experiment.run_benchmark(cfg, "vimsketch", "qvim_eval", names=("metadata",), runs=runs, ranks_out=empty)
    assert not empty.exists()


def test_benchmark_command_passes_models_runs_and_rank_file(tmp_path, monkeypatch, capsys):
    bench = Mock(return_value={"models": {"shared@490": {"mrr": 0.3, "recall@1": 0.2, "recall@5": 0.4,
                                                          "n_queries": 9}}})
    monkeypatch.setattr(experiment, "run_benchmark", bench)
    run = tmp_path / "recipe-490"
    assert main(["--lake", str(tmp_path / "lake"), "benchmark", "--source", "vimsketch", "--on", "qvim_eval",
                 "--runs", str(run), "--checkpoint", "bench", "--models", "shared, greif",
                 "--ranks-out", str(tmp_path / "r.csv")]) == 0
    kw = bench.call_args.kwargs
    assert kw["names"] == ("shared", "greif") and kw["runs"] == [run] and kw["checkpoint"] == "bench"
    assert kw["ranks_out"] == tmp_path / "r.csv"
    assert "shared@490" in capsys.readouterr().out
    assert main(["--lake", str(tmp_path / "lake"), "benchmark", "--runs", str(run)]) == 0
    assert bench.call_args.kwargs["names"] == ALL_RECIPES


def test_onnx_benchmark_writes_ranks_and_report_where_asked(tmp_path, monkeypatch):
    rate = 16_000

    def write(name, sign):
        path = tmp_path / f"{name}.wav"
        sf.write(path, np.full(rate // 100, 0.5 * sign, dtype=np.float32), rate, subtype="FLOAT")
        return str(path)

    refs = pd.DataFrame({"clip_id": ["a", "b"], "clean_path": [write("ra", 1), write("rb", -1)]})
    queries = pd.DataFrame({"imitation_clip_id": ["qb", "qa"], "reference_clip_id": ["b", "a"],
                            "imitation_path": [write("qb", -1), write("qa", 1)]})
    ds = SimpleNamespace(split_pairs=lambda s: queries, split_candidates=lambda s: refs,
                         meta=lambda: {c: SFXMeta(c, frozenset(), c) for c in "ab"})
    monkeypatch.setattr(experiment, "load_dataset", Mock(return_value=ds))
    session = SimpleNamespace(
        get_inputs=lambda: [SimpleNamespace(name="audio", shape=[None, None])],
        get_outputs=lambda: [SimpleNamespace(name="emb")],
        get_providers=lambda: ["CPUExecutionProvider"],
        run=lambda outs, inp: [np.array([[inp["audio"][0, 10] > 0, inp["audio"][0, 10] < 0]], dtype=np.float32)],
    )
    monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace(
        get_available_providers=lambda: ["CPUExecutionProvider"], InferenceSession=Mock(return_value=session)))

    cfg = PipelineConfig(lake_root=tmp_path / "lake")
    out = experiment.run_onnx_benchmark(cfg, tmp_path / "m.onnx", "qvim_eval", sr=rate, label="winners_onnx",
                                        ranks_out=tmp_path / "ranks" / "r.csv", out_dir=tmp_path / "reports")
    assert out["metrics"]["mrr"] == 1.0
    ranks = pd.read_csv(tmp_path / "ranks" / "r.csv")
    assert ranks.to_dict("list") == {"query_id": ["qb", "qa"], "target_id": ["b", "a"], "winners_onnx": [1, 1]}
    report = json.loads((tmp_path / "reports" / "winners_onnx_qvim_eval_16k.json").read_text(encoding="utf-8"))
    assert report["published_mrr"] is None
    assert not (cfg.lake_root / "benchmarks").exists()


def test_load_dataset_rebases_audio_paths_recorded_relative_to_another_folder(tmp_path):
    import duckdb

    from vocalocate_demo.data import load_dataset

    cfg = PipelineConfig(lake_root=tmp_path / "lake")
    cfg.warehouse_path.parent.mkdir(parents=True)
    old = "runs_vim/lake/silver/audio/qvim_eval/ab/{}.wav"  # relative to the folder the ingest ran in
    with duckdb.connect(str(cfg.warehouse_path)) as con:
        con.execute(f"""
            CREATE TABLE v_training_pairs AS SELECT
                'qvim_eval' AS source, 'q' AS imitation_clip_id, 'r' AS reference_clip_id, 'test' AS split,
                'gold/features/q.npy' AS imitation_feature_path, 'gold/features/r.npy' AS reference_feature_path,
                '{old.format("q")}' AS imitation_path, '{old.format("r")}' AS reference_path;
            CREATE TABLE v_sfx_candidates AS SELECT 'qvim_eval' AS source, 'r' AS clip_id, 'reference' AS role,
                'test' AS split, 'gold/features/r.npy' AS feature_path, '{old.format("r")}' AS clean_path;
            CREATE TABLE queries AS SELECT 'qvim_eval' AS source, 'q' AS imitation_clip_id, NULL AS text_hint;
        """)
    ds = load_dataset(cfg, ["qvim_eval"])
    audio = cfg.lake_root / "silver" / "audio" / "qvim_eval" / "ab"
    assert ds.split_pairs("test").imitation_path.tolist() == [str(audio / "q.wav")]
    assert ds.split_candidates("test").clean_path.tolist() == [str(audio / "r.wav")]


def test_recipe_metrics_reads_run_jsons_and_feeds_the_reproduction_check(tmp_path, capsys):
    run = tmp_path / "recipe-490"
    run.mkdir()
    bench = {"qvim_eval": {"n_queries": 30, "mrr": 0.41234, "recall@1": 0.2}}
    (run / "shared.json").write_text(json.dumps({
        "model_version": "vimsketch-recipe-shared-490", "kept_epoch": 9, "benchmark": bench,
        "benchmark_selected_on_benchmark": {"kept_epoch": 12, **bench}}), encoding="utf-8")
    (run / "greif.json").write_text(json.dumps({"model_version": "vimsketch-recipe-greif-490", "kept_epoch": 3,
                                                "benchmark": bench}), encoding="utf-8")
    (run / "results.json").write_text(json.dumps({"models": {}}), encoding="utf-8")
    df = stats.recipe_metrics([run])
    assert df[["model", "selection", "kept_epoch"]].values.tolist() == [["greif", "val", 3], ["shared", "val", 9],
                                                                         ["shared", "bench", 12]]
    assert set(df.seed) == {490} and df.mrr.iloc[0] == 0.41234

    out = tmp_path / "orig" / "metrics.csv"
    assert main(["recipe-metrics", str(run), "--out", str(out)]) == 0
    assert "3 rows" in capsys.readouterr().out
    assert stats.load_original(out) == {("qvim_eval", "val"): {"greif@490": 0.41234, "shared@490": 0.41234},
                                        ("qvim_eval", "bench"): {"shared@490": 0.41234}}

    ranks, _ = _report_inputs(tmp_path)
    stats.significance_report(ranks, tmp_path / "rep", original=out, n_resamples=50)
    md = (tmp_path / "rep" / "results.md").read_text(encoding="utf-8")
    assert "against the original runs (`original/metrics.csv`)" in md
    assert len(pd.read_csv(tmp_path / "rep" / "reproduction.csv")) == 3  # shared val + bench, greif val
