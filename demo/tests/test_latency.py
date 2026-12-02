"""`vocalocate-demo latency`: the benchmark drives the real AppState/HTTP path on a tiny library, offline."""

import io
import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from vocalocate_pipeline.config import PipelineConfig
from vocalocate_demo import latency
from vocalocate_demo import train as T
from vocalocate_demo.cli import main
from vocalocate_demo.model import DualEncoder
from vocalocate_demo.text import ClapScorer


def _model(folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "shared.pt"
    T.save(DualEncoder(dim=16, width=4, frames=64), path, T.TrainConfig(frames=64, device="cpu"),
           {"model_version": "tiny-shared"})
    return path


def _sounds(root: Path, n: int, f0: float = 220.0) -> Path:
    rng = np.random.default_rng(int(f0))
    root.mkdir(parents=True)
    for i in range(n):
        t = np.arange(16_000) / 32_000
        wave = 0.3 * np.sin(2 * np.pi * (f0 + 70 * i) * t) + 0.01 * rng.standard_normal(t.size)
        sf.write(root / f"s{i}.wav", wave.astype(np.float32), 32_000)
    return root


def test_summarize_and_jittered_tile():
    s = latency.summarize([1.0, 2.0, 3.0, 4.0])
    assert (s["n"], s["mean"], s["p50"], s["min"], s["max"]) == (4, 2.5, 2.5, 1.0, 4.0)
    assert s["p95"] == pytest.approx(3.85) and s["p99"] == pytest.approx(3.97)
    x = np.eye(3, dtype=np.float32)
    tiled = latency.jittered_tile(x, 7, np.random.default_rng(0))
    assert tiled.shape == (7, 3) and np.allclose(np.linalg.norm(tiled, axis=1), 1.0, atol=1e-6)
    assert np.argmax(tiled[4]) == 1  # row 4 is a jittered copy of row 1
    assert len({tuple(r) for r in tiled}) == 7  # no exact duplicates, so no ties in top-k


def test_recorder_counts_skipped_stages_as_zero():
    rec = latency._Recorder()
    rec.add("s", 3, {"encode": 2.0, "total": 3.0, "zz_custom": 1.0})
    rec.add("s", 3, {"total": 1.0})
    out = rec.summary()["s"]
    assert out["library_size"] == 3
    assert list(out["stages"]) == ["encode", "total", "zz_custom"]
    assert out["stages"]["encode"]["mean"] == 1.0


def test_run_latency_with_text_and_http(tmp_path):
    cfg = PipelineConfig(lake_root=tmp_path / "lake", workers=1)
    res = latency.run_latency(cfg, [_sounds(tmp_path / "sfx", 6)], sorted(_sounds(tmp_path / "q", 2, 300).glob("*.wav")),
                              _model(tmp_path / "m"), sizes=(4, 9), repeats=2, size_repeats=2, k=3,
                              clap_factory=lambda: ClapScorer(backend="fake"), seed=1,
                              concurrency=(1, 3), load_requests=5)
    meta, sc = res["meta"], res["scenarios"]
    assert meta["library_clips"] == 6 and meta["model_version"] == "tiny-shared" and meta["device"] == "cpu"
    assert not meta["clap_cached_before_first_hint"]
    assert set(meta["synthetic"]) == {"4", "9"}
    assert {"cold voice", "warm voice", "first hint", "new hint", "repeated hint", "HTTP warm voice",
            "HTTP repeated hint", "voice, 4 clips", "new hint, 9 clips", "repeated hint, 9 clips"} <= set(sc)
    assert sc["cold voice"]["stages"]["total"]["n"] == 1 and sc["warm voice"]["stages"]["total"]["n"] == 2
    assert "encode" in sc["warm voice"]["stages"] and "http_round_trip" in sc["HTTP warm voice"]["stages"]
    assert sc["voice, 9 clips"]["library_size"] == 9
    assert set(res["load"]) == {"1", "3"} and res["load"]["3"]["n"] == 5 and res["load"]["3"]["qps"] > 0
    md = latency.to_markdown(res)
    assert "| 3 | 5 |" in md
    assert "| cold voice | 6 | 1 |" in md and "Synthetic 9-clip library" in md
    latency.write_results(res, tmp_path / "out")
    assert json.loads((tmp_path / "out" / "latency.json").read_text())["meta"]["repeats"] == 2
    assert (tmp_path / "out" / "latency.md").read_text(encoding="utf-8") == md


def test_run_latency_voice_only(tmp_path, monkeypatch):
    monkeypatch.setattr(latency, "_git_sha", lambda: None)
    cfg = PipelineConfig(lake_root=tmp_path / "lake", workers=1)
    res = latency.run_latency(cfg, [_sounds(tmp_path / "sfx", 4)], [next(_sounds(tmp_path / "q", 1).glob("*.wav"))],
                              _model(tmp_path / "m"), sizes=(5,), repeats=1, size_repeats=1, http=False)
    assert set(res["scenarios"]) == {"cold voice", "warm voice", "voice, 5 clips"} and "load" not in res
    assert "Load:" not in latency.to_markdown(res)
    assert "clap_load_ms" not in res["meta"] and res["meta"]["git"] is None


def test_run_latency_errors(tmp_path, monkeypatch):
    cfg = PipelineConfig(lake_root=tmp_path / "lake", workers=1)
    with pytest.raises(ValueError, match="no query"):
        latency.run_latency(cfg, [tmp_path], [], _model(tmp_path / "m"))
    gone = tmp_path / "gone"
    with pytest.raises(RuntimeError, match="indexing failed"):
        latency.run_latency(cfg, [gone], [_model(tmp_path / "m")], _model(tmp_path / "m"))


def test_git_sha_without_git(monkeypatch):
    def boom(*a, **k):
        raise OSError("no git")

    monkeypatch.setattr(latency.subprocess, "run", boom)
    assert latency._git_sha() is None


def test_cli_latency(tmp_path, capsys):
    out = tmp_path / "res"
    assert main(["latency", "--workdir", str(tmp_path / "w"), "--library", str(_sounds(tmp_path / "sfx", 4)),
                 "--queries", str(_sounds(tmp_path / "q", 2, 300)), "--n-queries", "1",
                 "--model", str(_model(tmp_path / "m")), "--sizes", "5", "--repeats", "1", "--size-repeats", "1",
                 "--text", "--clap-backend", "fake", "--no-http", "--out", str(out)]) == 0
    assert "| warm voice | 4 | 1 |" in capsys.readouterr().out
    assert (out / "latency.md").exists() and (tmp_path / "w" / "lake" / "models" / "latency" / "shared.pt").exists()
    assert main(["latency", "--workdir", str(tmp_path / "w2"), "--library", str(tmp_path / "sfx"),
                 "--queries", str(tmp_path / "q"), "--model", str(tmp_path / "m" / "shared.pt"), "--sizes", "",
                 "--repeats", "1", "--concurrency", "", "--load-requests", "2"]) == 0


def test_variant_changes_the_bytes_not_the_sound(tmp_path):
    wav = next(_sounds(tmp_path / "q", 1).glob("*.wav")).read_bytes()
    a, b = latency._variant(wav, 0), latency._variant(wav, 1)
    assert len({wav, a, b}) == 3
    x, _ = sf.read(io.BytesIO(a), dtype="float32")
    y, _ = sf.read(io.BytesIO(wav), dtype="float32")
    assert np.abs(x - y).max() == pytest.approx(1e-4, rel=1e-3)
