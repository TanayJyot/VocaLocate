"""The model promotion gate, offline: a tiny lake (VIS-shaped with hints + QVIM DEV-shaped) and a CNN checkpoint."""

import json
import os
import runpy
import subprocess
import sys

import pytest
import torch
from vocalocate_pipeline.config import PipelineConfig, SplitConfig
from vocalocate_pipeline.flows import run_dataset_flow
from vocalocate_pipeline.sync import SyncResult

from test_recipe import _qvim_dev_dir, _vis_dir
from vocalocate_demo import promote as P
from vocalocate_demo import train as T
from vocalocate_demo.model import DualEncoder


@pytest.fixture(scope="module")
def lake(tmp_path_factory):
    root = tmp_path_factory.mktemp("promote")
    # Split seed 514 gives the VIS fixture validation and test imitations with text hints.
    cfg = PipelineConfig(lake_root=root / "lake", workers=1, splits=SplitConfig(seed=514))
    run_dataset_flow("vis", _vis_dir(root / "VocalImitationSet"), cfg)
    run_dataset_flow("qvim_dev", _qvim_dev_dir(root / "qvim-dev"), cfg)
    return cfg


def _ckpt(path, version="vis-recipe-shared-7"):
    torch.manual_seed(0)
    T.save(DualEncoder(dim=16, width=4, frames=32), path, T.TrainConfig(frames=32, dim=16, width=4, seed=7),
           {"model_version": version, "recipe": {"name": "shared"}, "history": []})
    return path


def _args(lake, ckpt, target, *extra):
    return [str(ckpt), "--lake", str(lake.lake_root), "--target", str(target), "--date", "2026-11-30",
            "--git-commit", "abc123", "--device", "cpu", *extra]


def test_passing_model_is_promoted_with_card_and_tuned_alpha(lake, tmp_path, capsys):
    ckpt, target, record = _ckpt(tmp_path / "cand" / "shared.pt"), tmp_path / "models", tmp_path / "record"
    rc = P.main(_args(lake, ckpt, target, "--threshold", "0", "--trained-on", "vis", "--record-dir", str(record),
                      "--alpha-source", "vis", "--clap-backend", "fake"))
    assert rc == 0 and "PROMOTED" in capsys.readouterr().out
    assert (target / "shared.pt").read_bytes() == ckpt.read_bytes()
    card = json.loads((target / "model_card.json").read_text(encoding="utf-8"))
    assert card["model_version"] == "vis-recipe-shared-7" and card["git_commit"] == "abc123"
    assert card["date"] == "2026-11-30" and card["seed"] == 7 and "device" not in card["training_recipe"]["train"]
    assert card["dataset"] == {"trained_on": "vis", "benchmark": "qvim_dev", "split": "test", "n_queries": 8,
                               "n_candidates": 4}
    assert card["gate"]["passed"] and card["gate"]["comparison"] == "none" and len(card["gate"]["checks"]) == 3
    assert card["fusion"]["tuned"] and card["fusion"]["source"] == "vis"
    fusion = json.loads((target / "fusion.json").read_text(encoding="utf-8"))
    assert fusion["alpha"] == {"shared": card["fusion"]["alpha"]} and fusion["clap"] == "clap:fake"
    assert json.loads((record / "model_card.json").read_text(encoding="utf-8")) == card

    # Promoting the same model again is a tie with the promoted one (it replaces it); other α entries survive.
    fusion["alpha"]["baseline"] = 0.3
    (target / "fusion.json").write_text(json.dumps(fusion), encoding="utf-8")
    assert P.main(_args(lake, ckpt, target, "--threshold", "0")) == 0
    card2 = json.loads((target / "model_card.json").read_text(encoding="utf-8"))
    assert card2["gate"]["comparison"] == "tie" and len(card2["gate"]["checks"]) == 4
    fusion2 = json.loads((target / "fusion.json").read_text(encoding="utf-8"))
    assert fusion2["alpha"] == {"shared": 0.5, "baseline": 0.3} and fusion2["clap"] == "clap:fake"
    assert "no --alpha-source" in fusion2["notes"]["shared"]


def test_failing_model_is_recorded_but_not_copied(lake, tmp_path, capsys):
    ckpt, target, record = _ckpt(tmp_path / "shared.pt"), tmp_path / "models", tmp_path / "record"
    assert P.main(_args(lake, ckpt, target, "--threshold", "1.01", "--record-dir", str(record))) == 1
    assert "NOT PROMOTED" in capsys.readouterr().out and not target.exists()
    card = json.loads((record / "model_card.json").read_text(encoding="utf-8"))
    assert not card["gate"]["passed"] and card["fusion"]["alpha"] == 0.5


def test_worse_than_promoted_model_fails_and_other_cards_are_ignored(lake, tmp_path):
    ckpt, target = _ckpt(tmp_path / "shared.pt"), tmp_path / "models"
    target.mkdir()
    card = {"name": "shared", "model_version": "old", "dataset": {"benchmark": "qvim_dev"}, "metrics": {"mrr": 0.99}}
    (target / "model_card.json").write_text(json.dumps(card), encoding="utf-8")
    record = tmp_path / "record"
    assert P.main(_args(lake, ckpt, target, "--record-dir", str(record))) == 1  # default threshold on QVIM DEV
    gate = json.loads((record / "model_card.json").read_text(encoding="utf-8"))["gate"]
    assert gate["threshold"] == 0.273 and gate["comparison"] == "worse"
    # A card for another benchmark is not comparable: the gate then checks only the threshold.
    (target / "model_card.json").write_text(json.dumps({**card, "dataset": {"benchmark": "qvim_eval"}}), encoding="utf-8")
    assert P.main(_args(lake, ckpt, target, "--threshold", "0")) == 0


def test_alpha_falls_back_when_the_source_has_no_usable_hints(lake, tmp_path, monkeypatch):
    model, tcfg, _ = T.load(_ckpt(tmp_path / "shared.pt"), "cpu")
    no_hints = P.choose_fusion(lake, "shared", model, tcfg, "qvim_dev", None)
    assert no_hints["alpha"] == 0.5 and not no_hints["tuned"] and "no text hints" in no_hints["note"]
    monkeypatch.setattr(P, "run_text_branch", lambda *a: {"clap": "x", "n_queries": {}, "models": {}})
    empty = P.choose_fusion(lake, "shared", model, tcfg, "vis", lambda: None)
    assert empty["alpha"] == 0.5 and "no validation and test" in empty["note"]


def test_decide_rules():
    m = {"n_queries": 10, "mrr": 0.30}
    assert P.decide(m, 0.273, None, "v", "shared.pt")["passed"]
    assert not P.decide(m, 0.273, None, "v", "shared.benchsel.pt")["passed"]
    assert not P.decide(m, 0.273, None, "v-selected-on-qvim_dev", "x.pt")["passed"]
    assert not P.decide({"n_queries": 0, "mrr": 0.0}, 0.0, None, "v", "x.pt")["passed"]
    prev = {"model_version": "p", "metrics": {"mrr": 0.28}}
    assert P.decide(m, 0.0, prev, "v", "x.pt")["comparison"] == "better"
    assert P.decide({**m, "mrr": 0.285}, 0.0, prev, "v", "x.pt")["comparison"] == "tie"
    worse = P.decide({**m, "mrr": 0.26}, 0.0, prev, "v", "x.pt")
    assert worse["comparison"] == "worse" and not worse["passed"]


def test_incomplete_copy_is_an_error(lake, tmp_path, monkeypatch):
    ckpt = _ckpt(tmp_path / "shared.pt")
    real = P.sync
    monkeypatch.setattr(P, "sync", lambda src, dst, only=(), s3=None:
                        real(src, dst, only, s3) if only == [P.CARD, P.FUSION] else SyncResult(copied=1))
    with pytest.raises(RuntimeError, match="copied 1 of 3"):
        P.promote(ckpt, lake, str(tmp_path / "models"), "2026-11-30", threshold=0.0, commit="x", device="cpu")


def test_threshold_is_required_off_qvim_dev(tmp_path):
    with pytest.raises(SystemExit):
        P.main(["x.pt", "--lake", str(tmp_path), "--target", str(tmp_path), "--date", "d", "--on", "vis"])


def test_git_commit(monkeypatch):
    assert P.git_commit("given") == "given"
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 0, "deadbeef\n", ""))
    assert P.git_commit() == "deadbeef"

    def boom(*a, **k):
        raise OSError("no git")

    monkeypatch.setattr(subprocess, "run", boom)
    assert P.git_commit() == "unknown"


def test_module_entry_point(lake, tmp_path, monkeypatch):
    ckpt = _ckpt(tmp_path / "shared.pt")
    monkeypatch.setattr(sys, "argv", ["promote", *_args(lake, ckpt, tmp_path / "models", "--threshold", "0")])
    monkeypatch.delitem(sys.modules, "vocalocate_demo.promote", raising=False)
    with pytest.raises(SystemExit) as e:
        runpy.run_module("vocalocate_demo.promote", run_name="__main__")
    assert e.value.code == 0
    assert os.path.exists(tmp_path / "models" / "shared.pt")
