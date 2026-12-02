"""AppState's latency work: index-time CLAP precompute (warm_text), hints during a precompute, timings, query path set-up."""

import threading
import types

import numpy as np

from vocalocate_pipeline.config import PipelineConfig
from vocalocate_demo import app, search
from vocalocate_demo import text as text_mod
from vocalocate_demo.app import AppState, Library
from vocalocate_demo.model import DualEncoder
from vocalocate_demo.search import ClapAudio, LibraryIndex
from vocalocate_demo.train import TrainConfig


def _index(ids):
    return LibraryIndex(clip_ids=list(ids), paths=[f"/lib/{c}.wav" for c in ids], projects=[None] * len(ids),
                        vectors=np.eye(len(ids), dtype=np.float32), n_embedded=0)


def _state(tmp_path, clap=None):
    return AppState(PipelineConfig(lake_root=tmp_path / "lake", workers=1), "sfx_meta", clap=clap)


def _count_builds(monkeypatch):
    built = []

    def build(cfg, library, idx, clap, lock=None):  # like search.clap_matrix: a built index is left alone
        if idx.clap is not None:
            return idx.clap
        built.append(library)
        idx.clap = ClapAudio(np.ones((len(idx.clip_ids), 2), np.float32), np.arange(len(idx.clip_ids)), "v")
        return idx.clap

    monkeypatch.setattr(app, "_clap_matrix", build)
    return built


def test_warm_text_builds_once_per_clip_list(tmp_path, monkeypatch):
    built = _count_builds(monkeypatch)
    lib = Library("lib", [])
    _state(tmp_path).warm_text(lib)  # no CLAP: nothing to do
    warmed = []
    state = _state(tmp_path, clap=types.SimpleNamespace(warm_up=lambda: warmed.append(1)))
    state.libraries["lib"] = lib
    state.warm_text(lib)  # no index yet
    assert built == [] and warmed == []
    lib.indexes = {"a": _index("xyz"), "b": _index("xyz"), "c": _index("zyx")}
    state.warm_text(lib)
    assert built == ["lib", "lib"] and warmed == [1]  # b shares a's matrix; c lists the clips in another order
    assert lib.indexes["b"].clap is lib.indexes["a"].clap and lib.indexes["c"].clap is not None


def test_warm_text_failure_is_logged_not_raised(tmp_path, monkeypatch, caplog):
    def boom(*a, **k):
        raise OSError("disk gone")

    monkeypatch.setattr(app, "_clap_matrix", boom)
    lib = Library("lib", [], indexes={"a": _index("xy")})
    state = _state(tmp_path, clap=object())
    state.libraries["lib"] = lib
    state.warm_text(lib)
    assert "preparing text hints for lib failed" in caplog.text


def test_reindex_keeps_the_matrix_of_unchanged_clips_and_warms_new_ones(tmp_path, monkeypatch):
    built = _count_builds(monkeypatch)
    state = _state(tmp_path, clap=object())
    state.models["shared"] = (None, None, "v1")
    monkeypatch.setattr(state, "available_models", lambda: ["shared"])
    scans = iter([list("abc"), list("abc"), list("abcd")])
    monkeypatch.setattr(app, "index_library", lambda *a, **k: _index(next(scans)))
    lib = Library("lib", [str(tmp_path)])
    state.libraries["lib"] = lib
    state._index(lib)
    first = lib.indexes["shared"].clap
    assert built == ["lib"] and first is not None
    state._index(lib)  # same clips: the fresh index takes the old matrix, nothing is rebuilt
    assert built == ["lib"] and lib.indexes["shared"].clap is first
    state._index(lib)  # a new clip: rebuilt (only the new clip is CLAP-embedded, via the lake cache)
    assert built == ["lib", "lib"]


def test_clap_load_warms_existing_libraries(tmp_path, monkeypatch):
    built = _count_builds(monkeypatch)
    monkeypatch.setattr(text_mod, "ClapScorer", lambda device: types.SimpleNamespace(version="v"))
    # CI installs demo[dev] without the optional `text` extra; pretend transformers is present.
    find_spec = app.importlib.util.find_spec
    monkeypatch.setattr(app.importlib.util, "find_spec",
                        lambda name, *a: object() if name == "transformers" else find_spec(name, *a))
    state = _state(tmp_path)
    state.libraries["lib"] = Library("lib", [], indexes={"m": _index("ab")})
    state._load_clap()
    assert state.text_state == "ready" and built == ["lib"]


def test_hint_during_a_precompute_answers_voice_only(tmp_path, monkeypatch):
    state = _state(tmp_path, clap=object())
    state.models["shared"] = (None, None, "v1")
    idx = _index("abc")
    state.libraries["lib"] = Library("lib", [], state="ready", indexes={"shared": idx})
    monkeypatch.setattr(app, "embed_query", lambda *a: np.array([0.0, 1.0, 0.0], np.float32))
    monkeypatch.setattr(app, "text_scores", lambda *a, **k: np.array([0.1, 0.2, 0.3], np.float32))
    with search._clap_build:  # a warm_text build is running
        out = state.search("lib", "shared", b"rec", "metallic", 2)
    assert out["text_ignored"].startswith("text hints are still being prepared") and out["alpha"] is None
    assert [h["id"] for h in out["results"]] == [1, 0] and out["results"][0]["voice_score"] == 1.0
    assert {"rank", "annotate", "total"} <= set(out["timings"]) and out["ms"] == round(out["timings"]["total"], 1)
    out = state.search("lib", "shared", b"rec", "metallic", 2)  # build finished: the hint is used
    assert "text_ignored" not in out and out["results"][0]["text_score"] == np.float32(0.2)
    idx.text_score_cache.clear()
    idx.clap = ClapAudio(np.ones((3, 2), np.float32), np.arange(3), "v")
    with search._clap_build:  # another library is building, but this one is ready: hints still work
        assert "text_ignored" not in state.search("lib", "shared", b"rec", "wooden", 2)


def test_prepare_query_path_with_and_without_ort(tmp_path, monkeypatch):
    from vocalocate_demo import ort

    model, tcfg = DualEncoder(dim=16, width=4, frames=64).eval(), TrainConfig(frames=64)
    calls = []
    monkeypatch.setattr(ort, "query_encoder", lambda *a: None)
    app._prepare_query_path(model, tcfg, "v", tmp_path)
    assert model.query_encoder is None
    monkeypatch.setattr(ort, "query_encoder", lambda *a: lambda mel: calls.append(mel.shape))
    app._prepare_query_path(model, tcfg, "v", tmp_path)
    assert calls == [(1, 128, 64)]


def _blocking_builds(monkeypatch):
    """_clap_matrix that blocks until released; returns (started, release, built)."""
    started, release, built = threading.Event(), threading.Event(), []

    def build(cfg, library, idx, clap, lock=None):
        built.append(idx)
        started.set()
        assert release.wait(10)
        idx.clap = ClapAudio(np.ones((len(idx.clip_ids), 2), np.float32), np.arange(len(idx.clip_ids)), "v")
        return idx.clap

    monkeypatch.setattr(app, "_clap_matrix", build)
    return started, release, built


def _two_model_state(tmp_path, monkeypatch, scans):
    state = _state(tmp_path, clap=types.SimpleNamespace(version="v"))
    state.models.update(shared=(None, None, "va"), metadata=(None, None, "vb"))
    monkeypatch.setattr(state, "available_models", lambda: ["shared", "metadata"])
    it = iter(scans)
    monkeypatch.setattr(app, "index_library", lambda *a, **k: _index(next(it)))
    return state


def test_precompute_runs_after_index_lock_is_released(tmp_path, monkeypatch):
    started, release, built = _blocking_builds(monkeypatch)
    # Model b's index lists the clips in another order, so it would need a second build.
    state = _two_model_state(tmp_path, monkeypatch, ["abc", "cba"])
    lib = Library("lib", [str(tmp_path)])
    state.libraries["lib"] = lib
    t = threading.Thread(target=state._index, args=(lib,))
    t.start()
    try:
        assert started.wait(10)
        assert state.index_lock.acquire(timeout=2)  # another library can index during the precompute
        state.index_lock.release()
        state.delete_library("lib")  # deleted mid-precompute: the second build is skipped
    finally:
        release.set()
        t.join(10)
    assert not t.is_alive() and len(built) == 1


def test_precompute_stops_when_the_library_is_reindexed(tmp_path, monkeypatch):
    started, release, built = _blocking_builds(monkeypatch)
    state = _two_model_state(tmp_path, monkeypatch, ["abc", "cba"])
    lib = Library("lib", [str(tmp_path)])
    state.libraries["lib"] = lib
    t = threading.Thread(target=state._index, args=(lib,))
    t.start()
    try:
        assert started.wait(10)
        stale = lib.indexes
        lib.indexes = dict(stale)  # a newer index of the same library was swapped in
    finally:
        release.set()
        t.join(10)
    assert len(built) == 1 and stale["metadata"].clap is None


def test_failed_or_superseded_index_skips_the_precompute(tmp_path, monkeypatch):
    built = _count_builds(monkeypatch)
    state = _two_model_state(tmp_path, monkeypatch, [])
    lib = Library("lib", [str(tmp_path)])
    state.libraries["lib"] = lib
    state._index(lib)  # index_library raises (StopIteration): reported, no precompute
    assert lib.state == "error" and built == []


def test_text_scores_stay_aligned_with_clip_order_after_a_reindex(tmp_path, monkeypatch):
    # End to end with the real clap_matrix and text_scores: each clip's CLAP vector depends on its id, so
    # a matrix (or a score cache) left over from the previous clip order would put scores on the wrong clips.
    vec = {"a": [1.0, 0.0], "b": [0.0, 1.0], "c": [-1.0, 0.0], "d": [0.5, 0.5]}
    paths = {c: f"{c}.wav" for c in vec}
    clap = types.SimpleNamespace(version="v", text_cache={}, embed_text=lambda t: np.array([[1.0, 0.0]], np.float32))
    state = _state(tmp_path, clap=clap)
    state.models["shared"] = (None, None, "vm")
    monkeypatch.setattr(state, "available_models", lambda: ["shared"])
    current = {}
    monkeypatch.setattr(app, "embed_query", lambda *a: np.ones(len(current["ids"]), np.float32))
    scans = iter(["abc", "cab", "dcab"])
    monkeypatch.setattr(app, "index_library", lambda *a, **k: _index(next(scans)))
    monkeypatch.setattr(search.warehouse, "query", lambda cfg, sql: [(c, paths[c]) for c in current["ids"]])
    monkeypatch.setattr(text_mod, "cached_audio_embeddings",
                        lambda cfg, part, ids, p, clap: np.array([vec[c] for c in ids], np.float32))
    monkeypatch.setattr(app, "_clap_matrix", search.clap_matrix)
    monkeypatch.setattr(app, "text_scores", search.text_scores)
    old = {}
    for ids in ("abc", "cab", "dcab"):
        current["ids"] = ids
        lib = state.libraries["lib"] = Library("lib", [str(tmp_path)], indexes=dict(old))  # as add_library
        state._index(lib)
        idx, old = lib.indexes["shared"], lib.indexes
        assert idx.clap is not None and idx.clip_ids == list(ids)
        out = state.search("lib", "shared", ids.encode(), "metal", len(ids))
        for h in out["results"]:
            assert h["text_score"] == vec[idx.clip_ids[h["id"]]][0], ids
