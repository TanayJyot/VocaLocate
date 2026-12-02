"""The low-latency query path in search.py: argpartition top-k, in-memory decoding, CLAP matrices and text caches."""

import io
import threading
import types

import numpy as np
import pytest
import soundfile as sf

from vocalocate_pipeline.config import PipelineConfig
from vocalocate_demo import search
from vocalocate_demo import text as text_mod
from vocalocate_demo.model import DualEncoder
from vocalocate_demo.search import ClapAudio, LibraryIndex
from vocalocate_demo.train import TrainConfig


def _index(vectors, ids=None):
    n = len(vectors)
    ids = ids or [f"c{i}" for i in range(n)]
    return LibraryIndex(clip_ids=ids, paths=[f"/lib/{c}.wav" for c in ids], projects=[None] * n,
                        vectors=np.asarray(vectors, np.float32), n_embedded=0)


def _old_search(index, q, k, text=None, alpha=0.5):
    """The search() this replaced (full argsort), kept to pin the new ranking to it."""
    from vocalocate_demo.fusion import fuse

    scores = index.vectors @ q
    if text is not None:
        scores = fuse(scores[None], text[None], alpha)[0]
    return [int(i) for i in np.argsort(-scores, kind="stable")[:k]]


@pytest.mark.parametrize("k", [0, 1, 5, 50, 200])
def test_search_matches_a_full_sort(k):
    rng = np.random.default_rng(k)
    idx = _index(rng.standard_normal((50, 8)))
    q, text = rng.standard_normal(8).astype(np.float32), rng.standard_normal(50).astype(np.float32)
    for t in (None, text):
        hits = search.search(idx, q, k, text=t, alpha=0.3)
        assert [h["id"] for h in hits] == _old_search(idx, q, k, t, 0.3)
        assert [h["rank"] for h in hits] == list(range(1, min(k, 50) + 1))
        for h in hits:
            assert h["path"] == idx.paths[h["id"]] and h["voice_score"] == pytest.approx(float(idx.vectors[h["id"]] @ q), abs=1e-5)


def test_search_ties_rank_by_position_and_empty_index():
    idx = _index(np.ones((6, 2)))
    assert [h["id"] for h in search.search(idx, np.ones(2, np.float32), 3)] == [0, 1, 2]
    assert search.search(_index(np.zeros((0, 2))), np.ones(2, np.float32), 5) == []


def _wav_bytes(sr=44_100, seconds=0.5, silent=False):
    t = np.arange(int(sr * seconds)) / sr
    x = np.zeros_like(t) if silent else 0.4 * np.sin(2 * np.pi * 440 * t)
    buf = io.BytesIO()
    sf.write(buf, np.stack([x, x], 1).astype(np.float32), sr, format="WAV")
    return buf.getvalue()


def test_embed_query_from_bytes_equals_from_file(tmp_path):
    cfg = PipelineConfig(lake_root=tmp_path / "lake", workers=1)
    model, tcfg = DualEncoder(dim=16, width=4, frames=64).eval(), TrainConfig(frames=64)
    data = _wav_bytes()
    (tmp_path / "q.wav").write_bytes(data)
    timings = {}
    from_bytes = search.embed_query(data, model, tcfg, cfg, timings)
    assert np.allclose(from_bytes, search.embed_query(tmp_path / "q.wav", model, tcfg, cfg))
    assert set(timings) == {"decode", "clean", "log_mel", "encode"}
    model.query_encoder = lambda mel: np.full((1, 3), mel.shape[-1], np.float32)  # an attached fast encoder
    assert search.embed_query(data, model, tcfg, cfg).tolist() == [64.0, 64.0, 64.0]
    with pytest.raises(ValueError, match="could not decode"):
        search.embed_query(b"not audio", model, tcfg, cfg)
    with pytest.raises(ValueError, match="rejected by cleaning: silent"):
        search.embed_query(_wav_bytes(silent=True), model, tcfg, cfg)


def test_lap_without_timings():
    assert search.lap(None, "x", 0.0) > 0


# -- CLAP matrices and text caches ---------------------------------------------------------------------------
@pytest.fixture
def fake_lake(monkeypatch):
    """Warehouse rows for clips a and c, and a CLAP cache that counts its calls."""
    calls = []
    monkeypatch.setattr(search.warehouse, "query", lambda cfg, sql: [("a", "a.wav"), ("c", "c.wav")])

    def cached(cfg, part, ids, paths, clap):
        calls.append(ids)
        return np.array([[0.2, 0.0], [0.9, 0.0]][: len(ids)], np.float32)

    monkeypatch.setattr(text_mod, "cached_audio_embeddings", cached)
    return calls


def _clap(version="v1"):
    seen = []

    def embed_text(texts):
        seen.append(texts[0])
        return np.array([[1.0, 0.0]], np.float32) * (1 + len(texts[0]))

    return types.SimpleNamespace(embed_text=embed_text, version=version, text_cache={}, seen=seen)


def test_clap_matrix_is_built_once_per_index_and_clap_version(fake_lake):
    idx = _index(np.zeros((3, 2)), ["a", "b", "c"])
    clap = _clap()
    timings = {}
    s1 = search.text_scores(None, "lib", idx, "boom", clap, timings=timings)
    assert np.allclose(s1, np.array([0.2, 0.2, 0.9]) * 5)  # b (deleted) gets the lowest score
    assert {"warehouse", "clap_audio", "text_embed", "text_score"} <= set(timings)
    search.text_scores(None, "lib", idx, "hiss", clap)
    search.text_scores(None, "lib", idx, "boom", clap)
    assert len(fake_lake) == 1 and clap.seen == ["boom", "hiss"]  # matrix and text embeddings reused
    assert idx.clap.present.tolist() == [0, 2]
    search.text_scores(None, "lib", idx, "boom", _clap("v2"))  # another CLAP: rebuilt
    assert len(fake_lake) == 2


def test_clap_matrix_with_no_clips_left(monkeypatch):
    monkeypatch.setattr(search.warehouse, "query", lambda cfg, sql: [])
    idx = _index(np.zeros((2, 2)))
    assert np.allclose(search.text_scores(None, "lib", idx, "x", _clap()), 0.0)
    assert idx.clap.audio.shape == (0, 0)


def test_clap_matrix_built_by_another_thread_while_waiting(fake_lake, monkeypatch):
    idx = _index(np.zeros((3, 2)), ["a", "b", "c"])
    ready = ClapAudio(np.ones((3, 2), np.float32), np.arange(3), "v1")

    class Lock:  # the other builder finishes just before we get the lock
        def __enter__(self):
            idx.clap = ready

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(search, "_clap_build", Lock())
    assert search.clap_matrix(None, "lib", idx, _clap()) is ready and fake_lake == []


def test_clap_busy_follows_the_build_lock():
    assert not search.clap_busy()
    with search._clap_build:
        assert search.clap_busy()


def test_text_embedding_cache(monkeypatch):
    clap = _clap()
    monkeypatch.setattr(search, "TEXT_CACHE_SIZE", 2)
    for t in ("a", "b", "a", "c", "a"):
        search.text_embedding(clap, t)
    assert clap.seen == ["a", "b", "c", "a"]  # "a" was evicted when "c" arrived
    assert list(clap.text_cache) == ["c", "a"]
    plain = types.SimpleNamespace(embed_text=lambda texts: np.ones((1, 2), np.float32))
    assert search.text_embedding(plain, "x").tolist() == [1.0, 1.0]


def test_clap_scorer_has_a_text_cache():
    clap = text_mod.ClapScorer(backend="fake")
    assert clap.text_cache == {}
    search.text_embedding(clap, "metallic")
    assert set(clap.text_cache) == {"metallic"}


def test_share_clap_only_between_identical_clip_lists():
    mat = ClapAudio(np.ones((2, 2), np.float32), np.arange(2), "v1")
    a, b, c = _index(np.zeros((2, 2))), _index(np.zeros((2, 2))), _index(np.zeros((2, 2)), ["c1", "c0"])
    assert not search.share_clap(None, b)
    assert not search.share_clap(a, b)  # a has no matrix yet
    a.clap = mat
    assert not search.share_clap(a, c)  # same clips, other order
    assert search.share_clap(a, b) and b.clap is mat
    assert not search.share_clap(a, b)  # already has one


def test_query_time_build_waits_for_a_running_build(fake_lake):
    idx = _index(np.zeros((3, 2)), ["a", "b", "c"])
    out = {}
    with search._clap_build:
        t = threading.Thread(target=lambda: out.update(s=search.text_scores(None, "lib", idx, "x", _clap())))
        t.start()
        t.join(0.2)
        assert t.is_alive()  # blocked behind the running build
    t.join(5)
    assert "s" in out


def test_clap_warm_up_runs_one_text_forward_for_real_models(monkeypatch):
    clap = text_mod.ClapScorer(backend="fake")
    seen = []
    monkeypatch.setattr(clap, "embed_text", lambda texts: seen.append(texts))
    clap.warm_up()  # the fake backend has nothing to initialise
    clap.backend = "hf"
    clap.warm_up()
    assert seen == [["warm up"]] and clap.text_cache == {}


def test_share_clap_never_copies_a_partial_matrix():
    # Built while a re-index had dropped c1 from the warehouse: c1 has no CLAP row. A later index that has
    # c1 back must build its own matrix, not inherit "c1 scores lowest".
    a, b = _index(np.zeros((2, 2))), _index(np.zeros((2, 2)))
    a.clap = ClapAudio(np.ones((1, 2), np.float32), np.array([0]), "v1")
    assert not search.share_clap(a, b) and b.clap is None


@pytest.mark.parametrize("seed", range(40))
def test_ties_across_the_top_k_cut_rank_by_position(seed):
    # Few distinct scores, so the k-th value is shared by clips on both sides of the cut.
    rng = np.random.default_rng(seed)
    n = int(rng.integers(2, 40))
    idx = _index(np.c_[rng.integers(0, 4, n), np.zeros(n)].astype(np.float32))
    q = np.array([1.0, 0.0], np.float32)
    for k in range(1, n + 1):
        assert [h["id"] for h in search.search(idx, q, k)] == _old_search(idx, q, k)


def test_text_embedding_eviction_survives_a_concurrent_evict(monkeypatch):
    clap = _clap()
    monkeypatch.setattr(search, "TEXT_CACHE_SIZE", 1)

    class Racy(dict):  # another request evicts the oldest entry between our lookup and our pop
        def pop(self, key, *default):
            super().pop(key, None)
            return super().pop(key, *default)

    clap.text_cache = Racy(a=np.ones(2, np.float32))
    search.text_embedding(clap, "b")
    assert list(clap.text_cache) == ["b"]
