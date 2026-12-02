"""Text-only search (textsearch.py) and its app wiring: BM25, RRF, the ranked lists, the library's CLAP
audio vectors, AppState.text_search / the LLM query-rewriting workflow / voice hint, and the HTTP routes."""

import base64
import json
import threading
import time
import urllib.error
import urllib.request
from types import SimpleNamespace

import numpy as np
import pytest

from vocalocate_pipeline import warehouse
from vocalocate_pipeline.config import PipelineConfig
from vocalocate_demo import app as app_mod
from vocalocate_demo import text as text_mod
from vocalocate_demo import textsearch as ts
from vocalocate_demo.app import AppState, Library
from vocalocate_demo.query_agent import FakeBackend, QueryAgent, QueryPlan
from vocalocate_demo.search import LibraryIndex


@pytest.fixture(autouse=True)
def _no_llm_env(monkeypatch):
    for var in ("VOCALOCATE_LLM_BACKEND", "VOCALOCATE_LLM_URL", "VOCALOCATE_LLM_KEY", "VOCALOCATE_LLM_MODEL",
                "ANTHROPIC_API_KEY", "VOCALOCATE_LLM_TIMEOUT"):
        monkeypatch.delenv(var, raising=False)


def _wait(cond, timeout=10.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if cond():
            return True
        time.sleep(0.01)
    return False


PATHS = ["lib/Weapons/Sword_Swing_Whoosh_03.wav", "lib/Animals/Dog_Bark.wav", "lib/Music/Piano_Loop.wav",
         "lib\\Doors\\door_creak.wav"]


def _index(paths=PATHS):
    return LibraryIndex(clip_ids=[f"c{i}" for i in range(len(paths))], paths=list(paths),
                        projects=[None] * len(paths), vectors=np.zeros((len(paths), 1)), n_embedded=0)


class _Clap:
    version = "clap:stub"

    def __init__(self):
        self.calls = 0

    def embed_text(self, texts):
        self.calls += 1
        return np.array([[1.0, 0.0] if "sword" in texts[0] else [0.0, 1.0]], np.float32)


# -- textsearch.py -----------------------------------------------------------------------------------
def test_doc_tokens_and_bm25():
    assert ts.doc_tokens("lib\\Weapons\\Sword_Swing_Whoosh_03.wav") == ["sword", "swing", "whoosh", "weapon", "lib"]
    lex = ts.LexicalIndex.from_paths(PATHS)
    s = lex.scores(["sword", "sword", "nope"])
    assert s[0] > 0 and np.all(s[1:] == 0)
    lexical = ts.lexical_list(lex, ["dog"])
    assert np.isfinite(lexical[1]) and np.isneginf(lexical[[0, 2, 3]]).all()
    assert ts.LexicalIndex([]).scores(["x"]).shape == (0,)
    assert ts.LexicalIndex([[], []]).scores(["x"]).tolist() == [0, 0]


def test_rrf_skips_non_finite_and_weights():
    fused = ts.rrf([(np.array([1.0, 3.0, -np.inf]), 1.0), (np.array([2.0, 1.0, 0.0]), -0.5)], 3, k=0)
    assert np.allclose(fused, [1 / 2 - 0.5 / 1, 1 / 1 - 0.5 / 2, -0.5 / 3])


def test_rank_lists_with_and_without_clap_and_lexical():
    lex = ts.LexicalIndex.from_paths(PATHS)
    clap = lambda q: np.full(4, float(len(q)))  # noqa: E731
    plan = QueryPlan(captions=["Sword whoosh", "a blade swishing"], keywords=["blade", "sword"], negative=["music"])
    lists = ts.rank_lists(lex, clap, "sword whoosh", plan)
    assert [x["name"] for x in lists] == ["clap:query", "clap:a blade swishing", "lexical", "not:music",
                                          "not-lexical:music"]
    assert [x["weight"] for x in lists][-2:] == [-ts.NEGATIVE_WEIGHT] * 2
    fused = ts.fuse_lists(lists, 4)
    assert int(np.argmax(fused)) == 0
    # No CLAP and no lexical index: nothing to rank; negatives add nothing either.
    assert ts.rank_lists(None, lambda q: None, "sword", plan) == []
    # A query with no word tokens and no plan: no lexical list.
    assert ts.rank_lists(lex, lambda q: None, "123") == []


def test_library_clap_audio(tmp_path, monkeypatch):
    cfg = PipelineConfig(lake_root=tmp_path / "lake")
    sql, embedded = [], []
    rows = [("c0", "/clean/c0.wav"), ("c2", "/clean/c2.wav"), ("gone", "/clean/gone.wav")]
    monkeypatch.setattr(warehouse, "query", lambda cfg, q: sql.append(q) or list(rows))

    def cached(cfg, part, ids, paths, clap):
        embedded.append((part, ids, paths))
        return np.array([[1.0, 2.0]] * len(ids), np.float32)

    monkeypatch.setattr(text_mod, "cached_audio_embeddings", cached)
    idx, clap = _index(), _Clap()
    vectors, present = ts.library_clap_audio(cfg, "o'brien", idx, clap, lock=threading.Lock())
    assert "source = 'library_o''brien'" in sql[0]
    assert embedded == [("library_o'brien__clap", ["c0", "c2"], ["/clean/c0.wav", "/clean/c2.wav"])]
    assert present.tolist() == [True, False, True, False]
    assert vectors.tolist() == [[1, 2], [0, 0], [1, 2], [0, 0]]
    # Cached on the index for this CLAP version.
    assert ts.library_clap_audio(cfg, "o'brien", idx, clap)[0] is vectors and len(sql) == 1
    # A new CLAP version recomputes; no clip present in the warehouse gives None (also cached).
    rows[:] = []
    clap2 = SimpleNamespace(version="clap:other")
    assert ts.library_clap_audio(cfg, "o'brien", idx, clap2) is None
    assert idx._clap_audio == ("clap:other", None) and len(embedded) == 1
    assert ts.library_clap_audio(cfg, "o'brien", idx, clap2) is None and len(sql) == 2



def test_library_clap_audio_reuses_index_time_matrix(tmp_path, monkeypatch):
    """warm_text builds index.clap at index time; text search must reuse it, not re-read the library."""
    from vocalocate_demo.search import ClapAudio

    monkeypatch.setattr(warehouse, "query", lambda *a, **k: (_ for _ in ()).throw(AssertionError("re-read")))
    idx, clap = _index(), _Clap()
    idx.clap = ClapAudio(np.array([[3.0, 4.0], [5.0, 6.0]], np.float32), np.array([1, 3]), clap.version)
    vectors, present = ts.library_clap_audio(PipelineConfig(lake_root=tmp_path), "demo", idx, clap)
    assert present.tolist() == [False, True, False, True]
    assert vectors.tolist() == [[0, 0], [3, 4], [0, 0], [5, 6]]

# -- AppState ------------------------------------------------------------------------------------------
def _state(tmp_path, clap=None, paths=PATHS):
    state = AppState(PipelineConfig(lake_root=tmp_path / "lake"), "sfx_meta", clap=clap)
    lib = Library("demo", [str(tmp_path)], state="ready", folders=[{"path": str(tmp_path), "files": len(paths)}])
    lib.indexes["metadata"] = _index(paths)
    state.libraries["demo"] = lib
    return state, lib.indexes["metadata"]


def test_query_agent_is_built_once_and_falls_back_on_misconfiguration(tmp_path, monkeypatch):
    state, _ = _state(tmp_path)
    agent = state.query_agent()
    assert agent.name == "rules" and agent.timeout == 8 and state.agent_error == ""
    assert state.query_agent() is agent
    assert state.status()["agent"] == {"backend": "rules", "error": ""}
    monkeypatch.setenv("VOCALOCATE_LLM_BACKEND", "openai")
    monkeypatch.setenv("VOCALOCATE_LLM_TIMEOUT", "1.5")
    state2, _ = _state(tmp_path)
    assert state2.query_agent().name == "rules" and state2.query_agent().timeout == 1.5
    assert "VOCALOCATE_LLM_URL" in state2.agent_error
    assert state2.voice_hint("dog") == ("dog", "as typed")
    assert state2.voice_hint("a big dog barking loudly") == ("big dog barking", "rules")


def test_text_vector_cache(tmp_path):
    clap = _Clap()
    state, _ = _state(tmp_path, clap)
    v = state._text_vector("Sword")
    assert state._text_vector("sword") is v and clap.calls == 1
    state._text_vectors.update({("v", str(i)): None for i in range(513)})
    state._text_vector("dog")
    assert list(state._text_vectors) == [(clap.version, "dog")] and clap.calls == 2


def test_clap_audio_background_job(tmp_path, monkeypatch, caplog):
    state, idx = _state(tmp_path, _Clap())
    gate, calls = threading.Event(), []

    def slow(cfg, library, index, clap, lock=None):
        # The job holds the CLAP embedding lock (shared with the voice search's hint scores).
        calls.append((library, lock is state.wh_lock, state.clap_embed_lock.locked()))
        gate.wait(10)
        index._clap_audio = (clap.version, "vectors")

    monkeypatch.setattr(ts, "library_clap_audio", slow)
    reading = (None, "the text model is still reading this library")
    assert state._clap_audio("demo", idx) == reading  # starts the job
    assert state._clap_audio("demo", idx) == reading  # already running
    gate.set()
    assert _wait(lambda: not state._clap_jobs)
    assert calls == [("demo", True, True)]
    assert state._clap_audio("demo", idx) == ("vectors", None)
    # No clip with audio: said so, not "still reading" forever.
    idx._clap_audio = (state.clap.version, None)
    assert state._clap_audio("demo", idx) == (None, "the text model has no audio for this library yet")
    # A stale version restarts the job; a failure is logged, remembered on the index (no restart on
    # every keystroke) and the job slot freed.
    state.clap = SimpleNamespace(version="new")
    broken_calls = []

    def broken(*a, **k):
        broken_calls.append(1)
        raise RuntimeError("no warehouse")

    monkeypatch.setattr(ts, "library_clap_audio", broken)
    assert state._clap_audio("demo", idx) == reading
    assert _wait(lambda: not state._clap_jobs and getattr(idx, "_clap_failed", None))
    assert _wait(lambda: "CLAP embedding of demo failed" in caplog.text)
    vec, why = state._clap_audio("demo", idx)
    assert vec is None and why == ("the text model could not read this library (RuntimeError: no warehouse); "
                                   "rescan it to retry")
    assert broken_calls == [1]
    # A newer CLAP version tries again.
    state.clap = SimpleNamespace(version="newer")
    assert state._clap_audio("demo", idx) == reading
    assert _wait(lambda: not state._clap_jobs and len(broken_calls) == 2)


def test_text_search_without_clap(tmp_path):
    state, idx = _state(tmp_path)
    for bad, reason in [(("demo", "   "), "type what"), (("nope", "x"), "not indexed"), (("demo", None), "type what")]:
        with pytest.raises(ValueError, match=reason):
            state.text_search(*bad)
    state.libraries["empty"] = Library("empty", [str(tmp_path)])
    with pytest.raises(ValueError, match="not indexed"):
        state.text_search("empty", "x")
    out = state.text_search("demo", "  dog   bark ", k=2)
    assert out["stage"] == "instant" and out["query"] == "dog bark" and out["agent"] == "rules"
    assert out["lists"] == ["lexical"] and out["note"] == "the text model is off; matching file names only"
    assert out["results"][0]["name"] == "Dog_Bark.wav" and out["results"][0]["lexical"] is True
    # Only files that match are returned: no padding with arbitrary non-matches.
    assert len(out["results"]) == 1 and "plan" not in out and "clap_score" not in out["results"][0]
    assert out["searched"] == 4 and out["folders"] == state.libraries["demo"].folders
    assert len(state.text_search("demo", "door or dog", k=0)["results"]) == 1  # k is at least 1
    lex = idx._lexical
    state.text_state = "loading"
    out = state.text_search("demo", "123", k=5)  # no tokens: no lists at all, so nothing matches
    assert out["lists"] == [] and out["results"] == []
    assert out["note"].startswith("the text model is still loading") and idx._lexical is lex
    # A negated word is not a positive file-name term: "no music" must not find the Music folder.
    assert [r["name"] for r in state.text_search("demo", "piano, no music")["results"]] == ["Piano_Loop.wav"]
    assert state.text_search("demo", "no music")["results"] == []


def test_text_search_with_clap_stages(tmp_path, monkeypatch):
    clap = _Clap()
    state, idx = _state(tmp_path, clap)
    monkeypatch.setattr(ts, "library_clap_audio", lambda *a, **k: None)
    out = state.text_search("demo", "sword")
    assert out["note"].startswith("the text model is still reading") and out["lists"] == ["lexical"]
    # CLAP vectors ready, one clip missing from the warehouse.
    vectors = np.array([[1, 0], [0, 1], [0.5, 0.5], [0, 0]], np.float32)
    idx._clap_audio = (clap.version, (vectors, np.array([True, True, True, False])))
    state._clap_jobs.clear()
    state._query_agent = QueryAgent(FakeBackend([json.dumps(
        {"captions": ["a sword swishing"], "keywords": ["blade"], "negative": ["music"], "hint": "sword"})]))
    out = state.text_search("demo", "sword whoosh")
    assert "note" not in out and out["lists"] == ["clap:query", "lexical"] and out["agent"] == "fake"
    by_name = {r["name"]: r for r in out["results"]}
    assert by_name["Sword_Swing_Whoosh_03.wav"]["rank"] == 1
    assert by_name["Sword_Swing_Whoosh_03.wav"]["clap_score"] == pytest.approx(1.0)
    # The clip the warehouse no longer has is in no positive list, so it is not returned at all.
    assert "door_creak.wav" not in by_name and len(out["results"]) == 3
    # Stage 2: the agent's plan (prefetched by stage 1), then a user-edited plan.
    assert _wait(lambda: state._query_agent.cached("sword whoosh") is not None)
    out = state.text_search("demo", "sword whoosh", refine=True)
    assert out["stage"] == "refined" and out["plan"]["source"] == "llm:fake" and out["plan"]["cached"]
    assert out["lists"] == ["clap:query", "clap:a sword swishing", "lexical", "not:music", "not-lexical:music"]
    out = state.text_search("demo", "sword whoosh", refine=True,
                            plan={"captions": ["sword whoosh"], "keywords": [], "negative": [], "hint": ""})
    assert out["plan"] == {"plan": {"captions": ["sword whoosh"], "keywords": [], "negative": [], "hint": ""},
                           "source": "user", "ms": 0.0, "cached": False}
    assert out["lists"] == ["clap:query", "lexical"]
    with pytest.raises(ValueError, match="missing"):
        state.text_search("demo", "sword", refine=True, plan={"captions": ["x"]})
    state._query_agent._pool.shutdown(wait=True)


# -- HTTP ----------------------------------------------------------------------------------------------
def _call(base, path, body):
    req = urllib.request.Request(base + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_http_text_search_and_hint_agent(tmp_path, monkeypatch):
    state, _ = _state(tmp_path)
    hints = []
    monkeypatch.setattr(app_mod, "load_engine", lambda wait=True: None)
    monkeypatch.setattr(state, "search", lambda library, model, audio, text, k: hints.append(text) or {"results": []})
    server = app_mod.serve(state, port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    audio = base64.b64encode(b"imitation").decode()
    try:
        status, out = _call(base, "/api/text-search", {"text": "dog bark", "k": 1})
        assert status == 200 and out["library"] == "demo" and len(out["results"]) == 1
        status, out = _call(base, "/api/text-search", {"library": "demo", "text": "dog", "refine": True})
        assert status == 200 and out["plan"]["source"] == "rules"
        status, out = _call(base, "/api/text-search", {"text": "dog", "refine": True,
                                                       "plan": {"captions": ["dog"], "keywords": [], "negative": [],
                                                                "hint": "dog"}})
        assert status == 200 and out["plan"]["source"] == "user"
        assert _call(base, "/api/text-search", {"text": "dog", "plan": ["x"]}) == (
            400, {"error": "plan must be a JSON object"})
        assert _call(base, "/api/text-search", {"text": " "})[0] == 400
        long = "a big dog barking loudly at night"
        status, out = _call(base, "/api/search", {"audio": audio, "text": long, "hint_agent": True})
        assert status == 200 and out["hint_rewrite"] == {"from": long, "to": "big dog barking", "source": "rules"}
        status, out = _call(base, "/api/search", {"audio": audio, "text": long})
        assert status == 200 and "hint_rewrite" not in out
        status, out = _call(base, "/api/search", {"audio": audio, "text": "  ", "hint_agent": True})
        assert status == 200 and "hint_rewrite" not in out
        status, out = _call(base, "/api/search", {"audio": audio, "text": "dog", "hint_agent": True})
        assert status == 200 and "hint_rewrite" not in out
        assert hints == ["big dog barking", long, "  ", "dog"]
    finally:
        server.shutdown()
        server.server_close()


# -- review fixes: configuration, privacy, re-index alignment --------------------------------------------
@pytest.mark.parametrize("raw", ["abc", "0", "-3", "inf", "nan"])
def test_a_bad_timeout_falls_back_to_8_s_and_status_still_works(tmp_path, monkeypatch, raw):
    monkeypatch.setenv("VOCALOCATE_LLM_TIMEOUT", raw)
    state, _ = _state(tmp_path)
    assert state.query_agent().timeout == 8.0
    st = state.status()["agent"]
    assert st["backend"] == "rules" and "VOCALOCATE_LLM_TIMEOUT must be a positive number" in st["error"]
    monkeypatch.setenv("VOCALOCATE_LLM_BACKEND", "gpt")
    state2, _ = _state(tmp_path)
    error = state2.status()["agent"]["error"]
    assert error.startswith("unknown LLM backend") and "VOCALOCATE_LLM_TIMEOUT" in error


def test_only_the_typed_text_ever_reaches_a_remote_llm(tmp_path, monkeypatch):
    """Privacy: file names, folders and paths of the library must never be sent to the model, on any
    path (instant prefetch, refine, the retry after an invalid reply, the voice-search hint)."""
    from vocalocate_demo import query_agent as qa

    canary = "ZQX_canary_secret"
    paths = [f"/home/u/{canary}_folder/{canary}_sword_whoosh.wav", f"/home/u/{canary}_folder/dog_bark.wav"]
    sent = []

    class _Resp:
        def __init__(self, payload):
            self.payload = payload

        def read(self):
            return json.dumps(self.payload).encode()

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    replies = iter(["not json"] + [json.dumps({"captions": ["a sword swishing"], "keywords": ["sword"],
                                               "negative": [], "hint": "sword"})] * 10)

    def fake_urlopen(req, timeout):
        sent.append((req.full_url, req.data.decode(), dict(req.header_items())))
        return _Resp({"choices": [{"message": {"content": next(replies)}}]})

    monkeypatch.setattr(qa.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setenv("VOCALOCATE_LLM_URL", "https://llm.example/v1")
    state, _ = _state(tmp_path, paths=paths)
    assert state.query_agent().name == "openai"
    out = state.text_search("demo", "the sword whoosh please")
    assert canary in json.dumps(out)  # the results do show the user their own files, locally
    out = state.text_search("demo", "the sword whoosh please", refine=True)
    assert out["plan"]["source"] == "llm:openai"
    state.voice_hint("a sword whoosh in a big empty hall")
    assert _wait(lambda: state.query_agent().cached("a sword whoosh in a big empty hall") is not None)
    state.query_agent()._pool.shutdown(wait=True)
    assert len(sent) >= 3 and any("That reply was not a valid plan" in body for _, body, _ in sent)
    for url, body, headers in sent:
        assert url == "https://llm.example/v1/chat/completions"
        assert canary not in body and canary not in json.dumps(headers) and "/home/u" not in body
        user_texts = [m["content"] for m in json.loads(body)["messages"] if m["role"] == "user"]
        assert user_texts[-1] in ("the sword whoosh please", "a sword whoosh in a big empty hall") or \
            user_texts[-1].startswith("That reply was not a valid plan")


def test_a_reindexed_library_never_reuses_the_old_index_clap_vectors(tmp_path, monkeypatch):
    """The A5 bug class: after a re-index the clip order changes; text scores must follow the new order."""
    clap = _Clap()
    state, old = _state(tmp_path, clap)
    old._clap_audio = (clap.version, (np.array([[1, 0], [0, 1], [0, 1], [0, 1]], np.float32), np.ones(4, bool)))
    out = state.text_search("demo", "sword")
    assert out["results"][0]["name"] == "Sword_Swing_Whoosh_03.wav" and out["results"][0]["id"] == 0
    # Re-index: a new index object, same files in another order (a file was added in front, one deleted).
    new_paths = ["lib/Animals/Cat_Meow.wav", "lib/Animals/Dog_Bark.wav", "lib/Weapons/Sword_Swing_Whoosh_03.wav"]
    jobs = []
    monkeypatch.setattr(ts, "library_clap_audio", lambda cfg, library, index, clap, lock=None: jobs.append(index))
    new = _index(new_paths)
    with state.lock:
        state.libraries["demo"].indexes = {"metadata": new}
    out = state.text_search("demo", "sword")
    # The old index's vectors are not used: the new index is embedded in the background, names only meanwhile.
    assert out["lists"] == ["lexical"] and out["note"].startswith("the text model is still reading")
    assert _wait(lambda: jobs == [new])
    new._clap_audio = (clap.version, (np.array([[0, 1], [0, 1], [1, 0]], np.float32), np.ones(3, bool)))
    state._clap_jobs.clear()
    out = state.text_search("demo", "sword")
    top = out["results"][0]
    assert top["name"] == "Sword_Swing_Whoosh_03.wav" and top["id"] == 2 and top["clap_score"] == pytest.approx(1.0)
    assert state.library_file("demo", top["id"]).name == top["name"]
    for r in out["results"]:
        assert state.library_file("demo", r["id"]).name == r["name"]


def test_voice_hint_scores_and_the_background_job_take_the_same_embedding_lock(tmp_path, monkeypatch):
    clap = _Clap()
    state, idx = _state(tmp_path, clap)
    held = []
    monkeypatch.setattr(app_mod, "text_scores", lambda *a, **k: held.append(state.clap_embed_lock.locked())
                        or np.zeros(len(idx.clip_ids), np.float32))
    monkeypatch.setattr(app_mod, "embed_query", lambda *a, **k: np.zeros(1, np.float32), raising=False)
    monkeypatch.setattr(state, "model", lambda name: (None, None, "v1"))
    out = state.search("demo", "metadata", b"RIFF", "sword", 2)
    assert held == [True] and out["text"] == "sword"
