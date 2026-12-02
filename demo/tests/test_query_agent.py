"""The LLM query-rewriting workflow (query_agent.py, "query agent" in code): plan validation, the rules rewrite, every backend offline, and the agent's
cache, timeout, retry and fallback."""

import json
import sys
import threading
import time
import types
import urllib.error

import numpy as np
import pytest

from vocalocate_demo import query_agent as qa
from vocalocate_demo.query_agent import (
    AnthropicBackend, FakeBackend, LocalBackend, OpenAIBackend, PlanError, PlanResult, QueryAgent, QueryPlan, RulesBackend,
    make_backend, parse_plan, rules_plan, stem, tokens, validate_plan,
)

GOOD = {"captions": ["a sword swishing", "a sword swishing", "  "], "keywords": ["Sword", "swoosh SOUND", "sword"],
        "negative": ["Music", "music"], "hint": "  sword   whoosh "}


@pytest.fixture(autouse=True)
def _no_llm_env(monkeypatch):
    for var in ("VOCALOCATE_LLM_BACKEND", "VOCALOCATE_LLM_URL", "VOCALOCATE_LLM_KEY", "VOCALOCATE_LLM_MODEL",
                "ANTHROPIC_API_KEY", "VOCALOCATE_LLM_TIMEOUT", "VOCALOCATE_LOCAL_LLM", "VOCALOCATE_LLM_DEVICE"):
        monkeypatch.delenv(var, raising=False)


def _reply(plan=None):
    return json.dumps(plan or GOOD)


def _wait(cond, timeout=10.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if cond():
            return True
        time.sleep(0.01)
    return False


# -- the plan --------------------------------------------------------------------------------------
def test_validate_plan_normalises():
    plan = validate_plan(GOOD)
    assert plan == QueryPlan(captions=["a sword swishing"], keywords=["sword", "swoosh", "sound"],
                             negative=["music"], hint="sword whoosh")
    assert plan.to_dict()["hint"] == "sword whoosh"


@pytest.mark.parametrize("obj, reason", [
    ([], "JSON object"),
    ({"captions": ["x"]}, "missing keywords, negative, hint"),
    ({**GOOD, "extra": 1, "more": 2}, "unknown fields extra, more"),
    ({**GOOD, "hint": 3}, "hint must be a string"),
    ({**GOOD, "captions": "x"}, "captions must be a list"),
    ({**GOOD, "captions": [1]}, "captions must be a list"),
    ({**GOOD, "captions": [" "]}, "at least one caption"),
])
def test_validate_plan_rejects(obj, reason):
    with pytest.raises(ValueError, match=reason):
        validate_plan(obj)


def test_parse_plan_finds_the_object_in_prose():
    assert parse_plan("Sure! ```json\n" + _reply() + "\n``` done").hint == "sword whoosh"
    for bad, reason in [("no json here", "no JSON object"), ("} oops {", "no JSON object"),
                        ("{not json}", "not valid JSON")]:
        with pytest.raises(ValueError, match=reason):
            parse_plan(bad)


# -- the rules rewrite -----------------------------------------------------------------------------
def test_stem_and_tokens():
    assert stem("doors") == "door" and stem("glass") == "glass" and stem("cas") == "cas"
    assert tokens("SwordSwing_Whoosh03 doors 42") == ["sword", "swing", "whoosh", "door"]


def test_rules_plan():
    plan = rules_plan("the whoosh when a sword swings past, no music without any voices")
    assert plan.negative == ["music", "voices"]
    assert plan.keywords[0] == "whoosh" and "swoosh" in plan.keywords and len(plan.keywords) <= qa.MAX_KEYWORDS
    assert plan.captions[0].startswith("the sound of whoosh sword") and len(plan.captions) == 2
    assert plan.hint == "whoosh sword swings"
    # A repeated word counts once.
    dog = rules_plan("dog dog")
    assert dog.captions == ["the sound of dog", "dog"] and dog.keywords.count("dog") == 1
    # Only stopwords: the first raw words are used (the phrase is the query: one caption); only negators: "sound".
    assert rules_plan("the a").captions == ["the sound of the a"]
    assert rules_plan("no").captions == ["the sound of sound", "sound"]
    # A negation stops at the end of its clause, so the dog after the comma is wanted.
    plan = rules_plan("sword whoosh, no music, dog barking 3 times")
    assert plan.negative == ["music"] and "dog" in plan.keywords and plan.hint == "sword whoosh dog"
    assert rules_plan("no music; voices").negative == ["music"]
    # Synonym groups overlap ("doors" stems to "door", whose group repeats stemmed words).
    assert rules_plan("doors").keywords[:3] == ["door", "gate"][:3]


# -- backends --------------------------------------------------------------------------------------
def test_rules_and_fake_backends():
    assert RulesBackend().plan("dog barking", None, 1).keywords[0] == "dog"
    fake = FakeBackend([RuntimeError("down"), _reply()], delay=0.001)
    with pytest.raises(RuntimeError):
        fake.plan("x", None, 1)
    assert fake.plan("x", "err", 1).hint == "sword whoosh"
    assert fake.plan("dog", None, 1).keywords[0] == "dog"  # out of replies: the rules plan
    assert fake.calls == [("x", None), ("x", "err"), ("dog", None)]


class _Resp:
    def __init__(self, payload):
        self.payload = payload

    def read(self):
        return json.dumps(self.payload).encode()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _urlopen(monkeypatch, payloads):
    seen = []

    def fake(req, timeout):
        seen.append((req, json.loads(req.data), timeout))
        p = payloads.pop(0)
        if isinstance(p, Exception):
            raise p
        return _Resp(p)

    monkeypatch.setattr(qa.urllib.request, "urlopen", fake)
    return seen


def test_openai_backend(monkeypatch):
    seen = _urlopen(monkeypatch, [
        {"choices": [{"message": {"content": _reply()}}]},
        {"choices": [{"message": {"content": _reply()}}]},
        {"choices": []}, {"nothing": 1}, {"choices": [None]},
        {"choices": [{"message": {"content": None}}]},
        {"choices": [{"message": {"content": "{\"captions\": []}"}}]},
        urllib.error.HTTPError("http://x", 500, "boom", {}, None),
    ])
    backend = OpenAIBackend("http://llm/v1/", model="m", key="secret")
    assert backend.plan("sword", "bad reply", 2.5).hint == "sword whoosh"
    req, body, timeout = seen[0]
    assert req.full_url == "http://llm/v1/chat/completions" and timeout == 2.5
    assert req.get_header("Authorization") == "Bearer secret" and req.get_header("Content-type") == "application/json"
    assert body["model"] == "m" and body["response_format"]["type"] == "json_schema"
    assert body["response_format"]["json_schema"]["schema"] == qa.PLAN_SCHEMA
    assert body["messages"][-1]["content"].startswith("That reply was not a valid plan (bad reply)")
    keyless = OpenAIBackend("http://llm/v1")
    assert keyless.plan("sword", None, 1).captions
    assert seen[1][0].get_header("Authorization") is None and len(seen[1][1]["messages"]) == 4
    for _ in range(3):
        with pytest.raises(ValueError, match="no message"):
            keyless.plan("x", None, 1)
    with pytest.raises(ValueError, match="no JSON object"):
        keyless.plan("x", None, 1)
    with pytest.raises(ValueError, match="missing"):
        keyless.plan("x", None, 1)
    with pytest.raises(urllib.error.HTTPError):
        keyless.plan("x", None, 1)


def test_anthropic_backend(monkeypatch):
    seen = _urlopen(monkeypatch, [
        {"content": [{"type": "thinking", "thinking": ""}, {"type": "text", "text": _reply()}]},
        {"content": None, "stop_reason": "refusal"},
        {"content": [{"type": "text"}]},
        {"content": [{"type": "text", "text": "{\"captions\": [\"x\"]}"}]},
    ])
    backend = AnthropicBackend("k-1", model="claude-x")
    assert backend.plan("sword", None, 3).hint == "sword whoosh"
    req, body, _ = seen[0]
    assert req.full_url == qa.ANTHROPIC_URL
    assert req.get_header("X-api-key") == "k-1" and req.get_header("Anthropic-version") == "2023-06-01"
    # Structured outputs, no forced tool call (newer Opus/Sonnet reject it) and no sampling parameters
    # (Haiku 5.5, the default, rejects non-default ones).
    assert "tools" not in body and "tool_choice" not in body and "temperature" not in body
    fmt = body["output_config"]["format"]
    assert fmt["type"] == "json_schema" and fmt["schema"] == qa.ANTHROPIC_SCHEMA
    assert body["output_config"]["effort"] == "low"
    assert "maxItems" not in json.dumps(qa.ANTHROPIC_SCHEMA) and "minItems" not in json.dumps(qa.ANTHROPIC_SCHEMA)
    assert qa.ANTHROPIC_SCHEMA["required"] == qa.PLAN_SCHEMA["required"]
    assert body["system"] == qa.SYSTEM_PROMPT
    assert body["model"] == "claude-x" and body["messages"][0]["role"] == "user"
    with pytest.raises(PlanError, match="no plan .stop_reason refusal"):
        backend.plan("x", None, 1)
    with pytest.raises(PlanError, match="no JSON object"):
        backend.plan("x", None, 1)
    with pytest.raises(PlanError, match="missing"):
        backend.plan("x", None, 1)


# -- the local backend with fake torch/transformers --------------------------------------------------
class _Batch(dict):
    def to(self, device):
        self["device"] = device
        return self


class _Tokenizer:
    def __init__(self, replies, pad=None):
        self.replies, self.pad_token_id, self.eos_token_id, self.calls = list(replies), pad, 7, []

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        assert tokenize is False and add_generation_prompt is True
        return "|".join(m["content"][:10] for m in messages)

    def __call__(self, prompts, return_tensors, padding):
        self.calls.append(list(prompts))
        return _Batch(input_ids=np.zeros((len(prompts), 3)))

    def batch_decode(self, rows, skip_special_tokens):
        assert skip_special_tokens and rows.shape[1] == 2
        return [self.replies.pop(0) for _ in range(len(rows))]


class _Model:
    def __init__(self):
        self.kw = None

    def to(self, device):
        self.device = device
        return self

    def eval(self):
        return self

    def generate(self, input_ids, device, **kw):
        self.kw = kw
        return np.zeros((len(input_ids), input_ids.shape[1] + 2))


def _fake_hf(monkeypatch, replies, cuda=False, pad=None):
    loads = []
    tok, model = _Tokenizer(replies, pad), _Model()
    torch = types.ModuleType("torch")
    torch.cuda = types.SimpleNamespace(is_available=lambda: cuda)
    torch.float16, torch.float32 = "f16", "f32"
    torch.device = lambda d: f"dev:{d}"
    torch.no_grad = lambda: __import__("contextlib").nullcontext()
    tf = types.ModuleType("transformers")
    tf.AutoTokenizer = types.SimpleNamespace(
        from_pretrained=lambda name, padding_side: loads.append(("tok", name, padding_side)) or tok)
    tf.AutoModelForCausalLM = types.SimpleNamespace(
        from_pretrained=lambda name, dtype: loads.append(("model", name, dtype)) or model)
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "transformers", tf)
    return loads, tok, model


def _body(plan=None):
    return _reply(plan)[1:]  # generate() prefills "{"


@pytest.mark.parametrize("device, cuda, expected", [("auto", True, ("cuda", "f16")), ("auto", False, ("cpu", "f32")),
                                                    ("cpu", True, ("cpu", "f32"))])
def test_local_backend_loads_once_on_the_right_device(monkeypatch, device, cuda, expected):
    loads, tok, model = _fake_hf(monkeypatch, [_body(), _body()], cuda=cuda, pad=0)
    backend = LocalBackend("tiny-model", device=device, max_new_tokens=5)
    assert backend.plan("sword", None, 1).hint == "sword whoosh"
    assert backend.plan("sword", "bad", 1).captions == ["a sword swishing"]
    assert loads == [("tok", "tiny-model", "left"), ("model", "tiny-model", expected[1])]
    assert backend.device == f"dev:{expected[0]}" and model.device == backend.device
    assert model.kw == {"max_new_tokens": 5, "do_sample": False, "pad_token_id": 7}
    assert tok.calls[0][0].endswith("{") and "That reply" in tok.calls[1][0]


def test_local_backend_plan_many_retries_invalid_replies(monkeypatch):
    _, tok, _ = _fake_hf(monkeypatch, [_body(), "oops", "oops", "still bad", _body()], pad=3)
    out = LocalBackend().plan_many(["a", "b", "c"])
    assert out[0].hint == "sword whoosh" and out[1] is None and out[2].hint == "sword whoosh"
    assert [len(c) for c in tok.calls] == [3, 1, 1]


# -- make_backend ------------------------------------------------------------------------------------
def test_make_backend():
    assert isinstance(make_backend(env={}), RulesBackend)
    assert isinstance(make_backend(), RulesBackend)  # os.environ, cleared by the fixture
    o = make_backend(env={"VOCALOCATE_LLM_URL": "http://h/v1", "VOCALOCATE_LLM_KEY": ""})
    assert isinstance(o, OpenAIBackend) and o.model == "default" and o.key is None
    o = make_backend("OpenAI", env={"VOCALOCATE_LLM_URL": "http://h/v1", "VOCALOCATE_LLM_MODEL": "m",
                                    "VOCALOCATE_LLM_KEY": "k"})
    assert (o.model, o.key) == ("m", "k")
    # A stray ANTHROPIC_API_KEY never switches the remote Claude backend on by itself.
    assert isinstance(make_backend(env={"ANTHROPIC_API_KEY": "k"}), RulesBackend)
    a = make_backend(env={"VOCALOCATE_LLM_BACKEND": "anthropic", "ANTHROPIC_API_KEY": "k"})
    assert isinstance(a, AnthropicBackend) and a.model == qa.DEFAULT_ANTHROPIC_MODEL
    assert make_backend("anthropic", env={"ANTHROPIC_API_KEY": "k", "VOCALOCATE_ANTHROPIC_MODEL": "c"}).model == "c"
    local = make_backend(env={"VOCALOCATE_LLM_BACKEND": " local "})
    assert (local.model_name, local.device_name) == (qa.DEFAULT_LOCAL_LLM, "cpu")
    local = make_backend("local", env={"VOCALOCATE_LOCAL_LLM": "x", "VOCALOCATE_LLM_DEVICE": "cuda"})
    assert (local.model_name, local.device_name) == ("x", "cuda")
    assert isinstance(make_backend("rules", env={}), RulesBackend)
    assert isinstance(make_backend("fake", env={}), FakeBackend)
    for name, reason in [("openai", "VOCALOCATE_LLM_URL"), ("anthropic", "ANTHROPIC_API_KEY"), ("gpt", "unknown")]:
        with pytest.raises(ValueError, match=reason):
            make_backend(name, env={})
    for url in ("file:///etc/passwd", "llm:8080/v1"):
        with pytest.raises(ValueError, match="http:// or https://"):
            make_backend(env={"VOCALOCATE_LLM_URL": url})
    assert make_backend(env={"VOCALOCATE_LLM_URL": "HTTPS://h/v1"}).url == "HTTPS://h/v1"


# -- the agent -------------------------------------------------------------------------------------
def test_plan_result_public():
    plan = QueryPlan(["c"], ["k"])
    assert PlanResult(plan, "rules", 1.234).public() == {"plan": plan.to_dict(), "source": "rules", "ms": 1.2,
                                                        "cached": False}
    assert PlanResult(plan, "fallback", 0, error="slow").public()["error"] == "slow"


def test_rules_agent_never_prefetches():
    agent = QueryAgent()
    assert agent.name == "rules" and QueryAgent.key("  Dog   BARK ") == "dog bark"
    agent.prefetch("dog barking loudly")
    assert not agent._pending
    res = agent.plan("dog barking")
    assert res.source == "rules" and not res.cached
    with pytest.raises(ValueError, match="type what"):
        agent.plan("   ")


def test_agent_caches_llm_plans_and_evicts_the_oldest():
    fake = FakeBackend([_reply(), _reply(), _reply()])
    agent = QueryAgent(fake, cache_size=2)
    first = agent.plan("Sword whoosh")
    assert first.source == "llm:fake" and not first.cached
    again = agent.plan("sword   WHOOSH")
    assert again.cached and again.plan == first.plan and len(fake.calls) == 1
    agent.plan("b")
    assert agent.cached("sword whoosh") is not None  # touched: now newest
    agent.plan("c")
    assert list(agent.cache) == ["sword whoosh", "c"]
    assert agent.cached("b") is None


def test_agent_retries_once_then_falls_back():
    fake = FakeBackend(["not json", _reply()])
    agent = QueryAgent(fake)
    res = agent.plan("sword")
    # The retry is told only the validation message about the model's own reply.
    assert res.source == "llm:fake" and fake.calls[1][1] == "the reply has no JSON object"
    fake.replies = ["not json", "still not json"]
    res = agent.plan("dog bark")
    assert res.source == "fallback" and res.error == "PlanError: the reply has no JSON object"
    assert res.plan == rules_plan("dog bark") and agent.cached("dog bark") is None and not agent._pending
    # A transport error is not retried (it would only double the wait) and its text never reaches the model.
    fake.calls.clear()
    fake.replies = [ValueError("unknown url type: 'http://secret-host'"), _reply()]
    res = agent.plan("cat meow")
    assert res.source == "fallback" and "secret-host" in res.error and fake.calls == [("cat meow", None)]
    assert not agent._waiting


def test_agent_times_out_and_the_background_call_fills_the_cache():
    agent = QueryAgent(FakeBackend([_reply()], delay=0.3), timeout=0.02)
    res = agent.plan("sword swing")
    assert res.source == "fallback" and "took longer than 0.02 s" in res.error
    assert _wait(lambda: agent.cached("sword swing") is not None)
    assert agent.plan("sword swing").cached
    agent._pool.shutdown(wait=True)


def test_prefetch_shares_one_pending_call():
    fake = FakeBackend([_reply()], delay=0.2)
    agent = QueryAgent(fake)
    agent.prefetch("")
    agent.prefetch("sword swing")
    agent.prefetch("Sword swing")  # already pending
    assert _wait(lambda: agent.cached("sword swing") is not None)
    agent.prefetch("sword swing")  # cached: nothing to do
    agent._pool.shutdown(wait=True)
    assert len(fake.calls) == 1


def test_hint():
    gate = threading.Event()

    class Gated(FakeBackend):
        def plan(self, text, error, timeout):
            gate.wait(10)
            return super().plan(text, error, timeout)

    agent = QueryAgent(Gated([_reply(), _reply({**GOOD, "hint": ""})]))
    assert agent.hint("dog bark") == ("dog bark", "as typed")
    long = "the whoosh when a sword swings past"
    assert agent.hint(long) == ("whoosh sword swings", "rules")  # starts the LLM plan
    gate.set()
    assert _wait(lambda: agent.cached(long) is not None)
    assert agent.hint(long) == ("sword whoosh", "llm:fake")
    # A cached plan with an empty hint falls back to the rules hint.
    other = "a big loud dog barking at night"
    agent.plan(other)
    assert agent.cached(other).hint == ""
    assert agent.hint(other) == (rules_plan(other).hint, "rules")
    agent._pool.shutdown(wait=True)


def test_hint_keeps_a_list_of_hint_words():
    agent = QueryAgent(FakeBackend())
    chips = "metallic short high-pitched distant"
    assert agent.hint(chips) == (chips, "as typed")
    assert agent.hint("metal door slam without echo") == (rules_plan("metal door slam without echo").hint, "rules")
    agent._pool.shutdown(wait=True)


def test_latest_text_cancels_queued_stale_prefixes():
    gate = threading.Event()

    started = []

    class Gated(FakeBackend):
        def plan(self, text, error, timeout):
            started.append(text)
            gate.wait(10)
            return super().plan(text, error, timeout)

    fake = Gated()
    agent = QueryAgent(fake, workers=1)
    agent.prefetch("the sw")  # starts running (cannot be cancelled)
    assert _wait(lambda: started == ["the sw"])
    agent.prefetch("the swo")  # queued behind it
    agent.prefetch("the swor")  # cancels "the swo"
    assert set(agent._pending) == {"the sw", "the swor"}
    gate.set()
    assert agent.plan("the swor").source == "llm:fake"
    agent._pool.shutdown(wait=True)
    assert [c[0] for c in fake.calls] == ["the sw", "the swor"]
    assert agent.cached("the sw") is not None and agent.cached("the swo") is None


def test_a_text_someone_waits_for_is_never_cancelled_as_stale():
    gate, started = threading.Event(), []

    class Gated(FakeBackend):
        def plan(self, text, error, timeout):
            started.append(text)
            gate.wait(10)
            return super().plan(text, error, timeout)

    agent = QueryAgent(Gated([_reply(), _reply(), _reply()]), workers=1)
    agent.prefetch("busy")  # occupies the only worker
    assert _wait(lambda: started == ["busy"])
    out = []
    waiter = threading.Thread(target=lambda: out.append(agent.plan("the refine")))
    waiter.start()
    assert _wait(lambda: "the refine" in agent._waiting and "the refine" in agent._pending)
    agent.prefetch("a newer prefix")  # would cancel a queued stale prefix, but someone waits for this one
    assert "the refine" in agent._pending
    gate.set()
    waiter.join(10)
    assert out[0].source == "llm:fake" and not agent._waiting
    agent._pool.shutdown(wait=True)


def test_two_callers_waiting_for_the_same_text_share_one_call():
    gate = threading.Event()

    class Gated(FakeBackend):
        def plan(self, text, error, timeout):
            gate.wait(10)
            return super().plan(text, error, timeout)

    fake = Gated([_reply()])
    agent = QueryAgent(fake)
    out = []
    threads = [threading.Thread(target=lambda: out.append(agent.plan("sword"))) for _ in range(2)]
    for t in threads:
        t.start()
    assert _wait(lambda: agent._waiting.get("sword") == 2)
    gate.set()
    for t in threads:
        t.join(10)
    assert [r.source for r in out] == ["llm:fake", "llm:fake"] and len(fake.calls) == 1 and not agent._waiting
    agent._pool.shutdown(wait=True)
