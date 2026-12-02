"""The LLM query-rewriting workflow ("query agent" in code): a language model turns a typed request
into a structured search plan.

Strictly this is a workflow, not an autonomous agent: one structured LLM call per query, with fixed
code around it (validation, one retry, cache, timeout, rules fallback). The model chooses no tools
and never sees results. Identifiers keep the name "agent" (QueryAgent, `agent` in the JSON replies).

"the whoosh when a sword swings past, no music" is a poor CLAP query and a poor
file-name query: CLAP was trained on audio captions ("a sword swishing through
the air") and SFX file names use a few nouns and onomatopoeia ("swoosh",
"whoosh", "swish"). The workflow asks a language model for a plan that serves both:

    {"captions": [2-4 CLAP-style audio captions],
     "keywords": [file-name words, synonyms included],
     "negative": [sounds to push down],
     "hint": "one to three words, usable as a voice-search hint"}

The output is constrained to that JSON schema where the backend supports it
(OpenAI-compatible `response_format: json_schema`, Anthropic structured outputs
`output_config.format`; the local model gets the schema in the prompt and its reply
is prefilled with "{"), then validated here, so a malformed plan never reaches
retrieval. A reply that is not a valid plan is retried once (the retry is told what
was wrong); a transport error or a timeout is not retried. Any failure falls back to
the deterministic "rules" plan (stopwords stripped, a small sound-synonym lexicon).
Plans are cached per query string (LRU).

Privacy: the only thing a backend receives is the text the user typed (plus the fixed
system prompt and worked example, and on a retry the validation message about the
model's own reply). File names, paths, folder names and audio never go to the model:
retrieval over the library happens afterwards, on this machine. The remote backends
(openai pointed at a non-local URL, anthropic) are off unless explicitly configured.

Speed is the point of the design (course feedback: a search bar loses to
Spotlight if it is slow). The plan never blocks the first results: the app
answers with the raw query first (textsearch.py, stage 1) and only the separate
refine call waits for the model, bounded by a hard timeout.

Backends, chosen with environment variables only (no hosts or keys live in the repo):
* "openai": any OpenAI-compatible /v1/chat/completions server (Ollama, vLLM,
  LM Studio, llama.cpp). VOCALOCATE_LLM_URL is the base URL ending in /v1,
  VOCALOCATE_LLM_MODEL the model name, VOCALOCATE_LLM_KEY an optional bearer key.
  Used by default when VOCALOCATE_LLM_URL is set.
* "anthropic": the Claude Messages API. Only when VOCALOCATE_LLM_BACKEND=anthropic is set
  explicitly (an ANTHROPIC_API_KEY that happens to be in the environment never switches
  it on); needs ANTHROPIC_API_KEY (VOCALOCATE_ANTHROPIC_MODEL, default claude-haiku-5-5).
* "local": a small Hugging Face instruct model run with transformers
  (VOCALOCATE_LOCAL_LLM, default Qwen/Qwen2.5-0.5B-Instruct; VOCALOCATE_LLM_DEVICE
  auto/cpu/cuda, default cpu). Optional and loaded lazily on first use.
* "rules": no model at all. The default when VOCALOCATE_LLM_BACKEND and VOCALOCATE_LLM_URL are unset.
* "fake": canned replies for tests.
Standard library only (urllib), so no SDK is needed for any backend.
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
import urllib.request
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from dataclasses import asdict, dataclass, field

log = logging.getLogger(__name__)

DEFAULT_LOCAL_LLM = "Qwen/Qwen2.5-0.5B-Instruct"
DEFAULT_ANTHROPIC_MODEL = "claude-haiku-5-5"
ANTHROPIC_URL = "https://api.anthropic.com/v1/messages"
MAX_CAPTIONS, MAX_KEYWORDS, MAX_NEGATIVE, MAX_WORDS = 4, 12, 6, 40

PLAN_SCHEMA = {
    "type": "object",
    "properties": {
        "captions": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": MAX_CAPTIONS},
        "keywords": {"type": "array", "items": {"type": "string"}, "maxItems": MAX_KEYWORDS},
        "negative": {"type": "array", "items": {"type": "string"}, "maxItems": MAX_NEGATIVE},
        "hint": {"type": "string"},
    },
    "required": ["captions", "keywords", "negative", "hint"],
    "additionalProperties": False,
}
# Anthropic structured outputs reject array-size constraints; validate_plan enforces the limits.
ANTHROPIC_SCHEMA = {**PLAN_SCHEMA, "properties": {
    k: {kk: vv for kk, vv in v.items() if kk not in ("minItems", "maxItems")} for k, v in PLAN_SCHEMA["properties"].items()}}

SYSTEM_PROMPT = (
    "You turn a request for a sound effect into a search plan for a sound library. Reply with one JSON "
    'object only: {"captions": [...], "keywords": [...], "negative": [...], "hint": "..."}.\n'
    "captions: 2 to 4 short descriptions of how the wanted sound itself sounds, written like audio "
    'captions ("a sword swishing quickly through the air"). Describe only the sound, never the scene.\n'
    "keywords: 3 to 10 single lowercase words likely to appear in sound-effect file names: the sound "
    "source, the action, synonyms and onomatopoeia (whoosh, swoosh, swish).\n"
    'negative: sounds the user does not want ("music", "voices"); an empty list if none.\n'
    "hint: 1 to 3 words naming the sound, short enough to use as a hint next to a vocal imitation."
)
EXAMPLE_REQUEST = "the whoosh when a sword swings past, no music"
EXAMPLE_PLAN = {
    "captions": ["a sword swishing quickly through the air", "a fast whoosh of a blade swinging past"],
    "keywords": ["sword", "whoosh", "swoosh", "swish", "swing", "blade"],
    "negative": ["music"],
    "hint": "sword whoosh",
}


# -- the plan --------------------------------------------------------------------------------------
class PlanError(ValueError):
    """The model's reply is not a valid plan (the only failure worth a retry)."""


@dataclass
class QueryPlan:
    captions: list[str]
    keywords: list[str]
    negative: list[str] = field(default_factory=list)
    hint: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def _strings(value, name: str, limit: int, lower: bool = False) -> list[str]:
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise PlanError(f"{name} must be a list of strings")
    out = []
    for v in value:
        v = " ".join(v.split()[:MAX_WORDS])
        v = v.lower() if lower else v
        if v and v not in out:
            out.append(v)
    return out[:limit]


def validate_plan(obj) -> QueryPlan:
    """Check a decoded reply against PLAN_SCHEMA and normalise it. Raises PlanError with the reason."""
    if not isinstance(obj, dict):
        raise PlanError("the plan must be a JSON object")
    missing = [k for k in PLAN_SCHEMA["required"] if k not in obj]
    if missing:
        raise PlanError(f"the plan is missing {', '.join(missing)}")
    extra = sorted(set(obj) - set(PLAN_SCHEMA["properties"]))
    if extra:
        raise PlanError(f"the plan has unknown fields {', '.join(extra)}")
    if not isinstance(obj["hint"], str):
        raise PlanError("hint must be a string")
    captions = _strings(obj["captions"], "captions", MAX_CAPTIONS)
    if not captions:
        raise PlanError("the plan needs at least one caption")
    # Keywords are matched against single file-name tokens, so multi-word keywords are split.
    words = [w for k in _strings(obj["keywords"], "keywords", 10 * MAX_KEYWORDS, lower=True) for w in tokens(k)]
    return QueryPlan(
        captions=captions,
        keywords=list(dict.fromkeys(words))[:MAX_KEYWORDS],
        negative=_strings(obj["negative"], "negative", MAX_NEGATIVE, lower=True),
        hint=" ".join(obj["hint"].split()[:8]),
    )


def parse_plan(text: str) -> QueryPlan:
    """The plan in a model reply: the outermost {...} (models like to wrap JSON in prose or fences)."""
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise PlanError("the reply has no JSON object")
    try:
        obj = json.loads(text[start : end + 1])
    except json.JSONDecodeError as exc:
        raise PlanError(f"the reply is not valid JSON ({exc.msg})") from exc
    return validate_plan(obj)


# -- the deterministic rewrite ("rules" backend and the fallback) ------------------------------------
STOPWORDS = frozenset("""
a an the of to in on at by for from with into onto over under up down out off as is are was were be been
being it its this that these those there here i me my we our you your he she they them his her their
and or but if then than so very really just some any all more most such only own same too can could
would should will shall may might must do does did doing have has had having get gets got getting
find search look looking want wanted need needed like sounds sound sounding noise noises effect effects
sfx audio clip clips file files recording recordings something kind sort type bit little please give
show when where while which who whom what how why one ones thing things kinda maybe also using use
""".split())
NEGATORS = frozenset({"no", "not", "without", "except", "minus", "excluding", "nothing", "non"})

# Groups of words that name the same sound in file names and captions.
SYNONYMS = [
    {"whoosh", "swoosh", "swish", "woosh", "swoop", "swipe"},
    {"explosion", "explode", "boom", "blast", "detonation", "kaboom"},
    {"footstep", "footsteps", "step", "steps", "walk", "walking", "foley"},
    {"door", "doors", "gate"},
    {"knock", "knocking", "tap", "rap"},
    {"dog", "bark", "barking", "woof", "puppy"},
    {"cat", "meow", "purr", "kitten"},
    {"bird", "birds", "chirp", "chirping", "tweet", "birdsong"},
    {"rain", "raining", "drizzle", "downpour"},
    {"wind", "gust", "breeze", "howl"},
    {"water", "splash", "drip", "pour", "liquid", "stream"},
    {"fire", "flame", "crackle", "burning", "campfire"},
    {"glass", "shatter", "smash", "break", "breaking"},
    {"metal", "metallic", "clang", "clank", "steel"},
    {"wood", "wooden", "creak", "creaking"},
    {"car", "engine", "vehicle", "motor", "rev"},
    {"horn", "honk", "klaxon"},
    {"gun", "gunshot", "shot", "rifle", "pistol", "firearm"},
    {"punch", "hit", "impact", "thud", "smack", "whack"},
    {"bell", "ding", "chime", "ring", "ringing"},
    {"beep", "bleep", "alarm", "buzzer", "alert"},
    {"click", "clicks", "clicking", "tick"},
    {"laugh", "laughter", "laughing", "giggle"},
    {"scream", "shriek", "yell", "shout"},
    {"crowd", "applause", "clapping", "cheer", "cheering"},
    {"thunder", "thunderstorm", "storm", "rumble"},
    {"zap", "laser", "electric", "spark", "zip"},
    {"swoosh", "swish", "sword", "blade", "slash"},
    {"keyboard", "typing", "type", "keys"},
    {"clock", "ticking", "tick", "tock"},
    {"snore", "snoring"},
    {"cough", "coughing"},
    {"sneeze", "sneezing"},
    {"chainsaw", "saw", "sawing"},
    {"helicopter", "chopper"},
    {"airplane", "plane", "jet", "aircraft"},
    {"train", "railway", "locomotive"},
    {"siren", "ambulance", "police"},
    {"rooster", "crow", "crowing"},
    {"cow", "moo", "mooing"},
    {"pig", "oink", "grunt"},
    {"frog", "croak", "ribbit"},
]
_SYN: dict[str, set[str]] = {}
for _group in SYNONYMS:
    for _w in _group:
        _SYN.setdefault(_w, set()).update(_group)

_SPLIT = re.compile(r"[^a-z0-9]+")
_CLAUSE_MARKS = frozenset(",.;:!?()")
_CLAUSE = re.compile(r"[a-z0-9]+|[,.;:!?()]")
_CAMEL = re.compile(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Za-z])(?=[0-9])|(?<=[0-9])(?=[A-Za-z])")


def stem(word: str) -> str:
    """A tiny plural stemmer, applied identically to file names and queries ("doors" == "door")."""
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def tokens(text: str) -> list[str]:
    """Lowercase word tokens of a query or file name: camelCase, snake_case and digits split, numbers dropped."""
    words = _SPLIT.split(_CAMEL.sub(" ", str(text)).lower())
    return [stem(w) for w in words if w and not w.isdigit()]


def rules_plan(text: str) -> QueryPlan:
    """Deterministic rewrite: content words (minus stopwords), negated words, and lexicon synonyms."""
    raw, content, negative, negate = [], [], [], 0
    # A negation reaches at most the next two content words of its own clause: "no music, dog barking".
    for w in _CLAUSE.findall(str(text).lower()):
        if w in _CLAUSE_MARKS:
            negate = 0
            continue
        if w.isdigit():
            continue
        raw.append(w)
        if w in NEGATORS:
            negate = 2  # "no music", "without any voices": the next content word or two are unwanted
            continue
        if w in STOPWORDS:
            continue
        if negate:
            negative.append(w)
            negate -= 1
        elif w not in content:
            content.append(w)
    content = content or [w for w in raw if w not in NEGATORS][:3] or ["sound"]
    keywords = []
    for w in content:
        for k in [w, *sorted(_SYN.get(w, set()) | _SYN.get(stem(w), set()))]:
            k = stem(k)
            if k not in keywords:
                keywords.append(k)
    phrase = " ".join(content[:6])
    captions = [f"the sound of {phrase}"]
    if phrase != text.strip().lower():
        captions.append(phrase)
    return QueryPlan(captions=captions, keywords=keywords[:MAX_KEYWORDS], negative=negative[:MAX_NEGATIVE],
                     hint=" ".join(content[:3]))


# -- backends --------------------------------------------------------------------------------------
def _messages(text: str, error: str | None = None) -> list[dict]:
    msgs = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": EXAMPLE_REQUEST},
        {"role": "assistant", "content": json.dumps(EXAMPLE_PLAN)},
        {"role": "user", "content": text},
    ]
    if error:
        msgs.append({"role": "user", "content": f"That reply was not a valid plan ({error}). Reply with the JSON "
                                                "object only, with exactly the fields captions, keywords, negative and hint."})
    return msgs


def _post_json(url: str, body: dict, headers: dict, timeout: float) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json", **headers})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


class RulesBackend:
    name = "rules"

    def plan(self, text: str, error: str | None, timeout: float) -> QueryPlan:
        return rules_plan(text)


class FakeBackend:
    """Test double: `replies` is a list of strings (model replies) or exceptions, used in order, then the rules plan."""

    name = "fake"

    def __init__(self, replies: list | None = None, delay: float = 0.0):
        self.replies, self.delay, self.calls = list(replies or []), delay, []

    def plan(self, text: str, error: str | None, timeout: float) -> QueryPlan:
        self.calls.append((text, error))
        if self.delay:
            time.sleep(self.delay)
        if not self.replies:
            return rules_plan(text)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return parse_plan(reply)


class OpenAIBackend:
    """Any OpenAI-compatible chat-completions server, with the plan schema as `response_format`."""

    name = "openai"

    def __init__(self, url: str, model: str = "default", key: str | None = None):
        self.url, self.model, self.key = url.rstrip("/"), model, key

    def plan(self, text: str, error: str | None, timeout: float) -> QueryPlan:
        body = {
            "model": self.model, "messages": _messages(text, error), "temperature": 0, "max_tokens": 300,
            "response_format": {"type": "json_schema",
                                "json_schema": {"name": "query_plan", "schema": PLAN_SCHEMA, "strict": True}},
        }
        headers = {"Authorization": f"Bearer {self.key}"} if self.key else {}
        out = _post_json(f"{self.url}/chat/completions", body, headers, timeout)
        try:
            content = out["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ValueError("the server's reply has no message") from exc
        return parse_plan(content or "")


class AnthropicBackend:
    """Claude via the Messages API with structured outputs (`output_config.format`), so the reply text is
    schema-shaped JSON. No sampling parameters (Haiku 5.5, the default, rejects non-default ones) and no
    forced tool call (newer Opus and Sonnet models reject it); low effort."""

    name = "anthropic"

    def __init__(self, key: str, model: str = DEFAULT_ANTHROPIC_MODEL, url: str = ANTHROPIC_URL):
        self.key, self.model, self.url = key, model, url

    def plan(self, text: str, error: str | None, timeout: float) -> QueryPlan:
        msgs = _messages(text, error)
        body = {
            "model": self.model, "max_tokens": 1024, "system": msgs[0]["content"], "messages": msgs[1:],
            "output_config": {"effort": "low", "format": {"type": "json_schema", "schema": ANTHROPIC_SCHEMA}},
        }
        out = _post_json(self.url, body, {"x-api-key": self.key, "anthropic-version": "2023-06-01"}, timeout)
        for block in out.get("content") or []:
            if block.get("type") == "text":
                return parse_plan(block.get("text") or "")
        raise PlanError(f"Claude's reply has no plan (stop_reason {out.get('stop_reason')})")


class LocalBackend:
    """A small instruct model on this machine (transformers). Loaded on first use; greedy decoding.

    The reply is prefilled with "{" so the model starts inside the JSON object; `plan_many` batches
    requests (left padding) for the offline evaluation.
    """

    name = "local"

    def __init__(self, model: str = DEFAULT_LOCAL_LLM, device: str = "cpu", max_new_tokens: int = 200):
        self.model_name, self.device_name, self.max_new_tokens = model, device, max_new_tokens
        self._lock = threading.Lock()
        self.model = self.tokenizer = None

    def _load(self):
        with self._lock:
            if self.model is None:
                import torch
                from transformers import AutoModelForCausalLM, AutoTokenizer

                device = self.device_name
                if device == "auto":
                    device = "cuda" if torch.cuda.is_available() else "cpu"
                dtype = torch.float16 if device == "cuda" else torch.float32
                self.torch, self.device = torch, torch.device(device)
                self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, padding_side="left")
                self.model = AutoModelForCausalLM.from_pretrained(self.model_name, dtype=dtype).to(self.device).eval()

    def _prompt(self, text: str, error: str | None) -> str:
        return self.tokenizer.apply_chat_template(_messages(text, error), tokenize=False, add_generation_prompt=True) + "{"

    def generate(self, prompts: list[str]) -> list[str]:
        self._load()
        batch = self.tokenizer(prompts, return_tensors="pt", padding=True).to(self.device)
        with self.torch.no_grad():
            out = self.model.generate(**batch, max_new_tokens=self.max_new_tokens, do_sample=False,
                                      pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id)
        n = batch["input_ids"].shape[1]
        return ["{" + t for t in self.tokenizer.batch_decode(out[:, n:], skip_special_tokens=True)]

    def plan(self, text: str, error: str | None, timeout: float) -> QueryPlan:
        self._load()
        return parse_plan(self.generate([self._prompt(text, error)])[0])

    def plan_many(self, texts: list[str]) -> list[QueryPlan | None]:
        """One batched pass, then a one-by-one retry for invalid replies. None where the retry failed too."""
        self._load()
        out: list[QueryPlan | None] = []
        for text, reply in zip(texts, self.generate([self._prompt(t, None) for t in texts])):
            try:
                out.append(parse_plan(reply))
            except PlanError as exc:
                try:
                    out.append(parse_plan(self.generate([self._prompt(text, str(exc))])[0]))
                except PlanError:
                    out.append(None)
        return out


def make_backend(name: str | None = None, env=None):
    """The backend named by `name` or VOCALOCATE_LLM_BACKEND; unset means openai if VOCALOCATE_LLM_URL is set,
    else rules. The Claude API is never chosen implicitly: an ANTHROPIC_API_KEY that happens to be set
    (other tools use it) must not start sending the user's queries off the device."""
    env = os.environ if env is None else env
    name = (name or env.get("VOCALOCATE_LLM_BACKEND") or "").strip().lower()
    if not name:
        name = "openai" if env.get("VOCALOCATE_LLM_URL") else "rules"
    if name == "openai":
        url = env.get("VOCALOCATE_LLM_URL") or ""
        if not url:
            raise ValueError("the openai backend needs VOCALOCATE_LLM_URL (an OpenAI-compatible base URL ending in /v1)")
        if not url.lower().startswith(("http://", "https://")):
            raise ValueError("VOCALOCATE_LLM_URL must start with http:// or https://")
        return OpenAIBackend(url, env.get("VOCALOCATE_LLM_MODEL") or "default",
                             env.get("VOCALOCATE_LLM_KEY") or None)
    if name == "anthropic":
        if not env.get("ANTHROPIC_API_KEY"):
            raise ValueError("the anthropic backend needs ANTHROPIC_API_KEY")
        return AnthropicBackend(env["ANTHROPIC_API_KEY"], env.get("VOCALOCATE_ANTHROPIC_MODEL") or DEFAULT_ANTHROPIC_MODEL)
    if name == "local":
        return LocalBackend(env.get("VOCALOCATE_LOCAL_LLM") or DEFAULT_LOCAL_LLM, env.get("VOCALOCATE_LLM_DEVICE") or "cpu")
    if name == "rules":
        return RulesBackend()
    if name == "fake":
        return FakeBackend()
    raise ValueError(f"unknown LLM backend {name!r}; choose openai, anthropic, local, rules or fake")


# -- the agent: cache, timeout, retry, fallback ------------------------------------------------------
@dataclass
class PlanResult:
    plan: QueryPlan
    source: str  # "llm:<backend>", "rules" (no LLM configured) or "fallback" (the LLM failed or timed out)
    ms: float
    cached: bool = False
    error: str = ""

    def public(self) -> dict:
        out = {"plan": self.plan.to_dict(), "source": self.source, "ms": round(self.ms, 1), "cached": self.cached}
        if self.error:
            out["error"] = self.error
        return out


class QueryAgent:
    """Plans queries with `backend`, never taking longer than `timeout` seconds per call.

    The backend runs on a worker thread; on timeout the caller gets the rules plan at once while
    the call finishes in the background and still fills the cache, so the next refine is instant.
    Only LLM plans are cached; a fallback is recomputed (it is cheap) so a later call can retry the LLM.
    """

    def __init__(self, backend=None, timeout: float = 8.0, cache_size: int = 256, workers: int = 2):
        self.backend = backend if backend is not None else RulesBackend()
        self.timeout, self.cache_size = timeout, cache_size
        self.cache: OrderedDict[str, QueryPlan] = OrderedDict()
        self._lock = threading.Lock()
        self._pending: dict[str, object] = {}
        self._waiting: dict[str, int] = {}  # keys a plan() call is blocked on: never cancelled as stale
        self._pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="query-agent")

    @property
    def name(self) -> str:
        return self.backend.name

    @staticmethod
    def key(text: str) -> str:
        return " ".join(text.lower().split())

    def cached(self, text: str) -> QueryPlan | None:
        with self._lock:
            plan = self.cache.get(self.key(text))
            if plan is not None:
                self.cache.move_to_end(self.key(text))
            return plan

    def _remember(self, key: str, plan: QueryPlan) -> None:
        with self._lock:
            self.cache[key] = plan
            self.cache.move_to_end(key)
            while len(self.cache) > self.cache_size:
                self.cache.popitem(last=False)

    def _run(self, text: str, key: str) -> QueryPlan:
        """Backend call, retried once if the reply was not a valid plan. The retry is told what was wrong
        (the validation message only, never local error text). Transport errors are not retried. Caches the plan."""
        try:
            try:
                plan = self.backend.plan(text, None, self.timeout)
            except PlanError as exc:
                log.info("query plan attempt 1 was invalid: %s", exc)
                plan = self.backend.plan(text, str(exc), self.timeout)
            self._remember(key, plan)
            return plan
        finally:
            with self._lock:
                self._pending.pop(key, None)

    def _submit(self, text: str, key: str):
        """The pending call for `key`, started if needed. Latest wins: queued calls for other texts
        (stale prefixes of what the user is typing) are cancelled, so the final text never waits
        behind them; a text some plan() call is waiting for is never cancelled. Calls already
        running finish and still fill the cache."""
        with self._lock:
            for other, f in list(self._pending.items()):
                if other != key and other not in self._waiting and f.cancel():
                    del self._pending[other]
            fut = self._pending.get(key)
            if fut is None:
                fut = self._pending[key] = self._pool.submit(self._run, text, key)
            return fut

    def prefetch(self, text: str) -> None:
        """Start planning in the background (e.g. while stage-1 results are shown). No-op for rules or a cached plan."""
        key = self.key(text)
        if key and self.name != "rules" and self.cached(text) is None:
            self._submit(text, key)

    def plan(self, text: str) -> PlanResult:
        t0 = time.perf_counter()
        key = self.key(text)
        if not key:
            raise ValueError("type what you are looking for first")
        hit = self.cached(text)
        if hit is not None:
            return PlanResult(hit, f"llm:{self.name}", 1000 * (time.perf_counter() - t0), cached=True)
        if self.name == "rules":
            return PlanResult(rules_plan(text), "rules", 1000 * (time.perf_counter() - t0))
        with self._lock:
            self._waiting[key] = self._waiting.get(key, 0) + 1
        try:
            plan = self._submit(text, key).result(timeout=self.timeout)
            return PlanResult(plan, f"llm:{self.name}", 1000 * (time.perf_counter() - t0))
        except FutureTimeout:
            error = f"the {self.name} model took longer than {self.timeout:g} s"
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        finally:
            with self._lock:
                self._waiting[key] -= 1
                if not self._waiting[key]:
                    del self._waiting[key]
        log.info("query plan fell back to rules: %s", error)
        return PlanResult(rules_plan(text), "fallback", 1000 * (time.perf_counter() - t0), error=error)

    def hint(self, text: str, max_words: int = 3) -> tuple[str, str]:
        """A short voice-search hint for `text`, without waiting for a model: (hint, source).

        Short hints and lists of hint words ("metallic short high-pitched distant") pass through. A
        sentence (more than `max_words` words, with stopwords or a negation) uses a cached LLM plan's
        hint if there is one, else the rules hint, and starts the LLM plan in the background for next time.
        """
        words = _SPLIT.split(text.lower())
        if len(text.split()) <= max_words or not any(w in STOPWORDS or w in NEGATORS for w in words):
            return text, "as typed"
        hit = self.cached(text)
        if hit is not None and hit.hint:
            return hit.hint, f"llm:{self.name}"
        self.prefetch(text)
        return rules_plan(text).hint, "rules"
