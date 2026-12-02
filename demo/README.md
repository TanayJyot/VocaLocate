# VocaLocate demos: semi-hard negative mining

Two working versions of VocaLocate from the "Semi-Hard Negative Mining Approach"
table in *Project Feature - List to Confirm*, built on top of the A2 data
pipeline in [`../pipeline`](../pipeline):

| | **A. Retrieval-driven mining** | **B. Pre-constructed metadata-guided mining** |
| --- | --- | --- |
| Idea | Learn from the real retrieval mistakes the baseline makes | Teach fine distinctions between SFX that metadata says are related, even if they are not current mistakes |
| Negative | A non-target real SFX the baseline already ranks highly (top-K) | A non-target real SFX from a pool built from category / tags before fine-tuning |
| False-negative guard | Drop other takes of the target's recording (metadata) and audio near-duplicates (top 1% SFX-SFX similarity); never take candidates scored above the positive | Other takes of the target's recording are never in the pool; same near-duplicate filter |
| Semi-hard rule | Keep `s_pos − band < s_neg < s_pos`, sample from the band (not just the top wrong result) | Same band on the metadata pool, filled tier by tier: same category + tags → same category → shared tags |
| Training example | same imitation + correct SFX + semi-hard negative SFX | same |
| Code | `mining.py` (`strategy="retrieval"`) | `mining.py` (`strategy="metadata"`) |

Both start from the same QVIM baseline and are fine-tuned the same way
(contrastive + triplet loss). A third fine-tune with **random** real-SFX
negatives is the control from stage 5 of the technical flow: it shows whether
mining helps beyond simply training for longer. Metadata is only read at
training time. Searching a user's library never needs it.

## Models

| Part | Default | Option | Notes |
| --- | --- | --- | --- |
| Voice encoders (imitation + SFX) | small CNN from scratch (`--encoder cnn`) | **`--encoder mobilenetv3`**: EfficientAT `mn10_as`, AudioSet-pretrained | The QVIM challenge baseline's encoder. Both towers start from the same weights and the 960-value pooled features are the embedding. The model code is vendored in `efficientat/` (MIT); weights download to `~/.cache/efficientat` on first use. The CNN stays as the default so tests and CPU demos need no download. |
| Text branch | off | **`--text-branch`**: frozen CLAP, `laion/clap-htsat-unfused` via Hugging Face `transformers` | Stage 6-7: hints such as "metallic short" are scored against every SFX's CLAP audio embedding and fused with the voice score, `α·z(voice) + (1 − α)·z(text)`, with α tuned on validation. We use LAION CLAP instead of Microsoft's msclap (cited in A1) because msclap pins `numpy<2` and needs a CUDA-matched torchaudio, which break the pipeline's pyarrow. LAION-Audio-630K includes AudioCaps, Clotho, Freesound and BBC Sound Effects, so text scores on those sets will look optimistic (A2 Part Two). |

`vocalocate-demo fetch-models` downloads both sets of weights and prints a quick check.

## How it follows the A2 pipeline

```
synthetic SFX + imitations ──► pipeline dataset flow (sfx_meta ingester)
   (A2 "data we can generate")     bronze raw_files → silver clips, pairs, sfx_metadata
                                   → gold log-mel features, grouped splits → DuckDB
                                                       │
            v_training_pairs, v_sfx_candidates ◄───────┘
                     │
   1. baseline dual encoder (contrastive)                         train split
   2-3. mine negatives: retrieval / metadata / random  ──► gold hard_negatives table,
                                                           pipeline_runs (flow "mining")
   4. fine-tune one model per strategy                            train split
   5. keep each model's best epoch by validation MRR              val split only
   8. score the frozen models once                                test split
                     │
   messy library (held-out SFX renamed SFX_0001.wav in project folders)
          ──► pipeline library flow (incremental) ──► gold embeddings table (cached per model)
          ──► search with a held-out imitation
```

What was added to the pipeline for this (all covered by its tests):

* `ingest/sfx_meta.py`: an ingester for any SFX dataset with a metadata CSV
  (`file, role, sound_id, imitates, category, tags, recording_id, ...`). Clips
  cut from one recording share a group key, so they never straddle splits.
* New tables: `sfx_metadata` (silver, the SFX_Metadata wish-list schema),
  `embeddings` and `hard_negatives` (gold; the "mined hard negatives" dataset
  from A2 Part Two, the relevance schema with a model score instead of a rating).
* New views: `v_sfx_candidates` (every clean reference/library SFX with split
  and metadata) and `v_hard_negatives` (mined negatives joined with metadata);
  `v_training_pairs` now carries the feature paths.

## The app

VocaLocate is a local desktop app: hum or say a sound, and it finds the matching file in your
sound folders. Nothing is uploaded.

```bash
cd demo
pip install -e ../pipeline -e '.[text]'   # Python 3.11+; [text] adds the CLAP text hint
vocalocate                                # opens the app window
```

On Windows, `scripts/install_windows.ps1 -Wheels <dir> [-Models <dir>] [-Autostart]` installs from
the two wheels (`pip wheel --no-deps -w dist ../pipeline .`) into `%LOCALAPPDATA%\VocaLocate\venv`,
optionally imports trained models, and adds a Start-menu shortcut.

`vocalocate` starts the background server if it is not already running (one instance per data
dir), waits for it, and opens its own window (Edge or Chrome in app mode, else your default
browser). `vocalocate --background` starts the server without a window; `vocalocate --serve` runs
it in the current process (this is what the launcher starts, logging to `logs/server.log`).
`--home DIR` overrides the data dir.

**Data dir:** `%LOCALAPPDATA%\VocaLocate` on Windows (`~/Library/Application Support/VocaLocate` on
macOS, `~/.local/share/vocalocate` on Linux), or `VOCALOCATE_HOME`. It holds `lake/` (library index,
cached embeddings, installed models), `settings.json` (libraries, preferred model, autostart),
`server.json` and `logs/`.

**First run** is a two-step setup screen:

1. *Import models*: pick a folder of model files, a `.pt` per model plus `fusion.json`, for example a
   run's `lake/models/vis`. They are copied into the data dir.
2. *Add your sound folder*: pick the folder to search. Indexing runs in the background and search
   works as soon as the first model's index is ready.

**Later launches** restore the saved libraries from the cached index straight away and rescan them in
the background (incremental: only new or changed files are embedded). A folder that is missing, such
as an unplugged drive, keeps its cached index.

**Searching** is one screen. Press Space to start recording and Space again to stop; the search runs
automatically. Recording always uses the operating system's default input, not a microphone picked
in the browser's site settings; to record from another mic, make it the system default. Typing in the hint box re-ranks the results (a short delay after you stop typing)
using the cached query embedding. Up/Down moves through the matches, Enter plays the selected one
(5-second preview), and each result can be dragged into an editor or shown in its folder. The
model (the shared model by default when it is installed; otherwise VocaLocate B, A or the baseline)
is chosen in the settings popover (the sliders button, top right).

**Start when I sign in** (Windows, off by default) is a setting in the app. It puts `VocaLocate.vbs`
in your Startup folder, which starts the background server with no window. Turning it off deletes
the file.

| Setup | Search results |
| --- | --- |
| ![Setup screen](docs/app_setup.png) | ![Results screen](docs/app_results.png) |

[`docs/app_walkthrough.mp4`](docs/app_walkthrough.mp4) shows the previous UI (demo CNN model,
synthetic library, Chromium's fake microphone); the flow is the same but the screens differ.

The server is standard-library Python (`app.py`) and binds to 127.0.0.1 only. Every request must
carry a localhost `Host` header, a request with an `Origin` must come from the same localhost
origin, and requests with a body must be JSON, which blocks DNS-rebinding and cross-site requests
from web pages. It serves only files that are in a library index.

### Dev and demo path

The older command serves a pipeline run directly, without the data dir or onboarding:

```bash
vocalocate-demo app --workdir demo_out            # after `vocalocate-demo run`; opens on http://127.0.0.1:8765
vocalocate-demo app --workdir demo_mn_491 --text  # MobileNetV3 run with CLAP text hints
vocalocate-demo app --lake demo_out/lake --root ~/SFX --name mine --text
# the chosen model (see "Choosing the app's model"): the shared encoder from round 3, seed 492
vocalocate-demo app --lake ~/vocalocate/lake --models runs_vim/models/vimsketch/recipe-492 --source vimsketch     --root ~/SFX --name mine --text
```

`--models` points the app at any folder of trained `.pt` files, such as a recipe run. The first
model present in the order `shared`, `metadata` (B), `retrieval` (A), `baseline`, `random` is the
default, so a recipe folder opens on the shared model. The lake only holds the user's library
index, so it can be a fresh folder.

## Text search and the LLM query-rewriting workflow

You can also search the library by typing, with no imitation at all ("the whoosh when a sword
swings past, no music"). This is the generative part of the project: a language model rewrites the
request into the queries the two retrievers understand. Two pieces of course feedback shaped it:
add a generative component, and do not be slower than a Spotlight bar. So **the LLM never blocks
the first results**.

**Two stages** (`textsearch.py`, `POST /api/text-search`, contract in `APP_CONTRACT.md`):

1. *Instant* (every debounced keystroke). The raw text goes to two retrievers, and their rankings are
   merged with Reciprocal Rank Fusion (RRF, k = 60). One retriever is BM25 over the tokens of each
   file name and its two parent folders; SFX libraries are usually named descriptively. The other is
   CLAP text-to-audio, using the library's cached CLAP audio embeddings. No LLM call is made here;
   the request only starts planning the query in the background.
2. *Refined* (sent automatically once the instant results are on screen). The LLM rewrite's plan
   adds 2-4 CLAP-style captions, each its own ranking. Its file-name keywords, with synonyms and
   onomatopoeia, are added to the BM25 query. Its negative terms enter as down-weighted lists
   (weight -0.5). Everything is fused with RRF, and the UI swaps the refined results in place. It
   also shows the plan ("Searched for: ..."), which the user can edit and re-run.

**The query-rewriting workflow** (`query_agent.py`; the code calls it the "query agent") asks the model for a JSON plan
`{captions, keywords, negative, hint}`. How the output is shaped depends on the backend:
* `anthropic`: Claude structured outputs (`output_config.format` with the plan's JSON schema), so the
  reply is schema-constrained. No forced tool call and no `temperature`: the default model, Claude
  Haiku 5.5, rejects non-default sampling parameters with a 400, and newer Opus and Sonnet models reject
  forced `tool_choice`, so structured outputs is the mechanism that works across current models.
* `openai`: the JSON schema as `response_format` (`json_schema`, strict). The output is
  schema-constrained only if the server honours that field. We have not tested this against a real
  server; the adapter is tested against a fake one.
* `local`: **prompting only, not constrained decoding.** The model gets the schema in the system
  prompt plus one worked example, and its reply is prefilled with `{`. Nothing stops it from writing
  an invalid plan (the 0.5B model does, for 87 of 1,000 CAPTDURE captions even after the retry).

So only the API backends get true schema-constrained output. Every reply, from every backend, is
validated against the schema afterwards. A reply that is not a valid plan is retried once, with
the validation error (transport errors are not retried). The plan is cached per query (LRU). Any
error, or the hard timeout (`VOCALOCATE_LLM_TIMEOUT`, default 8 s), falls back to
a deterministic **rules** plan: stopwords stripped, negations ("no music") turned into negative
terms, and a small sound-synonym lexicon. A call that times out still finishes in the background
and fills the cache.

Backends are chosen by environment variables only; no host or key lives in the repo:

| `VOCALOCATE_LLM_BACKEND` | what it uses | settings |
|---|---|---|
| `openai` (default if `VOCALOCATE_LLM_URL` is set) | any OpenAI-compatible `/v1/chat/completions`: Ollama, vLLM, LM Studio, llama.cpp | `VOCALOCATE_LLM_URL` (base URL ending in `/v1`), `VOCALOCATE_LLM_MODEL`, `VOCALOCATE_LLM_KEY` |
| `anthropic` (only when set explicitly) | Claude Messages API | `ANTHROPIC_API_KEY`, `VOCALOCATE_ANTHROPIC_MODEL` (default `claude-haiku-5-5`) |
| `local` | a Hugging Face instruct model run with transformers, loaded on first use | `VOCALOCATE_LOCAL_LLM` (default `Qwen/Qwen2.5-0.5B-Instruct`), `VOCALOCATE_LLM_DEVICE` (`cpu` default, `cuda`, `auto`) |
| `rules` (default otherwise) | no model | none |

**Privacy.** The product promise is that audio and libraries never leave the device, and the rewrite
keeps it. The only thing sent to a model is the text the user typed into the search box (or a
sentence-long voice-search hint), with a fixed system prompt and one worked example; on a retry, also
the validation error about the model's own reply. File names, folder names, paths and audio are never
sent: the plan is made from the typed text alone, and retrieval over the library runs afterwards, on
this machine. A test plants a marker in the library's file and folder names and checks every request
body (`test_only_the_typed_text_ever_reaches_a_remote_llm`). Nothing is sent anywhere unless a backend
is configured. `rules` and `local` never use the network to plan, although `local` downloads its model
weights from Hugging Face on first use. `openai` sends the typed text to the URL you give it, which
can be a server on your own machine. `anthropic` sends it to the Claude API and is never switched on
just because an `ANTHROPIC_API_KEY` happens to be set.

Voice search uses the rewrite too. When the hint typed next to an imitation is a sentence (more than
three words, including a stopword or a negation), `/api/search` with `hint_agent: true` replaces it with the plan's short `hint`. That is
a cached LLM plan if one exists, else the rules rewrite, so the voice search never waits for a model
either.

*Workflow, not agent.* This is an LLM query-rewriting **workflow**, not an autonomous agent (the
distinction from the course's Week 4). It makes one structured call per query: the model does not
choose tools, loop or observe results, and the retrieval steps around it are fixed code. Only the
identifiers keep the course feedback's word "agent" (`query_agent.py`, `QueryAgent`, the `agent` JSON
field). Making it a true agent (letting the model see the first results and re-plan) is the obvious next
step. It would cost one more LLM round trip, which the latency numbers below show is only
affordable on a GPU.

### Does the LLM help? (human-written queries; `demo/results/text_agent/`)

`python scripts/eval_text_agent.py plans|eval|latency` reproduces everything (the exact commands are in
the script's docstring). Every query is written by a person: the 50 ESC-50 class labels, and the
CAPTDURE crowd captions (written in Japanese; we use the English translations that ship with the
dataset). The LLMs only rewrite the queries. Planners:
* `rules`
* Qwen2.5-Instruct 0.5B, 1.5B and 3B.

The quality plans were generated greedily on the GPU in fp16. The same weights in fp32 on the CPU give
the identical plan for 46/50 (0.5B) and 49/50 (1.5B) ESC-50 labels. 95% CIs are percentile
bootstrap over queries, and differences are paired against the raw query.

| ESC-50, 50 labels x 2,000 clips | mAP | R@1 | nDCG@10 | mAP diff vs raw [95% CI] |
|---|---|---|---|---|
| raw label -> CLAP | **0.869** | 0.92 | 0.911 | - |
| "the sound of a {label}" -> CLAP | 0.809 | 0.90 | 0.897 | -0.060 [-0.101, -0.017] |
| rules plan, raw + captions, RRF | 0.857 | 0.92 | 0.912 | -0.012 [-0.040, +0.012] |
| Qwen 0.5B plan, raw + captions, RRF | 0.771 | 0.92 | 0.856 | -0.098 [-0.152, -0.046] |
| Qwen 1.5B plan, raw + captions, RRF | 0.826 | 0.94 | 0.907 | -0.043 [-0.088, -0.001] |
| Qwen 3B plan, raw + captions, RRF | 0.789 | 0.84 | 0.858 | -0.080 [-0.136, -0.025] |
| Qwen 3B plan, captions only | 0.699 | 0.80 | 0.784 | -0.170 [-0.248, -0.095] |

| CAPTDURE, same 1,000 captions x 1,044 clips | MRR | R@10 | nDCG@10 | class R@1 | MRR diff vs raw [95% CI] |
|---|---|---|---|---|---|
| raw caption -> CLAP (= `benchmark-text`) | 0.053 | 0.110 | 0.190 | 0.448 | - |
| file-name BM25 only | 0.023 | 0.041 | 0.123 | 0.324 | -0.030 [-0.040, -0.020] |
| stage 1: CLAP + BM25, RRF | 0.057 | 0.117 | 0.208 | 0.502 | +0.004 [-0.002, +0.010] |
| refined, rules plan | **0.062** | **0.128** | **0.211** | **0.515** | +0.009 [-0.000, +0.018] |
| refined, Qwen 0.5B plan | 0.055 | 0.119 | 0.196 | 0.476 | +0.002 [-0.007, +0.011] |
| refined, Qwen 1.5B plan | 0.053 | 0.125 | 0.205 | 0.496 | +0.000 [-0.007, +0.008] |
| refined, Qwen 3B plan | 0.055 | 0.114 | 0.198 | 0.494 | +0.002 [-0.007, +0.011] |

On all 4,902 CAPTDURE captions, Qwen 1.5B's refined search is +0.002 MRR [-0.001, +0.005] over the
raw query; with its captions alone it is -0.007 [-0.011, -0.003]. The raw row reproduces our earlier `vocalocate-demo benchmark-text` run on CAPTDURE exactly (a local
output, `runs_real/bench_text_captdure.txt`, not in the repository)
(MRR 0.052, R@10 0.112, nDCG@10 0.195). Stage 1 is +0.003 MRR [+0.001, +0.006], and the refined
rules-plan search is +0.005 [+0.002, +0.009] with class R@1 0.454 -> 0.525. Both gains are small, but
their intervals exclude zero.

Two caveats on these numbers:
* **ESC-50 may be partly in CLAP's training data.** ESC-50 clips come from Freesound, which is in
  LAION-Audio-630K (see `text.py`). The absolute ESC-50 numbers may therefore be optimistic. The
  paired comparisons between query rewrites over the same clips still hold.
* **The rules lexicon contains some CAPTDURE class words** (clock, door, keyboard, knock, tap, water). The
  refined rules row is therefore partly a fit of the lexicon to this benchmark, so the hybrid claim
  below rests on stage 1, which uses no lexicon.

What this says, honestly:
* **The LLM rewrite does not improve retrieval on these benchmarks; on ESC-50 it hurts.** A clean
  class label such as "dog" is already the ideal CLAP query. Replacing it with paraphrases (the 3B
  model's "a woof from a canine") moves away from CLAP's training captions, and the captions-only
  rows show the damage. Keeping the raw query in the fusion limits it. Weighting the raw query as
  much as all the captions together (an ablation in `results.md`) halves the loss for 0.5B and 3B
  (-0.098 -> -0.044, -0.080 -> -0.040 mAP) but barely changes it for 1.5B (-0.043 -> -0.039).
* **Model size does not rescue it.** 1.5B is the least harmful on ESC-50 and 3B is not better than
  1.5B. On CAPTDURE no LLM planner differs from the raw query by more than the CI. The 0.5B model also
  produced 87 plans out of 1,000 that were still invalid after one retry. They fell back to rules,
  which is the fallback working as designed.
* **What helps is the hybrid**, i.e. file names fused with CLAP by RRF. Stage 1, which uses no
  lexicon and no LLM, gives +0.003 MRR [+0.001, +0.006] and lifts class R@1 from 0.45 to 0.51 on all
  4,902 captions. CAPTDURE's file names name the class (`microwave/...`), so BM25 cannot find the
  exact take, only the class. In a real SFX library with descriptive names this signal is stronger,
  and these benchmarks cannot measure it.
* **RRF vs score fusion (ablation; paired CIs in `results.md`).** Over the same CLAP lists, a mean
  of per-query z-scored cosines beats RRF on ESC-50 for every planner, by +0.018 to +0.028 mAP (all
  CIs exclude zero). On CAPTDURE the two tie, with differences of at most +0.002 MRR inside the CI.
  RRF stays in the app because it also has to fuse BM25, whose scores are on an unrelated scale and
  undefined for non-matching files. A better design suggested by this ablation: z-fuse the CLAP
  lists into one list first, then RRF that list with BM25.
* Neither benchmark has what the rewrite is for: vague or compositional requests ("the whoosh when a
  sword swings past, no music") over files named in a different vocabulary. A human-written benchmark
  of such requests over a descriptively named library would be the right test; we have none, and
  we did not let an LLM write one.

### Latency (`demo/results/text_agent/latency.md`)

The figures below are for 60 queries run one at a time on a laptop (20-thread CPU, RTX 3070 Ti
Laptop 8 GB, fp16 on the GPU), with a library of 1,044 clips. **Latency on this laptop is not stable
from run to run.** We measured three times: once before the final review fixes, then twice on the
final code (they do not change the planners, and add well under 1 ms to the retrieval stages). Each
cell gives the range over the three runs, as low-high. Identical code differed by up to 3x between
runs, with GPU and CPU rows moving independently (thermal and background load on a laptop, on mains
power). `latency.md` and `latency.json` hold the latest run, and `latency_run1.md` holds the other
run on the final code; the first run is in git history.

| stage or planner | p50 | p95 |
|---|---|---|
| stage 1, instant (CLAP text encoder on CPU + BM25 + RRF) | **23-56 ms** | **33-78 ms** |
| refine retrieval once a plan exists (captions embedded + RRF) | 24-62 ms | 37-80 ms |
| plan: rules | < 0.1 ms | < 0.1 ms |
| plan: Qwen2.5 0.5B, GPU | 2.1-5.8 s | 3.1-10.4 s |
| plan: Qwen2.5 1.5B, GPU | 2.4-6.1 s | 3.7-9.2 s |
| plan: Qwen2.5 3B, GPU | 3.5-10.4 s | 5.7-12.2 s |
| plan: Qwen2.5 0.5B, CPU (the reproducible default for `local`) | 3.4-7.2 s | 5.0-10.5 s |
| plan: Qwen2.5 1.5B, CPU | 8.3-15.2 s | 11.4-19.4 s |

Stage 1 stayed under the 50 ms target in two of the three runs (p50 29 ms and 23 ms) and missed it
in the slowest (56 ms). Even then it stayed far below the LLM, which costs seconds on this hardware
in every run. That gap is exactly why the LLM never blocks the first results.

With the default 8 s timeout, some CPU 0.5B plans fall back to the rules plan (the slowest ones, and
the first, which includes the model load). The CPU 1.5B model falls back for most queries (p50 above
8 s in every run), so raise `VOCALOCATE_LLM_TIMEOUT` if you use it. A call that falls back still
finishes in the background and is cached.

A local server with a GPU (llama.cpp, vLLM) or a hosted model via the `openai` or `anthropic`
backends is the practical way to get sub-second plans. We could not reach either during the
evaluation, so those adapters are tested only against fake servers.

## Latency

People judge a search box against Spotlight, so we measure the query path the app actually runs:
`AppState.search` and the HTTP handler around it. Every search response now carries a `timings`
field with server-side milliseconds per stage (APP_CONTRACT.md). The app shows it as the tooltip
on the "… ms" in the results summary. `vocalocate-demo latency` drives a real index through every
scenario a user hits and reports p50/p95/p99/mean per stage:

```powershell
$env:PYTHONPATH = "demo/src;pipeline"
vocalocate-demo latency --workdir <scratch> --library <ESC-50>/audio `
    --queries <qvim-dev>/DEVUpdatedDataset/Queries --model runs_vim/models/vimsketch/recipe-492/shared.pt `
    --text --device cpu --out demo/results/latency/after-cpu   # --device cuda for the GPU column
```

**What it runs.**
* The library is ESC-50 (2,000 real 5-second clips), indexed into a fresh scratch lake with the
  app's model (shared encoder, VimSketch seed 492).
* The queries are 20 QVIM DEV imitations spread over its categories. There are 30 repeats per
  scenario and k = 10.
* Scenarios:
  * cold voice: the first query after the model loads.
  * warm voice: a new recording each time.
  * first hint: the first text hint on a freshly indexed library.
  * new hint: the same recording with a different hint each time. This is what typing does.
  * repeated hint: the same recording and hint again.
  * HTTP: the warm voice and repeated hint scenarios through the real handler and socket.
  * load: 1, 4 and 8 concurrent HTTP clients, 48 warm voice searches per level.
* Libraries of 1k, 10k and 100k clips are **synthetic**. The real SFX and CLAP vectors are tiled,
  jittered with N(0, 0.01²) noise and re-normalised, then registered in the scratch lake and
  warehouse like a real library. So the text path does the real Parquet and warehouse work, but
  nothing is re-embedded.

**Results.**
* All results are in [`results/latency/`](results/latency): `before-cpu`, `after-cpu`,
  `after-cuda` (JSON and markdown) and `query_encoder` (the ONNX and quantisation study).
* **Before** is commit `cda5d70` (now `a402a90` after rebasing on main): the timings
  instrumentation only, with no behaviour change.
* Hardware: an i9-12900H laptop (6P+8E cores, 20 threads), Windows 11, torch 2.11 with 14
  intra-op threads, onnxruntime 1.31, and an RTX 3070 Ti Laptop GPU for the CUDA column.
* Unless noted, each search ran alone (concurrency 1). Other jobs, including other workstreams' test
  runs, shared the machine, and the load changed between runs. Across four AFTER runs of nearly the same
  code, warm voice p50 ranged from 17.8 to 35 ms and the CLAP text forward (`text_embed`) from 20.8 to
  88 ms. BEFORE and the final AFTER also ran under different background load. Stages that changed by
  2x or more (most here change 3x to 3000x) are real; smaller differences may not be.

**Budget, and where we stand.** The course audit asked for the first and third targets (warm voice
p95 < 150 ms end to end on a laptop CPU, typed-text p95 < 50 ms) after a first AFTER run existed. We
added the other four. "p95" is over 30
searches, or 48 for the load rows.

| Target (laptop CPU unless noted) | Before | After | Met? |
|---|---|---|---|
| Warm voice search, end to end over HTTP, 1 client: p95 < 150 ms | 193 ms | **75 ms** | yes |
| Re-rank with a hint already used (typing back and forth), over HTTP: p95 < 50 ms | 30 ms | **21 ms** | yes |
| A new hint (typing a new word, server side): p95 < 50 ms | 510 ms | **120 ms** (30.6 ms in an earlier AFTER run at `7f8a1f0` on a quieter machine, not in the committed results; 46 ms on the GPU) | CPU no, GPU yes |
| First hint after a library is indexed: < 1 s | **411 s** | **140 ms** (once the background CLAP precompute has finished, 366-460 s on the CPU; a hint sent during it gets voice-only results with `text_ignored`) | yes |
| Warm voice over HTTP with 4 concurrent clients: p95 < 150 ms | (not measured) | **104 ms** | yes |
| Warm voice over HTTP with 8 concurrent clients: p95 < 150 ms | (not measured) | **187 ms** | no (CPU saturated) |

What a new hint still costs is CLAP's text forward: one 12-layer transformer pass, 20 ms on an idle
CPU and 60-90 ms in the final run, while other jobs were using the machine. The cache makes every
hint after the first free (`repeated hint`). Getting under 50 ms on a busy CPU would take a
smaller or quantised text tower, or ONNX for CLAP's text encoder as well (not done).

**Before → after, p50 / p95 ms** (server side, from `timings.total`, except the HTTP rows, which are
client-side round trips; GPU = `--device cuda`, run at `729a2b7`):

| Scenario | Library | Before (CPU) | After (CPU) | After (GPU) |
|---|---|---|---|---|
| cold voice (first query after load, n = 1) | 2,000 | 81.5 | 33.2 | 56.0 |
| warm voice | 2,000 | 69.8 / 97.7 | **25.9 / 33.6** | 38.3 / 46.5 |
| first hint (n = 1) | 2,000 | **411,016** | **139.9** | 83.2 |
| new hint (same recording) | 2,000 | 455.2 / 510.1 | 90.6 / 120.1 | 34.2 / 46.2 |
| repeated hint | 2,000 | 2.0 / 2.2 | 1.6 / 1.8 | 1.1 / 1.6 |
| HTTP warm voice | 2,000 | 138.9 / 192.9 | **41.2 / 75.4** | 93.7 / 139.8 |
| HTTP repeated hint | 2,000 | 10.0 / 29.5 | 11.5 / 21.2 | 8.9 / 41.9 |
| voice (query cached) | 1,000 (synthetic) | 1.3 / 1.5 | 0.8 / 0.9 | 0.8 / 0.8 |
| new hint | 1,000 (synthetic) | 302.3 / 325.1 | 1.4 / 1.5 | 1.1 / 1.3 |
| voice (query cached) | 10,000 (synthetic) | 5.6 / 5.9 | 1.9 / 9.3 | 1.6 / 1.7 |
| new hint | 10,000 (synthetic) | 1,602 / 1,770 | 3.3 / 4.4 | 2.7 / 2.9 |
| voice (query cached) | 100,000 (synthetic) | 45.1 / 58.3 | **12.3 / 13.6** | 9.1 / 10.5 |
| new hint | 100,000 (synthetic) | 9,881 / 13,961 | **20.2 / 24.4** | 15.9 / 17.7 |

* **Synthetic sizes.** At those sizes the recording's embedding is cached, so the rows time
  ranking and the text path. Their new hints reuse a cached text embedding (the hint strings
  repeat across sizes), so they time the library side: Parquet, warehouse and the matrix product.
* **p95 of "repeated hint" at 1k/10k/100k (in the JSON).** It includes the first use of that hint
  on the index: 6.8 s before and 17 ms after at 100k.

**Where a warm voice query's time goes, p50 / p95 ms (CPU):**

| Stage | Before | After |
|---|---|---|
| write temp file → **decode from memory** | 2.0 / 2.8 | 0.6 / 1.3 |
| clean (decode before; trim, resample to 32 kHz, loudness) | 23.6 / 30.3 | 10.9 / 13.9 |
| log-mel | 2.3 / 6.9 | 2.7 / 5.9 |
| encode (PyTorch → **ONNX Runtime**) | 37.7 / 60.0 | 10.7 / 12.2 |
| rank (scores, fusion, top-k) | 0.7 / 0.9 | 0.6 / 0.9 |
| annotate (path→position dict + 2nd matmul → none) | 0.9 / 1.0 | 0.1 / 0.2 |
| **total** | **69.8 / 97.7** | **25.9 / 33.6** |

For a new hint, the per-hint warehouse query (p50/p95 42/49 ms) and Parquet re-read/rewrite
(332/380 ms) are gone.
What remains is the CLAP text forward (`text_embed`) plus a 0.5 ms (N × 512) product.

**Load: concurrent HTTP clients sending warm voice searches** (after, CPU, 48 requests per level):

| Clients | QPS | p50 ms | p95 ms | p99 ms |
|---|---|---|---|---|
| 1 | 23.7 | 41.4 | 47.4 | 65.5 |
| 4 | 53.5 | 68.1 | 103.8 | 130.0 |
| 8 | 57.8 | 133.5 | 186.9 | 217.4 |

Throughput levels off at about 55-60 QPS from 4 clients up. Each search already uses several
cores (ONNX Runtime's and numpy's thread pools), so with 8 clients requests just share the CPU and
p95 roughly doubles. A desktop app serves one person, so the 1-client row is the realistic one.

**What changed** (each is measured above):
1. **CLAP audio embeddings at index time** (`AppState.warm_text`). Each library's CLAP matrix is
   built after indexing (after the indexing lock is released, so other libraries keep indexing, and
   abandoned if the library is deleted or re-indexed meanwhile) and again once CLAP loads, not on the
   first hint. It runs in the background
   (CPU 366-460 s for 2,000 clips, GPU 255 s). Decoding and resampling the files to 48 kHz on the CPU
   limits the GPU here. A hint sent during the build gets voice-only results with `text_ignored`
   instead of waiting minutes.
2. **In-memory CLAP matrices and text embeddings.** The matrix is kept on the `LibraryIndex`, shared
   between a library's model indexes and carried over to an unchanged re-scan when the clip lists
   match. Text embeddings are cached per hint string on the scorer.
3. **One pass for voice search.** One matmul, `argpartition` top-k with a deterministic tie order,
   and `id` / `voice_score` on each hit, so `AppState.search` no longer rebuilds a path→position dict
   or recomputes the product.
4. **ONNX Runtime query encoder** (`ort.py`, details below), plus a dummy forward at model load.
5. **No temp file.** The recording is decoded from memory. Writing, reopening and deleting a fresh
   temp file on Windows cost about 13-15 ms per query (the before `clean` includes that read).
6. **CLAP text warm-up** after the matrices are built, and **ONNX Runtime threads that sleep
   instead of spin**. Spinning ORT threads made the first CLAP text forward take 579 ms instead of
   65 ms (isolated with a probe). That was the last big piece of the first-hint latency.

**ONNX and quantisation verdict** for the imitation encoder ([`results/latency/query_encoder`](results/latency/query_encoder),
[`scripts/query_encoder_eval.py`](scripts/query_encoder_eval.py)). Batch 1 on the CPU at the default
14 threads, QVIM DEV test split, library vectors from the PyTorch SFX tower. p50 is the study's first
pass; its second pass (in brackets) ran under heavy background load and was slower for every variant:

| Variant | p50 ms | MRR | Cosine vs PyTorch (min) | Same top-10 |
|---|---|---|---|---|
| PyTorch fp32, `no_grad` (before) | 27.2 (75.8) | 0.2825 | 1 | 100% |
| PyTorch `inference_mode` | same within noise | 0.2825 | 1.000000 | 100% |
| **ONNX Runtime fp32 (adopted)** | **5.6 (17.6)** | **0.2825** | **1.000000** | **100%** |
| PyTorch dynamic int8 (Linear layers) | about 10% slower | 0.2825 | 0.9991 | **56%** (rejected) |
| PyTorch fp32 on the RTX 3070 Ti | 14.0 (16.4), first forward 0.85 s | – | – | – |

* **ONNX Runtime.** About 4x faster, with identical rankings. The study table above used a
  features-only export. The export the app ships (`ort.query_encoder`, the full tower) was checked
  separately on all 969 QVIM DEV test queries: MRR 0.2825 for both, min cosine 1.000000 and the
  same top-10 for every query
  ([`app_export_gate.json`](results/latency/query_encoder/app_export_gate.json)). The app exports the tower once per
  model (its version and weights), checks it against PyTorch at load and falls back to PyTorch if anything fails. It
  is CPU only and optional (`pip install onnxruntime`; `VOCALOCATE_ORT=0` turns it off).
* **int8.** MobileNet's Linear layers are its squeeze-excitation gates, so quantising them moved
  44% of top-10 lists even though MRR stayed the same. ONNX Runtime int8 needs the `onnx` package,
  which isn't installed, so it was not tried.
* **GPU.** It does not speed up the batch-1 query path. Over HTTP, the encode took 66 ms, apparently CUDA
  per-thread set-up in each new handler thread. It does speed up CLAP text (34 vs 90 ms) and the index-time
  precompute, so the desktop app's CPU default stays.

**No ANN index.** Brute-force scoring over 960-d float32 vectors costs 12 ms at 100k clips. That is
a memory-bound scan of 384 MB, and it grows linearly: about 120 ms at 1M. The rest of a warm query is
about 25 ms, so ranking only catches up with it at about 200k clips. Personal SFX libraries are
thousands to tens of thousands of clips (0.8-1.9 ms here). Past about 200k, the first steps would
be float16 vectors (half the bandwidth), then IVF/HNSW.

**Not done.** `clean` (11 ms) is now the largest voice stage. It is mostly scipy's `resample_poly`
from 44.1 to 32 kHz, which redesigns the same FIR filter on every call (about 1 ms, A5 Part 1).
A faster resampler would change the samples and the features. The UI also re-sends the whole
recording, base64-encoded, when only the hint changes (about 10 ms of the 11.5 ms HTTP repeated
hint). Sending a query id instead would remove that.

## Real data: Vocal Imitation Set, QVIM DEV and CAPTDURE

The synthetic set is too small and too unlike real audio to settle the mining question (see Results).
The same pipeline and commands run on real data:

* **Training and evaluation: the [Vocal Imitation Set](https://github.com/interactiveaudiolab/VocalImitationSet)**
  (`ingest-dataset --source vis`). It has 302 AudioSet classes, one imitated Freesound reference per
  class, and about 2,700 other recordings of the same classes (`non_reference`, the fine-grained
  distractors the dataset was built for). There are 5,601 accepted imitations. Mining metadata
  comes straight from the dataset:
  * category = AudioSet class, tags = its ontology path (depth 1-6),
  * recording = Freesound ID;
  * each imitator's own written description of the sound is the text hint for CLAP.
* **External benchmark: the QVIM challenge DEV set** (`ingest-dataset --source qvim_dev`,
  `vocalocate-demo benchmark --source vis --on qvim_dev`). The models never train or tune on it.
  The table prints next to the published MRRs: random 0.044, the challenge's MobileNetV3
  baseline 0.273, the winner 0.293. Those models trained on all of VimSketch, which is larger than
  the Vocal Imitation Set and contains it, so they are a reference point, not an equal comparison.
* **Text-branch benchmark: [CAPTDURE](https://zenodo.org/records/7965763)** (`ingest-dataset --source
  captdure`, `vocalocate-demo benchmark-text --on captdure`). 1,044 single-source household sounds
  the authors recorded themselves (14 classes), with 4,902 crowd-written captions. Each English
  caption ranks every clip with frozen CLAP. The audio is not from Freesound or AudioSet and the set
  postdates the CLAP models, so CLAP has not seen it (A2 Part Two reserves it for this test).

```bash
vocalocate-pipeline --config demo/configs/demo.toml --lake runs_real/lake --workers 6 \
    ingest-dataset --source vis --path ~/data/VocalImitationSet
vocalocate-pipeline --config demo/configs/demo.toml --lake runs_real/lake ingest-dataset --source qvim_dev --path ~/data/qvim-dev
vocalocate-demo --lake runs_real/lake -v train --source vis --encoder mobilenetv3 --text-branch \
    --device cuda --frames 1000 --batch-size 16 --epochs 20 --ft-epochs 5 --seed 490
vocalocate-demo --lake runs_real/lake benchmark --source vis --on qvim_dev
vocalocate-pipeline --config demo/configs/demo.toml --lake runs_real/lake ingest-dataset --source captdure --path ~/data/captdure
vocalocate-demo --lake runs_real/lake benchmark-text --on captdure --device cuda
vocalocate-demo app --lake runs_real/lake --source vis --root ~/SFX --text   # search your own library with these models
```

### Real-data results (MobileNetV3 + CLAP, 3 seeds: 490, 491, 492)

Trained on the Vocal Imitation Set train split (3,317 pairs), 20 baseline epochs and 5 fine-tuning
epochs per strategy, 1,000 frames, batch 16, on an 8 GB GPU (about 35 minutes per seed including
the QVIM DEV benchmark). Mining settings were picked on validation; every seed kept band 0.25 and
near-duplicate quantile 0.99.

**Vocal Imitation Set test split** (1,158 imitations), mean ± std over 3 seeds:

| model | R@1 | R@5 | MRR | fine MRR | nDCG@10 | Δ MRR vs baseline |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| QVIM baseline (no mining) | 0.170 ± 0.009 | 0.438 ± 0.005 | 0.295 ± 0.006 | 0.853 ± 0.010 | 0.323 ± 0.004 | – |
| Control: random negatives | 0.168 ± 0.011 | 0.432 ± 0.007 | 0.293 ± 0.009 | 0.851 ± 0.008 | 0.320 ± 0.007 | −0.003 (0/3 seeds better) |
| A: retrieval-driven mining | 0.168 ± 0.010 | 0.436 ± 0.006 | 0.295 ± 0.006 | 0.855 ± 0.008 | 0.324 ± 0.003 | −0.001 (0/3 seeds better) |
| B: metadata-guided mining | 0.165 ± 0.012 | 0.428 ± 0.012 | 0.291 ± 0.010 | 0.852 ± 0.010 | 0.320 ± 0.007 | −0.005 (0/3 seeds better) |

**QVIM DEV** (969 imitations, never trained or tuned on), MRR per seed:

| model | seed 490 | seed 491 | seed 492 |
| --- | ---: | ---: | ---: |
| QVIM baseline (no mining) | 0.266 | 0.263 | 0.269 |
| Control: random negatives | 0.266 | 0.263 | 0.267 |
| A: retrieval-driven mining | 0.267 | 0.263 | 0.270 |
| B: metadata-guided mining | 0.270 | 0.263 | 0.268 |
| published: random ranking | 0.044 | | |
| published: QVIM challenge MobileNetV3 baseline (trained on VimSketch) | 0.273 | | |
| published: challenge winner | 0.293 | | |

**Text branch on the Vocal Imitation Set** (test imitations with the imitator's description, α tuned
on validation, mean of 3 seeds): voice only 0.295, text only 0.286, voice + text **0.483** for the
baseline (+0.187, better on 3/3 seeds; the other models gain +0.185 to +0.189), α = 0.6 every time.

**CAPTDURE text-to-audio** (frozen `laion/clap-htsat-unfused`, 4,902 captions × 1,044 clips):

| | MRR | R@1 | R@5 | R@10 | fine MRR | nDCG@10 | class R@1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CLAP (frozen) | 0.052 | 0.013 | 0.061 | 0.112 | 0.097 | 0.195 | 0.454 |
| random ranking | 0.007 | 0.001 | | 0.010 | | | ≈ 0.07 |

How to read the real-data results:

* **Mining does not help here.** No strategy beat the baseline on the test split in any seed; the
  differences are within one standard deviation. Fine-tuning rarely improved validation MRR (most
  strategies kept epoch 0, the baseline weights), so model selection mostly returned the baseline.
* **The baseline is competitive.** 0.263–0.270 on QVIM DEV against the published 0.273, trained on
  the Vocal Imitation Set alone, a subset of VimSketch.
* **Text hints add a lot on this set (+0.19 MRR), but treat that number with care.** The Vocal
  Imitation Set's reference sounds come from Freesound, which is part of CLAP's training data.
  On CAPTDURE, which CLAP has not seen, CLAP picks the right *kind* of sound first 45% of the time
  (vs ~7% by chance) but rarely the exact take (MRR 0.052): each class has many near-identical
  recordings and captions that fit all of them. So a text hint narrows the class; the voice has to
  pick the take. The two benchmarks measure different things, so CAPTDURE does not show that the
  Vocal Imitation Set number is inflated, only that it should not be read as clip-level text search.
* **Leakage checks.** `mn10_as` is pretrained on AudioSet only (YouTube audio, no imitations), so
  the Vocal Imitation Set test split is clean for the voice model. The published QVIM models trained
  on VimSketch, which contains the Vocal Imitation Set, so we compare with them only on QVIM DEV. If
  the team later trains the encoders on VimSketch, the Vocal Imitation Set can no longer be a test set.

## The QVIM 2025 winning recipe on our data

The winning challenge entry ([Bhattacharjee et al., arXiv 2608.19174](https://arxiv.org/abs/2608.19174),
Submission #2) trains one shared MobileNetV3 with a contrastive loss plus a semi-hard triplet loss
from the first epoch, with augmentation on both branches. Its negatives are extra imitations that
never form pairs. `vocalocate-demo recipe` replicates that recipe on our data and changes only the
negative source between runs, so A, B and their method are compared on equal terms
(`recipe.py` documents every choice the paper leaves open):

| run | encoder | augmentation | triplet negatives |
| --- | --- | --- | --- |
| `greif` | two towers | yes | none (the Greif et al. / QVIM baseline recipe) |
| `shared` | shared | yes | none (the reference for Δ) |
| `excluded` | shared | yes | **C**: rejected/practice imitations of related sounds (their method) |
| `excluded_noaug` | shared | no | C, to separate augmentation from mining |
| `retrieval` | shared | yes | **A**: the current model's top wrong SFX, re-mined every 5 epochs |
| `metadata` | shared | yes | **B**: metadata-related SFX |
| `random` | shared | yes | random SFX (control) |

The Vocal Imitation Set's 5,260 excluded imitations (drafts, practice takes, rejected takes) are
ingested as `unpaired_imitation` clips: they share their target's split but never form a pair.
Each class there has one reference, so "related" means a *different* sound that shares the
category or ontology tags, never the anchor's own sound.

```bash
vocalocate-demo --lake runs_real/lake -v recipe --source vis --encoder mobilenetv3 --device cuda \
    --frames 1000 --batch-size 16 --seed 490          # one seed, all seven runs; re-run to resume
vocalocate-demo --lake runs_real/lake benchmark-onnx --model model_v1.onnx --on qvim_dev  # the winner's released model
vocalocate-demo summarize runs_real/lake/models/vis/recipe-490 runs_real/lake/models/vis/recipe-491 ...
```

On an 8 GB GPU the recipe fits only batch 16 (the paper uses 64) at about 3 minutes an epoch, so
one seed of seven runs takes about 11 hours. `modal/recipe_app.py` instead runs every
(seed, recipe) training in its own Modal GPU container, in parallel, at batch 64. It first copies
the warehouse and features from the S3 lake that the AWS pipeline fills (`infra/`), and at the end
publishes the models to the S3 models bucket, through an AWS role it assumes with its Modal OIDC
token. See its docstring for the one-time setup, or `--no-sync` to use a hand-uploaded volume:

```bash
pip install modal && modal setup
terraform -chdir=infra/envs/prod output -raw modal_secret_command | sh       # once: AWS role + buckets
modal run demo/modal/recipe_app.py --seeds 9999 --models excluded --epochs 1   # probe one epoch
modal run --detach demo/modal/recipe_app.py                                   # 3 seeds x 7 recipes
aws s3 sync s3://<models bucket>/vis ./runs_modal/vis
```

### Recipe results (3 seeds: 490, 491, 492)

Trained on the Vocal Imitation Set train split, 30 epochs, batch 64, on Modal L40S GPUs (all 21
trainings in parallel: about 21 minutes of wall time, 4–9 minutes of training each). The kept
epoch was chosen on validation, and it was a real epoch (8–24) in every run.

**Vocal Imitation Set test split** (1,158 imitations) and **QVIM DEV** (969), mean ± std over 3 seeds:

| run | R@1 | R@5 | MRR | nDCG@10 | Δ MRR vs `shared` | QVIM DEV MRR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `greif`: two towers + augmentation | 0.176 ± 0.006 | 0.425 ± 0.006 | 0.296 ± 0.006 | 0.323 ± 0.003 | −0.008 (0/3 seeds better) | 0.266 ± 0.002 |
| **`shared`: shared encoder + augmentation** | 0.194 ± 0.005 | 0.419 ± 0.006 | **0.304 ± 0.004** | 0.326 ± 0.004 | – | **0.275 ± 0.001** |
| `excluded` (C): their excluded-imitation negatives | 0.188 ± 0.004 | 0.422 ± 0.011 | 0.302 ± 0.005 | 0.327 ± 0.005 | −0.003 (0/3 seeds better) | 0.267 ± 0.007 |
| `excluded_noaug`: C without augmentation | 0.182 ± 0.006 | 0.402 ± 0.006 | 0.287 ± 0.007 | 0.301 ± 0.007 | −0.017 (0/3 seeds better) | 0.264 ± 0.002 |
| `retrieval` (A): re-mined top wrong SFX | 0.191 ± 0.007 | 0.419 ± 0.002 | 0.302 ± 0.005 | 0.324 ± 0.004 | −0.002 (1/3 seeds better) | 0.268 ± 0.004 |
| `metadata` (B): metadata-related SFX | 0.182 ± 0.004 | 0.408 ± 0.006 | 0.291 ± 0.003 | 0.314 ± 0.001 | −0.014 (0/3 seeds better) | 0.262 ± 0.005 |
| `random`: control | 0.184 ± 0.006 | 0.394 ± 0.002 | 0.288 ± 0.003 | 0.310 ± 0.004 | −0.016 (0/3 seeds better) | 0.264 ± 0.001 |
| the winner's released model (`model_v1.onnx`, our pipeline, 32 kHz, one clip per call) | | | | | | 0.284 |
| published: QVIM baseline / challenge winner | | | | | | 0.273 / 0.293 |

The share of anchors with an active semi-hard triplet falls during training for C (0.88 → 0.63),
B (0.88 → 0.79) and random (0.93 → 0.57), but rises for A (0.54 → 0.97): re-mining keeps finding
negatives that still break the margin as the model improves.

How to read the recipe results:

* **The recipe is better than our earlier setup, and the gain comes from the shared encoder and
  augmentation, not the triplet term.** `shared` is the best run on both test sets: 0.304 test MRR
  against 0.295 for the earlier baseline, and 0.275 on QVIM DEV against 0.263–0.270. That is close
  to the published QVIM baseline (0.273) while training on the Vocal Imitation Set alone, but below
  the winners' released model on the same pipeline (0.284; this was first reported as 0.272, from a
  benchmark that embedded clips in batches of 16, which this model does not handle the same way).
  The gap to the published 0.293 remains.
* **No negative source beats contrastive training alone.** Their method (C), A and B all fall
  slightly below `shared` on test and on QVIM DEV. A and C are within one standard deviation of it;
  B and the random control are clearly below it. This repeats what we found on our earlier setup,
  now under the winners' own recipe.
* **Augmentation matters more than mining.** Removing it from C costs 0.015 MRR, more than any
  negative source changes.
* **Why C may help them but not here.** Their negatives are VocalSketch's excluded imitations,
  sampled by AudioSet class, added to VimSketch training. Here each Vocal Imitation Set class has one
  reference, so "related" excluded imitations are imitations of *other* sounds. Their paper also
  reports single runs with no ablation, so its gain from C was never isolated.

## Replicating the winners' data and protocol: VimSketch, QVIM DEV and QVIM EVAL

The runs above train on the Vocal Imitation Set alone, so they cannot say whether C fails here only
because our data differs from theirs. This replication removes that difference. It trains on the
winners' own data and scores on the challenge's own evaluation set, with every other setting held
as above.

**Training data.**
- [VimSketch](https://doi.org/10.5281/zenodo.2596911), the data the challenge baseline and the
  winners trained on. It holds 542 sounds and 12,453 imitations, 13–37 per sound (counted in the
  release's `references/` and `vocal_imitations/` folders; the A1 and A2 write-ups quote 12,543).
- [VocalSketch 1.1.2](https://doi.org/10.5281/zenodo.1251982)'s 9,553 excluded takes, as
  `unpaired_imitation` clips. Each one is linked to the sound it imitates.
- One reference was rejected as too short (a clock tick), so its 17 imitations have no pair.
- Hashing by sound splits the rest into 486 train sounds (11,205 pairs) and 55 validation sounds
  (1,220 pairs). There is no test split, because the two QVIM sets are the test sets.

**Test data.**
- **QVIM DEV:** 969 queries over 119 references.
  - This is the version on Zenodo, which the organisers updated after the challenge (1,014 queries
    before cleaning). The challenge was scored on a 985-query version.
  - We dropped 33 queries that are byte-identical copies of another imitator's takes, and 12 whose
    reference is silent or duplicated.
- **QVIM EVAL** ([MR20VI](https://zenodo.org/records/17453307)), the set the challenge's objective
  ranking used: 1,039 queries over 98 references.
  - The organisers list 1,062 queries over 100 references. We dropped 8 duplicate queries, plus 15
    queries whose reference is a byte-identical copy of another reference.
  - EVAL is scored only at the end, on both kept checkpoints, so it never influences which epoch is
    kept.
- **Leakage check:** no VimSketch clip is identical to any DEV or EVAL clip
  (`v_cross_source_duplicates`). The one cross-set duplicate is `Whip06.wav`, a reference that
  appears in both DEV and EVAL.

**Runs.** Six of the seven runs above (all but `excluded_noaug`), plus two more, so 8 runs:
- `excluded_same`, the paper's exact rule for C ("same-class negatives when available, random
  otherwise"). It uses the anchor sound's own rejected takes, or random ones for the sounds that
  have none.
- `excluded_same_noaug`, the same without augmentation.

`excluded` keeps our earlier variant of C, which uses excluded takes of related, *different*
sounds.

```bash
VOCALOCATE_MODAL_GPU=L40S VOCALOCATE_MODAL_VOLUME=vocalocate-vim modal run --detach \
    demo/modal/recipe_app.py --no-sync --source vimsketch --extra-bench qvim_eval \
    --models greif,shared,excluded_same,excluded_same_noaug,excluded,retrieval,metadata,random
```

The 24 trainings (8 runs × 3 seeds, 30 epochs each, batch 64) ran on Modal L40S GPUs in 65 minutes
of wall time. They used about 11–12 GPU-hours (≈ $25), of which 8.8 was training.

### Results (3 seeds: 490, 491, 492)

Every run was scored under two ways of choosing which epoch to keep:
- **"val":** the epoch that scored best on our validation split. This is the fair protocol,
  because no test set influences the choice.
- **"DEV":** the epoch that scored best on QVIM DEV. This is the winners' protocol. It inflates
  the DEV score, but EVAL remains unseen.

Mean ± std over 3 seeds; Δ is versus `shared`, with the number of seeds on which the run beat
`shared` in brackets.

| run | DEV MRR (val) | DEV MRR (DEV) | **EVAL MRR (val)** | Δ EVAL (val) | EVAL MRR (DEV) | EVAL R@1 | EVAL R@5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `greif`: two towers + augmentation | 0.268 ± 0.006 | 0.275 ± 0.005 | 0.321 ± 0.003 | −0.022 (0/3) | 0.327 ± 0.005 | 0.179 | 0.491 |
| **`shared`: shared encoder + augmentation** | **0.289 ± 0.005** | **0.294 ± 0.004** | 0.343 ± 0.005 | – | 0.340 ± 0.005 | 0.200 | 0.514 |
| `excluded_same` (C, paper-exact) | 0.283 ± 0.001 | 0.286 ± 0.002 | 0.342 ± 0.001 | −0.001 (2/3) | 0.341 ± 0.001 | 0.198 | 0.517 |
| `excluded_same_noaug`: C without augmentation | 0.273 ± 0.004 | 0.275 ± 0.001 | 0.335 ± 0.001 | −0.008 (0/3) | 0.335 ± 0.001 | 0.192 | 0.501 |
| `excluded` (C, related-sound variant) | 0.284 ± 0.001 | 0.290 ± 0.003 | 0.347 ± 0.004 | +0.004 (3/3) | 0.347 ± 0.002 | 0.202 | 0.522 |
| `retrieval` (A): re-mined top wrong SFX | 0.287 ± 0.006 | 0.292 ± 0.005 | 0.343 ± 0.001 | +0.000 (2/3) | 0.343 ± 0.005 | 0.199 | 0.521 |
| `metadata` (B): metadata-related SFX | 0.285 ± 0.003 | 0.289 ± 0.001 | **0.349 ± 0.003** | +0.006 (2/3) | 0.341 ± 0.001 | 0.203 | 0.521 |
| `random`: control | 0.289 ± 0.003 | 0.291 ± 0.005 | 0.347 ± 0.001 | +0.003 (2/3) | 0.346 ± 0.002 | 0.200 | 0.515 |

**The official challenge results**, each a single submitted model:

| team | DEV MRR | EVAL MRR | listening test (MOS) |
| --- | ---: | ---: | ---: |
| QMUL, the winners (Bhattacharjee et al.) | 0.299 | 0.348 | 68.5 |
| Chung | 0.310 | 0.359 | 61.8 |
| Aalto | 0.303 | 0.345 | 54.7 |
| challenge baseline (Greif et al. two towers) | 0.282 | 0.326 | 62.5 |

The challenge was ranked by the listening test, not by MRR. The winners chose their checkpoint on
DEV.

**Two sets of DEV reference numbers appear in this README.** Rounds 2 and 3 (and the `benchmark`
command's printout, `QVIM_DEV_PUBLISHED` in `experiment.py`) compare to the development-set scores
quoted in A2: random 0.044, MobileNetV3 baseline 0.273, winner 0.293. Round 4 and the model choice
compare to the official results table above: baseline 0.282 / 0.326, winners 0.299 / 0.348
(DEV / EVAL). Neither pair was scored on our cleaned 969-query DEV, so both are approximate
reference points; compare a run only to one pair at a time.

**What the replication shows.**
- **It reproduces both reference points on EVAL.**
  - Our `greif` run scores 0.327 on EVAL under the winners' DEV protocol; the official baseline,
    the same recipe, scored 0.326.
  - Our paper-exact C scores 0.341 under the same protocol (0.339–0.343 across seeds); the
    winners' single model scored 0.348.
  - Our DEV numbers sit a little lower than the official ones, as expected, because our DEV is the
    later, cleaned version.
- **The winners' EVAL gain over the baseline comes from the shared encoder and augmentation, not
  from mining.**
  - Going from two towers to one shared encoder adds about 0.02 MRR on both sets. That is about
    the whole gap between the official baseline and the winner.
  - Adding C's triplet on top changes nothing: −0.001 on EVAL and −0.006 on DEV.
- **No negative source clearly beats contrastive training alone.**
  - On EVAL every mining run is within ±0.006 of `shared`, which is about one to two seed standard
    deviations. B's 0.349 is the best mean, but it beats `shared` on only 2 of 3 seeds and drops
    to 0.341 under DEV selection.
  - The random control does as well as A, B and C. On DEV no mining run (A, B, C) beats `shared`
    on more than 1 of 3 seeds; the random control does on 2 of 3, by −0.000 on average.
  - Paired bootstrap intervals over queries confirm this: no mining run differs from `shared` on
    EVAL MRR by more than the interval allows. See [`results/qvim/`](results/qvim/README.md).
  - This repeats the Vocal Imitation Set result, now on the winners' own data.
- **Augmentation still matters more than any negative source.** Removing it from C costs 0.010 on
  DEV and 0.007 on EVAL. With paired query-level intervals this is marginally significant on DEV
  MRR (+0.011 [+0.001, +0.021]) and significant on R@5 (val-selected), but not on EVAL MRR
  (+0.008 [−0.002, +0.018]); resampling whole target sounds, none of it is.
- **Shared vs two towers is the only gain significant under the query-level bootstrap:** +0.022
  EVAL MRR [+0.009, +0.035], +0.022 DEV [+0.008, +0.036]. Resampling whole target sounds instead
  (about 10 imitations per sound) widens both to just include 0.
- **Choosing the epoch on DEV mostly inflates DEV only.** It raises DEV by 0.002–0.007 in every
  run, but leaves EVAL the same or lower in every run except `greif` (+0.006). So DEV numbers
  chosen this way, including the challenge's, overstate performance on unseen data.
- **Validation keeps early epochs** (6–17 of 30). C without augmentation keeps epoch 6 on every
  seed, which suggests it overfits VimSketch quickly.

The share of anchors whose semi-hard triplet is still active, from epoch 1 to epoch 30:
- paper-exact C stays near 0.8 (0.82 → 0.79);
- the related-sound C and random fall (0.89 → 0.67 and 0.93 → 0.67), as on the Vocal Imitation Set;
- A rises (0.72 → 0.96).

**Caveats.**
- Our numbers are means of 3 seeds; each official number is one model.
- Our DEV and EVAL are slightly smaller than the challenge's after removing duplicate clips, so
  the EVAL comparison is close but not exact.
- The winners also trained in ways we did not copy, such as their own epoch count and
  hyperparameter search. They report no ablation, so the size of their gain from C is not known.

## Choosing the app's model

**Decision: the app uses `shared` (one shared MobileNetV3 + augmentation, contrastive loss only)
trained on VimSketch, seed 492: `runs_vim/models/vimsketch/recipe-492/shared.pt`.** It ties the
QVIM 2025 winners' released model on accuracy and wins the tie-break on practical grounds.

The rule was fixed before the released model was scored on EVAL:
- The primary metric is QVIM EVAL MRR, with the checkpoint chosen on our validation split, so
  no test set influences the choice.
- A gap under about 0.01 MRR (about 1,000 queries) counts as a tie. A tie is broken on
  practical grounds: runs in the app, can be retrained, has text-hint results.

All on the same pipeline, the same cleaned queries and the same test sets:

| model | QVIM DEV MRR | QVIM EVAL MRR |
| --- | ---: | ---: |
| **`shared`, VimSketch, 3 seeds** | **0.289** (0.282–0.294) | **0.343** (0.340–0.350) |
| `shared`, seed 492 (best validation MRR, 0.584) | 0.282 | 0.350 |
| our rebuild of the winners' method (`excluded_same`) | 0.283 | 0.342 |
| the winners' released model, `model_v1.onnx`, one clip per call | 0.284 | 0.338 |

- **Accuracy is a tie.** `shared` is ahead by 0.005 on both sets, under the 0.01 threshold. Two
  of our three seeds beat the released model on EVAL; one (0.340) is level with it. Paired
  bootstrap intervals agree: `shared` − released on EVAL MRR +0.006 [−0.009, +0.021], and the app's
  seed-492 checkpoint +0.013 [−0.003, +0.029] ([`results/qvim/`](results/qvim/results.md)).
- **The tie-break picks `shared`.** It runs natively in the app's PyTorch pipeline and text-hint
  fusion, we can retrain it on new data (FSD50K, our own recordings) with `vocalocate-demo recipe`,
  and its training is fully known. The released model is a fixed ONNX file we can only run.
- **The model from the paper is not on offer.** The released file
  ([thatsoundslikeme](https://github.com/thatsoundslikeme/app), SHA-256 `a652b09c…d4d6`) is, per
  its model card, *developed from* the winning entry for a web app; the checkpoint scored in the
  challenge was never released. Our rebuild of their method scores the same as `shared`.
- **Not `metadata` (B) or `excluded` (C, related-sound) either.** Their EVAL means (0.349, 0.347)
  are within noise of `shared`, and random negatives score the same (0.347). Picking them would be
  choosing on test-set luck. `shared` is also the simplest: no mining step.
- **How the released model was scored:** 32 kHz, mono, zero-padded to 10 s, one clip per call
  (`[1, samples]`), as its app does (`web/src/lib/model/embedding.ts`). In batches of 16 it scores
  lower (DEV 0.272, EVAL 0.329), so `benchmark-onnx` now embeds one clip per call. It received the
  pipeline's cleaned audio (trimmed, loudness-normalised), as our models do; its app feeds raw
  audio. Outputs: `runs_vim/onnx_qmul_single_qvim_{dev,eval}.txt` (copied to
  [`results/qvim/original/`](results/qvim/original/)); re-scored with per-query ranks and
  paired confidence intervals in [`results/qvim/`](results/qvim/README.md).
- **Not tested:** the winners' frozen-CED entry (0.288 DEV, published) and Chung's model (0.359
  EVAL, published, not released).
- **Text hints:** the fusion weight α was tuned only for the round 2 (Vocal Imitation Set) models.
  A recipe folder has no `fusion.json`, so the app uses α = 0.5 until `recipe-text` is run for
  the VimSketch models.

**The rule as a gate.** `vocalocate-promote` (or `python -m vocalocate_demo.promote`) applies this
rule before a model reaches the app. It refuses a checkpoint selected on the benchmark
(`*.benchsel.pt`), scores the candidate on QVIM DEV with `evaluate_split`, and requires an MRR of at
least 0.273, the challenge's published baseline. It also fails a model that is 0.01 or more worse
than the promoted model already in the target. A model that passes is copied, through the
pipeline's sync helper, to a local folder or an `s3://` prefix, together with its `model_card.json`
and `fusion.json`. A model that fails exits with code 1 and is not copied.

```bash
vocalocate-promote runs_vim/models/vimsketch/recipe-492/shared.pt --lake runs_vim/lake \
  --target lake/models/installed --date 2026-11-30 --trained-on vimsketch \
  --alpha-source vimsketch --record-dir results/promotion
```

`--alpha-source <source with text hints>` tunes α on that source's validation split. Without it, or
when the source has no hints (VimSketch and QVIM have none), α = 0.5 is written explicitly with the
reason. The run for the shipped model is in [`results/promotion/`](results/promotion/).

## Same-class negatives: the Fine-grained Vocal Imitation Set

None of the negatives above can be "another recording of the same class" whose wrongness we know:
- VimSketch has one recording per class.
- The Vocal Imitation Set's ~9 extra recordings per class were never imitated.

The [Fine-grained Vocal Imitation Set](https://zenodo.org/records/3538534) fills that gap for 12
animal classes. Each class has 9 recordings (exactly those classes' Vocal Imitation Set extras),
with 705 imitations of them.

Three sources go into the VimSketch lake:
- `fgvis`: the fine-grained set. Each of its 108 recordings pairs with its own imitations, and all of
  it goes to train.
- `vis_extras`: the Vocal Imitation Set's 2,633 un-imitated recordings, as library clips. Each one
  takes the category and split of its class's VimSketch reference.
- `vimsketch`, as before.

Both new sources use VimSketch's class names. A fine-grained class then holds 10 imitated
recordings, and every Vocal Imitation Set class gains about 9 un-imitated ones.

| run | negatives |
| --- | --- |
| `shared` | none (the reference) |
| `same_class` | other *imitated* recordings of the anchor's class (12 classes) |
| `same_class_extras` | the same plus the class's un-imitated recordings (all 302 VIS classes) |
| `random` | random SFX (control) |

The four runs are set up so that only the negatives differ:
- **Same data in every run.** All four load the three sources, with the fine-grained pairs repeated
  4 times per epoch (`--oversample fgvis=4`), so enough batches hold a same-class triplet.
- **What counts as a class.** It means the same category *and* tag set, so VocalSketch's coarse
  subsets never count as one class.
- **No fallback.** An anchor with no other recording of its class gets no triplet.

```bash
vocalocate-pipeline --config demo/configs/vimsketch.toml ingest-dataset --source fgvis --path ~/data/fgvis
vocalocate-pipeline --config demo/configs/vimsketch.toml ingest-dataset --source vis_extras --path ~/data/VocalImitationSet
VOCALOCATE_MODAL_GPU=L40S VOCALOCATE_MODAL_VOLUME=vocalocate-vim modal run --detach demo/modal/recipe_app.py \
    --no-sync --source vimsketch+fgvis+vis_extras --oversample fgvis=4 --extra-bench qvim_eval \
    --models shared,same_class,same_class_extras,random
```

The 108 fine-grained recordings are byte-identical to Vocal Imitation Set extras. The loader keeps
one copy of each clip, as the imitated reference.

## The synthetic data

`synth.py` writes a dataset in the `sfx_meta` layout so the demo runs offline
and in minutes. It copies the structure of the real data:

* 12 categories (metal impact, wood knock, glass clink, whoosh, wind, alarm
  beep, siren, laser zap, engine, rattle, water drip, door creak), each with
  its own generator and tags. Some tags are shared across categories.
* 14 imitated recordings + 4 distractor recordings per category. Every
  recording has a reference take plus a "distant" and a "pitched" take, like
  several takes of one Freesound recording. These are the likely false
  negatives the miners have to avoid.
* 5 imitations per reference from 8 imitators (voice or whistle, different
  vowels and ranges). An imitation keeps the reference's envelope, rhythm and
  pitch contour, folded into the voice range, with a voice timbre, timing and
  pitch errors, background noise and a 16 kHz laptop-mic sample rate.

That is 1,488 files. The pipeline cleans them to 32 kHz mono and computes the
QVIM-baseline log-mels.

## Run it

```bash
pip install -e pipeline -e 'demo[dev,text]'   # from the repo root; needs torch
cd demo
vocalocate-demo -v run                       # CNN, voice only, writes demo_out/ (≈10 min on a laptop CPU)
vocalocate-demo -v run --small               # tiny version, about a minute
vocalocate-demo fetch-models                 # once: MobileNetV3 + CLAP weights
vocalocate-demo -v run --encoder mobilenetv3 --text-branch --sweep --device cuda --seed 491 --workdir demo_mn_491
```

`demo_out/report.md` has the results, `demo_out/results.json` has everything
including training curves. Try the search yourself on the simulated library:

```bash
vocalocate-demo --lake demo_out/lake search --root demo_out/library --name demo \
    --query demo_out/queries/<one of the files>.wav          # compares baseline, A and B
vocalocate-demo --lake demo_out/lake search --root ~/SFX --name mine --query my_whoosh.wav --model metadata
vocalocate-demo --lake demo_mn_491/lake search --root ~/SFX --name mine --query my_clang.wav --text "metallic"
```

`demo_out/queries/queries.csv` says which library file each example query imitates, and its text hint.
A second search on the same folder skips unchanged files and reuses the cached
embeddings.

Other commands: `vocalocate-demo generate --out DIR` writes only the dataset,
and `vocalocate-demo train --source <source>` runs the training comparison on
any source already in a lake. For example, VimSketch after
`vocalocate-pipeline ingest-dataset --source vimsketch`, with
`--frames 1000` for its 10-second clips.

## Offline fusion calibration

With the demo's `text` dependencies installed, run
`python -m vocalocate_demo.fusion_calibration.calibrate_fusion` to select a voice/text weight on validation recordings and evaluate it on held-out recordings.
Both phases use a saved voice checkpoint and a local CLAP snapshot directory.
See the [calibration guide](src/vocalocate_demo/fusion_calibration/README.md) for the manifest requirements and commands.

## Results

All runs: 5 seeds (490–494) on an RTX 3070 Laptop GPU, `--sweep` (mining settings tuned on
validation only). Each seed's test split has 185 imitation queries against 138 candidate SFX.
Mean ± std over seeds; Δ MRR is each model minus the same seed's baseline.

### Pretrained MobileNetV3 (`--encoder mobilenetv3 --text-branch`, 30 + 10 epochs, 8–18 min per seed)

| model | R@1 | R@5 | MRR | fine MRR | nDCG@10 | Δ MRR vs baseline |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| QVIM baseline | 0.309 ± 0.019 | 0.811 ± 0.018 | 0.530 ± 0.013 | 0.538 ± 0.012 | 0.762 ± 0.006 | – |
| Control: random negatives | 0.309 ± 0.019 | 0.811 ± 0.018 | 0.530 ± 0.013 | 0.538 ± 0.012 | 0.762 ± 0.006 | +0.000 (better on 0/5 seeds) |
| **A. retrieval-driven** | 0.309 ± 0.017 | 0.813 ± 0.019 | 0.530 ± 0.013 | 0.539 ± 0.012 | 0.762 ± 0.006 | +0.000 (1/5) |
| **B. metadata-guided** | 0.308 ± 0.018 | 0.813 ± 0.017 | 0.530 ± 0.013 | 0.538 ± 0.012 | 0.762 ± 0.006 | −0.000 (0/5) |

Text branch (frozen `laion/clap-htsat-unfused`, 145 test imitations with a hint per seed):

| | MRR voice only | MRR text only | MRR voice + text | α chosen on validation |
| --- | ---: | ---: | ---: | ---: |
| every model, every seed | 0.526–0.551 | 0.094 | = voice only | 1.0 (voice only) |

### Small CNN from scratch (60 + 20 epochs, about 5 min per seed)

| model | R@1 | R@5 | MRR | fine MRR | nDCG@10 | Δ MRR vs baseline |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| QVIM baseline | 0.197 ± 0.030 | 0.712 ± 0.038 | 0.423 ± 0.023 | 0.498 ± 0.028 | 0.605 ± 0.015 | – |
| Control: random negatives | 0.205 ± 0.033 | 0.719 ± 0.048 | 0.429 ± 0.025 | 0.503 ± 0.025 | 0.605 ± 0.018 | +0.006 (better on 2/5 seeds) |
| **A. retrieval-driven** | 0.219 ± 0.038 | 0.722 ± 0.046 | 0.434 ± 0.036 | 0.512 ± 0.018 | 0.602 ± 0.031 | +0.011 (3/5) |
| **B. metadata-guided** | 0.224 ± 0.031 | 0.724 ± 0.044 | 0.443 ± 0.034 | 0.517 ± 0.027 | 0.605 ± 0.019 | +0.021 (3/5) |

### How to read this

* **The pretrained encoder is the big win.** MobileNetV3 pretrained on AudioSet lifts the baseline
  from MRR 0.423 to 0.530 and nDCG@10 from 0.605 to 0.762, with much less seed-to-seed spread.
  This is the encoder to build on.
* **Mining helped the weak encoder a little and the strong one not at all.** With the CNN, the
  ordering was B > A > random > baseline, but the gains (+0.01 to +0.02 MRR) were inside the
  seed-to-seed noise. With MobileNetV3, 15 of the 20 fine-tuned models never beat the baseline on
  validation, so model selection kept the baseline weights and the Δ column is 0. About 70% of the
  mined negatives were fallbacks rather than in the semi-hard band: the pretrained embeddings leave
  few candidates within 0.15 of the positive. The fine-tuning learning rate, epochs and band need
  retuning for this encoder, and the synthetic set (99 training references) is likely too small
  to show a mining effect on top of AudioSet pretraining.
* **CLAP text hints add nothing on synthetic audio.** Text-only MRR is 0.094 (chance is about 0.04
  for 138 candidates), so validation always picks α = 1 (voice only). Our procedural beeps, zaps
  and clinks don't sound like the real-world audio CLAP was trained on, so hints like "metallic"
  barely separate them. The text branch needs real SFX (BBC Sound Effects, or our team recordings
  with hints) to be judged; on this data the honest result is "no effect".
* **Real data:** done; see "Real-data results" above. Mining does not help there either.

## Limits and next steps

* Training data so far is the Vocal Imitation Set and VimSketch (with VocalSketch's excluded takes as
  negatives). FSD50K as a larger candidate pool, and a test set of team imitations of real-library
  sounds, are the next data steps.
* In rounds 1 and 2 (`train`), negatives are mined once from the baseline (`--sweep` tunes `band` and
  the near-duplicate cutoff on validation). The recipe's `retrieval` run (rounds 3 and 4) re-mines
  every 5 epochs with the current model (`remine_every` in `recipe.py`) and does no better than
  `shared`. Tuning `top_k` and the re-mining interval are untried.
* Search is a brute-force cosine over cached embeddings. FAISS slots in where
  `search.search` ranks the vectors.
