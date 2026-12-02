# Fusion calibration (#76) on QVIM

This is the first run of #76's `fusion_calibration.calibrate_fusion` on real data. QVIM DEV is the
validation split: α is chosen there, on a grid with step 0.01. QVIM EVAL is the held-out split: it is
reported once, at that α. Each QVIM imitation is paired with a text hint for its target sound, in five
forms built from #74's annotation fields. The shared VimSketch model is calibrated separately for
seeds 490, 491 and 492. #76's code runs unchanged. **Start with [`results.md`](results.md).**

## Hints

| Condition | Example | Source |
| --- | --- | --- |
| `class` | `dog barks` | QVIM class only (#74's *Sound category*) |
| `class_filename` | `dog barks english shepherd deep barking lively` | class plus the readable words of the reference file name (#74's *Additional literal descriptors*), with no LLM; codes, counters and extensions are dropped |
| `acoustic` | `high-pitched, sharp, brief, metallic, transient` | MOSS-Audio-4B-Instruct keywords only (#74's acoustic prompt and parser); the source is not named |
| `literal_acoustic` | `sword shing hits, high-pitched, metallic, sharp, brief, resonant` | the literal phrase followed by the MOSS keywords, joined with no LLM |
| `combined` | `A sword hits with a high-pitched, metallic, sharp, brief, and resonant sound.` | #74's combined-hint prompt, written by Qwen2.5-3B-Instruct, greedy |

**How the MOSS keywords were made.** `scripts/moss-acoustic-tag-generation/moss_modal.py` ran #74's
`moss.annotate_audio` with its acoustic prompt on all 217 QVIM DEV/EVAL reference clips (cleaned
32 kHz mono). It used 4 Modal L4 GPUs and had 0 failures. The only change from #74 is how audio is
loaded: the WAV is decoded with soundfile and resampled in the container, because MOSS's torchcodec
loader could not find FFmpeg there. The prompt forbids source names, yet 10 of 217 sounds still got one
(mostly "hissing"/"rumble"; "thunder" on 4 clips). `scripts/build_qvim_hints.py` then wrote all five
conditions. All 217 LLM replies were valid, so none fell back to the literal text.

## Findings (EVAL, mean of 3 seeds)

- **The shipped α = 0.5 holds up.** DEV picks about 0.3–0.5 for hints that name the source, and about 0.7
  for MOSS keywords that only describe the sound. At α = 0.5, EVAL MRR is within 0.01 of the selected α
  for every hint except `acoustic` (0.377 vs 0.391).
- **Text finds the kind of sound; the voice finds the exact recording.** With the class hint, text alone ranks
  a sound of the right class first 96% of the time; voice alone does 49%. Within the right class,
  the voice ranks the exact recording better than text: within-category MRR 0.602 vs 0.456.
  Fusion keeps both strengths: 92% top-1 category, 0.567 within-category MRR, and the best overall MRR.
- **Fusion beats voice alone with every hint, in every seed.** This holds even for MOSS keywords that
  never name the source (+0.045).
- **The LLM sentence does not beat the plainly joined words.** `combined` scores 0.546 and
  `literal_acoustic` 0.560. On their own as text, MOSS keywords make the hint weaker, not stronger:
  `class_filename` text MRR is 0.536 and `literal_acoustic` is 0.490.
- **An independent implementation agrees.** A separate α script written earlier (PR #75, closed in favour of
  this one) gave the same EVAL MRR within 0.005 for every hint, using the same hints.

## Files

| File | What it is |
| --- | --- |
| `moss_acoustic.json` | MOSS's raw output per sound: model revision, prompt hash, file hash. |
| `hints.csv`, `hints_moss.json` | Every hint, plus the MOSS-based hints with the LLM's raw replies. |
| `queries.csv`, `references.csv` | #76's manifests, from `scripts/qvim_calibration_manifests.py`. Audio paths are relative to the folder that holds the lake. |
| `cross_split_exclusions.csv` | `Whip/Whip06.wav` is the same recording in QVIM DEV and EVAL. As #76's README asks, it is removed from both splits with `--exclude-recordings`; this drops 3 imitations per split. |
| `runs/seed-*/<hint>_{validation,evaluation}.json` | #76's own reports. Machine-specific paths are replaced by `<WORK>`, `<AUDIO_ROOT>` and `<CLAP …>`. |
| `summary.json`, `results.md` | Seed-averaged tables, from `scripts/summarize_qvim_calibration.py`. |

## Caveats

- **The hints describe the target itself** (an oracle-style user who knows what they want). CLAP may also
  have seen these Freesound-derived sounds. The text and fused rows are therefore upper bounds, not
  estimates for real hints. The training-overlap audit (`--training-inventory`) was not run.
- **Category precision@20 is capped low on QVIM.** A class has about 5–6 reference sounds, so at most about
  0.3 of the 20 shown results can match. Compare methods with each other, not with 1.0.
- **#76 cleans audio a second time.** It re-runs the pipeline's cleaning and feature steps on the lake's
  already-cleaned audio. This changes voice MRR very slightly (EVAL voice-only 0.346 here vs 0.344 from
  the lake's own features).
- **DEV is used to choose α.** In the voice-only benchmark results, DEV is only reported.

## Reproduce

```bash
modal run scripts/moss-acoustic-tag-generation/moss_modal.py --lake $LAKE     # from the repo root; ~minutes on 4 L4s
cd demo
OUT=results/fusion_calibration_qvim
python scripts/build_qvim_hints.py --lake $LAKE --moss $OUT/moss_acoustic.json --out $OUT
python scripts/qvim_calibration_manifests.py --lake $LAKE --audio-root $AUDIO_ROOT \
    --hints $OUT/hints.csv --moss $OUT/moss_acoustic.json --out $OUT
RUNS=$RUNS AUDIO_ROOT=$AUDIO_ROOT CLAP=/path/to/clap-htsat-unfused-snapshot WORK=/tmp/calib \
    bash scripts/run_qvim_calibration.sh
python scripts/summarize_qvim_calibration.py --dir $OUT
```

`build_qvim_hints.py --combined-from $OUT/hints_moss.json` reuses the committed LLM sentences instead of
loading the model. Rebuilt that way, `hints.csv` is byte-identical to the committed file. The 30
calibration phases (5 hints × 3 seeds × validate/evaluate) took about an hour on an RTX 3070 Ti.
