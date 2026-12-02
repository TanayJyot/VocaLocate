# Calibrate VocaLocate’s voice and text weights

Fusion calibration scores paired queries, chooses α on validation recordings, and evaluates the chosen weight on held-out recordings. Both encoders stay frozen while the script chooses the voice weight α and the CLAP text weight 1 − α. The equal-weight baseline uses α = 0.5.

## Run the standalone command

Install the pipeline and demo with `pip install -e pipeline -e 'demo[text]'` from the repository root. Run the offline calibration module directly.

```bash
python -m vocalocate_demo.fusion_calibration.calibrate_fusion validate --help
python -m vocalocate_demo.fusion_calibration.calibrate_fusion evaluate --help
```

Pass the local CLAP snapshot directory to `--clap-model` in both phases. The directory must contain the model, tokenizer, and feature extractor files. Use the same snapshot and voice checkpoint when you pass the validation report and its `selected_alpha` into evaluation. The reports record hashes for both models. If you generated your validation report with the earlier `vocalocate-demo calibrate-fusion` command, rerun validation with the standalone command before evaluating. See the complete commands for Bash, Zsh, and PowerShell in the [implementation summary](IMPLEMENTATION_SUMMARY.md#run-calibration-and-evaluation).

## Inputs

- **Models and run settings.** Configure paths for the voice checkpoint, a local CLAP snapshot, query and reference manifests, audio root, and output directory. Also configure preprocessing, split, hint condition, and seed. Do not bake machine-specific paths into the script. The available `shared.pt` is VIS seed 490, so use the intended app checkpoint for release calibration and record its hash. Keep both encoders frozen. The grid step β defaults to **0.01**. Set `--device` to `cpu`, `cuda`, or `mps` for your environment.
- **Query and annotation manifest.** Each calibration/evaluation row must link one **vocal imitation, text hint, and exact target reference SFX**. Include query/clip IDs, recording group, split, hint condition, imitation audio path (or a resolvable clip ID), text hint, and target ID. Keep all variants of one recording group in one split. Include the available PR #74 annotation columns: **Sound category**, acoustic tags, and **Additional literal descriptors**. The category comes from QVIM `Class` or ESC-50-Voice `category`. Text hint is the actual CLAP query; annotation columns support hint creation and category diagnostics. Choose the primary hint condition before scoring. [PR #74](https://github.com/UofT-CSC490-F2026/VocaLocate/pull/74)
- **Candidate reference set.** Use the reference SFX already provided by the selected dataset/split as the candidate pool, including each query’s exact target. No hand-built “realistic distractor” set is assumed. Provide one record per reference clip with its ID, resolvable audio path, split, and Sound category. Both branches score the same ordered IDs within each split. Other reference clips in that split are the alternatives. Use **Sound category** to group candidates for the diagnostics below; report missing labels and diagnostic coverage.

- **Optional recording exclusions.** Pass `--exclude-recordings overlaps.csv` in both phases to remove matching Freesound references and every query targeting them before scoring. Use the same exclusion list for validation and evaluation. The bundled example covers three verified VIS-derived overlaps. Coverage of the rest of VimSketch remains unknown.

## Score and select α

1. For each triplet, score the imitation against all candidates with the voice encoder. Score its text hint against the same candidates with CLAP. Cache the scores and normalize each branch separately across candidates for each query, matching the app.
2. Compute `fused_score = α × normalized_voice + (1 − α) × normalized_text`. Find the exact target’s rank in descending score order. Average `1 / target_rank` across queries to get **mean reciprocal rank (MRR)**. A target moving from rank 2 to rank 1 improves its reciprocal rank from 0.5 to 1. Maximizing MRR is equivalent to minimizing `1 − MRR`.
3. **Validation only:** sweep α from 0 to 1. The default β is 0.01 (101 values). Set β to 0.1 for a coarser sweep (11 values). For equal validation MRR, prefer the higher α. Break equal candidate scores by clip ID and use the same rule in both phases. Select the highest validation MRR.
4. After validation selects α, pass that fixed value into held-out evaluation. On the same held-out queries, report MRR and Recall@1/5/10 for the chosen α, CLAP-only (0), equal weights (0.5), and voice-only (1). Save the validation curve, selected weights, scores or metrics, exclusion counts, and model and dataset versions in a separate run report.

## Check what each branch contributes

Compare the validation winner, the best interior α, equal weights, and both endpoints. At an endpoint, one user input has zero weight. Near an endpoint, one input may rarely change the ranking.

| Question | How to measure it | What to compare |
| --- | --- | --- |
| Can we find the right kind of sound? | Measure category precision in the top 20, matching the current UI. For each query, count how many displayed results have the target’s literal Sound category, then divide by the number displayed. Average this fraction across queries. Example: 12 of 20 results match, so that query scores 0.60. If fewer than 20 candidates exist, divide by the number actually returned. | Compare fusion with voice-only to see whether text helps find the right category. |
| Can we find the exact recording among similar sounds? | Keep the full ranking order and filter to the target’s literal Sound category. If the exact clip ranks second among the door slams, its reciprocal rank is 1/2 = 0.50. Average these values across queries with at least two distinct candidates in the target category. | Compare fusion with CLAP-only on the same qualifying queries to see whether voice helps distinguish recordings. |

For an additional category check, report top-1 category accuracy: whether the first result matches the target category. The top-20 precision check reflects the whole visible list, while top-1 shows whether the first suggestion is on-topic. The second table check uses the known target category for diagnosis. Keep the original full-library scores and report how many queries qualified. For uncertainty, compare methods on the same resampled recording groups.

## Implementation notes

- Reuse the saved-checkpoint scoring path in `experiment.py` and fusion functions in `fusion.py`. The existing loader stores one hint per imitation, so use a manifest adapter or run one hint condition at a time. Expose paths, β, split names, hint condition, device, and output location as config/CLI values.
- Validate inputs for the requested phase. Require usable queries in that split, at least two candidates, targets present in the catalog, aligned finite scores, and a consistent candidate tie rule. The historical evaluator gives tied targets the best tied rank, while the app returns one order. Match the app’s deterministic tie handling for release calibration and label any historical comparison that uses the older convention.
- QVIM DEV can serve as validation once hints are reviewed. If using QVIM EVAL for held-out reporting, disclose prior use and exclude cross-split recordings such as `Whip06.wav`. Check overlap with the checkpoint’s training data by audio hash and source recording ID, including shared Freesound uploads. Keep experiment roles in the input manifest.
- Build the script and try it with existing participant-written hints while the new hints are prepared. [Existing experiment runner](../experiment.py) · [CSC413 on generalization](https://r-three.github.io/deep-learning-lecture-notes/lectures/03-regularization.html) · [CSC490 on evaluation](https://docs.google.com/presentation/d/1JN2o2HhESzptCDlHgQzYAkH3GG-BvnxFnPFs814EjyA/htmlpresent)

## Appendix: Dataset coverage

| Dataset | Sound categories | Target recordings per category | Imitations per category | Imitations per person per category |
| --- | ---: | --- | --- | --- |
| ESC-50-Voice | 31 of 50 | 40 each (1,240 total) | 320 each (9,920 total) | 40 each across 8 people |
| QVIM DEV, cleaned | 20 | 5.95 average (119 total) | 48.45 average (969 total) | Unavailable in the cleaned counts |

ESC-50 has 50 classes with 40 recordings each. ESC-50-Voice's event list covers 31 classes. The paired manifest confirms 40 recordings and eight imitations per recording in each covered class. [ESC-50 source](https://github.com/karolpiczak/ESC-50) · [ESC-50-Voice release](https://zenodo.org/records/11385662) · [Event list](https://zenodo.org/records/11385662/files/EventList.csv?download=1)

The QVIM release CSV has 20 classes and 121 distinct reference filenames. The cleaned VocaLocate DEV tables retain 20 classes, 119 target recordings, and 969 imitations. The table uses the cleaned totals, so its per-category values are averages. These are audio-pair counts before requiring reviewed text hints. [QVIM source release](https://zenodo.org/records/17453307) · [VocaLocate benchmark notes](../../../README.md#replicating-the-winners-data-and-protocol-vimsketch-qvim-dev-and-qvim-eval)
