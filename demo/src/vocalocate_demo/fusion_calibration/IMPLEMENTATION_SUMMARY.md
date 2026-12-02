# VocaLocate fusion calibration implementation summary

The calibration command chooses how much weight to give voice similarity (α) and CLAP text similarity (1 − α). It uses saved models and a query manifest. It scores the same reference clips with both models, normalizes each set of scores per query, and searches for the highest exact recording MRR on validation. The held-out phase uses the selected weight as a fixed input.

## Prepare the inputs

- A saved MobileNetV3 voice checkpoint and the intended frozen CLAP model.
- A query CSV with `query_id, imitation_path, target_id, recording_group, split, hint_condition, text_hint, sound_category, acoustic_keywords, additional_literal_descriptors`.
- A reference CSV with `clip_id, audio_path, split, sound_category, recording_group`. Use the dataset’s reference clips for each split. Each query’s target must appear in its split and its category must agree with the reference label. Keep every imitation and hint variant of the same recording in one split.

- Optional training inventory CSV with `recording_group`, `sha256`, or `audio_path`. Pass it with `--training-inventory` in both phases. Use the same recording IDs as the query and reference manifests. The report flags matches and records when the check was skipped. Review and resolve overlaps before using the results as held-out evidence.

To exclude known shared Freesound uploads, add `--exclude-recordings /path/to/overlaps.csv` to the common options for both phases. The script drops matching reference clips and their paired queries before scoring. Use the same list in both phases. It matches the CSV’s `recording_id` against the reference manifest’s `recording_group` or explicit Freesound ID field. The report lists unmatched IDs. Filename columns in the example are for reference. The [example overlap CSV](vimsketch_vis_overlaps.csv) covers the three verified ESC-50-Voice matches from the VIS-derived portion of VimSketch.

## How the data split works

Assign each row in both CSVs a `split` before running the script. The script uses these labels as given, so there is no automatic split or fixed percentage. Keep each source recording and its imitations and hint variants together. Each query's target must be in the reference CSV with the same split label.

- **Validation** uses the queries and reference clips labeled `val` by default. It sweeps α and records the winner as `selected_alpha` in the validation report.
- **Held-out evaluation** uses the queries and reference clips labeled `test` by default. It reads the validation report and requires the same α, so evaluation measures performance with that weight fixed.

Use `--validation-split` and `--evaluation-split` if your CSVs use other labels, such as `DEV` and `EVAL`. The script rejects using the validation label for held-out evaluation.

## Run calibration and evaluation

Run from the repository root with Python 3.11 or 3.12 and the VocaLocate demo and pipeline installed (`python -m pip install -e ./pipeline -e "./demo[text]"`). Export PR #74 annotations and the final hints into UTF-8 CSVs. For manifests shared by Windows and Modal, use paths relative to `--audio-root`, such as `reference/rain.wav`. The command embeds the supplied text hint directly.

Set shared options once in Bash or Zsh. Replace the example paths and choose your device before running. Use `cpu` for a local CPU or `cuda` inside a prepared Modal GPU environment. The CLI runs where you launch it. Prepare a local CLAP snapshot containing the model, tokenizer, and feature extractor. Pass its directory with `--clap-model`. Use the same snapshot for both phases. Set `--preprocessing-config` as needed.

```sh
common=(
  --query-manifest /path/to/queries.csv
  --candidate-manifest /path/to/references.csv
  --audio-root /path/to/audio
  --checkpoint /path/to/shared.pt
  --clap-model /path/to/clap-snapshot
  --hint-condition combined
  --dataset qvim
  --device cpu
  --output-dir /path/to/output
)

python -m vocalocate_demo.fusion_calibration.calibrate_fusion validate "${common[@]}" \
  --validation-split val --report /path/to/output/validation.json
```

The default α increment is 0.01. Pass `--beta 0.1` for a coarser sweep. Both grids can use the same cached voice and CLAP scores. Copy `selected_alpha` from the validation report into the placeholder below.

```sh
python -m vocalocate_demo.fusion_calibration.calibrate_fusion evaluate "${common[@]}" \
  --evaluation-split test --alpha "<INSERT VALUE FROM VALIDATION>" \
  --validation-report /path/to/output/validation.json \
  --report /path/to/output/evaluation.json
```

### Windows PowerShell

Install the packages as above. Use the PowerShell array and splat syntax below. The example quotes paths so folders with spaces work. Use a short output path if your Windows setup enforces the legacy path length limit.

```powershell
$common = @(
  '--query-manifest', 'C:\VocaLocate data\queries.csv',
  '--candidate-manifest', 'C:\VocaLocate data\references.csv',
  '--audio-root', 'C:\VocaLocate data\audio',
  '--checkpoint', 'C:\VocaLocate data\shared.pt',
  '--clap-model', 'C:\VocaLocate data\clap-snapshot',
  '--hint-condition', 'combined',
  '--dataset', 'qvim',
  '--device', 'cpu',
  '--output-dir', 'C:\VocaLocate data\output'
)

python -m vocalocate_demo.fusion_calibration.calibrate_fusion validate @common --validation-split val
$validation = 'C:\VocaLocate data\output\validation.json'
$selected = (Get-Content -LiteralPath $validation -Raw | ConvertFrom-Json).selected_alpha
$alpha = ([double]$selected).ToString([System.Globalization.CultureInfo]::InvariantCulture)
python -m vocalocate_demo.fusion_calibration.calibrate_fusion evaluate @common --evaluation-split test --alpha "$alpha" --validation-report $validation
```

### Modal

Run the same two commands inside a prepared Modal function. Install both packages, including the demo's `text` extra, in its Linux image. The existing recipe image installs the demo without that extra. Mount the inputs at paths visible inside the container and point `--output-dir` at a persistent writable volume so the next invocation can read the report and cached scores. Use `--device cuda` if the function requests a GPU. In a Python wrapper, pass the argument list to `subprocess.run(..., check=True)` so paths remain individual arguments. Commit the output volume after each phase if the wrapper manages volume commits.

## What to look for in the report

The JSON files record experiment results. Promote a chosen α into a checkpoint-specific app configuration separately.

Validation selects α by exact recording MRR. Compare it with equal weighting and both single-branch baselines. Category precision shows how many of the first 20 results match the target category. Within-category MRR measures the exact clip’s rank after filtering to its known category. This diagnostic isolates fine distinctions between recordings. The main MRR still ranks across the whole split.

## Verification

The 44 calibration tests cover all executable lines and branches in `calibrate_fusion.py`, including score caching, split guards, ranking, and model-loading errors. Both standalone commands also completed on CPU with synthetic audio, the VIS seed 490 voice checkpoint, and a local LAION CLAP snapshot. Benchmark scoring on QVIM or ESC-50-Voice remains unverified.

## How this fits the earlier experiments

The script follows Tanay’s validation MRR approach with frozen voice and CLAP scores. The earlier α = 0.6 came from participant-written VIS hints and applies to that experiment. The app’s 0.5 fallback is a useful baseline for the selected VimSketch checkpoint. QVIM DEV and EVAL already have benchmark history, so report that history if you use those splits. For a release claim, use representative queries with independent human-authored text and held-out recordings.

The experiment breaks score ties by clip ID. The current app can display tied clips in a different order.

The review compared the feature checkout with GitHub `main` at `bd0aae0` and relevant experiment branches. Both local and GitHub checks found no branch named `develop` or `dev`. [Voice benchmark PR #53](https://github.com/UofT-CSC490-F2026/VocaLocate/pull/53) · [Checkpoint selection PR #54](https://github.com/UofT-CSC490-F2026/VocaLocate/pull/54) · [Paired evaluation PR #67](https://github.com/UofT-CSC490-F2026/VocaLocate/pull/67)
