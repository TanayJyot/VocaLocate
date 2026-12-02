#!/usr/bin/env bash
# Run fusion_calibration (#76) on QVIM: choose α on DEV ("val"), report once on EVAL ("test"),
# for every hint condition and every seed of the shared VimSketch model.
#   RUNS=.../models/vimsketch AUDIO_ROOT=... CLAP=.../clap-snapshot WORK=/tmp/calib \
#   bash scripts/run_qvim_calibration.sh
set -euo pipefail
OUT=results/fusion_calibration_qvim
PY=${PYTHON:-python}
for seed in 490 491 492; do
  for cond in class class_filename acoustic literal_acoustic combined; do
    common=(--query-manifest "$OUT/queries.csv" --candidate-manifest "$OUT/references.csv"
            --audio-root "$AUDIO_ROOT" --checkpoint "$RUNS/recipe-$seed/shared.pt" --clap-model "$CLAP"
            --exclude-recordings "$OUT/cross_split_exclusions.csv" --hint-condition "$cond"
            --dataset qvim --device "${DEVICE:-cuda}" --output-dir "$WORK" --seed "$seed")
    mkdir -p "$OUT/runs/seed-$seed"
    val="$OUT/runs/seed-$seed/${cond}_validation.json"
    "$PY" -m vocalocate_demo.fusion_calibration.calibrate_fusion validate "${common[@]}" \
      --validation-split val --report "$val"
    alpha=$("$PY" -c "import json,sys; print(json.load(open(sys.argv[1], encoding='utf-8'))['selected_alpha'])" "$val")
    "$PY" -m vocalocate_demo.fusion_calibration.calibrate_fusion evaluate "${common[@]}" \
      --evaluation-split test --alpha "$alpha" --validation-report "$val" \
      --report "$OUT/runs/seed-$seed/${cond}_evaluation.json"
  done
done
