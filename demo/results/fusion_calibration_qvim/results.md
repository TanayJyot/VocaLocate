# fusion_calibration (#76) on QVIM: α chosen on DEV, reported on EVAL

Shared VimSketch model, seeds 490, 491, 492; each seed is calibrated on its own and the table averages them. EVAL: 1036 imitations, 97 reference sounds. α grid step 0.01.

## Exact-recording MRR on EVAL

| Hint | α per seed (DEV) | Voice | Text | α = 0.5 | Selected α | Selected − voice | Selected − text |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `class` | 0.48, 0.43, 0.51 | 0.346 | 0.411 | 0.514 | **0.513** | +0.167 (3/3) | +0.102 (3/3) |
| `class_filename` | 0.38, 0.42, 0.46 | 0.346 | 0.536 | 0.564 | **0.572** | +0.226 (3/3) | +0.036 (1/3) |
| `acoustic` | 0.65, 0.71, 0.68 | 0.346 | 0.184 | 0.377 | **0.391** | +0.045 (3/3) | +0.207 (3/3) |
| `literal_acoustic` | 0.32, 0.33, 0.36 | 0.346 | 0.490 | 0.560 | **0.560** | +0.214 (3/3) | +0.070 (3/3) |
| `combined` | 0.42, 0.41, 0.40 | 0.346 | 0.481 | 0.541 | **0.546** | +0.200 (3/3) | +0.065 (3/3) |

Differences are the mean over seeds of #76's paired bootstrap (resampling whole target sounds); (k/3) counts the seeds whose 95% interval lies above 0.

## What each branch contributes (EVAL, #76's diagnostics)

Category precision@20: share of the 20 shown results in the target's QVIM class. Within-category MRR: rank of the exact recording among the sounds of its own class.

| Hint | Cat. prec@20 voice / text / selected | Top-1 category voice / text / selected | Within-cat MRR voice / text / selected | Within-cat: selected − text |
| --- | --- | --- | --- | ---: |
| `class` | 0.169 / 0.232 / 0.231 | 0.491 / 0.959 / 0.917 | 0.602 / 0.456 / 0.567 | +0.111 (3/3) |
| `class_filename` | 0.169 / 0.233 / 0.233 | 0.491 / 0.919 / 0.948 | 0.602 / 0.575 / 0.612 | +0.037 (0/3) |
| `acoustic` | 0.169 / 0.121 / 0.184 | 0.491 / 0.274 / 0.570 | 0.602 / 0.538 / 0.610 | +0.072 (0/3) |
| `literal_acoustic` | 0.169 / 0.228 / 0.230 | 0.491 / 0.861 / 0.920 | 0.602 / 0.561 / 0.609 | +0.048 (2/3) |
| `combined` | 0.169 / 0.232 / 0.230 | 0.491 / 0.861 / 0.891 | 0.602 / 0.542 / 0.612 | +0.070 (3/3) |
