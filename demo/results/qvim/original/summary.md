# VocaLocate recipe comparison on qvim_dev: 3 seeds (490, 491, 492)

qvim_dev test metrics, mean ± std over seeds. "Selected on validation" keeps the epoch with the best validation MRR (qvim_dev unseen); "selected on qvim_dev" keeps the epoch that scored best on qvim_dev, as the QVIM 2025 winners did (here that selection is on the benchmark itself). Δ is each model minus "Winner's recipe without triplet (shared encoder + augmentation)" of the same seed.

| model | MRR, selected on validation | Δ | MRR, selected on qvim_dev | Δ | R@1 | R@5 | nDCG@10 | val MRR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Control: random SFX negatives | 0.289 ± 0.003 | -0.000 (2/3 seeds better) | 0.291 ± 0.005 | -0.002 (1/3 seeds better) | 0.152 | 0.451 | 0.387 | 0.582 |
| A: retrieval-driven semi-hard negatives (re-mined) | 0.287 ± 0.006 | -0.002 (0/3 seeds better) | 0.292 ± 0.005 | -0.002 (1/3 seeds better) | 0.151 | 0.443 | 0.384 | 0.581 |
| B: metadata-guided semi-hard negatives | 0.285 ± 0.003 | -0.004 (1/3 seeds better) | 0.289 ± 0.001 | -0.004 (1/3 seeds better) | 0.151 | 0.439 | 0.385 | 0.580 |
| Greif et al. recipe (two towers + augmentation, contrastive only) | 0.268 ± 0.006 | -0.021 (0/3 seeds better) | 0.275 ± 0.005 | -0.019 (0/3 seeds better) | 0.134 | 0.415 | 0.369 | 0.607 |
| Winner's recipe without triplet (shared encoder + augmentation) | 0.289 ± 0.005 | – | 0.294 ± 0.004 | – | 0.155 | 0.440 | 0.383 | 0.581 |
| C: winner's method (rejected takes of the same sound as semi-hard negatives) | 0.283 ± 0.001 | -0.006 (1/3 seeds better) | 0.286 ± 0.002 | -0.007 (1/3 seeds better) | 0.147 | 0.439 | 0.381 | 0.574 |
| C without augmentation | 0.273 ± 0.004 | -0.016 (0/3 seeds better) | 0.275 ± 0.001 | -0.018 (0/3 seeds better) | 0.145 | 0.403 | 0.360 | 0.551 |
| C, related variant (excluded imitations of related, different sounds) | 0.284 ± 0.001 | -0.005 (1/3 seeds better) | 0.290 ± 0.003 | -0.003 (1/3 seeds better) | 0.146 | 0.444 | 0.383 | 0.580 |

# VocaLocate recipe comparison on qvim_eval: 3 seeds (490, 491, 492)

qvim_eval test metrics, mean ± std over seeds. "Selected on validation" keeps the epoch with the best validation MRR (qvim_eval unseen); "selected on qvim_dev" keeps the epoch that scored best on qvim_dev, as the QVIM 2025 winners did (qvim_eval is still unseen by either choice). Δ is each model minus "Winner's recipe without triplet (shared encoder + augmentation)" of the same seed.

| model | MRR, selected on validation | Δ | MRR, selected on qvim_dev | Δ | R@1 | R@5 | nDCG@10 | val MRR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Control: random SFX negatives | 0.347 ± 0.001 | +0.003 (2/3 seeds better) | 0.346 ± 0.002 | +0.005 (2/3 seeds better) | 0.200 | 0.515 | 0.435 | 0.582 |
| A: retrieval-driven semi-hard negatives (re-mined) | 0.343 ± 0.001 | +0.000 (2/3 seeds better) | 0.343 ± 0.005 | +0.002 (2/3 seeds better) | 0.199 | 0.521 | 0.433 | 0.581 |
| B: metadata-guided semi-hard negatives | 0.349 ± 0.003 | +0.006 (2/3 seeds better) | 0.341 ± 0.001 | +0.001 (1/3 seeds better) | 0.203 | 0.521 | 0.436 | 0.580 |
| Greif et al. recipe (two towers + augmentation, contrastive only) | 0.321 ± 0.003 | -0.022 (0/3 seeds better) | 0.327 ± 0.005 | -0.013 (1/3 seeds better) | 0.179 | 0.491 | 0.420 | 0.607 |
| Winner's recipe without triplet (shared encoder + augmentation) | 0.343 ± 0.005 | – | 0.340 ± 0.005 | – | 0.200 | 0.514 | 0.430 | 0.581 |
| C: winner's method (rejected takes of the same sound as semi-hard negatives) | 0.342 ± 0.001 | -0.001 (2/3 seeds better) | 0.341 ± 0.001 | +0.000 (1/3 seeds better) | 0.198 | 0.517 | 0.429 | 0.574 |
| C without augmentation | 0.335 ± 0.001 | -0.008 (0/3 seeds better) | 0.335 ± 0.001 | -0.006 (1/3 seeds better) | 0.192 | 0.501 | 0.413 | 0.551 |
| C, related variant (excluded imitations of related, different sounds) | 0.347 ± 0.004 | +0.004 (3/3 seeds better) | 0.347 ± 0.002 | +0.006 (2/3 seeds better) | 0.202 | 0.522 | 0.434 | 0.580 |

