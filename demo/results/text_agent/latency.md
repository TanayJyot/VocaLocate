# Latency

30 CAPTDURE captions + 30 ESC-50 labels, one query at a time, after a warm-up call. CPU: 20-thread laptop CPU; GPU: RTX 3070 Ti Laptop (8 GB), fp16.

| planner | p50 ms | p95 ms | model load s | refined end to end p50 ms (plan + retrieval) |
|---|---|---|---|---|
| rules | 0.0 | 0.0 | - | 62 |
| qwen0.5b-cuda | 5710.4 | 10405.2 | 22.8 | 5772 |
| qwen1.5b-cuda | 6134.2 | 9093.1 | 4.9 | 6196 |
| qwen3b-cuda | 10361.3 | 12187.8 | 8.7 | 10423 |
| qwen0.5b-cpu | 7164.8 | 10475.4 | 2.7 | 7227 |
| qwen1.5b-cpu | 15187.2 | 18771.3 | 4.4 | 15249 |

Stage 1 (instant) end to end on 1044 clips, CLAP text encoder on CPU: p50 56.2 ms, p95 77.9 ms. Refine retrieval alone (captions embedded + fusion): p50 61.8 ms, p95 79.7 ms.
