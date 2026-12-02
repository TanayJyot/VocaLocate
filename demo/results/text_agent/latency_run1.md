# Latency

30 CAPTDURE captions + 30 ESC-50 labels, one query at a time, after a warm-up call. CPU: 20-thread laptop CPU; GPU: RTX 3070 Ti Laptop (8 GB), fp16.

| planner | p50 ms | p95 ms | model load s | refined end to end p50 ms (plan + retrieval) |
|---|---|---|---|---|
| rules | 0.0 | 0.0 | - | 25 |
| qwen0.5b-cuda | 5840.3 | 9690.0 | 50.1 | 5865 |
| qwen1.5b-cuda | 6071.6 | 9161.9 | 6.1 | 6096 |
| qwen3b-cuda | 3539.5 | 9417.6 | 9.9 | 3564 |
| qwen0.5b-cpu | 3389.4 | 4983.7 | 1.9 | 3414 |
| qwen1.5b-cpu | 8325.8 | 11387.5 | 2.8 | 8350 |

Stage 1 (instant) end to end on 1044 clips, CLAP text encoder on CPU: p50 22.9 ms, p95 33.1 ms. Refine retrieval alone (captions embedded + fusion): p50 24.5 ms, p95 36.7 ms.
