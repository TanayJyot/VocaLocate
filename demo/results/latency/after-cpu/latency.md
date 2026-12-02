Device cpu, 14 torch threads, 20 logical CPUs, git 4ffe9d1, model vimsketch-recipe-shared-492, real library 2,000 clips, 20 query recordings, 30 repeats, k=10.

Libraries marked synthetic are the real library's vectors tiled and jittered (not real audio).

| scenario | library | n | p50 ms | p95 ms | p99 ms | mean ms |
|---|---|---|---|---|---|---|
| cold voice | 2,000 | 1 | 33.2 | 33.2 | 33.2 | 33.2 |
| warm voice | 2,000 | 30 | 25.9 | 33.6 | 39.9 | 26.7 |
| first hint | 2,000 | 1 | 139.9 | 139.9 | 139.9 | 139.9 |
| new hint | 2,000 | 30 | 90.6 | 120.1 | 124.4 | 93.0 |
| repeated hint | 2,000 | 30 | 1.6 | 1.8 | 1.9 | 1.5 |
| HTTP warm voice | 2,000 | 30 | 41.2 | 75.4 | 134.4 | 47.6 |
| HTTP repeated hint | 2,000 | 30 | 11.5 | 21.2 | 24.6 | 12.4 |
| voice, 1,000 clips | 1,000 (synthetic) | 10 | 0.8 | 0.9 | 1.0 | 0.8 |
| new hint, 1,000 clips | 1,000 (synthetic) | 10 | 1.4 | 1.5 | 1.6 | 1.4 |
| repeated hint, 1,000 clips | 1,000 (synthetic) | 10 | 1.0 | 1.2 | 1.3 | 1.0 |
| voice, 10,000 clips | 10,000 (synthetic) | 10 | 1.9 | 9.3 | 13.7 | 3.1 |
| new hint, 10,000 clips | 10,000 (synthetic) | 10 | 3.3 | 4.4 | 4.5 | 3.4 |
| repeated hint, 10,000 clips | 10,000 (synthetic) | 10 | 2.0 | 2.8 | 2.9 | 2.1 |
| voice, 100,000 clips | 100,000 (synthetic) | 10 | 12.3 | 13.6 | 13.9 | 12.5 |
| new hint, 100,000 clips | 100,000 (synthetic) | 10 | 20.2 | 24.4 | 24.6 | 21.0 |
| repeated hint, 100,000 clips | 100,000 (synthetic) | 10 | 13.6 | 16.9 | 18.4 | 13.9 |

p50 ms per stage (`total` is the server-side search; `http_round_trip` adds the handler, JSON, base64 and the socket):

| scenario | decode | clean | log_mel | encode | text_embed | text_score | rank | annotate | total | http_round_trip |
|---|---|---|---|---|---|---|---|---|---|---|
| cold voice | 1.29 | 12.21 | 5.97 | 9.77 |  |  | 3.22 | 0.15 | 33.17 |  |
| warm voice | 0.63 | 10.94 | 2.66 | 10.72 |  |  | 0.57 | 0.15 | 25.93 |  |
| first hint | 0.63 | 9.82 | 3.12 | 10.08 | 109.86 | 0.69 | 5.08 | 0.16 | 139.87 |  |
| new hint |  |  |  |  | 88.41 | 0.49 | 0.95 | 0.21 | 90.58 |  |
| repeated hint |  |  |  |  |  |  | 1.42 | 0.18 | 1.62 |  |
| HTTP warm voice | 0.86 | 12.53 | 3.51 | 12.93 |  |  | 0.73 | 0.18 | 31.93 | 41.17 |
| HTTP repeated hint |  |  |  |  |  |  | 1.66 | 0.18 | 1.83 | 11.48 |
| voice, 1,000 clips |  |  |  |  |  |  | 0.65 | 0.09 | 0.75 |  |
| new hint, 1,000 clips |  |  |  |  | 0.01 | 0.32 | 0.58 | 0.12 | 1.38 |  |
| repeated hint, 1,000 clips |  |  |  |  | 0.00 | 0.00 | 0.84 | 0.11 | 0.96 |  |
| voice, 10,000 clips |  |  |  |  |  |  | 1.78 | 0.12 | 1.90 |  |
| new hint, 10,000 clips |  |  |  |  | 0.01 | 1.02 | 1.79 | 0.14 | 3.32 |  |
| repeated hint, 10,000 clips |  |  |  |  | 0.00 | 0.00 | 1.81 | 0.14 | 2.04 |  |
| voice, 100,000 clips |  |  |  |  |  |  | 12.13 | 0.13 | 12.26 |  |
| new hint, 100,000 clips |  |  |  |  | 0.05 | 6.51 | 13.04 | 0.15 | 20.23 |  |
| repeated hint, 100,000 clips |  |  |  |  | 0.00 | 0.00 | 13.05 | 0.15 | 13.60 |  |

Load: concurrent HTTP clients sending warm voice searches (a new recording each), client-side round trip:

| clients | requests | QPS | p50 ms | p95 ms | p99 ms | mean ms |
|---|---|---|---|---|---|---|
| 1 | 48 | 23.7 | 41.4 | 47.4 | 65.5 | 42.0 |
| 4 | 48 | 53.5 | 68.1 | 103.8 | 130.0 | 73.2 |
| 8 | 48 | 57.8 | 133.5 | 186.9 | 217.4 | 130.5 |

One-off costs: engine_import_ms 111.1, model_load_ms 2821.8, index_sec 124.5, clap_load_ms 11880.2, clap_precompute_ms 459686.0.
Synthetic 1,000-clip library: build_ms 517.7, clap_precompute_ms 333.2.
Synthetic 10,000-clip library: build_ms 2532.1, clap_precompute_ms 1964.6.
Synthetic 100,000-clip library: build_ms 20408.0, clap_precompute_ms 15777.5.
