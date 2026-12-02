Device cuda, 14 torch threads, 20 logical CPUs, git 729a2b7, model vimsketch-recipe-shared-492, real library 2,000 clips, 20 query recordings, 30 repeats, k=10.

Libraries marked synthetic are the real library's vectors tiled and jittered (not real audio).

| scenario | library | n | p50 ms | p95 ms | p99 ms | mean ms |
|---|---|---|---|---|---|---|
| cold voice | 2,000 | 1 | 56.0 | 56.0 | 56.0 | 56.0 |
| warm voice | 2,000 | 30 | 38.3 | 46.5 | 50.1 | 37.5 |
| first hint | 2,000 | 1 | 83.2 | 83.2 | 83.2 | 83.2 |
| new hint | 2,000 | 30 | 34.2 | 46.2 | 52.8 | 34.5 |
| repeated hint | 2,000 | 30 | 1.1 | 1.6 | 1.9 | 1.2 |
| HTTP warm voice | 2,000 | 30 | 93.7 | 139.8 | 146.0 | 97.5 |
| HTTP repeated hint | 2,000 | 30 | 8.9 | 41.9 | 45.6 | 13.5 |
| voice, 1,000 clips | 1,000 (synthetic) | 10 | 0.8 | 0.8 | 0.8 | 0.8 |
| new hint, 1,000 clips | 1,000 (synthetic) | 10 | 1.1 | 1.3 | 1.3 | 1.1 |
| repeated hint, 1,000 clips | 1,000 (synthetic) | 10 | 0.9 | 1.1 | 1.2 | 0.9 |
| voice, 10,000 clips | 10,000 (synthetic) | 10 | 1.6 | 1.7 | 1.7 | 1.6 |
| new hint, 10,000 clips | 10,000 (synthetic) | 10 | 2.7 | 2.9 | 3.0 | 2.7 |
| repeated hint, 10,000 clips | 10,000 (synthetic) | 10 | 2.0 | 2.4 | 2.6 | 2.1 |
| voice, 100,000 clips | 100,000 (synthetic) | 10 | 9.1 | 10.5 | 10.8 | 9.4 |
| new hint, 100,000 clips | 100,000 (synthetic) | 10 | 15.9 | 17.7 | 17.7 | 15.9 |
| repeated hint, 100,000 clips | 100,000 (synthetic) | 10 | 10.0 | 14.1 | 14.9 | 10.9 |

p50 ms per stage (`total` is the server-side search; `http_round_trip` adds the handler, JSON, base64 and the socket):

| scenario | decode | clean | log_mel | encode | text_embed | text_score | rank | annotate | total | http_round_trip |
|---|---|---|---|---|---|---|---|---|---|---|
| cold voice | 1.04 | 14.47 | 7.55 | 31.18 |  |  | 1.07 | 0.14 | 56.04 |  |
| warm voice | 0.59 | 10.03 | 2.59 | 24.24 |  |  | 0.56 | 0.12 | 38.34 |  |
| first hint | 0.56 | 12.62 | 4.53 | 27.15 | 33.85 | 0.39 | 3.52 | 0.14 | 83.17 |  |
| new hint |  |  |  |  | 32.12 | 0.39 | 0.72 | 0.14 | 34.16 |  |
| repeated hint |  |  |  |  |  |  | 1.02 | 0.13 | 1.14 |  |
| HTTP warm voice | 0.51 | 7.19 | 2.47 | 66.56 |  |  | 0.54 | 0.12 | 77.44 | 93.70 |
| HTTP repeated hint |  |  |  |  |  |  | 1.07 | 0.10 | 1.20 | 8.86 |
| voice, 1,000 clips |  |  |  |  |  |  | 0.69 | 0.07 | 0.76 |  |
| new hint, 1,000 clips |  |  |  |  | 0.01 | 0.28 | 0.42 | 0.08 | 1.09 |  |
| repeated hint, 1,000 clips |  |  |  |  | 0.00 | 0.00 | 0.78 | 0.08 | 0.87 |  |
| voice, 10,000 clips |  |  |  |  |  |  | 1.46 | 0.12 | 1.59 |  |
| new hint, 10,000 clips |  |  |  |  | 0.02 | 0.65 | 1.53 | 0.14 | 2.67 |  |
| repeated hint, 10,000 clips |  |  |  |  | 0.00 | 0.00 | 1.84 | 0.13 | 2.02 |  |
| voice, 100,000 clips |  |  |  |  |  |  | 9.01 | 0.12 | 9.14 |  |
| new hint, 100,000 clips |  |  |  |  | 0.07 | 4.93 | 10.20 | 0.11 | 15.93 |  |
| repeated hint, 100,000 clips |  |  |  |  | 0.00 | 0.00 | 9.71 | 0.10 | 9.96 |  |

Load: concurrent HTTP clients sending warm voice searches (a new recording each), client-side round trip:

| clients | requests | QPS | p50 ms | p95 ms | p99 ms | mean ms |
|---|---|---|---|---|---|---|
| 1 | 48 | 12.1 | 74.1 | 114.0 | 126.0 | 82.9 |
| 4 | 48 | 30.0 | 125.8 | 161.9 | 172.6 | 130.3 |
| 8 | 48 | 35.6 | 211.7 | 261.3 | 276.6 | 215.2 |

One-off costs: engine_import_ms 92.6, model_load_ms 1182.8, index_sec 77.1, clap_load_ms 12149.9, clap_precompute_ms 255284.1.
Synthetic 1,000-clip library: build_ms 368.7, clap_precompute_ms 219.8.
Synthetic 10,000-clip library: build_ms 1555.5, clap_precompute_ms 1379.2.
Synthetic 100,000-clip library: build_ms 12493.6, clap_precompute_ms 8192.3.
