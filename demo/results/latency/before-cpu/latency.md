Device cpu, 14 torch threads, 20 logical CPUs, git cda5d70, model vimsketch-recipe-shared-492, real library 2,000 clips, 20 query recordings, 30 repeats, k=10.

Libraries marked synthetic are the real library's vectors tiled and jittered (not real audio).

| scenario | library | n | p50 ms | p95 ms | p99 ms | mean ms |
|---|---|---|---|---|---|---|
| cold voice | 2,000 | 1 | 81.5 | 81.5 | 81.5 | 81.5 |
| warm voice | 2,000 | 30 | 69.8 | 97.7 | 119.0 | 71.2 |
| first hint | 2,000 | 1 | 411016.2 | 411016.2 | 411016.2 | 411016.2 |
| new hint | 2,000 | 30 | 455.2 | 510.1 | 513.2 | 459.7 |
| repeated hint | 2,000 | 30 | 2.0 | 2.2 | 2.3 | 2.0 |
| HTTP warm voice | 2,000 | 30 | 138.9 | 192.9 | 260.8 | 148.2 |
| HTTP repeated hint | 2,000 | 30 | 10.0 | 29.5 | 34.0 | 12.4 |
| voice, 1,000 clips | 1,000 (synthetic) | 10 | 1.3 | 1.5 | 1.5 | 1.3 |
| new hint, 1,000 clips | 1,000 (synthetic) | 10 | 302.3 | 325.1 | 325.5 | 305.9 |
| repeated hint, 1,000 clips | 1,000 (synthetic) | 10 | 1.5 | 171.6 | 282.7 | 32.4 |
| voice, 10,000 clips | 10,000 (synthetic) | 10 | 5.6 | 5.9 | 6.0 | 5.4 |
| new hint, 10,000 clips | 10,000 (synthetic) | 10 | 1602.0 | 1769.7 | 1845.6 | 1554.5 |
| repeated hint, 10,000 clips | 10,000 (synthetic) | 10 | 5.8 | 900.6 | 1485.6 | 168.2 |
| voice, 100,000 clips | 100,000 (synthetic) | 10 | 45.1 | 58.3 | 59.7 | 46.3 |
| new hint, 100,000 clips | 100,000 (synthetic) | 10 | 9881.4 | 13961.2 | 14731.0 | 10665.7 |
| repeated hint, 100,000 clips | 100,000 (synthetic) | 10 | 46.4 | 6836.4 | 11268.9 | 1281.0 |

p50 ms per stage (`total` is the server-side search; `http_round_trip` adds the handler, JSON, base64 and the socket):

| scenario | write_tmp | clean | log_mel | encode | warehouse | clap_audio | text_embed | text_score | rank | annotate | total | http_round_trip |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cold voice | 1.22 | 21.20 | 4.22 | 52.24 |  |  |  |  | 1.27 | 0.72 | 81.45 |  |
| warm voice | 2.00 | 23.57 | 2.27 | 37.75 |  |  |  |  | 0.72 | 0.87 | 69.81 |  |
| first hint | 1.51 | 23.59 | 3.24 | 35.64 | 39.91 | 410602.66 | 289.56 | 0.65 | 17.05 | 0.98 | 411016.25 |  |
| new hint |  |  |  |  | 41.66 | 332.10 | 74.60 | 0.60 | 0.95 | 0.83 | 455.21 |  |
| repeated hint |  |  |  |  |  |  |  |  | 1.20 | 0.78 | 1.97 |  |
| HTTP warm voice | 1.90 | 24.50 | 4.96 | 95.82 |  |  |  |  | 0.71 | 0.82 | 129.62 | 138.88 |
| HTTP repeated hint |  |  |  |  |  |  |  |  | 1.33 | 0.83 | 2.14 | 9.98 |
| voice, 1,000 clips |  |  |  |  |  |  |  |  | 0.74 | 0.56 | 1.32 |  |
| new hint, 1,000 clips |  |  |  |  | 40.01 | 189.31 | 70.33 | 0.49 | 0.72 | 0.61 | 302.25 |  |
| repeated hint, 1,000 clips |  |  |  |  | 0.00 | 0.00 | 0.00 | 0.00 | 0.97 | 0.54 | 1.54 |  |
| voice, 10,000 clips |  |  |  |  |  |  |  |  | 2.37 | 3.07 | 5.59 |  |
| new hint, 10,000 clips |  |  |  |  | 56.85 | 1458.92 | 68.54 | 1.57 | 2.54 | 2.85 | 1601.96 |  |
| repeated hint, 10,000 clips |  |  |  |  | 0.00 | 0.00 | 0.00 | 0.00 | 2.83 | 2.84 | 5.81 |  |
| voice, 100,000 clips |  |  |  |  |  |  |  |  | 16.40 | 28.89 | 45.07 |  |
| new hint, 100,000 clips |  |  |  |  | 165.30 | 9616.98 | 33.59 | 11.55 | 16.72 | 28.24 | 9881.35 |  |
| repeated hint, 100,000 clips |  |  |  |  | 0.00 | 0.00 | 0.00 | 0.00 | 17.95 | 29.23 | 46.44 |  |

One-off costs: engine_import_ms 62.2, model_load_ms 244.3, index_sec 113.1, clap_load_ms 7717.3.
Synthetic 1,000-clip library: build_ms 653.2.
Synthetic 10,000-clip library: build_ms 2394.3.
Synthetic 100,000-clip library: build_ms 12932.5.
