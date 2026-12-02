# Query (imitation) encoder: CPU inference options

Intel64 Family 6 Model 154 Stepping 3, GenuineIntel | 20 logical CPUs | torch 2.11.0+cu128 (default 14 threads) | onnxruntime 1.31.0 | batch 1, input (1, 128, 1000) | 10 warm-ups + 100 runs, two passes

## Latency, p50 / p95 ms (pass 1 ; pass 2)

| variant | 1 thr | 2 thr | 4 thr | 8 thr | 14 thr |
|---|---|---|---|---|---|
| torch_fp32 (no_grad, app path) | 34.3/47.4 ; 37.1/62.1 | 26.0/43.2 ; 26.5/54.8 | 28.6/38.9 ; 46.9/74.4 (!) | 25.3/39.4 ; 52.0/68.2 (!) | 27.2/32.8 ; 75.8/277.6 (!) |
| torch_fp32 (inference_mode) | 33.3/44.2 ; 36.5/62.9 | 25.8/42.4 ; 26.0/46.2 | 28.6/38.3 ; 47.1/73.2 (!) | 24.2/42.5 ; 51.2/66.7 (!) | 27.3/32.3 ; 78.2/263.7 (!) |
| torch_fp32 features-only (no_grad) | 33.2/44.1 ; 37.1/58.8 | 25.7/49.3 ; 26.0/45.7 | 28.7/37.0 ; 46.5/69.7 (!) | 24.3/42.5 ; 52.2/65.5 (!) | 27.4/33.2 ; 76.1/262.8 (!) |
| torch_int8_dynamic_linear (no_grad) | 35.5/42.4 ; 40.1/67.1 | 28.7/47.0 ; 28.6/56.4 | 31.7/41.7 ; 52.3/76.6 (!) | 27.8/44.3 ; 56.6/71.1 (!) | 30.5/38.0 ; 84.3/284.1 (!) |
| ort_fp32 | 20.9/34.9 ; 20.4/31.9 | 11.2/15.0 ; 15.6/23.9 (!) | 7.4/11.9 ; 13.2/16.1 (!) | 6.7/7.6 ; 7.4/8.1 | 5.6/7.3 ; 17.6/35.5 (!) |

GPU (NVIDIA GeForce RTX 3070 Ti Laptop GPU) torch fp32 batch 1 p50/p95: 13.98/23.57 ; 16.43/24.29 ms

## Cold

- torch_fp32_no_grad_first_forward_ms: 47.4 ms
- model_load_ms: 123.9 ms
- torch_fp32_second_forward_ms: 21.6 ms
- ort_fp32_session_create_ms: 159.2 ms
- ort_fp32_first_run_ms: 8.9 ms
- cuda_fp32_first_forward_ms: 852.5 ms

## Quality (qvim_dev test; candidates embedded with torch fp32 sfx tower)

| variant | MRR | R@1 | R@5 | cos mean | cos min | top-10 identical | top-10 same set |
|---|---|---|---|---|---|---|---|
| torch_fp32 (reference) | 0.2825 | 0.1445 | 0.4345 | 1.000000 | 1.000000 | 1.000 | 1.000 |
| torch_fp32 features-only | 0.2825 | 0.1445 | 0.4345 | 1.000000 | 1.000000 | 1.000 | 1.000 |
| torch_int8_dynamic_linear | 0.2825 | 0.1445 | 0.4345 | 0.999741 | 0.999101 | 0.563 | 0.914 |
| ort_fp32 | 0.2825 | 0.1445 | 0.4345 | 1.000000 | 1.000000 | 1.000 | 1.000 |

## Notes

- features-only vs full tower max abs diff on one query: 0.00e+00
- torch quantize_dynamic: 18 nn.Linear layers quantised: 16 in the embedding path (squeeze-excitation), 2 in the unused classifier head
- ONNX export ok: True; int8 ok: False
- int8_error: `ModuleNotFoundError: No module named 'onnx'`
- passes disagreeing by >20% (p50): torch_fp32 (no_grad, app path) @ 4 threads: pass p50 28.61 vs 46.94 ms; torch_fp32 (no_grad, app path) @ 8 threads: pass p50 25.35 vs 51.97 ms; torch_fp32 (no_grad, app path) @ 14 threads: pass p50 27.18 vs 75.83 ms; torch_fp32 (inference_mode) @ 4 threads: pass p50 28.55 vs 47.14 ms; torch_fp32 (inference_mode) @ 8 threads: pass p50 24.25 vs 51.15 ms; torch_fp32 (inference_mode) @ 14 threads: pass p50 27.28 vs 78.16 ms; torch_fp32 features-only (no_grad) @ 4 threads: pass p50 28.66 vs 46.46 ms; torch_fp32 features-only (no_grad) @ 8 threads: pass p50 24.32 vs 52.24 ms; torch_fp32 features-only (no_grad) @ 14 threads: pass p50 27.39 vs 76.11 ms; torch_int8_dynamic_linear (no_grad) @ 4 threads: pass p50 31.73 vs 52.30 ms; torch_int8_dynamic_linear (no_grad) @ 8 threads: pass p50 27.84 vs 56.61 ms; torch_int8_dynamic_linear (no_grad) @ 14 threads: pass p50 30.46 vs 84.29 ms; ort_fp32 @ 2 threads: pass p50 11.23 vs 15.60 ms; ort_fp32 @ 4 threads: pass p50 7.35 vs 13.23 ms; ort_fp32 @ 14 threads: pass p50 5.56 vs 17.60 ms
