| Version | Setting | Time (s) | GCUPS | Speedup |
|---|---|---|---|---|
| Sequential | -- | 0.17300 | 0.58 | 1.0 |
| OpenMP anti-diagonal | 1 thread | 0.10500 | 0.95 | 1.6 |
| OpenMP tiled | 12 threads | 0.03800 | 2.63 | 4.6 |
| MPI pipeline | 4 ranks | 0.05268 | 1.90 | 3.3 |
| CUDA naive | -- | 0.15659 | 0.64 | 1.1 |
| CUDA tiled | T=256 | 0.00834 | 12.00 | 20.8 |
| CUDA optimized | T=256, K=1 | 0.00458 | 21.82 | 37.8 |
| D3 sequential | -- | 0.15500 | 0.65 | 1.0 |
| D3 OpenMP wave | 1 thread | 0.12700 | 0.79 | 1.2 |
| D3 OpenMP tiled | 12 threads | 0.05500 | 1.82 | 2.8 |
| D3 CUDA wave | -- | 0.25303 | 0.40 | 0.6 |
| D3 CUDA tiled | T=128 | 0.00725 | 13.79 | 21.4 |
