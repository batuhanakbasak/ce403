| Version | Setting | Time (s) | GCUPS | Speedup |
|---|---|---|---|---|
| Sequential | -- | 15.46800 | 0.65 | 1.0 |
| OpenMP anti-diagonal | 4 threads | 6.93300 | 1.44 | 2.2 |
| OpenMP tiled | 12 threads | 2.07000 | 4.83 | 7.5 |
| MPI pipeline | 12 ranks | 2.38062 | 4.20 | 6.5 |
| CUDA naive | -- | 1.95702 | 5.11 | 7.9 |
| CUDA tiled | T=512 | 0.19126 | 52.28 | 80.9 |
| CUDA optimized | T=256, K=2 | 0.07931 | 126.08 | 195.0 |
| D3 sequential | -- | 13.99100 | 0.71 | 1.0 |
| D3 OpenMP wave | 4 threads | 16.12400 | 0.62 | 0.9 |
| D3 OpenMP tiled | 12 threads | 2.26400 | 4.42 | 6.2 |
| D3 CUDA wave | -- | 3.17834 | 3.15 | 4.4 |
| D3 CUDA tiled | T=128 | 0.09945 | 100.55 | 140.7 |
