# CPU runtime for a 512 × 512 grey image (cpu, 4 threads)

Median of 5 runs on each of the 5 Set12 images of this size, Gaussian σ = 25. Proposal targets: < 1 s for the classical branches, < 3 s for the CNN branch.

| step | ms |
|---|---|
| detection | 11 |
| mean | 3 |
| gaussian | 3 |
| median | 3 |
| adaptive_median | 39 |
| bilateral | 4 |
| wiener | 8 |
| wavelet | 9 |
| nlm | 184 |
| bm3d | 2067 |
| dncnn_sigma | 794 |
| dncnn_blind | 984 |
