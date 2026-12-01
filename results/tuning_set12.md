# Classical filter tuning on Set12 (validation)

Mean PSNR (dB) over 12 images; noise level estimated blindly. **Fixed** = best single setting over all 9 conditions (used as the default); per-type columns = best setting for that noise type.

| method | settings tried | fixed setting | PSNR | Gaussian: best setting (PSNR) | salt & pepper: best setting (PSNR) | speckle: best setting (PSNR) |
|---|---|---|---|---|---|---|
| mean | 3 | ksize=3 | 24.22 | ksize=3 (25.20) | ksize=5 (22.69) | ksize=3 (25.07) |
| gaussian | 3 | ksize=5 | 24.79 | ksize=3 (25.66) | ksize=7 (23.24) | ksize=5 (25.57) |
| median | 3 | ksize=3 | 25.86 | ksize=3 (24.77) | ksize=3 (28.40) | ksize=5 (24.52) |
| adaptive_median | 4 | max_size=5 | 25.33 | max_size=5 (22.20) | max_size=5 (32.13) | max_size=5 (21.67) |
| bilateral | 27 | d=7, color_factor=3.0, sigma_space=2.0 | 24.02 | d=7, color_factor=3.0, sigma_space=2.0 (26.99) | d=9, color_factor=3.0, sigma_space=3.0 (19.31) | d=7, color_factor=3.0, sigma_space=2.0 (26.09) |
| wiener | 3 | size=5 | 22.39 | size=5 (26.32) | size=7 (17.67) | size=5 (23.35) |
| wavelet | 18 | wavelet=db8, levels=2, method=VisuShrink | 23.74 | wavelet=sym4, levels=4, method=BayesShrink (26.80) | wavelet=db8, levels=2, method=VisuShrink (22.23) | wavelet=db8, levels=4, method=BayesShrink (24.53) |
| nlm | 8 | h_factor=1.0, patch_size=5 | 24.59 | h_factor=0.6, patch_size=5 (28.19) | h_factor=1.2, patch_size=7 (20.41) | h_factor=1.0, patch_size=5 (26.64) |
