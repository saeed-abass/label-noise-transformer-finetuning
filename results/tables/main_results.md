### Test macro F1 (mean ± std over 3 seeds)

| method | 0% noise | 10% noise | 20% noise | 30% noise | 40% noise |
|---|---|---|---|---|---|
| No fix | 0.886 ± 0.004 | 0.878 ± 0.007 | 0.872 ± 0.011 | 0.865 ± 0.007 | 0.833 ± 0.020 |
| Label smoothing | 0.881 ± 0.006 | 0.877 ± 0.004 | 0.880 ± 0.008 | 0.863 ± 0.005 | 0.843 ± 0.019 |
| Loss filtering | 0.885 ± 0.004 | 0.877 ± 0.007 | 0.876 ± 0.010 | 0.870 ± 0.008 | 0.854 ± 0.020 |
| Confident Learning | 0.888 ± 0.009 | 0.883 ± 0.010 | 0.884 ± 0.005 | 0.880 ± 0.003 | 0.867 ± 0.009 |

### Test accuracy (mean ± std over 3 seeds)

| method | 0% noise | 10% noise | 20% noise | 30% noise | 40% noise |
|---|---|---|---|---|---|
| No fix | 0.929 ± 0.002 | 0.924 ± 0.001 | 0.918 ± 0.003 | 0.908 ± 0.001 | 0.886 ± 0.014 |
| Label smoothing | 0.927 ± 0.002 | 0.923 ± 0.000 | 0.921 ± 0.003 | 0.909 ± 0.002 | 0.890 ± 0.012 |
| Loss filtering | 0.928 ± 0.005 | 0.924 ± 0.003 | 0.923 ± 0.006 | 0.918 ± 0.007 | 0.910 ± 0.011 |
| Confident Learning | 0.929 ± 0.005 | 0.925 ± 0.007 | 0.923 ± 0.002 | 0.920 ± 0.004 | 0.912 ± 0.004 |

### Macro F1 minus no-fix baseline, paired by seed: mean (seeds better, p)

| method | 0% noise | 10% noise | 20% noise | 30% noise | 40% noise |
|---|---|---|---|---|---|
| Label smoothing | -0.004 (0/3, p=0.16) | -0.001 (1/3, p=0.55) | +0.008 (3/3, p=0.12) | -0.002 (1/3, p=0.64) | +0.010 (3/3, p=0.01) |
| Loss filtering | -0.001 (2/3, p=0.91) | -0.001 (1/3, p=0.85) | +0.004 (1/3, p=0.65) | +0.005 (2/3, p=0.60) | +0.021 (2/3, p=0.37) |
| Confident Learning | +0.002 (1/3, p=0.84) | +0.005 (3/3, p=0.11) | +0.012 (2/3, p=0.23) | +0.015 (3/3, p=0.08) | +0.034 (3/3, p=0.05) |

### Compute cost (T4 GPU)

| method | mean time per run (min) | relative to no fix |
|---|---|---|
| No fix | 2.4 | 1.0 |
| Label smoothing | 2.5 | 1.03 |
| Loss filtering | 2.5 | 1.06 |
| Confident Learning | 5.3 | 2.21 |
