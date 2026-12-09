# C02 full run: analysis

Written by `python -m sonore_infer analyze C02 --out results/data/C02/full`. The run was on Cho's PC (AMD Ryzen 5 7600X3D, Windows 11, Python 3.14.7, torch 2.15.0+cpu), from main at commit adf7559, 2026-12-08 to 2026-12-09. Each output file's first line records its run.


| Semitones | 67 ms | 83 ms | 100 ms | 117 ms | 134 ms | 150 ms |
|---|---|---|---|---|---|---|
| 1 | -17.3 | -21.1 | -18.9 | -18.3 | -19.8 | -18.5 |
| 3 | +8.5 | +9.6 | +12.6 | +7.6 | +8.8 | +12.5 |
| 6 | +90.3 | +94.5 | +97.4 | +92.0 | +92.4 | +97.6 |
| 9 | +213.6 | +221.5 | +226.8 | +213.7 | +213.2 | +227.0 |
| 12 | +377.8 | +382.3 | +385.5 | +378.1 | +374.1 | +386.4 |

Log odds of two streams over one (variational importance estimate plus structure prior; positive favors two streams), mean over seeds.

Reference test 2 (ABA streaming): PASS. Every scored cell has the right sign.
