# A08 full run: analysis

Written by `python -m sonore_infer analyze A08 --out results/data/A08/full`. The run was on Cho's PC (AMD Ryzen 5 7600X3D, Windows 11, Python 3.14.7, torch 2.15.0+cpu), from main at commit adf7559, 2026-12-08 to 2026-12-09. Each output file's first line records its run.


| Condition | 0% | 5% | 10% | 15% | 20% | 25% | 30% | Threshold (%) | Listeners (%) |
|---|---|---|---|---|---|---|---|---|---|
| 100/1 | -15.3 | -12.3 | -26.8 | -15.1 | -9.1 | -2.4 | +8.3 | 27.1 | 4.6 |
| 200/2 | -18.2 | -12.1 | -17.9 | +4.4 | +28.2 | +56.9 | +80.0 | 12.6 | 1.9 |
| 200/3 | -17.8 | -8.5 | -13.1 | -15.6 | -5.2 | +5.9 | +16.7 | 22.5 | 1.6 |
| 400/3 | -11.1 | -19.8 | -5.6 | +12.0 | +40.5 | +72.7 | +106.5 | 12.5 | 1.4 |

Log odds of two sources over one (variational importance estimate plus structure prior; positive favors two sources), mean over seeds. Threshold: Eqn 2 on the mean log odds; 30% means two sources were never preferred (not measurable).

Reference test 1 (mistuned harmonic): MISS. Spearman correlation with listeners 0.80 (needs 1); 100/1 threshold 27.1% against listeners' 4.6% (needs 2.3 to 9.2).
