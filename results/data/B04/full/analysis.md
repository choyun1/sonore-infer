# B04 full run: analysis

Written by `python -m sonore_infer analyze B04 --out results/data/B04/full`. The run was on Cho's PC (AMD Ryzen 5 7600X3D, Windows 11, Python 3.14.7, torch 2.15.0+cpu), from main at commit adf7559, 2026-12-08 to 2026-12-09. Each output file's first line records its run.


| Stimulus | Two notes | Whistles | Seeds |
|---|---|---|---|
| tritone_different_spectra 0 ms | +40.4 | -69.1 | 10 |
| tritone_different_spectra 10 ms | +42.1 | -61.0 | 10 |
| tritone_different_spectra 20 ms | +47.0 | -58.8 | 10 |
| tritone_different_spectra 40 ms | +55.4 | -51.3 | 10 |
| tritone_different_spectra 80 ms | +53.8 | -45.6 | 10 |
| tritone 0 ms | +34.2 | -106.8 | 10 |
| tritone 10 ms | +39.3 | -99.6 | 10 |
| tritone 20 ms | +39.2 | -94.1 | 10 |
| tritone 40 ms | +47.3 | -88.0 | 10 |
| tritone 80 ms | +56.9 | -74.2 | 10 |
| just_fifth 0 ms | +56.7 | +9.2 | 10 |
| just_fifth 10 ms | +58.9 | +8.1 | 10 |
| just_fifth 20 ms | +61.6 | +5.1 | 10 |
| just_fifth 40 ms | +67.6 | +13.7 | 10 |
| just_fifth 80 ms | +58.2 | +9.6 | 10 |
| octave 0 ms | -31.1 |  | 10 |
| octave 10 ms | -29.3 |  | 10 |
| octave 20 ms | -27.5 |  | 10 |
| octave 40 ms | -27.7 |  | 10 |
| octave 80 ms | -25.4 |  | 10 |
| octave 120 ms | -22.9 |  | 10 |
| octave 160 ms | -21.8 |  | 10 |
| octave 240 ms | -20.9 |  | 10 |
| control 200.0 Hz | -17.6 |  | 10 |
| control 282.8 Hz | -12.2 |  | 10 |
| control 300.0 Hz | -20.2 |  | 10 |
| control 400.0 Hz | -12.2 |  | 10 |

Log odds over the best one-note hypothesis of the same seed (variational importance estimate plus structure prior; positive favors the hypothesis), mean over seeds.

Reference test 7 (two simultaneous notes): PASS. Two notes win for the fifth and the tritones, one for the octave.
