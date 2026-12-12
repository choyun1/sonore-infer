# P01 full run: analysis

Written by `python -m sonore_infer analyze P01 --out results/data/P01/full`. The run was on Cho's PC (AMD Ryzen 5 7600X3D, Windows 11, Python 3.14.7, torch 2.15.0+cpu), from main at commit adf7559, 2026-12-08 to 2026-12-09. Each output file's first line records its run.


| Tone | Best harmonic reading | Best whistles | Harmonic over whistles |
|---|---|---|---|
| 1 | harmonic@77.8 | whistles×6 | +22.6 |
| 2 | harmonic@83.4 | whistles×6 | +27.1 |
| 3 | harmonic@89.4 | whistles×6 | +20.2 |
| 4 | harmonic@95.8 | whistles×6 | +22.1 |
| 5 | harmonic@102.7 | whistles×5 | +9.7 |
| 6 | harmonic@110.0 | whistles×5 | -5.1 |
| 7 | harmonic@59.0 | whistles×5 | -8.3 |
| 8 | harmonic@63.2 | whistles×6 | +16.0 |
| 9 | harmonic@67.7 | whistles×6 | +8.4 |
| 10 | harmonic@72.6 | whistles×6 | +13.4 |

Log odds of the best harmonic reading over the best whistle hypothesis (variational importance estimate plus structure prior; positive favors one harmonic source).

Reference test 8 (one Shepard tone): MISS. Whistles win at 2 of 10 tones (tones 6, 7).
