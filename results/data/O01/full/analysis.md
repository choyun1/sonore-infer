# O01 full run: analysis

Written by `python -m sonore_infer analyze O01 --out results/data/O01/full`. The run was on Cho's PC (AMD Ryzen 5 7600X3D, Windows 11, Python 3.14.7, torch 2.15.0+cpu), from main at commit 7ab9e74, 2026-12-12 to 2026-12-19. Each output file's first line records its run. The 0 st job of 60 triplets was stopped by hand on 2026-12-19, after its online windows were done, while it computed the optional batch check at each triplet (26 of 60 done, about 5 hours each); its `# values:` line was rebuilt from its printed window lines (two decimals) by `tools/online/stopped_job.py`, as its last line says.


| Semitones | 1 | 2 | 3 | 4 | 5 | 6 | 10 | 20 | 30 | 40 | 50 | 60 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | -10.4 | -15.6 | -18.8 | -21.3 | -23.6 | -25.7 | -32.0 | -39.9 | -40.7 | -36.5 | -28.6 | -17.5 |
| 4 | -3.3 | -1.7 | +2.5 | +7.1 | +11.7 | +16.6 |  |  |  |  |  |  |
| 8 | +17.0 | +36.5 | +59.4 | +83.0 | +106.3 | +130.2 |  |  |  |  |  |  |

Log odds of two streams over one at the end of each triplet (columns: triplet number; one triplet is 0.5 s), online, with the structure prior.

Reference test 3 (buildup): PASS. From triplet 1 to 6: 4 st +19.9, 8 st +113.3; they rise at every triplet.
Reference test 5 (identical tones stay one stream): PASS. Log odds at 60 triplets -17.5.
