# O03 full run: analysis

Written by `python -m sonore_infer analyze O03 --out results/data/O03/full`. The run was on Cho's PC (AMD Ryzen 5 7600X3D, Windows 11, Python 3.14.7, torch 2.15.0+cpu), from main at commit 7ab9e74, 2026-12-11 to 2026-12-12. Each output file's first line records its run.


| Stimulus | Readout | 0.5 s | 1 s | 2 s | 3 s | 4 s |
|---|---|---|---|---|---|---|
| 4 st | first sequence | +3.6 | +7.7 | +17.8 | +25.7 | +30.6 |
| 4 st | second sequence | +16.0 | +14.6 | +31.6 | +52.4 | +71.1 |
| 4 st | second, reset rule (E12) | -2.5 | +8.6 | +3.2 | +44.5 | +43.7 |
| 6 st | first sequence | +7.0 | +22.7 | +46.5 | +58.7 | +77.0 |
| 6 st | second sequence | +60.4 | +67.8 | +78.6 | +78.8 | +83.5 |
| 6 st | second, reset rule (E12) | +7.4 | +18.9 | +43.8 | +58.1 | +78.1 |

Log odds of two streams over one, leaky decision (tau 2.5 s, design O10), without the structure prior (it adds under 2), at each time after a sequence's first onset. The reset-rule row empties the decision at the second onset and compares the restart hypotheses (design E12; an option, not the default).

Reference test 4 (reset after silence): MISS. Largest difference between the second and a fresh sequence: 4 st 40.5, 6 st 53.5 (needs at most 3.5).
