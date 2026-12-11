# P12 full run: analysis

Written by `python -m sonore_infer analyze P12 --out results/data/P12/full`. The run was on Cho's PC (AMD Ryzen 5 7600X3D, Windows 11, Python 3.14.7, torch 2.15.0+cpu), from main at commit adf7559, 2026-12-09 to 2026-12-11 (stopped once at 38 of 270 jobs and resumed). Each output file's first line records its run. In 18 jobs (first tone 6 or 7, octave -1) both harmonic starts fall below the 30 Hz f0 floor, so those jobs fit no hypothesis and their pairs rest on the other two readings.


| Steps clockwise | Pairs | P(up), mean | Shepard Group I | Pairs at 0 or 1 |
|---|---|---|---|---|
| 1 | 10 | 1.00 | 1.00 | 10 |
| 2 | 10 | 1.00 | 1.00 | 9 |
| 3 | 10 | 0.96 | 0.89 | 8 |
| 4 | 10 | 0.83 | 0.75 | 5 |
| 5 | 10 | 0.40 | 0.53 | 1 |
| 6 | 10 | 0.09 | 0.25 | 3 |
| 7 | 10 | 0.09 | 0.09 | 7 |
| 8 | 10 | 0.00 | 0.02 | 10 |
| 9 | 10 | 0.11 | 0.02 | 9 |

P(up): posterior mass of the harmonic hypotheses whose fitted shift is upward, from the first tone's three readings, each hypothesis's variational evidence plus structure prior pooled over seeds.

Reference test 6 (Shepard pairs): MISS. P(up) at 5 steps 0.40 against 0.53 (needs within 0.1); 62 of 90 pairs at 0 or 1 (needs at most 45).
