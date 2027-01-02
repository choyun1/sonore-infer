# U01 full run: analysis

Written by `python -m sonore_infer analyze U01 --out results/data/U01/full`. The run was on Cho's PC (AMD Ryzen 5 7600X3D, Windows 11). Python 3.14.7, torch 2.15.0+cpu. Seventeen jobs ran from main at commit 3d5f020 on 2026-12-31; the three noise-alone jobs were rerun from main at commit 1b66cdd on 2027-01-02, after check 3 was changed to read the noise's rendered level (PR #261), which changed no other number of those jobs. Each output file's first line records its run.


| Tone ratio (dB) | Laplace log odds by exemplar | Laplace mean | Importance log odds | Importance mean | Signs differ (left out) |
|---|---|---|---|---|---|
| none | -11.0, -10.7, -10.7 | -10.8 | -7.3, -7.2, -7.3 | -7.2 |  |
| 12 | -10.9, -10.0, -9.8 | -10.2 | -7.2, -6.3, -6.5 | -6.7 |  |
| 18 | -12.6, -12.3, -12.4 | -12.4 | -9.7, -9.3, -9.4 | -9.5 |  |
| 24 | -12.1, -12.0, -11.3 | -11.8 | -10.5, -10.2, -9.6 | -10.1 |  |
| 30 | -3.4, -4.1, -2.8 | -3.4 | -2.7, -3.2, -2.2 | -2.7 |  |
| 36 | +17.6, +17.4, +17.3 | +17.5 | +17.9, +17.8, +17.6 | +17.8 |  |

Log odds of noise+whistle over noise alone (evidence plus structure prior); positive favors hearing the tone. The threshold uses the Laplace mean.

Threshold 31.0 dB against listeners' 18 dB: MISS (pass within 3 dB).

Checks 1 to 4 of the plan: no failure among the jobs run.
