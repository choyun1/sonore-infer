# N03 full run: analysis

Written by `python -m sonore_infer analyze N03 --out results/data/N03/full`. The run was on Cho's PC (AMD Ryzen 5 7600X3D, Windows 11, Python 3.14.7, torch 2.15.0+cpu), from main at commit 7ab9e74, 2026-12-19. Each output file's first line records its run.


| Semitones | Delay (ms) | Log odds, two vs one | Drop, one stream | Drop, two streams | Task variable |
|---|---|---|---|---|---|
| 0 | 0 | -48.4 | 0.000 | 0.000 | 0.000 |
| 0 | 16 | -47.6 | 0.826 | 0.015 | 0.826 |
| 0 | 36 | -40.0 | 9.125 | 0.083 | 9.125 |
| 6 | 0 | +562.7 | 0.019 | 0.000 | 0.000 |
| 6 | 16 | +581.7 | 1.719 | 0.016 | 0.016 |
| 6 | 36 | +564.6 | 8.609 | 0.084 | 0.084 |

Log odds at the end of the sound (online, with the structure prior). Drops in nats, at the fitted onsets. As on N03's page, each sound ends with the target triplet, so only one of the two rests the delay changes is scored.

Reference test 9 (starlings' time-shift task): MISS. Criterion 0.578 nats (0 st at 11.2 ms); 6 st threshold beyond 36 ms against the birds' 14 ms (needs 7 to 28).
