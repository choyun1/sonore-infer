"""Per-listener checks of W6's pass rule on Larigaldie et al. (2025), Experiment 1.

Reads the OSF .mat files of Experiment 1 (https://osf.io/ys94d/, folder
"Experiment 1/data"). The OSF project has no license, so the files are not in
the repository: pass the folder that holds them.

Prints, for the 20 cells (3 to 15 st, onset-to-onset 67 to 117 ms):
- the group's mean proportion of "two streams" answers per cell;
- for each listener, in how many of the 20 cells their majority answer agrees
  with the group's (part 1 of W6's rule applied to one listener);
- for each listener and for the group mean, in how many of the 5 rows the
  proportion falls with tempo, by Spearman correlation with the onset
  interval below 0 and at most -0.8 (part 2 of W6's rule, old and new form).

Usage: python -I tools/larigaldie/exp1_listeners.py <folder with *_AudOnly_session1_run*.mat>
"""

import collections
import glob
import os
import sys
import warnings

import numpy as np
import scipy.io
from scipy.stats import spearmanr

warnings.simplefilter("ignore")  # rows with a constant proportion (all 0 or 1) have no rank correlation

GAPS_MS = [17, 33, 50, 67]  # offset-to-onset as stored, rounded; onset-to-onset = gap + 50 ms
STEPS = [3, 6, 9, 12, 15]  # B above A, semitones


def main(folder: str) -> None:
    answers: dict = collections.defaultdict(lambda: collections.defaultdict(list))
    for path in sorted(glob.glob(os.path.join(folder, "*.mat"))):
        listener = os.path.basename(path).split("_")[0]
        data = scipy.io.loadmat(path, squeeze_me=True, struct_as_record=False)
        trial = data["trial_par"]
        gaps = np.atleast_1d(trial.requested.isi)
        steps = np.atleast_1d(trial.pitch_increments)
        for gap, step, answer in zip(gaps, steps, np.atleast_1d(data["response"]), strict=True):
            answers[listener][(int(step), int(round(gap)))].append(int(answer))
    listeners = sorted(answers)
    # response 2 means "two streams" (their experiment script and likelihood)
    p_two = np.array(
        [[[np.mean(np.array(answers[k][(s, g)]) == 2) for g in GAPS_MS] for s in STEPS] for k in listeners]
    )
    group = p_two.mean(0)
    print(f"{len(listeners)} listeners")
    print("group mean P(two), rows", STEPS, "st, columns", [g + 50 for g in GAPS_MS], "ms")
    print(group.round(2))

    def falling_rows(table: np.ndarray, limit: float) -> int:
        count = 0
        for row in table:
            rho = spearmanr(GAPS_MS, row).statistic
            if not np.isnan(rho) and rho <= limit + 1e-9:
                count += 1
        return count

    agree = [int(((p_two[k] > 0.5) == (group > 0.5)).sum()) for k in range(len(listeners))]
    below0 = [falling_rows(p_two[k], -1e-6) for k in range(len(listeners))]
    strong = [falling_rows(p_two[k], -0.8) for k in range(len(listeners))]
    print("cells agreeing with the group majority, per listener (of 20):", agree)
    print("rows with rho < 0, per listener (of 5):", below0)
    print("  listeners with >= 4:", sum(c >= 4 for c in below0))
    print("rows with rho <= -0.8, per listener (of 5):", strong)
    print("  listeners with >= 4:", sum(c >= 4 for c in strong))
    print(
        "group mean: rows with rho < 0:",
        falling_rows(group, -1e-6),
        "; rows with rho <= -0.8:",
        falling_rows(group, -0.8),
    )
    print("group mean rho per row:", [round(float(spearmanr(GAPS_MS, row).statistic), 2) for row in group])


if __name__ == "__main__":
    main(sys.argv[1])
