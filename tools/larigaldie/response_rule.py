"""Properties of Larigaldie, Yates & Beierholm's (2025) response rule and prior.

Standalone checks for docs/design/larigaldie-comparison.md, written from the
paper's equations and from reading their OSF code (not copied: the OSF project
has no license). No data are read and nothing here imports sonore_infer.

Prints:
1. The summed probabilities that a pair of tones shares a source (S) and does
   not (D) when the whole posterior sits on the clean two-stream split of a
   10-triplet ABA- sequence (20 A tones, 10 B tones), and what the paper's
   Eq. 10 and their code's power-form rule answer for it.
2. For identical tones (0 st), the exact CRP answer: every pair shares a
   source with probability 1/(1 + alpha), so S and D follow in closed form;
   also the expected number of sources and the prior probability that all
   10 B tones share one source.
3. The pitch rate of the document's worked example (6 st across a 16.7 ms
   gap) with and without the 10 ms their code adds to every gap.
4. The chance that a model with no tempo effect passes W6's tempo rule:
   for 4 cells in random order, the probability of a Spearman correlation
   below 0 and at most -0.8, and of meeting it in at least 4 of 5 rows.

Usage: python tools/larigaldie/response_rule.py
"""

import itertools
import math

ALPHA = 4.68  # mean fitted alpha over Experiment 1's listeners [paper]
SIGMA = 107.4  # mean fitted width of the pitch-rate term, st/s [paper]


def pairs(n: int) -> int:
    return n * (n - 1) // 2


def main() -> None:
    n_a, n_b = 20, 10
    same = pairs(n_a) + pairs(n_b)
    different = n_a * n_b
    print(f"1. clean two-stream split, 20 A + 10 B: S = {same}, D = {different}")
    print("   Eq. 10 answers", "one stream" if same > different else "two streams")
    for beta in (0.5, 1.0, 5.0):
        power = different**beta / (same**beta + different**beta)
        print(f"   code's rule D^b/(S^b+D^b), b = {beta}: P(two) = {power:.3f}")
    exp_form = 1.0 / (1.0 + math.exp(1.0 * (same - different)))
    print(f"   Eq. 11 with beta = 1: P(two) = {exp_form:.2e}")

    n = 30
    p_same = 1.0 / (1.0 + ALPHA)
    total = pairs(n)
    print(f"2. 30 identical tones, exact CRP, alpha = {ALPHA}: P(pair same) = {p_same:.3f}")
    print(f"   S = {total * p_same:.1f}, D = {total * (1 - p_same):.1f} of {total} pairs")
    expected = sum(ALPHA / (ALPHA + i) for i in range(n))
    print(f"   expected number of sources: {expected:.1f}")
    # all of m tones in one group under a CRP (alone): prod_{i=1}^{m-1} i/(i+alpha)
    m = 10
    one_group = math.prod(i / (i + ALPHA) for i in range(1, m))
    print(f"   prior P(all {m} B tones in one source) = {one_group:.1e}")

    for gap_ms in (16.7, 26.7):
        rate = 6 / (gap_ms / 1000)
        factor = math.exp(-(rate**2) / (2 * SIGMA**2))
        print(f"3. 6 st across {gap_ms} ms: {rate:.0f} st/s = {rate / SIGMA:.2f} sigma, factor {factor:.3f}")

    ranks = list(range(4))
    rhos = []
    for perm in itertools.permutations(ranks):
        d2 = sum((a - b) ** 2 for a, b in zip(ranks, perm, strict=True))
        rhos.append(1 - 6 * d2 / (4 * (16 - 1)))
    below0 = sum(r < 0 for r in rhos) / len(rhos)
    strong = sum(r <= -0.8 + 1e-9 for r in rhos) / len(rhos)
    for label, p in (("rho < 0", below0), ("rho <= -0.8", strong)):
        at_least_4 = 5 * p**4 * (1 - p) + p**5
        print(f"4. random order of 4 cells: P({label}) = {p:.3f}; in >= 4 of 5 rows: {at_least_4:.4f}")


if __name__ == "__main__":
    main()
