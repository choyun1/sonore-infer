"""How much a delayed B tone lowers the rhythm prior's density, with one stream and with two (N03 design).

Itatani & Klump's (2014) regular ABA- triplets: 40 ms tones, a tone slot
every 80 ms, one triplet every 320 ms. The B tone of one target triplet is
delayed by d. For each structure the rests between a source's events are
taken from the stimulus's own onsets (no fits), and the rhythm prior
(``NormalGammaMarginal`` on each source's log rests, App. A.2) scores
them. Prints, for each delay, the drop in that log density from the sham
(d = 0) to the delayed target: one stream (all tones one source) and two
streams (A tones and B tones as separate sources). One stream has no
value ("-") once the delayed B would overlap the next A (d of 40 ms or
more), which Itatani & Klump's shifts (up to 36 ms) never reach.

    python tools/other_species/rhythm_surprise.py --triplets 4 --target 3
"""

import argparse

import torch

from sonore_infer.priors import NormalGammaMarginal

TONE = 0.040
SLOT = 0.080
TRIPLET = 4 * SLOT


def log_prior(onsets):
    """The rhythm prior's log density of a source's rests, from its onsets; None if events overlap."""
    rests = [onsets[j + 1] - onsets[j] - TONE for j in range(len(onsets) - 1)]
    if min(rests) <= 0:
        return None
    log_rests = torch.tensor(rests, dtype=torch.float64).log()
    return float(NormalGammaMarginal(len(rests)).log_prob(log_rests))


def structures(triplets, target, delay):
    """(one stream, two streams) log prior of the rests, with triplet ``target`` (from 0) delayed."""
    a_onsets, b_onsets = [], []
    for index in range(triplets):
        start = index * TRIPLET
        a_onsets += [start, start + 2 * SLOT]
        b_onsets.append(start + SLOT + (delay if index == target else 0.0))
    two = log_prior(a_onsets) + log_prior(b_onsets)  # within a stream nothing overlaps
    return log_prior(sorted(a_onsets + b_onsets)), two


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--triplets", type=int, default=4, help="triplets in the sound")
    parser.add_argument("--target", type=int, default=3, help="which triplet is the target, from 1")
    parser.add_argument(
        "--delays-ms",
        type=float,
        nargs="+",
        default=[4.0, 8.0, 11.2, 13.6, 16.2, 24.0, 36.0, 50.0, 70.0, 100.0],
        help="B-tone delays in ms",
    )
    args = parser.parse_args()
    one_sham, two_sham = structures(args.triplets, args.target - 1, 0.0)
    print(f"{args.triplets} triplets, target triplet {args.target}: drop in log prior of the rests")
    print("delay_ms  one_stream  two_streams")
    for delay_ms in args.delays_ms:
        one, two = structures(args.triplets, args.target - 1, delay_ms / 1000)
        one_drop = "-" if one is None else f"{one_sham - one:.3f}"
        print(f"{delay_ms:8.1f}  {one_drop:>10}  {two_sham - two:11.3f}")


if __name__ == "__main__":
    main()
