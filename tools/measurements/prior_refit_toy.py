"""Does refitting a prior to inferred events recover the true prior? A toy check.

Design sound-statistics.md G18 (A) step 4 proposed to infer events under a
prior, refit the prior to the inferred events, and repeat until the prior
stops changing. This toy asks whether that loop recovers a known prior, and
compares three ways of refitting it:

- **mode refit**: each pass takes each event's most probable value under the
  current prior (the "best explanation") and refits the prior's mean and
  spread to those values (a plug-in, or "hard", expectation-maximization);
- **sample refit**: each pass draws each event's value from its posterior
  under the current prior and refits to the draws (stochastic EM);
- **marginal likelihood**: choose the prior that maximizes the probability
  of the observations with the event values integrated out (empirical
  Bayes, the route of the paper's App. A for its Gaussian-process priors).

Model: each event's log duration is x ~ N(mu0, s0^2); the recording shows
y = x + noise, noise ~ N(0, e^2), where e stands for how uncertain the
inference of one event's duration is. The prior's spread s0 is the
regularity term that G7's candidate timing priors are compared on.

The mode refit's fixed point has a closed form. With w = s^2 / (s^2 + e^2)
and sd_y = sqrt(s0^2 + e^2), the refit spread is w * sd_y, so a fixed point
solves s^2 - sd_y * s + e^2 = 0. When sd_y < 2e there is no positive root
and the spread collapses to 0; otherwise the largest root is below s0.

    python tools/measurements/prior_refit_toy.py
"""

import numpy as np

MU0 = np.log(0.2)  # true median duration 0.2 s
S0 = 0.5  # true spread of log duration
N_EVENTS = 5000
PASSES = 2000
STARTS = [(s, np.log(m)) for s in (0.1, 1.0, 3.0) for m in (0.05, 1.0)]


def mode_refit(y, e, s, mu):
    for _ in range(PASSES):
        w = s**2 / (s**2 + e**2)
        x = w * y + (1 - w) * mu
        mu, s = x.mean(), x.std()
    return s, mu


def sample_refit(y, e, s, mu, rng):
    for _ in range(PASSES):
        w = s**2 / (s**2 + e**2)
        post_sd = np.sqrt(w) * e
        x = w * y + (1 - w) * mu + post_sd * rng.standard_normal(y.shape)
        mu, s = x.mean(), max(x.std(), 1e-6)
    return s, mu


def closed_form_mode_fixed_point(e):
    sd_y = np.sqrt(S0**2 + e**2)
    disc = sd_y**2 - 4 * e**2
    return 0.0 if disc < 0 else (sd_y + np.sqrt(disc)) / 2


def main():
    print(f"true spread s0 = {S0}, true median = {np.exp(MU0):.3f} s, {N_EVENTS} events")
    print("e     start(s, median)   mode_refit_s  sample_refit_s  marginal_s  closed_form_mode_s")
    for e in (0.2, 0.5):
        rng = np.random.default_rng(0)
        y = MU0 + S0 * rng.standard_normal(N_EVENTS) + e * rng.standard_normal(N_EVENTS)
        marginal = np.sqrt(max(y.var() - e**2, 0.0))
        for s_start, mu_start in STARTS:
            s_mode, _ = mode_refit(y, e, s_start, mu_start)
            s_sample, _ = sample_refit(y, e, s_start, mu_start, np.random.default_rng(1))
            print(
                f"{e:.1f}   ({s_start:.1f}, {np.exp(mu_start):.2f} s)    "
                f"{s_mode:.4f}        {s_sample:.4f}          {marginal:.4f}      "
                f"{closed_form_mode_fixed_point(e):.4f}"
            )


if __name__ == "__main__":
    main()
