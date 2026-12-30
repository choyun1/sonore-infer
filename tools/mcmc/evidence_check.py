"""The MCMC check of the evidence on two-notes stimuli (design evidence-check X2-X8).

One NUTS chain for one hypothesis of one stimulus, written to ``<out>/<stimulus>-<hypothesis>-
<coordinates>-chain<n>.pt`` with its draws, the log density at each and the chain's statistics;
progress goes to standard output::

    python tools/mcmc/evidence_check.py chain --stimulus octave-0ms --hypothesis one@200 \\
        --chain 0 --warmup 1000 --draws 1000 --out runs/B05

``--coordinates`` chooses the coordinates NUTS moves in: ``plain`` (Pyro's unconstrained
coordinates), ``white`` (Gaussian-process values whitened, X2) or ``recentered`` (each trajectory's
mean can move without moving the trajectory; see ``mcmc.scene_target``). Chain 0 starts at
the posterior mode that B04's fit finds; other chains start at a draw from the Laplace Gaussian
with three times its widths (X2), drawn with the chain's number as seed. The mode is fitted once
and kept in ``<out>/<stimulus>-<hypothesis>-mode.pt`` for the other chains.

``combine`` reads a hypothesis's chains and prints X6's convergence checks, the bridge estimate
of the log evidence with its standard error, and the Laplace, importance and variational
estimates of B04's stored full run (seed 0, and the variational spread over its ten seeds)::

    python tools/mcmc/evidence_check.py combine --stimulus octave-0ms --hypothesis one@200 \\
        --out runs/B05
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from pathlib import Path

import torch

from sonore_infer import mcmc
from sonore_infer.evidence import log_evidence
from sonore_infer.model import Model
from sonore_infer.provenance import record_run
from sonore_infer.recipes import two_notes
from sonore_infer.recipes.two_notes import B04
from sonore_infer.scene import evaluate

STIMULI = {
    "octave-0ms": {"interval": "octave", "asynchrony": 0.0},
    "just_fifth-0ms": {"interval": "just_fifth", "asynchrony": 0.0},
}
STORED = Path(__file__).resolve().parents[2] / "results" / "data" / "B04" / "full"


def say(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def setting(stimulus: str, hypothesis: str):
    model = Model.default()
    cochleagram = model.observation()
    sigma = model.likelihood_sd(cochleagram)
    condition = STIMULI[stimulus]
    observed = cochleagram(two_notes.stimulus_waveform(condition))
    found = {name: (scene, starts) for name, scene, starts in two_notes.hypotheses(condition, model)}
    if hypothesis not in found:
        raise SystemExit(f"{stimulus} has no hypothesis {hypothesis!r}; it has {sorted(found)}")
    scene, starts = found[hypothesis]
    return model, cochleagram, sigma, observed, scene, starts


def mode_of(out: Path, stimulus: str, hypothesis: str, scene, starts, observed, cochleagram, sigma) -> dict:
    """The posterior mode as B04's full run finds it (its Adam settings), fitted once."""
    path = out / f"{stimulus}-{hypothesis}-mode.pt"
    if path.exists():
        say(f"posterior mode read from {path}")
        return torch.load(path)
    inference = B04.inference
    say(f"fitting the posterior mode (Adam, up to {inference.steps} steps, B04's settings)")
    result = evaluate(
        scene,
        starts,
        observed,
        cochleagram,
        steps=inference.steps,
        n_samples=2,
        tolerance=inference.tolerance,
        sigma=sigma,
        report=say,
    )
    mode = {k: v.detach() for k, v in result.fit.params.items()}
    torch.save(mode, path)
    say(f"log joint at the mode {result.fit.log_likelihood:.1f}; saved to {path}")
    return mode


def annealing_target(stimulus: str, hypothesis: str, out: str, coordinates: str):
    """The target of one hypothesis, built from the mode saved in ``out`` (for each worker
    process of ``anneal``, which cannot be sent a target)."""
    _, cochleagram, sigma, observed, scene, _ = setting(stimulus, hypothesis)
    mode = torch.load(Path(out) / f"{stimulus}-{hypothesis}-mode.pt")
    return mcmc.scene_target(
        scene,
        observed,
        cochleagram,
        sigma,
        at=mode,
        whiten=coordinates == "white",
        recenter=coordinates == "recentered",
    )


def anneal(args: argparse.Namespace) -> int:
    """log Z of one hypothesis by annealing particles to the posterior (evidence-check X9)."""
    import multiprocessing

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    _, cochleagram, sigma, observed, scene, starts = setting(args.stimulus, args.hypothesis)
    mode = mode_of(out, args.stimulus, args.hypothesis, scene, starts, observed, cochleagram, sigma)
    target = annealing_target(args.stimulus, args.hypothesis, args.out, args.coordinates)
    if args.start == "laplace":
        reference = mcmc.laplace_gaussian(target, target.to_vector(mode))
    elif args.start == "mixed":
        # broad (prior-fitted) in the level and spectrum coordinates, where the shared-harmonic
        # split lies; Laplace in the others (f0, timing), which the sound pins down
        assert target.prior_draws is not None
        labels = [name for name in sorted(mode) for _ in range(mode[name].numel())]
        loose = torch.tensor(["level" in n or "spectrum" in n for n in labels])
        laplace = mcmc.laplace_gaussian(target, target.to_vector(mode))
        broad = mcmc.broad_gaussian(target.prior_draws(args.prior_draws, args.seed))
        covariance = laplace.covariance_matrix.clone()
        covariance[loose] = 0.0
        covariance[:, loose] = 0.0
        covariance[loose.nonzero()[:, 0, None], loose.nonzero()[:, 0]] = broad.covariance_matrix[loose][
            :, loose
        ]
        reference = torch.distributions.MultivariateNormal(laplace.loc, covariance_matrix=covariance)
        say(
            f"mixed start: {int(loose.sum())} level/spectrum coordinates broad, {int((~loose).sum())} Laplace"
        )
    else:
        assert target.prior_draws is not None
        reference = mcmc.broad_gaussian(target.prior_draws(args.prior_draws, args.seed))
    say(f"{target.dimension} coordinates; start: {args.start}; {args.particles} particles; seed {args.seed}")
    context = multiprocessing.get_context("spawn")
    with context.Pool(
        args.workers,
        initializer=mcmc.annealing_worker,
        initargs=(annealing_target, args.stimulus, args.hypothesis, args.out, args.coordinates),
    ) as pool:
        result = mcmc.annealed_evidence(
            target,
            reference,
            args.particles,
            n_moves=args.moves,
            n_leapfrog=args.leapfrog,
            seed=args.seed,
            map_moves=pool.map,
            report=say,
        )
    name = f"{args.stimulus}-{args.hypothesis}-anneal-{args.start}-seed{args.seed}"
    summary = {
        "stimulus": args.stimulus,
        "hypothesis": args.hypothesis,
        "coordinates": args.coordinates,
        "start": args.start,
        "particles": args.particles,
        "moves": args.moves,
        "leapfrog": args.leapfrog,
        "seed": args.seed,
        "log_evidence": result.log_evidence,
        "steps": len(result.betas) - 1,
        "seconds": result.seconds,
        "betas": result.betas,
        "effective_particles": result.effective_particles,
        "acceptance": result.acceptance,
    }
    (out / f"{name}.json").write_text(json.dumps(summary), encoding="utf-8")
    torch.save({"particles": result.particles, "summary": summary}, out / f"{name}.pt")
    say(f"log evidence {result.log_evidence:.2f} after {len(result.betas) - 1} steps, {result.seconds:.0f} s")
    return 0


def chain(args: argparse.Namespace) -> int:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    _, cochleagram, sigma, observed, scene, starts = setting(args.stimulus, args.hypothesis)
    mode = mode_of(out, args.stimulus, args.hypothesis, scene, starts, observed, cochleagram, sigma)
    coordinates = args.coordinates
    target = mcmc.scene_target(
        scene,
        observed,
        cochleagram,
        sigma,
        at=mode,
        whiten=coordinates == "white",
        recenter=coordinates == "recentered",
    )
    start = target.to_vector(mode)
    say(f"{target.dimension} coordinates; log density at the mode {float(target.log_density(start)):.1f}")
    if args.chain > 0:
        hessian = torch.autograd.functional.hessian(lambda x: -target.log_density(x), start)
        eigenvalues, eigenvectors = torch.linalg.eigh(0.5 * (hessian + hessian.T))
        widths = eigenvalues.abs().clamp_min(1e-6).rsqrt()
        g = torch.Generator().manual_seed(args.chain)
        start = start + eigenvectors @ (3 * widths * torch.randn(len(widths), generator=g, dtype=start.dtype))
        say(f"scattered start (Laplace x 3 widths); log density there {float(target.log_density(start)):.1f}")
    result = mcmc.nuts_chain(
        target,
        start,
        warmup=args.warmup,
        draws=args.draws,
        max_tree_depth=args.max_tree_depth,
        seed=args.chain,
        report=say,
    )
    path = out / f"{args.stimulus}-{args.hypothesis}-{coordinates}-chain{args.chain}.pt"
    gradients = result.gradients
    summary = {
        "stimulus": args.stimulus,
        "hypothesis": args.hypothesis,
        "coordinates": coordinates,
        "chain": args.chain,
        "dimension": target.dimension,
        "warmup": args.warmup,
        "draws": args.draws,
        "divergences": result.divergences,
        "at_max_depth": result.at_max_depth,
        "mean_gradients_per_draw": sum(gradients) / len(gradients),
        "step_size": result.step_size,
        "warmup_seconds": result.warmup_seconds,
        "seconds": result.seconds,
        "mean_log_density": float(result.log_density.mean()),
    }
    torch.save({"summary": summary, "draws": result.draws, "log_density": result.log_density}, path)
    say("chain done: " + json.dumps(summary))
    say(f"saved to {path}")
    return 0


def stored(stimulus: str, hypothesis: str) -> dict:
    """B04's full-run estimates for this hypothesis: seed 0's, and the variational estimate over
    every seed."""
    found: dict = {"vi_by_seed": []}
    for seed in range(10):
        path = STORED / f"{stimulus}-seed{seed}.txt"
        if not path.exists():
            continue
        for line in path.read_text().splitlines():
            if line.startswith("# values: "):
                values = json.loads(line[len("# values: ") :])
                if seed == 0:
                    for key in ("laplace", "importance", "vi_importance", "elbo", "structure"):
                        found[key] = values[f"{hypothesis}.{key}"]
                found["vi_by_seed"].append(values[f"{hypothesis}.vi_importance"])
    return found


def combine(args: argparse.Namespace) -> int:
    out = Path(args.out)
    coordinates = args.coordinates
    paths = sorted(out.glob(f"{args.stimulus}-{args.hypothesis}-{coordinates}-chain*.pt"))
    if not paths:
        raise SystemExit(f"no chains in {out} for {args.stimulus} {args.hypothesis} ({coordinates})")
    loaded = [torch.load(p) for p in paths]
    chains = [
        mcmc.Chain(
            d["draws"],
            d["log_density"],
            d["summary"]["divergences"],
            [],
            d["summary"]["at_max_depth"],
            0,
            0,
            0,
        )
        for d in loaded
    ]
    for d in loaded:
        say(f"chain {d['summary']['chain']}: " + json.dumps(d["summary"]))
    check = mcmc.convergence(chains)
    say(
        f"X6 convergence: max R-hat {check.r_hat:.4f} (limit 1.01), min bulk ESS {check.bulk_ess:.0f} "
        f"(limit 400), divergences {check.divergences} (limit 0): {'PASS' if check.passed else 'FAIL'}"
    )
    _, cochleagram, sigma, observed, scene, _ = setting(args.stimulus, args.hypothesis)
    mode = torch.load(out / f"{args.stimulus}-{args.hypothesis}-mode.pt")
    target = mcmc.scene_target(
        scene,
        observed,
        cochleagram,
        sigma,
        at=mode,
        whiten=coordinates == "white",
        recenter=coordinates == "recentered",
    )
    bridge = mcmc.bridge_evidence(target, chains, generator=torch.Generator().manual_seed(0))
    say(
        f"bridge log evidence {bridge.log_evidence:.2f} +- {bridge.standard_error:.2f} "
        f"({bridge.n_posterior} posterior draws, effective {bridge.effective_posterior:.0f}; "
        f"{bridge.n_proposal} proposal draws, {bridge.failed_proposals} failed; "
        f"{bridge.iterations} iterations)"
    )
    # the same Laplace estimate in these coordinates, at the mode, as a check of the comparison
    laplace_here = log_evidence(lambda p: target.log_density(p["x"]), {"x": target.to_vector(mode)}).laplace
    b04 = stored(args.stimulus, args.hypothesis)
    spread = statistics.stdev(b04["vi_by_seed"]) if len(b04["vi_by_seed"]) > 1 else math.nan
    say(
        f"B04 seed 0: Laplace {b04.get('laplace', math.nan):.2f}, "
        f"importance {b04.get('importance', math.nan):.2f}, "
        f"variational {b04.get('vi_importance', math.nan):.2f} (SD over {len(b04['vi_by_seed'])} seeds "
        f"{spread:.2f}); Laplace recomputed in these coordinates {laplace_here:.2f}"
    )
    # which parameters the chains disagree on most (each coordinate named by its parameter)
    labels = [f"{n}[{i}]" for n in sorted(mode) for i in range(mode[n].numel())] + ["log density"]
    assert check.r_hat_by_coordinate is not None
    order = torch.argsort(check.r_hat_by_coordinate, descending=True)[:5].tolist()
    worst = [(labels[i], round(float(check.r_hat_by_coordinate[i]), 3)) for i in order]
    say(f"largest R-hat: {worst}")
    if args.summary:
        record = {
            "stimulus": args.stimulus,
            "hypothesis": args.hypothesis,
            "coordinates": coordinates,
            "chains": [d["summary"] for d in loaded],
            "r_hat": check.r_hat,
            "bulk_ess": check.bulk_ess,
            "divergences": check.divergences,
            "passed": check.passed,
            "largest_r_hat": worst,
            "bridge": {"log_evidence": bridge.log_evidence, "standard_error": bridge.standard_error},
            "laplace_here": laplace_here,
            "b04_seed0": {k: b04.get(k, math.nan) for k in ("laplace", "importance", "vi_importance")},
            "b04_vi_sd": spread,
        }
        with open(args.summary, "a", encoding="utf-8") as file:
            file.write(json.dumps(record) + "\n")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("chain", "combine", "anneal"):
        command = commands.add_parser(name)
        command.add_argument("--stimulus", choices=sorted(STIMULI), required=True)
        command.add_argument("--hypothesis", required=True, help="e.g. one@200, two")
        command.add_argument("--out", required=True)
        command.add_argument("--coordinates", choices=["plain", "white", "recentered"], default="plain")
    annealing = commands.choices["anneal"]
    annealing.add_argument(
        "--start",
        choices=["prior", "laplace", "mixed"],
        default="mixed",
        help="mixed (default; evidence-check.md, X9): wide in level and spectrum, Laplace in f0 and timing",
    )
    annealing.add_argument("--particles", type=int, default=200)
    annealing.add_argument("--moves", type=int, default=5)
    annealing.add_argument("--leapfrog", type=int, default=10)
    annealing.add_argument("--prior-draws", type=int, default=2000)
    annealing.add_argument("--seed", type=int, default=0)
    annealing.add_argument("--workers", type=int, default=6)
    commands.choices["combine"].add_argument(
        "--summary", help="append the results as one JSON line to this file"
    )
    run = commands.choices["chain"]
    run.add_argument("--chain", type=int, default=0)
    run.add_argument("--warmup", type=int, default=1000)
    run.add_argument("--draws", type=int, default=1000)
    run.add_argument("--max-tree-depth", type=int, default=8)
    args = parser.parse_args()
    record_run()
    return {"chain": chain, "combine": combine, "anneal": anneal}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
