"""Run and check experiments by recipe (design model-library K7, K8).

    python -m sonore_infer list
    python -m sonore_infer show B04
    python -m sonore_infer run B04 --out runs/B04 --jobs 6 [--quick]
    python -m sonore_infer job B04 octave-0ms-seed0 [--quick]
    python -m sonore_infer verify B04 --quick [--stored results/data/B04/quick]
    python -m sonore_infer analyze B04 [--out runs/B04] [--quick]

``run`` starts every job of a recipe that has no finished output yet, each
in its own Python process, and writes each job's output to ``<name>.txt``
in ``--out`` (its progress messages to ``<name>.log``). It prints when each
job starts and ends, and a failed job's last messages, to the console. An
output is written under a temporary name and renamed once the job has
ended, so a stopped run started again continues with the jobs not yet
done. Each process gets one thread (``OMP_NUM_THREADS=1``) unless the
caller set the thread variables.

``job`` runs one job and prints its output: the ``# run:`` record (with the
recipe, the job and the model), the experiment's own text, a
``# values:`` line with every number of the job at full precision, and the
``# end:`` record.

``verify`` runs the recipe's jobs again into a temporary folder and
compares every number with the stored outputs (``results/data/<id>/quick``
with ``--quick``), in three tiers (model-library.md §16). If the stored run
was made on a machine and environment that match this one (processor,
platform, Python, package versions, lock file, PyTorch's vector code path,
thread variables), every number must be identical, because the same machine
and environment give identical results (model-library.md, K4 and K15). On another machine, each
job's scored log odds must agree within the tolerances of
:mod:`sonore_infer.tolerances` (K17, K18), and the recipe's conclusions
(signs, winners, threshold brackets, verdicts) must be the same, except those
too close to call (K16); numbers that rest on a Laplace estimate whose floored
eigenvalue count differs are listed as unstable, not judged. A job whose
numbers have different names (a hypothesis missing or added) fails on any
machine. Any failure gives exit status 1 (K19).

``analyze`` reads the ``# values:`` lines of the finished jobs in ``--out``
(default ``runs/<id>``, or with ``--quick`` the stored quick outputs) and
prints the recipe's table and the verdict of each of its reference tests
(design model-testing G2): pass, miss, or not judged where jobs the rule
needs are missing.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import dataclasses
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from sonore_infer import provenance, recipes, tolerances
from sonore_infer.recipes import VALUES_PREFIX, Recipe
from sonore_infer.recipes.outputs import TEXT, finished, read_outputs, read_values

ROOT = Path(__file__).resolve().parents[2]
# the record fields that must match for results to be bit-identical (model-library K4)
MACHINE_FIELDS = (
    "processor",
    "platform",
    "python",
    "packages",
    "lock_sha256",
    "cpu_capability",
    "environment",
)
TAIL_LINES = 15
# how outputs are read: UTF-8, as the runner has them written, without failing on a file written
# in another encoding (a stray character only spoils its own text, not the # values: line)


def _recipe(args: argparse.Namespace) -> Recipe:
    recipe = recipes.get(args.recipe)
    return recipe.quick() if getattr(args, "quick", False) else recipe


def _list(args: argparse.Namespace) -> int:
    for recipe in recipes.recipes().values():
        print(f"{recipe.id}  {recipe.title}  ({len(recipe.jobs())} jobs)")
    return 0


def _show(args: argparse.Namespace) -> int:
    recipe = _recipe(args)
    print(f"{recipe.id}: {recipe.title}")
    print(json.dumps(recipe.as_dict(), indent=2))
    differences = recipe.model.differences()
    print("model: " + ("the default" if not differences else "default except " + "; ".join(differences)))
    print(f"{len(recipe.jobs())} jobs: " + ", ".join(job.name for job in recipe.jobs()))
    return 0


def _job(args: argparse.Namespace) -> int:
    recipe = _recipe(args)
    job = recipe.job(args.name)
    record = provenance.run_record(["sonore_infer", *sys.argv[1:]], model=recipe.model)
    record["recipe"] = recipe.as_dict()
    record["job"] = dataclasses.asdict(job)
    start = time.time()
    print(provenance.run_line(record), flush=True)
    values = recipe.run_job(recipe, job, sys.stdout)
    print(VALUES_PREFIX + json.dumps(values), flush=True)
    print(provenance.end_line(start), flush=True)
    return 0


def _environment() -> dict[str, str]:
    environment = dict(os.environ)
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        environment.setdefault(name, "1")
    # write the outputs in UTF-8 on every platform (Windows would use its locale's code page)
    environment.setdefault("PYTHONUTF8", "1")
    return environment


def run_jobs(recipe: Recipe, out: Path, quick: bool, parallel: int) -> list[str]:
    """Run every unfinished job of ``recipe`` into ``out``; return the names of those that failed."""
    out.mkdir(parents=True, exist_ok=True)
    todo = [job for job in recipe.jobs() if not finished(out / f"{job.name}.txt")]
    done = len(recipe.jobs()) - len(todo)
    print(
        f"{recipe.id}: {len(recipe.jobs())} jobs, {done} already done,"
        f" {len(todo)} to run, {parallel} at a time"
    )
    environment = _environment()

    def one(name: str) -> tuple[str, int, float]:
        print(f"start  {name}", flush=True)
        begin = time.time()
        partial = out / f"{name}.txt.partial"
        command = [sys.executable, "-m", "sonore_infer", "job", recipe.id, name] + (
            ["--quick"] if quick else []
        )
        with open(partial, "w") as stdout, open(out / f"{name}.log", "w") as stderr:
            code = subprocess.call(command, stdout=stdout, stderr=stderr, env=environment)
        if code == 0:
            partial.replace(out / f"{name}.txt")
        return name, code, time.time() - begin

    failed = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=parallel) as pool:
        for future in concurrent.futures.as_completed([pool.submit(one, job.name) for job in todo]):
            name, code, seconds = future.result()
            if code == 0:
                print(f"done   {name}  ({seconds:.0f} s)", flush=True)
                continue
            failed.append(name)
            print(f"FAILED {name}  (exit code {code}, {seconds:.0f} s); last messages:", flush=True)
            tail = (out / f"{name}.log").read_text(**TEXT).splitlines()[-TAIL_LINES:]
            print("\n".join("    " + line for line in tail), flush=True)
    print(
        f"{recipe.id}: {len(todo) - len(failed)} of {len(todo)} jobs ran"
        + (f"; failed: {', '.join(failed)}" if failed else "")
    )
    return failed


def _run(args: argparse.Namespace) -> int:
    recipe = _recipe(args)
    out = Path(args.out) if args.out else Path("runs") / (recipe.id + ("-quick" if args.quick else ""))
    return 1 if run_jobs(recipe, out, args.quick, args.jobs) else 0


def same_machine(stored: dict, new: dict) -> list[str]:
    """The fields of :data:`MACHINE_FIELDS` on which two ``# run:`` records differ."""
    return [field for field in MACHINE_FIELDS if stored.get(field) != new.get(field)]


def compare(stored: dict[str, float | int], new: dict[str, float | int]) -> tuple[list[str], list[str]]:
    """(problems with the names, one line per differing number) of two jobs' values."""
    missing = sorted(set(stored) - set(new))
    added = sorted(set(new) - set(stored))
    problems = [f"missing {name}" for name in missing] + [f"new {name}" for name in added]
    lines = []
    for name in sorted(set(stored) & set(new)):
        a, b = stored[name], new[name]
        if a == b or (isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b)):
            continue
        lines.append(f"{name}: stored {a!r}, now {b!r} (difference {b - a:+.3g})")
    return problems, lines


def _verify(args: argparse.Namespace) -> int:
    recipe = _recipe(args)
    stored_folder = (
        Path(args.stored)
        if args.stored
        else ROOT / "results" / "data" / recipe.id / ("quick" if args.quick else "full")
    )
    stored_files = {job.name: stored_folder / f"{job.name}.txt" for job in recipe.jobs()}
    absent = [name for name, path in stored_files.items() if not path.exists()]
    if absent:
        print(f"no stored output in {stored_folder} for: {', '.join(absent)}")
        return 1
    failures, listed = 0, 0
    stored_outputs: dict[str, dict[str, float | int]] = {}
    new_outputs: dict[str, dict[str, float | int]] = {}
    other_machine = False
    with tempfile.TemporaryDirectory() as folder:
        failed_jobs = run_jobs(recipe, Path(folder), args.quick, args.jobs)
        failures = len(failed_jobs)
        for name, path in stored_files.items():
            if name in failed_jobs:
                continue
            stored_text, new_text = path.read_text(**TEXT), (Path(folder) / f"{name}.txt").read_text(**TEXT)
            stored_record, _ = provenance.read_record(stored_text)
            new_record, _ = provenance.read_record(new_text)
            stored_values, new_values = read_values(stored_text), read_values(new_text)
            if stored_values is None or new_values is None or stored_record is None or new_record is None:
                print(f"{name}: FAIL, an output has no # run: or # values: line")
                failures += 1
                continue
            machine = same_machine(stored_record, new_record)
            problems, lines = compare(stored_values, new_values)
            if problems:
                print(f"{name}: FAIL, the quantities differ: " + "; ".join(problems))
                failures += 1
            elif not lines:
                print(f"{name}: identical ({len(new_values)} numbers)")
            elif not machine:
                # tier 1: the same machine and environment give identical numbers (model-library.md §5, K4)
                print(
                    f"{name}: FAIL, {len(lines)} of {len(new_values)} numbers differ on a matching machine:"
                )
                print("\n".join("    " + line for line in lines))
                failures += 1
            else:
                # tier 3: another machine; the scored log odds within their tolerance (model-library.md, K17)
                other_machine = True
                judgment = tolerances.judge_numbers(stored_values, new_values, args.quick)
                word = "FAIL" if judgment.failures else "within tolerance"
                print(
                    f"{name}: {word}; {len(lines)} of {len(new_values)} numbers differ, on a machine that "
                    "differs in " + ", ".join(machine)
                )
                print("\n".join("    " + line for line in judgment.failures + judgment.listed))
                if judgment.failures:
                    # the raw numbers behind a failure, to see which estimate moved
                    print("    the numbers that differ:")
                    print("\n".join("        " + line for line in lines))
                failures += bool(judgment.failures)
                listed += len(judgment.listed)
            stored_outputs[name], new_outputs[name] = stored_values, new_values
    if other_machine and recipe.analyze is not None:
        # tier 2: the conclusions of the jobs both runs have (model-library.md, K16)
        judgment = tolerances.judge_conclusions(
            recipe.analyze(recipe, stored_outputs), recipe.analyze(recipe, new_outputs), args.quick
        )
        print(
            f"conclusions: {'FAIL' if judgment.failures else 'the same'}"
            + (f", {len(judgment.listed)} too close to call" if judgment.listed else "")
        )
        print("\n".join("    " + line for line in judgment.failures + judgment.listed))
        failures += len(judgment.failures)
        listed += len(judgment.listed)
    print(
        f"{recipe.id}: "
        + ("verified" if not failures else f"{failures} failure(s)")
        + (f"; {listed} unstable or too close to call, not judged" if listed else "")
    )
    return 1 if failures else 0


def _analyze(args: argparse.Namespace) -> int:
    recipe = _recipe(args)
    if recipe.analyze is None:
        print(f"{recipe.id} has no analysis")
        return 1
    if args.out:
        folder = Path(args.out)
    elif args.quick:
        folder = ROOT / "results" / "data" / recipe.id / "quick"
    else:
        folder = Path("runs") / recipe.id
    outputs = read_outputs(recipe, folder)
    print(f"{recipe.id}: {len(outputs)} of {len(recipe.jobs())} jobs finished in {folder}")
    analysis = recipe.analyze(recipe, outputs)
    print()
    print(analysis.table)
    for note in analysis.notes:
        print()
        print(note)
    if analysis.verdicts:
        print()
    for verdict in analysis.verdicts:
        print(verdict.line())
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m sonore_infer", description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="list the recipes").set_defaults(handler=_list)
    for name, handler, text in (
        ("show", _show, "print a recipe"),
        ("run", _run, "run a recipe's unfinished jobs"),
        ("job", _job, "run one job and print its output"),
        ("verify", _verify, "rerun a recipe's jobs and compare them with the stored outputs"),
        ("analyze", _analyze, "print a recipe's table and its reference tests' verdicts"),
    ):
        command = commands.add_parser(name, help=text)
        command.add_argument("recipe", help="a recipe's id, e.g. B04")
        if name == "job":
            command.add_argument("name", help="the job's name, as show lists them")
        command.add_argument(
            "--quick", action="store_true", help="the recipe's quick version (short budgets, few jobs)"
        )
        if name in ("run", "verify"):
            command.add_argument(
                "--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2), help="jobs at a time"
            )
        if name == "run":
            command.add_argument("--out", help="folder for the outputs (default runs/<id>[-quick])")
        if name == "analyze":
            command.add_argument(
                "--out", help="folder of the outputs (default runs/<id>, or the stored quick outputs)"
            )
        if name == "verify":
            command.add_argument(
                "--stored", help="folder of stored outputs (default results/data/<id>/quick or full)"
            )
        command.set_defaults(handler=handler)
    args = parser.parse_args(argv)
    return int(args.handler(args))


if __name__ == "__main__":
    sys.exit(main())
