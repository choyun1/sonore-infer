"""Are reruns of the same job bit-identical, on one machine and across machines? (design model-library K4)

Runs three existing jobs, one each from experiments B04, A08, and C02, each
``--repeats`` times under two settings, and records every value the fits and
evidence estimates return, to the last bit:

- ``plain``: as ``tools/run_seeds.py`` runs a job (one thread:
  ``OMP_NUM_THREADS=1``, ``MKL_NUM_THREADS=1``).
- ``strict``: the same, plus ``torch.use_deterministic_algorithms(True)``,
  ``MKL_CBWR=COMPATIBLE`` (Intel MKL's setting for the same results across
  processors) and ``ATEN_CPU_CAPABILITY=default`` (PyTorch's plain code paths
  instead of its AVX2 and AVX-512 ones).

Each job is the tool's own command line, run unchanged. The values are
recorded by wrapping :func:`sonore_infer.fit.fit`,
:func:`sonore_infer.evidence.log_evidence` and
:func:`sonore_infer.evidence.variational_evidence`: each call's result is
written as hexadecimal floats (``float.hex``, exact) and SHA-256 hashes of its
tensors, so two runs can be compared bit for bit, which the tools' printed
tables (one decimal place) cannot show.

The jobs use shorter budgets than the experiments (``--steps 100``,
``--variational-steps 200``, ``--samples 32``) to keep each run to minutes:
the question is whether the arithmetic repeats, not what the result is, and
every stage the experiments run (Adam fits, Laplace with its Hessian,
importance sampling, the variational fit) still runs.

    # all jobs, both settings, 2 repeats
    python tools/measurements/determinism.py run --out det_cloud
    python tools/measurements/determinism.py run --out det_cloud --parallel 4
    python tools/measurements/determinism.py compare det_cloud              # repeats on this machine
    python tools/measurements/determinism.py compare det_cloud det_pc       # one machine against another

On Windows, call the project's interpreter explicitly,
``.venv\\Scripts\\python.exe tools\\measurements\\determinism.py run --out det_pc``.
Progress and errors are printed to the console as each run starts and ends.
"""

import argparse
import hashlib
import json
import os
import platform
import runpy
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1]
BUDGET = ["--steps", "100", "--variational-steps", "200", "--samples", "32", "--seed", "0"]
JOBS = {
    # B04: the fifth at 0 ms, where Cho's PC and the cloud differed by 10 in log odds
    "B04_fifth_0ms": [
        "bass/compare_two_notes.py",
        "--interval",
        "just_fifth",
        "--asynchronies",
        "0",
        *BUDGET,
    ],
    # A08: 400 Hz, harmonic 3, mistuned 5%, one of the cells that moved with the machine
    "A08_400_h3_5pct": [
        "bass/scene_mistuned_harmonic.py",
        "--f0",
        "400",
        "--harmonic",
        "3",
        "--percents",
        "5",
        *BUDGET,
    ],
    # C02: ABA at 1 semitone, 67 ms, GP kernels inferred, as in C02
    "C02_1st_67ms": [
        "grammar/compare_aba.py",
        "--semitones",
        "1",
        "--intervals",
        "0.067",
        "--infer-kernel",
        *BUDGET,
    ],
}
SETTINGS = {
    "plain": {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
    "strict": {
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "MKL_CBWR": "COMPATIBLE",
        "ATEN_CPU_CAPABILITY": "default",
        "SONORE_INFER_DETERMINISTIC": "1",
    },
}


# ---------------------------------------------------------------- recording, in the child process


def _exact(value, torch):
    """``value`` written so that equal strings mean bit-identical values."""
    if isinstance(value, float):
        return value.hex()
    if isinstance(value, bool | int | str) or value is None:
        return value
    if isinstance(value, torch.Tensor):
        data = value.detach().contiguous().cpu()
        return {
            "sha256": hashlib.sha256(data.numpy().tobytes()).hexdigest(),
            "shape": list(data.shape),
            "first": [float(x).hex() for x in data.flatten()[:3].tolist()],
        }
    if isinstance(value, dict):
        return {str(key): _exact(item, torch) for key, item in value.items()}
    if isinstance(value, list | tuple):
        if value and all(isinstance(item, float) for item in value):
            text = ",".join(item.hex() for item in value)
            digest = hashlib.sha256(text.encode()).hexdigest()
            return {"sha256": digest, "n": len(value), "last": value[-1].hex()}
        return [_exact(item, torch) for item in value]
    if hasattr(value, "__dataclass_fields__"):
        return {name: _exact(getattr(value, name), torch) for name in value.__dataclass_fields__}
    return repr(value)


def child(script: str, argv: list[str], record_path: Path) -> None:
    """Run ``script`` with ``argv`` as its command line, recording every fit and evidence result."""
    import torch

    if os.environ.get("SONORE_INFER_DETERMINISTIC") == "1":
        torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)

    import sonore_infer.evidence
    import sonore_infer.fit

    records = []
    originals = {
        sonore_infer.fit.fit: "fit",
        sonore_infer.evidence.log_evidence: "log_evidence",
        sonore_infer.evidence.variational_evidence: "variational_evidence",
    }

    def wrap(function, name):
        def wrapped(*args, **kwargs):
            result = function(*args, **kwargs)
            records.append({"call": name, "index": len(records), "result": _exact(result, torch)})
            return result

        return wrapped

    wrappers = {function: wrap(function, name) for function, name in originals.items()}
    for module in [m for n, m in list(sys.modules.items()) if n.startswith("sonore_infer")]:
        for attribute, value in list(vars(module).items()):
            if callable(value) and value in wrappers:
                setattr(module, attribute, wrappers[value])
    sys.argv = [script, *argv]
    sys.path.insert(0, str(Path(script).parent))
    try:
        runpy.run_path(script, run_name="__main__")
    finally:
        record_path.write_text(json.dumps(records, indent=1))


# ---------------------------------------------------------------- running, in the parent process


def machine() -> dict:
    """What made a run: versions, processor, operating system."""
    import numpy
    import torch

    info = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": numpy.__version__,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_capability": torch.backends.cpu.get_cpu_capability(),
    }
    try:
        import sonore

        info["sonore"] = sonore.__version__
    except ImportError:
        info["sonore"] = None
    if sys.platform.startswith("linux"):
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                info["processor"] = line.split(":", 1)[1].strip()
                break
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=TOOLS)
    dirty = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, cwd=TOOLS)
    info["commit"] = commit.stdout.strip() or None
    info["uncommitted_changes"] = bool(dirty.stdout.strip())
    return info


def run_one(out: Path, setting: str, job: str, repeat: int) -> str:
    folder = out / setting / job
    folder.mkdir(parents=True, exist_ok=True)
    record = folder / f"run{repeat}.json"
    if record.exists():
        return f"{setting}/{job}/run{repeat}: already done"
    partial = folder / f"run{repeat}.partial.json"
    script, *argv = JOBS[job]
    env = os.environ | SETTINGS[setting]
    start = time.time()
    print(f"[{time.strftime('%H:%M:%S')}] start {setting}/{job}/run{repeat}", flush=True)
    with open(folder / f"run{repeat}.txt", "w") as log:
        process = subprocess.run(
            [sys.executable, __file__, "_child", str(TOOLS / script), str(partial), *argv],
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    seconds = time.time() - start
    if process.returncode != 0:
        log_path = folder / f"run{repeat}.txt"
        return f"{setting}/{job}/run{repeat}: FAILED (exit {process.returncode}), see {log_path}"
    calls = json.loads(partial.read_text())
    record.write_text(
        json.dumps(
            {"job": job, "argv": JOBS[job], "setting": SETTINGS[setting], "seconds": seconds, "calls": calls},
            indent=1,
        )
    )
    partial.unlink()
    return f"{setting}/{job}/run{repeat}: done in {seconds:.0f} s, {len(calls)} calls recorded"


def run(args) -> None:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    info = machine()
    (out / "machine.json").write_text(json.dumps(info, indent=1))
    print("machine:", json.dumps(info), flush=True)
    tasks = [
        (setting, job, repeat)
        for repeat in range(1, args.repeats + 1)
        for setting in args.settings
        for job in args.jobs
    ]
    print(f"{len(tasks)} runs, {args.parallel} at a time; results go to {out}", flush=True)
    failed = 0
    with ThreadPoolExecutor(args.parallel) as pool:
        for message in pool.map(lambda task: run_one(out, *task), tasks):
            print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)
            failed += "FAILED" in message
    print(f"finished: {len(tasks) - failed} ok, {failed} failed", flush=True)
    if failed:
        sys.exit(1)


# ---------------------------------------------------------------- comparing


def _leaves(value, path=""):
    if isinstance(value, dict):
        for key, item in value.items():
            yield from _leaves(item, f"{path}.{key}" if path else key)
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from _leaves(item, f"{path}[{index}]")
    else:
        yield path, value


def _as_float(text):
    try:
        return float.fromhex(text)
    except (TypeError, ValueError):
        return None


def difference(a: list, b: list) -> tuple[int, int, float, list[str]]:
    """Leaves compared, leaves that differ, largest |difference| of the scalar
    evidence values that differ, and the first few differing paths."""
    left, right = dict(_leaves(a)), dict(_leaves(b))
    paths = sorted(set(left) | set(right))
    differing = [path for path in paths if left.get(path) != right.get(path)]
    largest = 0.0
    for path in differing:
        x, y = _as_float(left.get(path)), _as_float(right.get(path))
        if x is not None and y is not None and abs(x - y) < float("inf"):
            largest = max(largest, abs(x - y))
    return len(paths), len(differing), largest, differing[:4]


def evidence_values(calls: list) -> dict[str, float]:
    """The log evidence estimates, by call: what the log odds are made of."""
    values = {}
    for call in calls:
        result = call["result"]
        for name in ("laplace", "importance", "elbo", "log_likelihood"):
            if isinstance(result, dict) and isinstance(result.get(name), str):
                values[f"{call['index']}:{call['call']}.{name}"] = float.fromhex(result[name])
    return values


def compare(args) -> None:
    first = Path(args.first)
    second = Path(args.second) if args.second else None
    for setting in SETTINGS:
        for job in JOBS:
            runs = sorted((first / setting / job).glob("run[0-9].json"))
            if not runs:
                continue
            base = json.loads(runs[0].read_text())
            if second is None:
                others = [(run.stem, json.loads(run.read_text())) for run in runs[1:]]
                where = "repeat"
            else:
                others = [
                    (f"{second.name}/{run.stem}", json.loads(run.read_text()))
                    for run in sorted((second / setting / job).glob("run[0-9].json"))
                ]
                where = "other machine"
            for name, other in others:
                n, n_diff, largest, paths = difference(base["calls"], other["calls"])
                verdict = "bit-identical" if n_diff == 0 else f"{n_diff} of {n} values differ"
                print(f"{setting:7s} {job:16s} {runs[0].stem} vs {where} {name}: {verdict}", end="")
                if n_diff:
                    mine, theirs = evidence_values(base["calls"]), evidence_values(other["calls"])
                    worst = max((abs(mine[k] - theirs[k]), k) for k in mine if k in theirs)
                    print(f"; largest evidence difference {worst[0]:.3g} ({worst[1]})")
                else:
                    print()
                print(f"        seconds: {base['seconds']:.0f} and {other['seconds']:.0f}")


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "_child":
        child(sys.argv[2], sys.argv[4:], Path(sys.argv[3]))
        return
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    run_parser = commands.add_parser("run", help="run the jobs")
    run_parser.add_argument("--out", required=True)
    run_parser.add_argument("--jobs", nargs="+", choices=list(JOBS), default=list(JOBS))
    run_parser.add_argument("--settings", nargs="+", choices=list(SETTINGS), default=list(SETTINGS))
    run_parser.add_argument("--repeats", type=int, default=2)
    run_parser.add_argument("--parallel", type=int, default=1, help="runs at once, one CPU thread each")
    compare_parser = commands.add_parser("compare", help="compare stored runs")
    compare_parser.add_argument("first")
    compare_parser.add_argument("second", nargs="?")
    args = parser.parse_args()
    run(args) if args.command == "run" else compare(args)


if __name__ == "__main__":
    main()
