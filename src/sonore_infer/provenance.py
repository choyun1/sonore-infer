"""What made a run: a record printed at the start and end of an experiment's output (design model-library K5).

:func:`record_run` prints one line before anything else a tool prints::

    # run: {"started": "2026-12-07T01:02:03Z", "command": [...], "commit": "...", ...}

and, when the process exits, one line after everything else::

    # end: {"finished": "...", "seconds": 512.3}

The ``# run:`` line holds the command line, the git commit of the package
and whether the checkout had uncommitted changes to tracked files, the
version of Python and of every package the results depend on, the lock
file's hash, the operating system and processor, PyTorch's vector code path,
and the number of threads. The two lines are JSON after their prefix, so
:func:`read_record` gives them back as dictionaries, and :func:`strip_records`
removes them for a reader that expects only the tool's own output.

This module reads package versions with :mod:`importlib.metadata`, so it
never imports sonore (design-v1.md, D2: the core never depends on sonore at run time); it imports
torch only inside
:func:`run_record`.
"""

from __future__ import annotations

import atexit
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import time
from importlib import metadata
from pathlib import Path
from typing import Any

RUN_PREFIX = "# run: "
END_PREFIX = "# end: "
# the distributions whose versions can change a result
PACKAGES = ("sonore-infer", "torch", "numpy", "scipy", "sonore", "pyro-ppl", "soundfile")
# the environment variables that set how many threads a run uses
THREAD_VARIABLES = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "CUDA_VISIBLE_DEVICES")


def _git(args: list[str], folder: Path) -> str | None:
    """The output of ``git <args>`` run in ``folder``, or None where git or the checkout is missing."""
    try:
        result = subprocess.run(["git", *args], cwd=folder, capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def _processor() -> str:
    """The processor's model name, as the operating system reports it."""
    if sys.platform == "win32":  # mypy checks this branch only on Windows, where winreg exists
        import winreg

        try:
            key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
        except OSError:
            pass
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        match = re.search(r"^model name\s*:\s*(.+)$", cpuinfo.read_text(), re.MULTILINE)
        if match:
            return match.group(1).strip()
    return platform.processor() or platform.machine()


def _version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def run_record(argv: list[str] | None = None, model: Any = None) -> dict:
    """Everything :func:`record_run` prints on its ``# run:`` line, for the command ``argv``
    (default ``sys.argv``) and, if given, ``model`` (a :class:`~sonore_infer.model.Model`)."""
    import torch

    package = Path(__file__).resolve().parent
    root = _git(["rev-parse", "--show-toplevel"], package)
    lock = Path(root) / "uv.lock" if root else None
    status = _git(["status", "--porcelain", "--untracked-files=no"], package)
    command = list(sys.argv if argv is None else argv)
    if command:
        command[0] = Path(command[0]).name
    record = {
        "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "command": command,
        "commit": _git(["rev-parse", "HEAD"], package),
        "uncommitted_changes": None if status is None else bool(status),
        "python": platform.python_version(),
        "packages": {name: _version(name) for name in PACKAGES},
        "lock_sha256": hashlib.sha256(lock.read_bytes()).hexdigest() if lock and lock.exists() else None,
        "platform": platform.platform(),
        "processor": _processor(),
        "cpu_capability": torch.backends.cpu.get_cpu_capability(),
        "torch_threads": torch.get_num_threads(),
        "environment": {name: os.environ.get(name) for name in THREAD_VARIABLES},
    }
    if model is not None:
        record["model"] = model.as_dict()
    return record


def run_line(record: dict) -> str:
    """The ``# run:`` line for ``record`` (from :func:`run_record`), without its newline."""
    return RUN_PREFIX + json.dumps(record)


def end_line(start: float) -> str:
    """The ``# end:`` line of a run that started at ``start`` (:func:`time.time`), without its newline."""
    finished = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    return END_PREFIX + json.dumps({"finished": finished, "seconds": round(time.time() - start, 1)})


def record_run(argv: list[str] | None = None, model: Any = None) -> dict:
    """Print the ``# run:`` line to standard output now, and the ``# end:`` line when the process
    exits; return the record.

    Call it once, at the start of a tool's ``main``, before the tool prints
    anything. A tool that writes its results to files of its own instead
    writes :func:`run_line` and :func:`end_line` into each.
    """
    record = run_record(argv, model)
    start = time.time()
    print(run_line(record), flush=True)

    def end() -> None:
        if not sys.stdout.closed:
            print(end_line(start), flush=True)

    atexit.register(end)
    return record


def read_record(text: str) -> tuple[dict | None, dict | None]:
    """The ``# run:`` and ``# end:`` records in an output, each None if absent."""
    run = end = None
    for line in text.splitlines():
        if line.startswith(RUN_PREFIX):
            run = json.loads(line[len(RUN_PREFIX) :])
        elif line.startswith(END_PREFIX):
            end = json.loads(line[len(END_PREFIX) :])
    return run, end


def strip_records(text: str) -> str:
    """``text`` without its ``# run:`` and ``# end:`` lines."""
    lines = text.splitlines(keepends=True)
    return "".join(line for line in lines if not line.startswith((RUN_PREFIX, END_PREFIX)))
