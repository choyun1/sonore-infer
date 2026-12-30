"""Say whether a change touches anything the slow CI jobs check, for .github/workflows/tests.yml.

The tests, recipe checks and notebooks take about 20 minutes on GitHub's runners, and most of
that is spent even when a pull request changes only prose. This script lists the files that
changed between two commits and prints ``code=true`` when the slow jobs must run, or
``code=false`` when every changed file is prose that none of them reads:

    python tools/ci_changes.py <base commit> [<head commit>]    # head defaults to HEAD

A file counts as prose that no slow job reads when it is Markdown (``.md``) outside two places:
``docs/methods.md``, whose Options table ``tests/test_model.py`` checks against the code, and
``results/data/``, which holds stored run outputs. Results pages (``results/*.md``) count as
prose here because the job that checks them against their scripts (``tools/pages.py --check``)
runs on every change. When the base commit is missing (a new branch, or a manual run) or git
cannot list the changes, the slow jobs run.
"""

from __future__ import annotations

import subprocess
import sys

# Markdown files that a test or a recipe check reads, so a change to them runs the slow jobs
READ_BY_CHECKS = ("docs/methods.md",)
READ_BY_CHECKS_FOLDERS = ("results/data/",)


def needs_slow_jobs(paths: list[str]) -> bool:
    """True unless every path is Markdown that no test, recipe check or notebook reads."""
    if not paths:
        return True  # an empty list most likely means the comparison went wrong, so run them
    for path in paths:
        if not path.endswith(".md"):
            return True
        if path in READ_BY_CHECKS or path.startswith(READ_BY_CHECKS_FOLDERS):
            return True
    return False


def changed_paths(base: str, head: str) -> list[str] | None:
    """The files that differ between two commits, or None when git cannot compare them."""
    if not base or set(base) == {"0"}:  # GitHub's "before" commit for a newly pushed branch
        return None
    result = subprocess.run(
        ["git", "diff", "--name-only", base, head], capture_output=True, text=True, check=False
    )
    if result.returncode != 0:
        print(result.stderr, file=sys.stderr)
        return None
    return [line for line in result.stdout.splitlines() if line]


def main() -> None:
    base = sys.argv[1] if len(sys.argv) > 1 else ""
    head = sys.argv[2] if len(sys.argv) > 2 else "HEAD"
    paths = changed_paths(base, head)
    if paths is None:
        print("could not list the changed files, so every job runs", file=sys.stderr)
        code = True
    else:
        print(f"{len(paths)} changed files:", *paths, sep="\n  ", file=sys.stderr)
        code = needs_slow_jobs(paths)
    print(f"code={'true' if code else 'false'}")


if __name__ == "__main__":
    main()
