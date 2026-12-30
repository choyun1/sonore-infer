"""tools/ci_changes.py: CI skips its slow jobs only for Markdown that none of them reads."""

import importlib.util
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
PATH = ROOT / "tools" / "ci_changes.py"


@pytest.fixture(scope="module")
def ci_changes():
    spec = importlib.util.spec_from_file_location("ci_changes", PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_prose_alone_skips_the_slow_jobs(ci_changes):
    assert not ci_changes.needs_slow_jobs(
        ["README.md", "docs/design/online.md", "results/C02-aba-streaming.md"]
    )


@pytest.mark.parametrize(
    "path",
    [
        "src/sonore_infer/fit.py",
        "notebooks/two-notes.py",
        "results/plots/x.svg",
        "pyproject.toml",
        ".github/workflows/tests.yml",
        # Markdown that a check reads: methods.md's Options table (tests/test_model.py) and
        # stored run outputs
        "docs/methods.md",
        "results/data/O01/full/analysis.md",
    ],
)
def test_anything_a_check_reads_runs_the_slow_jobs(ci_changes, path):
    assert ci_changes.needs_slow_jobs(["README.md", path])


def test_an_empty_or_missing_comparison_runs_the_slow_jobs(ci_changes):
    assert ci_changes.needs_slow_jobs([])
    assert ci_changes.changed_paths("0" * 40, "HEAD") is None
    assert ci_changes.changed_paths("", "HEAD") is None
    assert ci_changes.changed_paths("not-a-commit", "HEAD") is None


def test_lists_the_files_between_two_commits(ci_changes):
    if subprocess.run(["git", "rev-parse", "HEAD~1"], cwd=ROOT, capture_output=True).returncode:
        pytest.skip("a shallow clone has no parent commit to compare with")
    listed = subprocess.run(
        ["git", "diff", "--name-only", "HEAD~1", "HEAD"], cwd=ROOT, capture_output=True, text=True
    ).stdout.split()
    assert ci_changes.changed_paths("HEAD~1", "HEAD") == listed


def test_the_workflow_runs_every_notebook():
    workflow = (ROOT / ".github" / "workflows" / "tests.yml").read_text(encoding="utf-8")
    line = next(line for line in workflow.splitlines() if line.strip().startswith("page: ["))
    listed = {name.strip() for name in line.split("[", 1)[1].rstrip("]").split(",")}
    assert listed == {path.stem for path in (ROOT / "notebooks").glob("*.py")}
