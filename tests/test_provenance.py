"""The run record (design model-library K5): what it holds, where it is printed, and how it is read back."""

import subprocess
import sys

from sonore_infer import provenance


def test_run_record_names_commit_versions_machine_and_threads():
    record = provenance.run_record(["tools/bass/some_tool.py", "--f0", "200"])
    assert record["command"] == ["some_tool.py", "--f0", "200"]
    for key in ("started", "commit", "uncommitted_changes", "python", "platform", "processor"):
        assert key in record
    assert record["packages"]["torch"] is not None
    assert record["packages"]["sonore-infer"] is not None
    assert record["torch_threads"] >= 1
    assert set(record["environment"]) == set(provenance.THREAD_VARIABLES)


def test_record_run_prints_first_and_last_line():
    code = (
        "from sonore_infer import provenance; provenance.record_run(['tool.py']); "
        "print('row 1'); print('row 2')"
    )
    output = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    lines = output.splitlines()
    assert lines[0].startswith(provenance.RUN_PREFIX)
    assert lines[1:3] == ["row 1", "row 2"]
    assert lines[3].startswith(provenance.END_PREFIX)
    run, end = provenance.read_record(output)
    assert run is not None and run["command"] == ["tool.py"]
    assert end is not None and end["seconds"] >= 0
    assert provenance.strip_records(output) == "row 1\nrow 2\n"


def test_read_record_of_an_output_without_one():
    assert provenance.read_record("f0 200 Hz, harmonic 1 mistuned\n  5  -9958.9\n") == (None, None)
