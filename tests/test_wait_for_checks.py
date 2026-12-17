"""
Checks .github/scripts/wait_for_checks.py: which workflow runs count, and which of
them haven't finished or didn't pass.

  .venv/bin/python tests/test_wait_for_checks.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / ".github" / "scripts"))
from wait_for_checks import latest_runs, pending_and_failed  # noqa: E402

GATE = 3  # the id of the workflow that runs wait_for_checks.py

failures: list[str] = []


def check(ok: bool, what: str) -> None:
    print(f"{'ok  ' if ok else 'FAIL'} {what}")
    if not ok:
        failures.append(what)


def fake_run(name: str, workflow_id: int, run_number: int = 1, status: str = "completed",
             conclusion: str | None = "success") -> dict:
    """A workflow run as GitHub's API lists it, with the fields the script reads."""
    return {"name": name, "workflow_id": workflow_id, "run_number": run_number,
            "status": status, "conclusion": conclusion}


def names(runs: list[dict]) -> list[str]:
    return [run["name"] for run in runs]


def test_latest_runs() -> None:
    runs = [fake_run("tests", 1), fake_run("PR check", 2, 7, conclusion="failure"),
            fake_run("PR check", 2, 9), fake_run("PR check", 2, 8, conclusion="failure"),
            fake_run("all checks", GATE, 4, status="in_progress")]
    latest = latest_runs(runs, GATE)
    check(sorted(names(latest)) == ["PR check", "tests"], "the gate leaves itself out")
    check([run["run_number"] for run in latest if run["name"] == "PR check"] == [9],
          "only the latest run of a workflow counts, in whatever order they're listed")


def test_pending_and_failed() -> None:
    passed = [fake_run("a", 1), fake_run("b", 2, conclusion="skipped"),
              fake_run("c", 3, conclusion="neutral")]
    check(pending_and_failed(passed) == ([], []), "success, skipped and neutral count as passed")

    statuses = ["queued", "in_progress", "waiting", "pending", "requested"]
    going = [fake_run(status, 4, status=status, conclusion=None) for status in statuses]
    pending, failed = pending_and_failed(passed + going)
    check(names(pending) == statuses and failed == [],
          "a run that hasn't finished is pending, whatever its status")

    conclusions = ["failure", "cancelled", "timed_out", "action_required", "startup_failure",
                   "stale"]
    bad = [fake_run(conclusion, 5, conclusion=conclusion) for conclusion in conclusions]
    pending, failed = pending_and_failed(passed + bad)
    check(pending == [] and names(failed) == conclusions,
          "any other conclusion didn't pass, like a cancelled run")


def main() -> None:
    test_latest_runs()
    test_pending_and_failed()
    print(f"\n{len(failures)} failed" if failures else "\nall passed")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
