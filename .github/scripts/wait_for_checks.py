"""
Decides whether a PR's checks allow merging, for a ruleset that requires only this one
check. A ruleset can only require checks by their names, so this way a workflow added
later counts without changing the ruleset.

The checks are the GitHub Actions workflows that ran on the PR's latest commit, the
latest run of each. Skipped and neutral runs count as passed, as they do for GitHub's
required checks.
"""
PASSED = {"success", "neutral", "skipped"}


def latest_runs(runs: list[dict], own_workflow_id: int) -> list[dict]:
    """The latest run of each workflow but this one, from runs as GitHub's API lists them.
    A workflow can run more than once on a commit, like the PR check after each edit of
    the description, and only its latest run counts."""
    latest: dict[int, dict] = {}
    for run in runs:
        workflow = run["workflow_id"]
        if workflow == own_workflow_id:
            continue
        if workflow not in latest or run["run_number"] > latest[workflow]["run_number"]:
            latest[workflow] = run
    return list(latest.values())


def pending_and_failed(runs: list[dict]) -> tuple[list[dict], list[dict]]:
    """The runs that haven't finished yet, and the finished ones that didn't pass."""
    pending = [run for run in runs if run["status"] != "completed"]
    failed = [run for run in runs
              if run["status"] == "completed" and run["conclusion"] not in PASSED]
    return pending, failed
