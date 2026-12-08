"""
Checks .github/scripts/check_prs.py: what blocks a PR from being merged, and which
PRs it skips.

- Each PR into main has to have a linked issue

  .venv/bin/python tests/test_check_prs.py
"""
import contextlib
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / ".github" / "scripts"))
from check_prs import check_pr, review  # noqa: E402

failures: list[str] = []


def check(ok: bool, what: str) -> None:
    print(f"{'ok  ' if ok else 'FAIL'} {what}")
    if not ok:
        failures.append(what)


def fake_pr(closes: tuple[int, ...] = (5,), **fields) -> dict:
    """A PR as fetch_pr returns it: open, ready for review, into main and closing #5,
    unless the arguments say otherwise."""
    return {"number": 7, "state": "OPEN", "isDraft": False, "baseRefName": "main",
            "baseRepository": {"defaultBranchRef": {"name": "main"}},
            "closingIssuesReferences": {"nodes": [{"number": number} for number in closes]},
            **fields}


def test_issue_links() -> None:
    check(review(fake_pr()) == [], "a PR into main that closes an issue passes")
    blockers = review(fake_pr(closes=()))
    check([blocker.problem for blocker in blockers] == ["closes no issue"]
          and "`Closes #N`" in blockers[0].fix,
          "a PR into main that closes no issue is blocked, and told to add `Closes #N`")
    check(review(fake_pr(closes=(), baseRefName="refactor/90-shared-description-parser")) == [],
          "a PR into another branch isn't asked to close an issue, as `Closes #N` doesn't "
          "link there")
    develop = {"baseRepository": {"defaultBranchRef": {"name": "develop"}}}
    check(len(review(fake_pr(closes=(), baseRefName="develop", **develop))) == 1
          and review(fake_pr(closes=(), **develop)) == [],
          "the default branch is the repository's, not always main")


def test_check_pr() -> None:
    def run(pr: dict) -> tuple[bool, str]:
        """What check_pr returns for the PR, and what it prints."""
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            blocked = check_pr(pr)
        return blocked, out.getvalue()

    check(run(fake_pr()) == (False, "#7 ok\n"), "a PR with no blockers passes")
    check(run(fake_pr(closes=())) == (True, "#7 closes no issue\n"),
          "a blocked PR fails, and the log says why")
    check(run(fake_pr(closes=(), isDraft=True)) == (False, "#7 skipped: draft\n"),
          "a draft isn't checked")
    check(run(fake_pr(closes=(), state="MERGED")) == (False, "#7 skipped: merged\n")
          and run(fake_pr(closes=(), state="CLOSED")) == (False, "#7 skipped: closed\n"),
          "merged and closed PRs aren't checked")


def main() -> None:
    test_issue_links()
    test_check_pr()
    print(f"\n{len(failures)} failed" if failures else "\nall passed")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
