"""
Checks .github/scripts/check_prs.py: what blocks a PR from being merged, and which
PRs it skips.

- Each PR into main has to have a linked issue
- Each issue it closes has to have a type and pass the issue check
- Its title has to be `type(scope): summary (#N)`, with a type CONTRIBUTING lists and #N
  an issue it closes

  .venv/bin/python tests/test_check_prs.py
"""
import contextlib
import io
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / ".github" / "scripts"))
from check_prs import TYPES, check_pr, review  # noqa: E402
from descriptions import ROOT, Template  # noqa: E402
# tests/ is on the path: this file's folder
from fake_issues import FILLED, TASK, form_body  # noqa: E402

TEMPLATES = {"task": Template("Task", "task.yml", TASK)}

failures: list[str] = []


def check(ok: bool, what: str) -> None:
    print(f"{'ok  ' if ok else 'FAIL'} {what}")
    if not ok:
        failures.append(what)


def fake_issue(number: int = 5, issue_type: str | None = "Task",
               body: str | None = form_body(FILLED)) -> dict:
    """An issue a PR closes, as fetch_pr returns it: a filled-in Task unless the arguments
    say otherwise. GitHub gives null for no type, and for an empty description."""
    return {"number": number, "issueType": issue_type and {"name": issue_type}, "body": body}


def fake_pr(closes: tuple[dict, ...] | None = None, **fields) -> dict:
    """A PR as fetch_pr returns it: open, ready for review, into main and closing a
    filled-in Task, #5, unless the arguments say otherwise. Its title ends with the
    first issue it closes."""
    issues = [fake_issue()] if closes is None else list(closes)
    title = f"ci(PRs): check each PR (#{issues[0]['number'] if issues else 5})"
    return {"number": 7, "title": title, "state": "OPEN", "isDraft": False, "baseRefName": "main",
            "baseRepository": {"defaultBranchRef": {"name": "main"}},
            "closingIssuesReferences": {"nodes": issues}, **fields}


def problems(pr: dict) -> list[str]:
    return [blocker.problem for blocker in review(pr, TEMPLATES)]


def test_issue_links() -> None:
    check(review(fake_pr(), TEMPLATES) == [], "a PR into main that closes an issue passes")
    blockers = review(fake_pr(closes=()), TEMPLATES)
    check([blocker.problem for blocker in blockers] == ["closes no issue"]
          and "`Closes #N`" in blockers[0].fix,
          "a PR into main that closes no issue is blocked, and told to add `Closes #N`")
    check(problems(fake_pr(closes=(), baseRefName="refactor/90-shared-description-parser")) == [],
          "a PR into another branch isn't asked to close an issue, as `Closes #N` doesn't "
          "link there")
    develop = {"baseRepository": {"defaultBranchRef": {"name": "develop"}}}
    check(len(problems(fake_pr(closes=(), baseRefName="develop", **develop))) == 1
          and problems(fake_pr(closes=(), **develop)) == [],
          "the default branch is the repository's, not always main")


def test_closed_issues() -> None:
    blockers = review(fake_pr(closes=(fake_issue(62, issue_type=None),)), TEMPLATES)
    check([blocker.problem for blocker in blockers] == ["closes #62, which has no type"]
          and "sidebar" in blockers[0].fix,
          "an issue without a type blocks the PR, and the fix says where to set one")

    short = fake_issue(62, body=form_body(FILLED | {"Context": "Too short"}))
    blockers = review(fake_pr(closes=(short,)), TEMPLATES)
    check([blocker.problem for blocker in blockers]
          == ["closes #62, which fails the issue check: Context (9 characters, needs at least 10)"]
          and "Task form" in blockers[0].fix,
          "an issue that fails the issue check blocks the PR, with what's wrong and which form "
          "to follow")
    check(problems(fake_pr(closes=(fake_issue(62, body=None),)))
          == ["closes #62, which fails the issue check: Context (missing), Steps (missing), "
              "Done when (missing)"],
          "an issue without a description misses every section")
    check(problems(fake_pr(closes=(fake_issue(62, issue_type="Epic", body=None),))) == [],
          "an issue whose type has no form passes, as the issue check skips it too")

    two = (fake_issue(5), fake_issue(62, issue_type=None))
    check(problems(fake_pr(closes=two)) == ["closes #62, which has no type"],
          "every issue the PR closes is checked, and only the one with a problem is named")
    stacked = fake_pr(closes=(fake_issue(62, issue_type=None),),
                      baseRefName="refactor/90-shared-description-parser")
    check(problems(stacked) == ["closes #62, which has no type"],
          "an issue linked by hand to a PR into another branch is checked too")


def test_title() -> None:
    wrong_format = "title isn't `type(scope): summary (#N)`"
    titles = ("Ci/5 pr template and check", "ci: check each PR (#5)", "ci(PRs): (#5)",
              "ci(PRs): check each PR", "ci(PRs): check each PR (#5), WIP")
    check(all(problems(fake_pr(title=title)) == [wrong_format] for title in titles),
          "a title without a type, scope, summary or (#N) at the end is blocked")
    fix = review(fake_pr(title=titles[0]), TEMPLATES)[0].fix
    check(all(kind in fix for kind in TYPES), "the fix for the format lists the types")

    check(problems(fake_pr(title="style(PRs): check each PR (#5)"))
          == ["title's type `style` isn't one CONTRIBUTING lists"]
          and len(problems(fake_pr(title="Ci(PRs): check each PR (#5)"))) == 1,
          "a type CONTRIBUTING doesn't list is blocked, and so is a listed one in capitals")
    contributing = (ROOT / "CONTRIBUTING.md").read_text(encoding="utf-8")
    listed = re.findall(r"^\| \*\*(\w+)\*\* \|", contributing, re.MULTILINE)
    check(set(listed) == set(TYPES),
          f"the types are the ones CONTRIBUTING lists: {', '.join(listed)}")

    blockers = review(fake_pr(title="ci(PRs): check each PR (#6)"), TEMPLATES)
    check([blocker.problem for blocker in blockers]
          == ["title ends with #6, which the PR doesn't close"]
          and "(#5)" in blockers[0].fix,
          "a title that ends with an issue the PR doesn't close is blocked, and the fix names "
          "the one it does")
    check(problems(fake_pr(closes=(fake_issue(5), fake_issue(62)))) == []
          and problems(fake_pr(closes=(fake_issue(5), fake_issue(62)),
                               title="ci(PRs): check each PR (#62)")) == [],
          "a PR that closes several issues may end its title with any of them")
    check(problems(fake_pr(closes=(), title="ci(PRs): check each PR (#6)")) == ["closes no issue"],
          "a PR that closes no issue isn't told its title names the wrong one too")

    stacked = {"baseRefName": "refactor/90-shared-description-parser"}
    check(problems(fake_pr(title="ci(PRs): check each PR (#6)", **stacked)) == [],
          "a PR into another branch may end its title with an issue it doesn't link yet")
    check(problems(fake_pr(title=titles[0], **stacked)) == [wrong_format],
          "a PR into another branch needs the format too, as its title reaches main in the end")


def test_check_pr() -> None:
    def run(pr: dict) -> tuple[bool, str]:
        """What check_pr returns for the PR, and what it prints."""
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            blocked = check_pr(pr, TEMPLATES)
        return blocked, out.getvalue()

    check(run(fake_pr()) == (False, "#7 ok\n"), "a PR with no blockers passes")
    check(run(fake_pr(closes=())) == (True, "#7 closes no issue\n"),
          "a blocked PR fails, and the log says why")
    untyped = (fake_issue(62, issue_type=None), fake_issue(63, issue_type=None))
    check(run(fake_pr(closes=untyped))
          == (True, "#7 closes #62, which has no type; closes #63, which has no type\n"),
          "the log line names every blocker")
    check(run(fake_pr(closes=(), isDraft=True)) == (False, "#7 skipped: draft\n"),
          "a draft isn't checked")
    check(run(fake_pr(closes=(), state="MERGED")) == (False, "#7 skipped: merged\n")
          and run(fake_pr(closes=(), state="CLOSED")) == (False, "#7 skipped: closed\n"),
          "merged and closed PRs aren't checked")


def main() -> None:
    test_issue_links()
    test_closed_issues()
    test_title()
    test_check_pr()
    print(f"\n{len(failures)} failed" if failures else "\nall passed")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
