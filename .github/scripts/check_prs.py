"""
Checks a PR for what it needs before it can be merged, and fails if something is
missing. A PR has to:
- close an issue: `Closes #N` in its description, or an issue linked under Development
- close only issues that have a type and pass the issue check

Only open PRs that are ready for review are checked.

To run it you need the GitHub CLI (gh), logged in.

  .venv/bin/python .github/scripts/check_prs.py 88 94    check these PRs
"""
import argparse
import json
import subprocess
import sys
from dataclasses import dataclass

from descriptions import Templates, find_problems, load_templates, normalize

QUERY = """
query($owner: String!, $repo: String!, $number: Int!) {
  repository(owner: $owner, name: $repo) {
    pullRequest(number: $number) {
      number
      state
      isDraft
      baseRefName
      baseRepository { defaultBranchRef { name } }
      closingIssuesReferences(first: 50) { nodes { number issueType { name } body } }
    }
  }
}
"""


@dataclass(frozen=True, slots=True)
class Blocker:
    problem: str  # what's wrong, as a short phrase for the log
    fix: str  # how to fix it


def review(pr: dict, templates: Templates) -> list[Blocker]:
    """What keeps a PR, as fetch_pr returns it, from being merged."""
    blockers = []
    issues = pr["closingIssuesReferences"]["nodes"]
    into_default = pr["baseRefName"] == pr["baseRepository"]["defaultBranchRef"]["name"]
    if into_default and not issues:
        blockers.append(Blocker(
            "closes no issue",
            "Add `Closes #N` to the description, where #N is the issue this PR resolves. "
            "If there's no issue for it yet, create one."))
    for issue in issues:
        blocker = issue_blocker(issue, templates)
        if blocker:
            blockers.append(blocker)
    return blockers


def issue_blocker(issue: dict, templates: Templates) -> Blocker | None:
    """What's wrong with an issue the PR closes, if anything. Like the issue check, this
    doesn't check an issue whose type has no form."""
    number = issue["number"]
    issue_type = (issue["issueType"] or {}).get("name")
    if not issue_type:
        return Blocker(f"closes #{number}, which has no type",
                       f"Give #{number} a type in its sidebar: the one whose form its "
                       f"description follows.")
    template = templates.get(normalize(issue_type))
    problems = find_problems(template.fields, issue["body"] or "") if template else []
    if not problems:
        return None
    details = ", ".join(f"{label} ({why})" for label, why in problems)
    return Blocker(f"closes #{number}, which fails the issue check: {details}",
                   f"Add what's missing to the description of #{number}, under the headings "
                   f"of the {template.name} form.")


def gh(*args: str) -> str:
    """Run the GitHub CLI and return what it prints. Its errors go straight to the terminal."""
    result = subprocess.run(["gh", *args], check=True, stdout=subprocess.PIPE, encoding="utf-8")
    return result.stdout


def fetch_pr(number: int) -> dict:
    """The PR, with the fields QUERY asks for. A number that isn't a PR stops the run."""
    # gh fills in {owner} and {repo}: the repository of the current folder, or of GH_REPO
    output = gh("api", "graphql", "-f", f"query={QUERY}", "-F", "owner={owner}",
                "-F", "repo={repo}", "-F", f"number={number}")
    return json.loads(output)["data"]["repository"]["pullRequest"]


def check_pr(pr: dict, templates: Templates) -> bool:
    """Print a line about the PR and what blocks it. Returns whether anything does."""
    if pr["state"] != "OPEN" or pr["isDraft"]:
        why = "draft" if pr["state"] == "OPEN" else pr["state"].lower()
        print(f"#{pr['number']} skipped: {why}")
        return False
    blockers = review(pr, templates)
    print(f"#{pr['number']} " + ("; ".join(blocker.problem for blocker in blockers) or "ok"))
    return bool(blockers)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fails if a PR isn't ready to be merged, "
                                                 "and says why.")
    parser.add_argument("numbers", nargs="+", type=int, help="the PRs to check")
    args = parser.parse_args()
    templates = load_templates()
    blocked = sum(check_pr(fetch_pr(number), templates) for number in args.numbers)
    print(f"\n{blocked} of {len(args.numbers)} PRs are blocked.")
    sys.exit(1 if blocked else 0)


if __name__ == "__main__":
    main()
