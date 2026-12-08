"""
Checks a PR for what it needs before it can be merged, and fails if something is
missing. A PR has to:
- close an issue: `Closes #N` in its description, or an issue linked under Development

Only open PRs that are ready for review are checked.

To run it you need the GitHub CLI (gh), logged in.

  .venv/bin/python .github/scripts/check_prs.py 88 94    check these PRs
"""
import argparse
import json
import subprocess
import sys
from dataclasses import dataclass

QUERY = """
query($owner: String!, $repo: String!, $number: Int!) {
  repository(owner: $owner, name: $repo) {
    pullRequest(number: $number) {
      number
      state
      isDraft
      baseRefName
      baseRepository { defaultBranchRef { name } }
      closingIssuesReferences(first: 50) { nodes { number } }
    }
  }
}
"""


@dataclass(frozen=True, slots=True)
class Blocker:
    problem: str  # what's wrong, as a short phrase for the log
    fix: str  # how to fix it


def review(pr: dict) -> list[Blocker]:
    """What keeps a PR, as fetch_pr returns it, from being merged."""
    blockers = []
    into_default = pr["baseRefName"] == pr["baseRepository"]["defaultBranchRef"]["name"]
    if into_default and not pr["closingIssuesReferences"]["nodes"]:
        blockers.append(Blocker(
            "closes no issue",
            "Add `Closes #N` to the description, where #N is the issue this PR resolves. "
            "If there's no issue for it yet, create one."))
    return blockers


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


def check_pr(pr: dict) -> bool:
    """Print a line about the PR and what blocks it. Returns whether anything does."""
    if pr["state"] != "OPEN" or pr["isDraft"]:
        why = "draft" if pr["state"] == "OPEN" else pr["state"].lower()
        print(f"#{pr['number']} skipped: {why}")
        return False
    blockers = review(pr)
    print(f"#{pr['number']} " + ("; ".join(blocker.problem for blocker in blockers) or "ok"))
    return bool(blockers)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fails if a PR isn't ready to be merged, "
                                                 "and says why.")
    parser.add_argument("numbers", nargs="+", type=int, help="the PRs to check")
    args = parser.parse_args()
    blocked = sum(check_pr(fetch_pr(number)) for number in args.numbers)
    print(f"\n{blocked} of {len(args.numbers)} PRs are blocked.")
    sys.exit(1 if blocked else 0)


if __name__ == "__main__":
    main()
