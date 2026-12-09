"""
Checks a PR for what it needs before it can be merged, and fails if something is
missing. A PR has to:
- close an issue: `Closes #N` in its description, or an issue linked under Development
- close only issues that have a type and pass the issue check
- have the title `type(scope): summary (#N)`, with a type from CONTRIBUTING.md and #N
  an issue it closes
- have the required sections of the PR template in its description, none too short

Only open PRs that are ready for review are checked.

To run it you need the GitHub CLI (gh), logged in.

  .venv/bin/python .github/scripts/check_prs.py 88 94    check these PRs
"""
import argparse
import json
import re
import subprocess
import sys
from dataclasses import dataclass

from descriptions import (PR_MIN_LENGTH, Field, Templates, find_problems, load_pr_template,
                          load_templates, normalize)

TYPES = ("feat", "fix", "refactor", "test", "docs", "chore", "perf", "ci")  # as in CONTRIBUTING.md
TITLE = re.compile(r"(?P<type>\w+)\((?P<scope>[^()]+)\): (?P<summary>.+) \(#(?P<issue>\d+)\)")

QUERY = """
query($owner: String!, $repo: String!, $number: Int!) {
  repository(owner: $owner, name: $repo) {
    pullRequest(number: $number) {
      number
      title
      body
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


def review(pr: dict, templates: Templates, pr_template: tuple[Field, ...]) -> list[Blocker]:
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
    # Closes #N doesn't link a PR into another branch, so its title may name any issue
    closes = [issue["number"] for issue in issues] if into_default else []
    blockers += title_blockers(pr["title"], closes)
    blocker = description_blocker(pr["body"], pr_template)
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
    problems = find_problems(template.fields, issue["body"]) if template else []
    if not problems:
        return None
    return Blocker(f"closes #{number}, which fails the issue check: {summarize(problems)}",
                   f"Add what's missing to the description of #{number}, under the headings "
                   f"of the {template.name} form.")


def title_blockers(title: str, closes: list[int]) -> list[Blocker]:
    """What's wrong with the PR's title. Its #N has to be one of closes, unless that's empty."""
    match = TITLE.fullmatch(title)
    if not match:
        return [Blocker("title isn't `type(scope): summary (#N)`",
                        f"Change the title to `type(scope): summary (#N)`, like "
                        f"`feat(train): optional gradient clipping (#16)`. The type is one of: "
                        f"{', '.join(TYPES)}. The scope is the part of the project it changes, "
                        f"and #N is the issue it closes.")]
    blockers = []
    kind, number = match["type"], int(match["issue"])
    if kind not in TYPES:
        blockers.append(Blocker(f"title's type `{kind}` isn't one CONTRIBUTING lists",
                                f"Change `{kind}` to one of: {', '.join(TYPES)}."))
    if closes and number not in closes:
        instead = " or ".join(f"(#{issue})" for issue in closes)
        blockers.append(Blocker(f"title ends with #{number}, which the PR doesn't close",
                                f"End the title with {instead} instead, or add "
                                f"`Closes #{number}` to the description."))
    return blockers


def description_blocker(body: str, pr_template: tuple[Field, ...]) -> Blocker | None:
    """What's missing from the PR's description, if anything."""
    problems = find_problems(pr_template, body)
    if not problems:
        return None
    return Blocker(f"description doesn't follow the PR template: {summarize(problems)}",
                   f"Each section needs a heading with its name, like `### {problems[0][0]}`, "
                   f"and at least {PR_MIN_LENGTH} characters under it. The hints in the PR "
                   f"template say what goes in each.")


def summarize(problems: list[tuple[str, str]]) -> str:
    """Sections and what's wrong with them, like "Steps (missing), Done when (empty)"."""
    return ", ".join(f"{label} ({why})" for label, why in problems)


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


def check_pr(pr: dict, templates: Templates, pr_template: tuple[Field, ...]) -> bool:
    """Print a line about the PR and what blocks it. Returns whether anything does."""
    if pr["state"] != "OPEN" or pr["isDraft"]:
        why = "draft" if pr["state"] == "OPEN" else pr["state"].lower()
        print(f"#{pr['number']} skipped: {why}")
        return False
    blockers = review(pr, templates, pr_template)
    print(f"#{pr['number']} " + ("; ".join(blocker.problem for blocker in blockers) or "ok"))
    return bool(blockers)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fails if a PR isn't ready to be merged, "
                                                 "and says why.")
    parser.add_argument("numbers", nargs="+", type=int, help="the PRs to check")
    args = parser.parse_args()
    templates, pr_template = load_templates(), load_pr_template()
    blocked = sum(check_pr(fetch_pr(number), templates, pr_template) for number in args.numbers)
    print(f"\n{blocked} of {len(args.numbers)} PRs are blocked.")
    sys.exit(1 if blocked else 0)


if __name__ == "__main__":
    main()
