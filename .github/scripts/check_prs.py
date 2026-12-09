"""
Checks a PR for what it needs before it can be merged, and fails if something is
missing. A PR has to:
- close an issue: `Closes #N` in its description, or an issue linked under Development
- close only open issues, none labeled wontfix, duplicate or invalid, and none with open
  sub-issues it doesn't close too
- close only issues that have a type and pass the issue check
- have the title `type(scope): summary (#N)`, with a type from CONTRIBUTING.md and #N
  an issue it closes
- have the required sections of the PR template in its description, none too short
- not wait for a PR or issue that isn't finished: the PR whose branch it's into, one
  listed under Depends on, or one that blocks an issue it closes

A blocked PR gets a comment that lists what blocks it and how to fix each. The
comment is kept up to date and deleted once nothing blocks the PR. Only open PRs that
are ready for review are checked: a draft loses the comment, and a closed or merged PR
is left alone.

To run it you need the GitHub CLI (gh), logged in. Without --dry-run, changes are made
as you.

  .venv/bin/python .github/scripts/check_prs.py 88 94              check these PRs
  .venv/bin/python .github/scripts/check_prs.py --all --dry-run    every open PR, change nothing
"""
import argparse
import json
import re
import subprocess
import sys
from dataclasses import dataclass

from descriptions import (PR_MIN_LENGTH, Field, Templates, find_problems, find_sections,
                          load_pr_template, load_templates, normalize)

TYPES = ("feat", "fix", "refactor", "test", "docs", "chore", "perf", "ci")  # as in CONTRIBUTING.md
TITLE = re.compile(r"(?P<type>\w+)\((?P<scope>[^()]+)\): (?P<summary>.+) \(#(?P<issue>\d+)\)")
DEPENDS_ON = "Depends on"  # the PR template's section for what has to be finished first
REFERENCE = re.compile(r"(?<!\w)#(\d+)")  # #N, but not owner/repo#N
WONT_DO = ("wontfix", "duplicate", "invalid")  # labels of an issue that won't be worked on
MARKER = "<!-- check_prs.py -->"  # starts this script's comments, so it can find them again
REPO = "repos/{owner}/{repo}"  # gh fills in the repository of the current folder, or of GH_REPO
# The states (see state_of) of a PR or issue that won't be finished, and how to say so
UNFINISHED = {"unmerged": "was closed without being merged",
              "not_planned": "was closed as not planned",
              "duplicate": "was closed as a duplicate",
              "missing": "isn't an issue or PR in this repository"}

QUERY = """
query($owner: String!, $repo: String!, $number: Int!) {
  repository(owner: $owner, name: $repo) {
    pullRequest(number: $number) {
      number
      title
      body
      state
      isDraft
      comments { totalCount }
      baseRefName
      baseRef { associatedPullRequests(states: OPEN, first: 10) { nodes { number } } }
      baseRepository { defaultBranchRef { name } }
      closingIssuesReferences(first: 50) {
        nodes {
          number state issueType { name } body labels(first: 20) { nodes { name } }
          blockedBy(first: 50) { nodes { number } }
          subIssues(first: 50) { nodes { number state labels(first: 20) { nodes { name } } } }
        }
      }
    }
  }
}
"""


@dataclass(frozen=True, slots=True)
class Blocker:
    problem: str  # what's wrong, as a short phrase for the log
    fix: str  # how to fix it


@dataclass(frozen=True, slots=True)
class Dependency:
    why: str  # why the PR waits for it, like "listed under Depends on"
    unlink: str  # how to stop waiting for it, like "take it out of Depends on"


def review(pr: dict, templates: Templates, pr_template: tuple[Field, ...],
           states: dict[int, str]) -> list[Blocker]:
    """What keeps a PR, as fetch_pr returns it, from being merged. states are those of the
    repository's issues and PRs, as fetch_states returns them."""
    blockers = []
    issues = pr["closingIssuesReferences"]["nodes"]
    into_default = pr["baseRefName"] == pr["baseRepository"]["defaultBranchRef"]["name"]
    if into_default and not issues:
        blockers.append(Blocker(
            "closes no issue",
            "Add `Closes #N` to the description, where #N is the issue this PR resolves. "
            "If there's no issue for it yet, create one."))
    linked = {issue["number"] for issue in issues}
    for issue in issues:
        blocker = closing_blocker(issue, linked) or issue_blocker(issue, templates)
        if blocker:
            blockers.append(blocker)
    # Closes #N doesn't link a PR into another branch, so its title may name any issue
    closes = [issue["number"] for issue in issues] if into_default else []
    blockers += title_blockers(pr["title"], closes)
    blocker = description_blocker(pr["body"], pr_template)
    if blocker:
        blockers.append(blocker)
    for number, dependency in waits_for(pr, pr_template, into_default).items():
        blocker = dependency_blocker(number, dependency, states.get(number, "missing"))
        if blocker:
            blockers.append(blocker)
    return blockers


def closing_blocker(issue: dict, linked: set[int]) -> Blocker | None:
    """Why the PR can't close this issue, if it can't: the issue is closed already, is
    labeled as one that won't be worked on, or has open sub-issues the PR doesn't close too.
    linked are all the issues the PR closes."""
    number = issue["number"]
    if issue["state"] == "CLOSED":
        return Blocker(f"closes #{number}, which is already closed",
                       f"Link the issue this PR resolves instead, or reopen #{number} if it "
                       f"isn't done.")
    label = wont_do_label(issue)
    if label:
        return Blocker(f"closes #{number}, which is labeled {label}",
                       f"Link the issue this PR resolves instead, or remove the label from "
                       f"#{number} if it should be done after all.")
    left = [f"#{sub['number']}" for sub in issue["subIssues"]["nodes"]
            if sub["state"] == "OPEN" and not wont_do_label(sub) and sub["number"] not in linked]
    if left:
        return Blocker(f"closes #{number}, which still has open sub-issues: {', '.join(left)}",
                       f"Close them first or in this PR too, or link the sub-issue this PR "
                       f"resolves instead of #{number}.")
    return None


def wont_do_label(issue: dict) -> str | None:
    """The label that says the issue won't be worked on, if it has one."""
    names = (label["name"] for label in issue["labels"]["nodes"])
    return next((name for name in names if name in WONT_DO), None)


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


def waits_for(pr: dict, pr_template: tuple[Field, ...],
              into_default: bool) -> dict[int, Dependency]:
    """The PRs and issues that have to be finished before this PR is merged: the PR whose
    branch it's into, the ones listed under Depends on, and the ones that block an issue it
    closes. The issues it closes itself are left out."""
    dependencies: dict[int, Dependency] = {}  # the first reason found for each number
    if not into_default and pr["baseRef"]:  # an open PR from main isn't one to wait for
        for base in pr["baseRef"]["associatedPullRequests"]["nodes"]:
            dependencies.setdefault(base["number"], Dependency(
                "this PR is into its branch", "change this PR's base branch"))
    sections = find_sections(pr["body"], (field.label for field in pr_template))
    for number in REFERENCE.findall(sections.get(normalize(DEPENDS_ON), "")):
        dependencies.setdefault(int(number), Dependency(
            "listed under Depends on", "take it out of Depends on"))
    issues = pr["closingIssuesReferences"]["nodes"]
    for issue in issues:
        blocked = issue["number"]
        for blocking in issue["blockedBy"]["nodes"]:
            dependencies.setdefault(blocking["number"], Dependency(
                f"it blocks #{blocked}, which this PR closes",
                f"remove it from Blocked by in the sidebar of #{blocked}"))
    for issue in issues:
        dependencies.pop(issue["number"], None)
    return dependencies


def dependency_blocker(number: int, dependency: Dependency, state: str) -> Blocker | None:
    """What's wrong with waiting for #number, given its state, if anything."""
    if state == "done":
        return None
    if state == "open":
        return Blocker(f"waits for #{number}, which is still open ({dependency.why})",
                       f"Convert this PR to a draft until #{number} is closed.")
    return Blocker(f"waits for #{number}, which {UNFINISHED[state]} ({dependency.why})",
                   f"Once this PR works without #{number}, {dependency.unlink}.")


def summarize(problems: list[tuple[str, str]]) -> str:
    """Sections and what's wrong with them, like "Steps (missing), Done when (empty)"."""
    return ", ".join(f"{label} ({why})" for label, why in problems)


def comment_text(blockers: list[Blocker]) -> str:
    """The comment for a PR that something blocks: each blocker, with how to fix it."""
    items = "\n".join(f"- **{blocker.problem[0].upper()}{blocker.problem[1:]}.** {blocker.fix}"
                      for blocker in blockers)
    return (f"{MARKER}\n"
            f"This PR can't be merged yet:\n\n"
            f"{items}\n\n"
            f"This comment is kept up to date and goes away once nothing blocks the PR. Fixing "
            f"something outside it, like an issue it closes or a PR it waits for, doesn't start "
            f"the check again: re-run it from the Checks tab.")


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


def state_of(item: dict) -> str:
    """An issue's or PR's state, as GitHub's REST API lists it: open, done or one of
    UNFINISHED. An issue closed without a reason is done, like one closed as completed."""
    if item["state"] == "open":
        return "open"
    if "pull_request" in item:
        return "done" if item["pull_request"]["merged_at"] else "unmerged"
    return item["state_reason"] if item["state_reason"] in UNFINISHED else "done"


def fetch_states() -> dict[int, str]:
    """The state_of each issue and PR in the repository, by number."""
    output = gh("api", "--paginate", f"{REPO}/issues?state=all&per_page=100", "--jq", ".[]")
    return {item["number"]: state_of(item) for item in map(json.loads, output.splitlines())}


def fetch_open_prs() -> list[int]:
    """The numbers of the open PRs."""
    output = gh("api", "--paginate", f"{REPO}/pulls?state=open&per_page=100", "--jq", ".[].number")
    return sorted(int(number) for number in output.split())


def find_comment(pr: dict) -> dict | None:
    """This script's comment on the PR, if there is one."""
    if pr["comments"]["totalCount"] == 0:
        return None
    lines = gh("api", "--paginate", f"{REPO}/issues/{pr['number']}/comments", "--jq", ".[]")
    comments = map(json.loads, lines.splitlines())
    return next((comment for comment in comments if comment["body"].startswith(MARKER)), None)


def sync_comment(pr: dict, wanted: str | None, dry_run: bool) -> str | None:
    """Post, update or delete this script's comment so it says `wanted`, and say which."""
    existing = find_comment(pr)
    if existing is None:
        if wanted is None:
            return None
        call = ["api", f"{REPO}/issues/{pr['number']}/comments", "-f", f"body={wanted}"]
        action = "post comment"
    elif wanted is None:
        call = ["api", "--method", "DELETE", f"{REPO}/issues/comments/{existing['id']}"]
        action = "delete comment"
    elif existing["body"].replace("\r\n", "\n") != wanted:
        call = ["api", "--method", "PATCH", f"{REPO}/issues/comments/{existing['id']}",
                "-f", f"body={wanted}"]
        action = "update comment"
    else:
        return None
    if not dry_run:
        gh(*call)
    return action


def check_pr(pr: dict, templates: Templates, pr_template: tuple[Field, ...],
             states: dict[int, str], dry_run: bool) -> bool:
    """Bring the PR's comment in line with what blocks it, and print a line about it.
    Returns whether anything blocks it."""
    if pr["state"] != "OPEN":
        print(f"#{pr['number']} skipped: {pr['state'].lower()}")
        return False
    blockers = [] if pr["isDraft"] else review(pr, templates, pr_template, states)
    action = sync_comment(pr, comment_text(blockers) if blockers else None, dry_run)
    why = "skipped: draft" if pr["isDraft"] else "; ".join(b.problem for b in blockers) or "ok"
    print(f"#{pr['number']} {why}" + (f" -> {action}" if action else ""))
    return bool(blockers)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fails if a PR isn't ready to be merged, and "
                                                 "keeps a comment on it saying why.")
    parser.add_argument("numbers", nargs="*", type=int, help="the PRs to check")
    parser.add_argument("--all", action="store_true", help="check every open PR")
    parser.add_argument("--dry-run", action="store_true", help="only print what would change")
    args = parser.parse_args()
    if bool(args.numbers) == args.all:
        parser.error("give either PR numbers or --all")

    templates, pr_template = load_templates(), load_pr_template()
    states = fetch_states()
    numbers = fetch_open_prs() if args.all else args.numbers
    blocked = sum(check_pr(fetch_pr(number), templates, pr_template, states, args.dry_run)
                  for number in numbers)
    print(f"\n{blocked} of {len(numbers)} PRs are blocked."
          + (" Dry run, nothing changed." if args.dry_run else ""))
    sys.exit(1 if blocked else 0)


if __name__ == "__main__":
    main()
