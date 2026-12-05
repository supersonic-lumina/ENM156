"""
Checks that an issue's description has the sections its issue type needs. The
issue forms in .github/ISSUE_TEMPLATE/ define them: each form sets a type (Bug,
Feature or Task), and each required field in it is a section that issues of that
type must have, at least min_length characters long.

An open issue that misses a section gets the "bad description" label, and loses it
once fixed. Issues with no type, or a type without a form, are not checked, and lose
the label if they have it.

A section is a heading with the field's label, at any level, in any case and with
or without a colon, and the text under it. The text runs until the next heading
with one of the form's labels, so headings people add inside a section are fine.
Headings in code blocks and HTML comments don't count, as GitHub doesn't show
them as headings.

This script disagrees with GitHub on two things.
Handling them would add a lot of unnecessary code here, and they will probably never get used.
1. Underlined headings:
    "Heading" with --- on the line below shows up as a heading on GitHub, but not handled here.
2. Unclosed comments:
    <!-- at the start of a line thats never closed hides the rest of the description on GitHub.

Needs the GitHub CLI (gh), logged in:

  .venv/bin/python .github/scripts/check_issues.py 63 64           check these issues
  .venv/bin/python .github/scripts/check_issues.py --all --dry-run  every open issue, change nothing
"""
import argparse
import json
import re
import subprocess
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote

import yaml

TEMPLATE_FOLDER = Path(__file__).resolve().parent.parent / "ISSUE_TEMPLATE"
NO_RESPONSE = "_No response_"  # what GitHub writes for an optional field left empty

LABEL = "bad description"
LABEL_COLOR = "fbca04"
LABEL_DESCRIPTION = ("The description lacks sections its issue type needs. "
                     "Goes away by itself once fixed.")
REPO = "repos/{owner}/{repo}"  # gh fills in the repository of the current folder, or of GH_REPO

HEADING = re.compile(r" {0,3}#{1,6}(?:[ \t]+(.*?))?(?:[ \t]+#+)?[ \t]*")  # group 1: its text
FENCE = re.compile(r" {0,3}(`{3,}|~{3,})(.*)")  # ``` or ~~~, then e.g. a language name
HTML_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)


@dataclass(frozen=True, slots=True)
class Field:
    label: str
    required: bool
    min_length: int


Templates = dict[str, tuple[Field, ...]]  # an issue form's fields, by normalized issue type


def normalize(name: str) -> str:
    """Names match without regard to case, extra spaces or a colon at the end."""
    return " ".join(name.split()).rstrip(":").rstrip().casefold()


def load_templates(folder: Path = TEMPLATE_FOLDER) -> Templates:
    """The fields of each issue form, by the normalized issue type it sets."""
    templates = {}
    for path in sorted(folder.iterdir()):
        if path.suffix not in (".yml", ".yaml") or path.stem == "config":
            continue
        form = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not form.get("type"):
            continue
        issue_type = normalize(form["type"])
        if issue_type in templates:
            raise ValueError(f"{path.name}: another issue form already sets type {form['type']}")
        templates[issue_type] = tuple(
            Field(label=element["attributes"]["label"],
                  required=element.get("validations", {}).get("required", False),
                  min_length=element.get("validations", {}).get("min_length", 1))
            for element in form["body"] if element["type"] != "markdown")
    return templates


def update_fence(fence: str, line: str) -> str:
    """The fence of the code block that is open after this line, or "" if none is."""
    match = FENCE.fullmatch(line)
    if not match:
        return fence
    marker, info = match.groups()
    if fence:  # only a bare fence of the same kind, at least as long, closes the block
        closes = marker[0] == fence[0] and len(marker) >= len(fence) and not info.strip()
        return "" if closes else fence
    if marker[0] == "`" and "`" in info:
        return ""  # inline code like ```this``` at the start of a line, not a fence
    return marker


def find_sections(body: str, labels: Iterable[str]) -> dict[str, str]:
    """The text under each heading that is one of the labels, by normalized label.
    Text under two headings with the same label is joined."""
    wanted = {normalize(label) for label in labels}
    sections: dict[str, list[str]] = {}
    current: list[str] | None = None  # lines of the section being read
    fence = ""
    for line in HTML_COMMENT.sub("", body).splitlines():
        heading = None if fence else HEADING.fullmatch(line)
        label = normalize(heading.group(1) or "") if heading else ""
        if label in wanted:
            current = sections.setdefault(label, [])
            continue
        fence = update_fence(fence, line)
        if current is not None:
            current.append(line)
    return {label: "\n".join(lines).strip() for label, lines in sections.items()}


def find_problems(fields: tuple[Field, ...], body: str) -> list[tuple[str, str]]:
    """(label, what's wrong) for each required section that is missing, empty or
    too short."""
    sections = find_sections(body, (field.label for field in fields))
    problems = []
    for field in fields:
        if not field.required:
            continue
        text = sections.get(normalize(field.label))
        if text is None:
            problems.append((field.label, "missing"))
        elif text in ("", NO_RESPONSE):
            problems.append((field.label, "empty"))
        elif len(text) < field.min_length:
            too_short = f"{len(text)} characters, needs at least {field.min_length}"
            problems.append((field.label, too_short))
    return problems


def review(issue: dict, templates: Templates) -> tuple[bool, str]:
    """Whether an issue from GitHub's API should have the label, and a line saying why."""
    issue_type = (issue.get("type") or {}).get("name")
    fields = templates.get(normalize(issue_type)) if issue_type else None
    if fields is None:
        return False, f"({issue_type or 'no type'}) not checked"
    problems = find_problems(fields, issue.get("body") or "")
    details = "; ".join(f"{label}: {why}" for label, why in problems)
    return bool(problems), f"({issue_type}) {details or 'ok'}"


def plan_changes(issues: list[dict], templates: Templates) -> dict[int, bool]:
    """Print a line per issue, and return the label changes needed: True to add it."""
    changes = {}
    for issue in issues:
        number = issue["number"]
        if "pull_request" in issue or issue["state"] != "open":
            print(f"#{number} skipped: not an open issue")
            continue
        wanted, why = review(issue, templates)
        if wanted != any(label["name"] == LABEL for label in issue["labels"]):
            changes[number] = wanted
            why += " -> add label" if wanted else " -> remove label"
        print(f"#{number} {why}")
    return changes


def gh(*args: str) -> str:
    """Run the GitHub CLI and return what it prints. Its errors go straight to the terminal."""
    result = subprocess.run(["gh", *args], check=True, stdout=subprocess.PIPE, encoding="utf-8")
    return result.stdout


def fetch_issue(number: int) -> dict:
    return json.loads(gh("api", f"{REPO}/issues/{number}"))


def fetch_open_issues() -> list[dict]:
    """Every open issue. The API lists pull requests as issues too, so they're left out."""
    lines = gh("api", "--paginate", f"{REPO}/issues?state=open&per_page=100", "--jq", ".[]")
    return [issue for issue in map(json.loads, lines.splitlines()) if "pull_request" not in issue]


def create_label_if_missing() -> None:
    names = gh("api", "--paginate", f"{REPO}/labels", "--jq", ".[].name").splitlines()
    if LABEL not in names:
        # --force: no error if another run created the label in the meantime
        gh("label", "create", LABEL, "--color", LABEL_COLOR, "--description", LABEL_DESCRIPTION,
           "--force")


def apply_changes(changes: dict[int, bool]) -> None:
    if any(changes.values()):
        create_label_if_missing()
    for number, wanted in changes.items():
        if wanted:
            gh("api", f"{REPO}/issues/{number}/labels", "-f", f"labels[]={LABEL}")
        else:
            gh("api", "--method", "DELETE", f"{REPO}/issues/{number}/labels/{quote(LABEL)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=f'Adds or removes the "{LABEL}" label.')
    parser.add_argument("numbers", nargs="*", type=int, help="the issues to check")
    parser.add_argument("--all", action="store_true", help="check every open issue")
    parser.add_argument("--dry-run", action="store_true", help="only print what would change")
    args = parser.parse_args()
    if bool(args.numbers) == args.all:
        parser.error("give either issue numbers or --all")

    templates = load_templates()
    issues = fetch_open_issues() if args.all else [fetch_issue(number) for number in args.numbers]
    changes = plan_changes(issues, templates)
    added = sum(changes.values())
    removed = len(changes) - added
    if args.dry_run:
        print(f"\nDry run, nothing changed. Would add the label to {added}, "
              f"remove it from {removed}.")
        return
    apply_changes(changes)
    print(f"\nAdded the label to {added}, removed it from {removed}.")


if __name__ == "__main__":
    main()
