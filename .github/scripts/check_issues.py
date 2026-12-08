"""
Checks that an issue's description has the sections its issue type needs. The
issue forms in .github/ISSUE_TEMPLATE/ define them: each form sets a type (Bug,
Feature or Task), and each required field in it is a section that issues of that
type must have, at least min_length characters long.

An open issue that misses a section gets the "bad description" label and a comment
listing what's wrong, which is kept up to date as the issue is edited. Both go away
once it's fixed. Issues with no type, or a type without a form, are not checked, and
lose the label and comment if they have them.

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
    <!-- at the start of a line that's never closed hides the rest of the description on GitHub.

.github/workflows/check-issues.yml runs this when an issue changes. To run it yourself
you need the GitHub CLI (gh), logged in. Without --dry-run, changes are made as you.

  .venv/bin/python .github/scripts/check_issues.py 63 64           check these issues
  .venv/bin/python .github/scripts/check_issues.py --all --dry-run  every open issue, change nothing
"""
import argparse
import functools
import json
import re
import subprocess
import sys
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote

import yaml

TEMPLATE_PATH = ".github/ISSUE_TEMPLATE"
TEMPLATE_FOLDER = Path(__file__).resolve().parents[2] / TEMPLATE_PATH
NO_RESPONSE = "_No response_"  # what GitHub writes for an optional field left empty

LABEL = "bad description"
LABEL_COLOR = "ff0000"
LABEL_DESCRIPTION = ("The description lacks sections its issue type needs. "
                     "Goes away by itself once fixed.")
MARKER = "<!-- check_issues.py -->"  # starts this script's comments, so it can find them again
REPO = "repos/{owner}/{repo}"  # gh fills in the repository of the current folder, or of GH_REPO

HEADING = re.compile(r" {0,3}#{1,6}(?:[ \t]+(.*?))?(?:[ \t]+#+)?[ \t]*")  # group 1: its text
FENCE = re.compile(r" {0,3}(`{3,}|~{3,})(.*)")  # ``` or ~~~, then e.g. a language name
HTML_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)


@dataclass(frozen=True, slots=True)
class Field:
    label: str
    required: bool
    min_length: int


@dataclass(frozen=True, slots=True)
class Template:
    name: str  # as shown when choosing a template, e.g. "Bug report"
    file: str  # e.g. "bug.yml"
    fields: tuple[Field, ...]


Templates = dict[str, Template]  # by normalized issue type


def normalize(name: str) -> str:
    """Names match without regard to case, extra spaces or a colon at the end."""
    return " ".join(name.split()).rstrip(":").rstrip().casefold()


def read_field(element: dict) -> Field:
    validations = element.get("validations", {})
    return Field(label=element["attributes"]["label"],
                 required=validations.get("required", False),
                 min_length=validations.get("min_length", 1))


def load_templates(folder: Path = TEMPLATE_FOLDER) -> Templates:
    """Each issue form, by the normalized issue type it sets."""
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
        fields = tuple(read_field(element) for element in form["body"]
                       if element["type"] != "markdown")
        templates[issue_type] = Template(name=form["name"], file=path.name, fields=fields)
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


def review(issue: dict, templates: Templates) -> tuple[str | None, str]:
    """The comment an issue from GitHub's API should have, or None if it needs neither
    a comment nor the label, and a line for the log."""
    issue_type = (issue.get("type") or {}).get("name")
    template = templates.get(normalize(issue_type)) if issue_type else None
    if template is None:
        return None, f"({issue_type or 'no type'}) not checked"
    problems = find_problems(template.fields, issue.get("body") or "")
    if not problems:
        return None, f"({issue_type}) ok"
    repo_url = issue["html_url"].rsplit("/issues/", 1)[0]
    details = "; ".join(f"{label}: {why}" for label, why in problems)
    return comment_text(template, problems, repo_url), f"({issue_type}) {details}"


def comment_text(template: Template, problems: list[tuple[str, str]], repo_url: str) -> str:
    link = f"{repo_url}/blob/HEAD/{TEMPLATE_PATH}/{template.file}"
    items = "\n".join(f"- **{label}**: {why}" for label, why in problems)
    return (f"{MARKER}\n"
            f"Some sections from the [{template.name} template]({link}) are missing or too "
            f"short:\n\n"
            f"{items}\n\n"
            f"Each section needs a heading with its name, like `### {problems[0][0]}`, and text "
            f"under it. This comment and the `{LABEL}` label go away by themselves once that's "
            f"fixed.")


def gh(*args: str) -> str:
    """Run the GitHub CLI and return what it prints. Its errors go straight to the terminal."""
    result = subprocess.run(["gh", *args], check=True, stdout=subprocess.PIPE, encoding="utf-8")
    return result.stdout


def fetch_issue(number: int) -> dict | None:
    """The issue, or None if it was deleted (HTTP 410). An issue can be deleted between
    the event that starts the workflow and this run, which isn't an error. Any other
    error, like 404 for a wrong number or repository, still stops the run."""
    result = subprocess.run(["gh", "api", f"{REPO}/issues/{number}"],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, encoding="utf-8")
    if result.returncode == 0:
        return json.loads(result.stdout)
    # gh prints "gh: <message> (HTTP 410)", or "gh: HTTP 410" if the response has no message
    if re.search(r"\bHTTP 410\b", result.stderr):
        print(f"#{number} skipped: deleted")
        return None
    print(result.stderr, end="", file=sys.stderr)
    raise subprocess.CalledProcessError(result.returncode, result.args)


def fetch_open_issues() -> list[dict]:
    """Every open issue. The API lists pull requests as issues too, so they're left out."""
    lines = gh("api", "--paginate", f"{REPO}/issues?state=open&per_page=100", "--jq", ".[]")
    return [issue for issue in map(json.loads, lines.splitlines()) if "pull_request" not in issue]


def find_comment(issue: dict) -> dict | None:
    """This script's comment on the issue, if there is one."""
    if issue["comments"] == 0:
        return None
    lines = gh("api", "--paginate", f"{REPO}/issues/{issue['number']}/comments", "--jq", ".[]")
    comments = map(json.loads, lines.splitlines())
    return next((comment for comment in comments if comment["body"].startswith(MARKER)), None)


@functools.cache  # runs once, however many issues get the label
def create_label_if_missing() -> None:
    names = gh("api", "--paginate", f"{REPO}/labels", "--jq", ".[].name").splitlines()
    if LABEL not in names:
        # --force: no error if another run created the label in the meantime
        gh("label", "create", LABEL, "--color", LABEL_COLOR, "--description", LABEL_DESCRIPTION,
           "--force")


def sync_label(issue: dict, wanted: bool, dry_run: bool) -> str | None:
    """Add or remove the label if needed, and say which."""
    if wanted == any(label["name"] == LABEL for label in issue["labels"]):
        return None
    labels = f"{REPO}/issues/{issue['number']}/labels"
    if not dry_run:
        if wanted:
            create_label_if_missing()
            gh("api", labels, "-f", f"labels[]={LABEL}")
        else:
            gh("api", "--method", "DELETE", f"{labels}/{quote(LABEL)}")
    return "add label" if wanted else "remove label"


def sync_comment(issue: dict, wanted: str | None, dry_run: bool) -> str | None:
    """Post, update or delete this script's comment so it says `wanted`, and say which."""
    existing = find_comment(issue)
    if existing is None:
        if wanted is None:
            return None
        call = ["api", f"{REPO}/issues/{issue['number']}/comments", "-f", f"body={wanted}"]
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


def check_issue(issue: dict, templates: Templates, dry_run: bool) -> bool:
    """Bring an issue's label and comment in line with its description, and print a line
    about it. Returns whether anything changed, or would have in a dry run."""
    if "pull_request" in issue or issue["state"] != "open":
        print(f"#{issue['number']} skipped: not an open issue")
        return False
    comment, why = review(issue, templates)
    actions = [action for action in (sync_label(issue, comment is not None, dry_run),
                                     sync_comment(issue, comment, dry_run)) if action]
    print(f"#{issue['number']} {why}" + (f" -> {', '.join(actions)}" if actions else ""))
    return bool(actions)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=f'Adds or removes the "{LABEL}" label and a comment saying what\'s wrong.')
    parser.add_argument("numbers", nargs="*", type=int, help="the issues to check")
    parser.add_argument("--all", action="store_true", help="check every open issue")
    parser.add_argument("--dry-run", action="store_true", help="only print what would change")
    args = parser.parse_args()
    if bool(args.numbers) == args.all:
        parser.error("give either issue numbers or --all")

    templates = load_templates()
    if args.all:
        issues = fetch_open_issues()
    else:
        issues = [issue for number in args.numbers if (issue := fetch_issue(number)) is not None]
    changed = sum(check_issue(issue, templates, args.dry_run) for issue in issues)
    if args.dry_run:
        print(f"\nDry run, nothing changed. Would change {changed} of {len(issues)} issues.")
    else:
        print(f"\nChanged {changed} of {len(issues)} issues.")


if __name__ == "__main__":
    main()
