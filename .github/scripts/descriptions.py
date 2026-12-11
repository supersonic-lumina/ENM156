"""
Reads the issue forms in .github/ISSUE_TEMPLATE/, and finds the sections their fields
stand for in a description. It's kept apart from check_issues.py, so other scripts can
use it without importing that one.

A section is a heading with the field's label, at any level, in any case and with
or without a colon, and the text under it. The text runs until the next heading
with one of the form's labels, so headings people add inside a section are fine.
Headings in code blocks and HTML comments don't count, as GitHub doesn't show
them as headings.

This module disagrees with GitHub on two things.
Handling them would add a lot of unnecessary code here, and they will probably never get used.
1. Underlined headings:
    "Heading" with --- on the line below shows up as a heading on GitHub, but not handled here.
2. Unclosed comments:
    <!-- at the start of a line that's never closed hides the rest of the description on GitHub.
"""
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import yaml

TEMPLATE_PATH = ".github/ISSUE_TEMPLATE"
TEMPLATE_FOLDER = Path(__file__).resolve().parents[2] / TEMPLATE_PATH
NO_RESPONSE = "_No response_"  # what GitHub writes for an optional field left empty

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
