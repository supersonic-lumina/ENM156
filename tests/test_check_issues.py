"""
Checks .github/scripts/check_issues.py: the comment and log line it makes for an
issue, skipping deleted issues, and listing the open ones.

  .venv/bin/python tests/test_check_issues.py
"""
import contextlib
import io
import json
import subprocess
import sys
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / ".github" / "scripts"))
from check_issues import MARKER, fetch_issue, fetch_open_issues, review  # noqa: E402
from descriptions import Template  # noqa: E402
# tests/ is on the path: this file's folder
from fake_issues import FILLED, TASK, form_body  # noqa: E402

failures: list[str] = []


def check(ok: bool, what: str) -> None:
    print(f"{'ok  ' if ok else 'FAIL'} {what}")
    if not ok:
        failures.append(what)


def test_review() -> None:
    """Issues as GitHub's API returns them: no type is null, and so can the body be."""
    templates = {"task": Template("Task", "task.yml", TASK)}
    url = "https://github.com/owner/repo/issues/6"

    def issue(issue_type: str | None, body: str | None) -> dict:
        return {"type": issue_type and {"name": issue_type}, "body": body, "html_url": url}

    check(review(issue("Task", form_body(FILLED)), templates) == (None, "(Task) ok"),
          "a filled-in Task gets no comment and no label")
    check(review(issue(None, None), templates) == (None, "(no type) not checked"),
          "an issue without a type isn't checked")
    check(review(issue("Epic", ""), templates) == (None, "(Epic) not checked"),
          "an issue whose type has no form isn't checked")

    comment, line = review(issue("Task", "### Context\n\nToo short"), templates)
    check(line == "(Task) Context: 9 characters, needs at least 10; Steps: missing; "
                  "Done when: missing", "the log line lists every problem")
    link = ("[Task template]"
            "(https://github.com/owner/repo/blob/HEAD/.github/ISSUE_TEMPLATE/task.yml)")
    items = ("- **Context**: 9 characters, needs at least 10\n"
             "- **Steps**: missing\n"
             "- **Done when**: missing")
    check(comment is not None and comment.startswith(MARKER) and link in comment
          and items in comment and "`### Context`" in comment,
          "the comment starts with the marker, links the template and lists every problem")


def test_fetch_issue() -> None:
    """gh is replaced by what it gives back: its exit status, the response on stdout and,
    on an error, its message on stderr."""
    def fetch(returncode: int, stderr: str = "") -> tuple[dict | str | None, str, str]:
        """What fetch_issue(73) returns ("raised" if it raises), and what it prints to stdout
        and stderr, when gh answers like that."""
        answer = subprocess.CompletedProcess([], returncode, '{"number": 73}', stderr)
        out, err = io.StringIO(), io.StringIO()
        with (mock.patch("subprocess.run", return_value=answer),
              contextlib.redirect_stdout(out), contextlib.redirect_stderr(err)):
            try:
                result = fetch_issue(73)
            except subprocess.CalledProcessError:
                result = "raised"
        return result, out.getvalue(), err.getvalue()

    check(fetch(0) == ({"number": 73}, "", ""), "an issue that exists is returned")
    check(fetch(1, "gh: This issue was deleted (HTTP 410)\n")
          == (None, "#73 skipped: deleted\n", ""),
          "a deleted issue is skipped with a line in the log")
    check(fetch(1, "gh: HTTP 410\n")[0] is None,
          "a deleted issue is also skipped when gh's error has no message")
    check(fetch(1, "gh: Not Found (HTTP 404)\n") == ("raised", "", "gh: Not Found (HTTP 404)\n"),
          "any other error, like 404, stops the run and shows gh's message")


def test_fetch_open_issues() -> None:
    listed = [{"number": 1, "title": "An issue"},
              {"number": 2, "title": "A PR", "pull_request": {}}]
    output = "".join(json.dumps(item) + "\n" for item in listed)
    with mock.patch("github_api.gh", return_value=output) as gh:
        found = fetch_open_issues()
    check(found == listed[:1]
          and gh.call_args.args[2] == "repos/{owner}/{repo}/issues?state=open&per_page=100",
          "the open issues are listed, without the PRs the API lists as issues too")


def main() -> None:
    test_review()
    test_fetch_issue()
    test_fetch_open_issues()
    print(f"\n{len(failures)} failed" if failures else "\nall passed")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
