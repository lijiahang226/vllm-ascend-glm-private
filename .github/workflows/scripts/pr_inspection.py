# Copyright (c) 2026 vLLM Ascend contributors.
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
import os
from pathlib import Path
from urllib.error import HTTPError

from codeowner_gate import CODEOWNERS_PATH, Rule, gh_api, match_rule, parse_codeowners, resolve_owners

TARGET_BRANCH = "glm54"
LABEL = "pr-inspection"
BOT = "github-actions[bot]"
CLOSERS = ("bnbryan", "lrf-vm", "TaoChen-M", "lijiahang226", "vrooml")

REPO = "repos/{owner}/{repo}"
ISSUE_MARKER = "<!-- glm54-pr-inspection: "
COMMENT_MARKER = "<!-- glm54-pr-inspection-issue: "
TASK_MARKER = " <!-- pr-inspection-task: "
MARKER_END = " -->"


def marked_number(body: str | None, marker: str) -> int | None:
    line = (body or "").partition("\n")[0].rstrip()
    if line.startswith(marker) and line.endswith(MARKER_END):
        number = line.removeprefix(marker).removesuffix(MARKER_END)
        if number.isascii() and number.isdecimal() and not number.startswith("0"):
            return int(number)
    return None


def tracked_pr(issue: dict) -> int | None:
    if "pull_request" in issue or (issue.get("user") or {}).get("login") != BOT:
        return None
    return marked_number(issue.get("body"), ISSUE_MARKER)


def checklist_state(body: str) -> dict[str, bool]:
    states = {}
    for line in body.splitlines():
        checkbox = line[:6].lower()
        _, marker, value = line.rstrip().rpartition(TASK_MARKER)
        if marker and value.endswith(MARKER_END) and checkbox in ("- [ ] ", "- [x] "):
            states[value.removesuffix(MARKER_END)] = checkbox == "- [x] "
    return states


def ensure_label() -> None:
    label_endpoint = REPO + "/labels/" + LABEL
    try:
        gh_api(label_endpoint)
        return
    except HTTPError as error:
        if error.code != 404:
            raise

    try:
        gh_api(
            REPO + "/labels",
            method="POST",
            json_body={"name": LABEL, "color": "1d76db", "description": "Outstanding PR inspection follow-up"},
        )
    except HTTPError as error:
        if error.code != 422:
            raise
        gh_api(label_endpoint)


def contacts_by_pattern(rules: list[Rule], changed_files: list[dict], author: str) -> dict[str, set[str]]:
    contacts: dict[str, set[str]] = {}
    for file in changed_files:
        for path in (file["filename"], file.get("previous_filename")):
            if not path:
                continue
            owners, skipped = resolve_owners(rules, path)
            if skipped:
                continue
            eligible = {owner.lstrip("@") for owner in owners if owner.lstrip("@").casefold() != author.casefold()}
            match = match_rule(rules, path)
            if eligible and match is not None:
                contacts.setdefault(match.pattern, set()).update(eligible)
    return contacts


def task_lines(contacts: dict[str, set[str]], existing_body: str) -> list[str]:
    existing_ids = checklist_state(existing_body)
    lines = []
    for pattern, owners in sorted(contacts.items()):
        names = sorted(owners, key=str.casefold)
        task_id = hashlib.sha256(json.dumps([pattern, names]).encode()).hexdigest()
        if task_id not in existing_ids:
            people = ", ".join(f"`{name}`" for name in names)
            lines.append(
                f"- [ ] `{pattern}`: Contact {people} and record the outcome.{TASK_MARKER}{task_id}{MARKER_END}"
            )
    return lines


def linked_tracker(pr_number: int) -> tuple[dict | None, dict | None]:
    pr_comments = gh_api(REPO + "/issues/{pr}/comments", pr=pr_number)
    for comment in pr_comments:
        if (comment.get("user") or {}).get("login") != BOT:
            continue
        link = marked_number(comment.get("body"), COMMENT_MARKER)
        if link is None:
            continue
        issue = gh_api(REPO + "/issues/{number}", number=link)
        if tracked_pr(issue) != pr_number:
            raise RuntimeError(f"PR #{pr_number} links to an unexpected inspection issue")
        return issue, comment

    # Recover if the issue was created before the PR comment could be posted.
    issues = gh_api(REPO + "/issues", query={"state": "all", "labels": LABEL})
    for issue in issues:
        if tracked_pr(issue) == pr_number:
            return issue, None
    return None, None


def update_tracker(pr_number: int) -> None:
    pr = gh_api(REPO + "/pulls/{pr}", pr=pr_number)
    if pr["base"]["ref"] != TARGET_BRANCH or pr["state"] != "open" or pr["draft"]:
        return

    author = pr["user"]["login"]
    files = gh_api(REPO + "/pulls/{pr}/files", pr=pr_number)
    rules = parse_codeowners(Path(CODEOWNERS_PATH).read_text(encoding="utf-8"))
    contacts = contacts_by_pattern(rules, files, author)
    if not contacts:
        return

    issue, comment = linked_tracker(pr_number)
    if issue is None:
        ensure_label()
        closers = ", ".join(f"`{login}`" for login in CLOSERS)
        body = "\n".join(
            [
                f"{ISSUE_MARKER}{pr_number}{MARKER_END}",
                f"Track inspection for PR #{pr_number}. The submitter records each outcome here.",
                f"After all items are checked, {closers} can close this issue.",
                "",
                *task_lines(contacts, ""),
            ]
        )
        issue = gh_api(
            REPO + "/issues",
            method="POST",
            json_body={"title": f"PR #{pr_number} inspection", "body": body, "labels": [LABEL]},
        )
    else:
        additions = task_lines(contacts, issue["body"])
        if additions:
            body = "\n".join([issue["body"].rstrip(), "", *additions])
            gh_api(
                REPO + "/issues/{number}",
                method="PATCH",
                number=issue["number"],
                json_body={"body": body, "state": "open"},
            )

    issue_number = issue["number"]
    reminder_lines = [
        f"{COMMENT_MARKER}{issue_number}{MARKER_END}",
        f"@{author}, please contact the code owners below and record the outcome in #{issue_number}.",
        "",
    ]
    for pattern, owners in sorted(contacts.items()):
        people = ", ".join(f"`{owner}`" for owner in sorted(owners, key=str.casefold))
        reminder_lines.append(f"- `{pattern}` — {people}")
    reminder = "\n".join(reminder_lines)
    if comment is None:
        gh_api(REPO + "/issues/{pr}/comments", method="POST", pr=pr_number, json_body={"body": reminder})
    elif comment["body"] != reminder:
        gh_api(REPO + "/issues/comments/{id}", method="PATCH", id=comment["id"], json_body={"body": reminder})


def check_close(event: dict) -> None:
    closed = event["issue"]
    if tracked_pr(closed) is None:
        return

    number = closed["number"]
    issue = gh_api(REPO + "/issues/{number}", number=number)
    if issue["state"] != "closed" or issue["closed_at"] != closed["closed_at"]:
        return

    closer = (issue.get("closed_by") or event["sender"])["login"].casefold()
    tasks = checklist_state(issue.get("body") or "")
    if closer in {login.casefold() for login in CLOSERS} and tasks and all(tasks.values()):
        return

    gh_api(REPO + "/issues/{number}", method="PATCH", number=number, json_body={"state": "open"})
    print(f"Reopened #{number}: closure requires an authorized user and a completed checklist.")


def main() -> None:
    event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text(encoding="utf-8"))
    event_name = os.environ["GITHUB_EVENT_NAME"]
    if event_name == "pull_request_target":
        update_tracker(event["pull_request"]["number"])
    elif event_name == "issues" and event["action"] == "closed":
        check_close(event)


if __name__ == "__main__":
    main()
