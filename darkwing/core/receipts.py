"""Tool evidence shared by execution, history and offline analysis."""

from __future__ import annotations

import json
import re
from typing import Any

from darkwing.tools.turn_undo import extract_v4a_paths

LESSON_FOOTER = "\n\n[STREAMED SCAR-TISSUE MEMORY]\n"
_NOTES = (LESSON_FOOTER, "\n[clock:", "\n[hud:", "\n[loop_guard:", "\n[goal:", "\n[mmu_thermostat:",
          "\n[exploration_nudge:", "\n[host_provenance:", "\n[budget_checkpoint:", "\n[strategy_checkpoint:")
_DECODER = json.JSONDecoder()


def decode_tool_receipt(rendered: str, *, history: bool = False) -> dict[str, Any]:
    """Only persisted messages may carry annotations added after verification."""
    if not isinstance(rendered, str):
        return {}
    text = rendered.lstrip()
    if history and text.startswith(("[Masked observation", "[Archived tool output")):
        text = text.partition("\n")[2]
    if not text.startswith("{"):
        return {}
    try:
        data, end = _DECODER.raw_decode(text)
    except (ValueError, RecursionError):
        return {}
    if end != len(text) and not text.startswith(_NOTES if history else LESSON_FOOTER, end) and text[end:].strip():
        return {}
    return data


def failed(data: dict[str, Any]) -> bool:
    return bool(data.get("error") or data.get("blocked") or data.get("ok") is False
                or data.get("success") is False or data.get("exit_code") not in (None, 0)
                or data.get("reported_test_failure") or data.get("savepoint_rollbacks"))


def failure_detail(data: dict[str, Any]) -> str:
    if data.get("savepoint_rollbacks"):
        return f"Restored savepoint: {data['savepoint_rollbacks']}"[:100]
    error = str(data.get("error") or "").strip()
    if error:
        return error.split("\n", 1)[0][:100]
    output = str(data.get("output") or data.get("tail") or "").rstrip()
    # Prefer the actionable diagnostic over a runner's timing/count footer.
    tail = output[-4096:]
    if ":" in tail or "assert " in tail:
        for line in reversed(tail.splitlines()):
            if re.match(r"^\s*(?:E\s+)?(?:[\w.]{1,120}(?:Error|Exception):|assert\s|error\[\w+\]:)", line):
                from darkwing.tools.file_safety import redact_secrets
                return redact_secrets(line.strip())[0][:160]
    return output.rpartition("\n")[2][:100] or ("tests failed" if data.get("reported_test_failure") else "")


def check_key(command: str) -> str:
    """Ignore a no-op directory change and pytest verbosity, retaining test selection."""
    check = command.strip()
    if check.startswith("cd "):
        check = re.sub(r"^cd +\. *&& *", "", check, count=1)
    if check.startswith("python"):
        check = re.sub(r"^python(?:3)?\s+-m\s+pytest\b", "pytest", check)
    if check.startswith("pytest "):
        check = re.sub(r"\s+-(?:q+|v+)(?=\s|$)", "", check)
    return check


def browser_failure(data: dict[str, Any]) -> str:
    """A completed audit may have failed at runtime. Optional design findings are separate."""
    for key in ("console_errors", "failed_requests"):
        items = data.get(key)
        if items:
            return str(items[0] if isinstance(items, list) else items) or "Browser error"
    measured = (type(data["issue_count"]) is int and data["issue_count"] >= 0 if "issue_count" in data
                else all(isinstance(data.get(k), list) for k in ("console_errors", "failed_requests")))
    if data.get("ok") is not True or not measured:
        return str(data.get("error") or "Browser check incomplete")
    return ""


def command_cutoff(data: dict[str, Any], count: int, *, mixed: bool) -> int:
    """Without ordering evidence, a mixed Code Mode result cannot prove a post-edit check."""
    cutoff = data.get("commands_before_last_edit")
    if type(cutoff) is int and 0 <= cutoff <= count:
        return cutoff
    return count if mixed else 0


def _command_summary(run: dict[str, Any]) -> dict[str, Any]:
    result = {k: run[k] for k in ("command", "exit_code", "reported_test_failure", "isolated") if k in run}
    if failed(run):
        result["error"] = failure_detail(run) or "failed"
    return result


def archive_summary(data: dict[str, Any]) -> str:
    """Keep a small machine-readable outcome next to the exact archive handle."""
    keys = ("success", "ok", "blocked", "exit_code", "reported_test_failure",
            "files_modified", "savepoint_rollbacks", "archive_digest")
    facts = {k: data[k] for k in keys if k in data}
    if "issue_count" in data or ("console_errors" in data and "failed_requests" in data):
        facts.update(issue_count=data.get("issue_count", len(data.get("issues") or [])))
        if data.get("target"):
            facts["target"] = str(data["target"])[:240]
        for key in ("console_errors", "failed_requests", "issues"):
            if isinstance(data.get(key), list) and data[key]:
                facts[key] = [str(data[key][0])[:300]]
    if failed(data):
        facts["error"] = failure_detail(data) or "failed"
    check = data.get("verification")
    if isinstance(check, dict) and check.get("command"):
        facts["verification"] = _command_summary(check)
    runs = data.get("commands_run")
    if isinstance(runs, list) and runs:
        first = max(0, len(runs) - 5)
        cutoff = command_cutoff(data, len(runs), mixed=bool(data.get("files_modified")))
        facts["commands_run"] = [_command_summary(r) if isinstance(r, dict) else {} for r in runs[first:]]
        facts["commands_before_last_edit"] = max(0, cutoff - first)
    return "\n" + json.dumps(facts, ensure_ascii=False, separators=(",", ":")) if facts else ""


def edited_paths(tool: str, args: dict[str, Any], data: dict[str, Any]) -> list[str]:
    """Code Mode may publish writes before a later exception. A savepoint is a restore."""
    if tool == "code_mode":
        paths = data.get("files_modified")
    elif (tool in ("patch", "write_file") and data.get("success", data.get("ok")) is True
          and not failed(data) and not data.get("savepoint_rollbacks")):
        paths = data.get("files_modified")
        if paths is None:
            if args.get("path") or data.get("path"):
                paths = [args.get("path") or data["path"]]
            elif tool == "patch":
                paths = extract_v4a_paths(args.get("patch"))
    else:
        return []
    if not isinstance(paths, list):
        return []
    return [p.strip() for p in paths if isinstance(p, str) and p.strip()]
