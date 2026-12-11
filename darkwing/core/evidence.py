"""Derive the last observed checks and recoveries from ordered tool receipts."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from darkwing.core.receipts import browser_failure, check_key, command_cutoff, edited_paths, failed, failure_detail
from darkwing.tools.file_safety import redact_secrets


@dataclass
class SessionEvidence:
    files: dict[str, None] = field(default_factory=dict)
    commands: list[str] = field(default_factory=list)
    last_edit: int | None = None
    status: str = ""
    recovery: str = ""
    _changes: list[str] = field(default_factory=list)
    _failures: dict[str, tuple[int, str, str]] = field(default_factory=dict)
    _last_classification: tuple[str, dict] | None = None

    def unresolved(self, *, digest: bool = False) -> list[str]:
        """The last observation per open check, bounded independently of log volume."""
        lines = []
        for key in list(self._failures)[-3:]:
            rev, detail, cmd = self._failures[key]
            label = redact_secrets(" ".join(cmd.splitlines()))[0][:80]
            if rev < len(self._changes):
                label += " (before later edits)"
            else:
                label = f"Failed {label}" if digest else f"{label} (failed)"
            lines.append(f"{label} {redact_secrets(detail)[0]!r}")
        return lines

    def observe(self, tool: str, args: dict[str, Any], data: dict[str, Any]) -> None:
        if tool == "web_inspect":
            target = args.get("target") or data.get("target")
            if target and data:
                self._outcome(f"browser {target}", browser_failure(data))
            return
        paths = edited_paths(tool, args, data)
        runs = data.get("commands_run") if tool == "code_mode" else None
        if isinstance(runs, list):
            cutoff = command_cutoff(data, len(runs), mixed=bool(paths))
            for run in runs[:cutoff]:
                self._command(run)
            runs = runs[cutoff:]
        else:
            runs = [data if tool == "terminal" else data.get("verification")]

        if paths or data.get("savepoint_rollbacks"):
            self.last_edit = len(self.commands)
            self.files.update(dict.fromkeys(paths))
            self._changes.extend(paths)
            self.recovery = ""
            self.status = "Stale after edit" if self.status and self.status != "Unverified" else "Unverified"
            if data.get("savepoint_rollbacks"):
                self._failures.clear()
        for run in runs:
            self._command(run, args.get("command") if tool == "terminal" else None)

    def _command(self, run: Any, command: Any = None) -> None:
        if not isinstance(run, dict):
            return
        cmd = str(command or run.get("command") or "").strip()
        if not cmd:
            return
        from darkwing.core.verifier import classify_command, output_shows_test_failure

        rc = run.get("exit_code", "?")
        checks = run.get("command_checks")
        if not checks:
            if not self._last_classification or self._last_classification[0] != cmd:
                self._last_classification = (cmd, classify_command(cmd))
            checks = self._last_classification[1]
        check = isinstance(checks, dict) and bool(checks.get("verification") or checks.get("deliverables"))
        bad = failed(run) or (check and output_shows_test_failure(str(run.get("tail") or run.get("output") or "")))
        detail = (failure_detail(run) or "failed") if bad else ""
        label = f"`{cmd[:90]}` -> exit={rc}"
        if run.get("isolated"):
            label += " (isolated)"
        self.commands.append(label + (f" ({detail})" if detail else ""))
        if not check:
            return
        if bad or type(rc) is int and rc == 0:
            self._outcome(cmd, detail)

    def _outcome(self, cmd: str, detail: str) -> None:
        key = check_key(cmd)
        previous = self._failures.pop(key, None)
        if detail:
            self._failures[key] = (len(self._changes), detail[:160], cmd)
            self.status = f"Failed {cmd[:90]}"
            self.recovery = ""
        else:
            if not self._failures:
                self.status = f"Passed {cmd[:90]}"
            # A truncated command cannot establish that the same test ran twice.
            if previous and not self._failures and previous[0] < len(self._changes) and len(cmd) < 120:
                targets = ", ".join(dict.fromkeys(self._changes[previous[0]:]))[:100]
                self.recovery = redact_secrets(f"Recovery observed for {cmd}: {previous[1]} -> edited {targets} -> passed")[0]
