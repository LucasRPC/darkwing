"""Derive the last observed checks and recoveries from ordered tool receipts."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any

from darkwing.core.receipts import browser_failure, check_key, command_cutoff, edited_paths, failed, failure_detail
from darkwing.tools.file_safety import redact_secrets, resolve_safe_path


def page_key(target: str, cwd: str) -> str:
    """Reuse the file tool's URL decoding. Never equate HTTP previews with disk files."""
    if target.startswith(("http://", "https://")):
        return target
    if target[:5].lower() == "file:":
        try:
            target = str(resolve_safe_path(target, cwd))
        except (OSError, ValueError):
            return target
    if cwd and os.path.isabs(target):
        try:
            target = os.path.relpath(target, cwd)
        except ValueError:
            pass  # Different drive.
    return os.path.normcase(os.path.normpath(target)).replace("\\", "/")


def page_labels(keys) -> str:
    # URLs may contain signed query strings. Keep exact keys internal.
    labels = (key.split("?", 1)[0].split("#", 1)[0] for key in sorted(keys)[:3])
    return redact_secrets(", ".join(labels))[0][:160]


@dataclass
class PageChecks:
    """A check can prove a page loaded while still reporting layout issues."""
    pending: set[str] = field(default_factory=set)
    findings: set[str] = field(default_factory=set)
    failures: dict[str, str] = field(default_factory=dict)
    prior: set[str] = field(default_factory=set)

    def open_keys(self) -> set[str]:
        """Carry only outstanding identities across turns, never previous successes."""
        return self.prior | self.pending | self.findings | self.failures.keys()

    def edit(self, key: str) -> None:
        self.prior.discard(key)
        self.pending.add(key)
        self.failures.pop(key, None)
        self.findings.discard(key)

    def inspect(self, key: str, data: dict) -> tuple[int, str]:
        self.prior.discard(key)
        self.pending.discard(key)
        failure = browser_failure(data) if key else "Browser check missing target"
        if failure:
            self.failures[key] = failure
        else:
            self.failures.pop(key, None)
        issues = data.get("issues")
        reported = data.get("issue_count")
        count = max(len(issues) if isinstance(issues, list) else 0, reported if type(reported) is int else 0)
        if count:
            self.findings.add(key)
        else:
            self.findings.discard(key)
        return count, failure

    def summary(self) -> str:
        if self.pending:
            return "Browser check pending for " + page_labels(self.pending)
        if self.findings:
            return "Browser findings remain on " + page_labels(self.findings)
        return ""


@dataclass
class SessionEvidence:
    cwd: str = ""
    pages: PageChecks = field(default_factory=PageChecks)
    files: dict[str, None] = field(default_factory=dict)
    commands: list[str] = field(default_factory=list)
    last_edit: int | None = None
    status: str = ""
    recovery: str = ""
    _changes: list[str] = field(default_factory=list)
    _failures: dict[str, tuple[int, str, str]] = field(default_factory=dict)
    _last_classification: tuple[str, dict] | None = None

    def summary(self) -> str:
        return self.pages.summary() or self.status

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
            target = args.get("target") or data.get("target") or data.get("url")
            if target and data:
                key = page_key(str(target), self.cwd)
                _, failure = self.pages.inspect(key, data)
                self._outcome(f"browser {key}", failure)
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
            restores = data.get("savepoint_rollbacks")
            for path in paths + (restores if isinstance(restores, list) else []):
                if isinstance(path, str) and path.lower().endswith((".html", ".htm")):
                    self.pages.edit(page_key(path, self.cwd))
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
