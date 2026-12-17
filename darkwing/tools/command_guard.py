"""Destructive shell command detection and interactive safety confirmation gate."""

from __future__ import annotations

from dataclasses import dataclass
import os
import re
from typing import Callable, Optional

from darkwing.config import env_flag

ApprovalCallback = Callable[[str, str], bool]  # (command, reason) -> approved?

PERMISSION_MODES: tuple[str, ...] = ("ask", "auto", "deny")
_MODE_ALIASES: dict[str, str] = {
    "ask": "ask",
    "prompt": "ask",
    "confirm": "ask",
    "default": "ask",
    "auto": "auto",
    "yolo": "auto",
    "bypass": "auto",
    "allow": "auto",
    "off": "auto",
    "deny": "deny",
    "strict": "deny",
    "block": "deny",
}

# Host-critical commands NEVER auto-approve under `/permissions auto` (must be explicitly confirmed
# or run by the user themselves — prevents surprise reboots to BIOS, disk wipes, or boot-config edits).
_HOST_CRITICAL_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b(?:shutdown|reboot|restart-computer|stop-computer)\b", re.IGNORECASE),
     "System shutdown/reboot command (requires explicit confirmation even in AUTO mode)"),
    (re.compile(r"\b(?:format\s+[a-z]:|diskpart\b|mkfs\b|dd\s+if=)", re.IGNORECASE),
     "Disk/filesystem formatting command (requires explicit confirmation even in AUTO mode)"),
    (re.compile(r"\bbcdedit\b[^\n]*/(?:set|delete|deletevalue|import|default|bootsequence|timeout|create|copy)\b", re.IGNORECASE),
     "Windows boot configuration modification (requires explicit confirmation even in AUTO mode)"),
)

_DESTRUCTIVE_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\brm\s+-[a-zA-Z]*r[a-zA-Z]*f|\brm\s+-[a-zA-Z]*f[a-zA-Z]*r|\brm\s+--recursive\b", re.IGNORECASE),
     "Recursive force delete (`rm -rf`)"),
    (re.compile(r"\b(?:remove-item|ri|del|erase)\b[^\n]*(?:-recurse|-r\b|/s\b)", re.IGNORECASE),
     "Recursive file deletion"),
    (re.compile(r"\b(?:rmdir|rd)\b[^\n]*(?:/s\b|-r\b)", re.IGNORECASE),
     "Recursive directory removal"),
    (re.compile(r"\bgit\s+reset\s+--hard\b", re.IGNORECASE),
     "Destructive `git reset --hard` (discards uncommitted work)"),
    (re.compile(r"\bgit\s+clean\s+-[a-zA-Z]*f", re.IGNORECASE),
     "Destructive `git clean -f` (deletes untracked files)"),
    (re.compile(r"\bgit\s+push\b[^\n]*(?:--force\b|-f\b|--force-with-lease\b)", re.IGNORECASE),
     "Force push to git remote"),
    (re.compile(r"\bgit\s+checkout\s+--\s+\.", re.IGNORECASE),
     "Discards all working-tree changes (`git checkout -- .`)"),
    (re.compile(r"\b(?:format\s+[a-z]:|diskpart\b|mkfs\b|dd\s+if=)", re.IGNORECASE),
     "Disk/filesystem formatting command"),
    (re.compile(r"\b(?:shutdown|reboot|restart-computer|stop-computer)\b", re.IGNORECASE),
     "System shutdown/reboot command"),
    (re.compile(r"\b(?:drop\s+database|drop\s+table|truncate\s+table)\b", re.IGNORECASE),
     "Destructive SQL schema/data operation"),
    (re.compile(r"\b(?:reg\s+delete|bcdedit|netsh\s+advfirewall)\b", re.IGNORECASE),
     "Windows system/registry modification"),
    (re.compile(r"\b(?:taskkill\s+/f|stop-process\s+-force)\b", re.IGNORECASE),
     "Force-killing running OS processes"),
)


@dataclass(frozen=True)
class CommandRisk:
    is_destructive: bool
    reason: str = ""
    host_critical: bool = False


def command_guard_enabled() -> bool:
    return env_flag("DARKWING_COMMAND_GUARD", default=True)


def auto_approve_enabled() -> bool:
    return env_flag("DARKWING_AUTO_APPROVE", default=False)


def normalize_permission_mode(raw: str) -> Optional[str]:
    return _MODE_ALIASES.get((raw or "").strip().lower())


def get_permission_mode() -> str:
    """Return active destructive-command policy: ``ask``, ``auto``, or ``deny``."""
    if not command_guard_enabled() or auto_approve_enabled():
        return "auto"
    raw = os.environ.get("DARKWING_PERMISSIONS", "").strip().lower()
    if raw:
        norm = normalize_permission_mode(raw)
        if norm:
            return norm
    return "ask"


def set_permission_mode(mode: str) -> str:
    """Switch active process permission policy (``ask`` | ``auto`` | ``deny``)."""
    norm = normalize_permission_mode(mode)
    if norm is None:
        raise ValueError(f"Unknown permission mode {mode!r}; expected one of: ask, auto, deny")
    os.environ["DARKWING_PERMISSIONS"] = norm
    if norm == "auto":
        os.environ["DARKWING_COMMAND_GUARD"] = "1"
        os.environ["DARKWING_AUTO_APPROVE"] = "1"
    else:
        os.environ["DARKWING_COMMAND_GUARD"] = "1"
        os.environ["DARKWING_AUTO_APPROVE"] = "0"
    return norm


def inspect_command_risk(command: str) -> CommandRisk:
    """Inspect a shell command and return whether it matches a host-critical or destructive pattern."""
    cmd = (command or "").strip()
    if not cmd:
        return CommandRisk(False)
    for rx, reason in _HOST_CRITICAL_PATTERNS:
        if rx.search(cmd):
            return CommandRisk(True, reason, host_critical=True)
    for rx, reason in _DESTRUCTIVE_PATTERNS:
        if rx.search(cmd):
            return CommandRisk(True, reason, host_critical=False)
    return CommandRisk(False)


def authorize_command(
    command: str,
    *,
    confirm_fn: Optional[ApprovalCallback] = None,
) -> tuple[bool, str]:
    """Check destructive guardrails. Returns ``(allowed, reason_if_blocked)``."""
    risk = inspect_command_risk(command)
    if not risk.is_destructive:
        return True, ""
    mode = get_permission_mode()
    if mode == "auto" and not risk.host_critical:
        return True, ""
    # Even when /permissions auto is active, host-critical commands (shutdown/reboot, diskpart/format, bcdedit /set)
    # require explicit confirmation unless DARKWING_COMMAND_GUARD=0 is explicitly set for headless CI.
    if not command_guard_enabled():
        return True, ""
    if mode == "deny":
        return (
            False,
            f"Blocked destructive command ({risk.reason}) by /permissions deny policy. "
            "Switch with `/permissions ask` or `/permissions auto` to allow.",
        )
    if confirm_fn is not None:
        try:
            if bool(confirm_fn(command, risk.reason)):
                return True, ""
        except Exception:
            pass
        return False, f"Blocked by user safety check: {risk.reason}."
    return (
        False,
        f"Blocked destructive command ({risk.reason}) because no interactive approval was granted. "
        "Ask the user to confirm or run with an explicit approval callback.",
    )
