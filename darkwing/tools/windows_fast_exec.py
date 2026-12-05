"""Native Windows CreateProcess fast-exec shell path with seamless Git Bash fallback."""

from __future__ import annotations

import os
from pathlib import Path
import re
import shlex
import shutil
import sys
from typing import Optional

from darkwing.config import env_flag

_SHELL_META_RE = re.compile(r"[|&;<>`$*?\n\r{}()\[\]~]")
_ENV_ASSIGN_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
_POWERSHELL_HINT_RE = re.compile(
    r"(?:^\s*(?:powershell|pwsh)(?:\.exe)?\b|\$_\.|\$env:|"
    r"\b(?:Get|Set|New|Remove|Select|Where|ForEach|Format|Out|Test|Resolve|Start|Stop|Invoke)-[A-Z][a-zA-Z]+\b)",
    re.IGNORECASE,
)
_CMD_BUILTIN_RE = re.compile(r"^\s*(?:cmd(?:\.exe)?\s+/c\b|dir\s+/|findstr\b)", re.IGNORECASE)
_FAST_BINARIES = frozenset({
    "python", "python3", "py", "pytest", "ruff", "git", "node", "npm", "npx",
    "cargo", "rustc", "go", "pip", "uv", "curl", "rg", "fd", "where", "whoami",
})


def fast_win_shell_enabled() -> bool:
    return os.name == "nt" and env_flag("DARKWING_FAST_WIN_SHELL", default=True)


def _resolve_fast_executable(name: str) -> Optional[str]:
    low = name.lower()
    if low in ("python", "python3"):
        return sys.executable
    if low == "pytest":
        cand = Path(sys.executable).parent / "pytest.exe"
        if cand.is_file():
            return str(cand)
    if low == "ruff":
        cand = Path(sys.executable).parent / "ruff.exe"
        if cand.is_file():
            return str(cand)
    return shutil.which(name)


def try_parse_fast_command(command: str) -> Optional[list[str]]:
    """Return an argv list if ``command`` can execute natively via CreateProcess, else None."""
    if not fast_win_shell_enabled():
        return None
    raw = (command or "").strip()
    if not raw or _SHELL_META_RE.search(raw):
        return None
    try:
        tokens = shlex.split(raw, posix=True)
    except ValueError:
        return None
    if not tokens:
        return None
    first = tokens[0]
    if _ENV_ASSIGN_RE.match(first):
        return None
    base = Path(first).stem.lower()
    if base not in _FAST_BINARIES:
        return None
    resolved = _resolve_fast_executable(base)
    if not resolved:
        return None
    return [resolved, *tokens[1:]]


def find_git_bash() -> Optional[str]:
    for cand in (
        r"C:\Program Files\Git\bin\bash.exe",
        r"C:\Program Files\Git\usr\bin\bash.exe",
        shutil.which("bash"),
    ):
        if cand and Path(cand).is_file():
            return str(cand)
    return None


def _extract_inner_powershell_cmd(command: str) -> Optional[str]:
    """If command is `powershell [-NoProfile] -Command "..."`, return the unwrapped script safely."""
    m = re.match(
        r"^\s*(?:powershell|pwsh)(?:\.exe)?\s+(?:-(?:NoProfile|NonInteractive|ExecutionPolicy\s+\S+)\s+)*-(?:Command|c)\s+(.+)$",
        command,
        re.IGNORECASE | re.DOTALL,
    )
    if not m:
        return None
    inner = m.group(1).strip()
    if len(inner) >= 2 and inner[0] == '"' and inner[-1] == '"':
        inner = inner[1:-1].replace('\\"', '"')
    elif len(inner) >= 2 and inner[0] == "'" and inner[-1] == "'":
        inner = inner[1:-1]
    return inner


def build_exec_argv(command: str) -> tuple[list[str], bool]:
    """Return ``(argv, used_fast_exec)``.

    Never routes PowerShell commands through Git Bash (which corrupts ``$_`` and ``$env:``!).
    """
    fast = try_parse_fast_command(command)
    if fast is not None:
        return fast, True
    if os.name == "nt":
        # Route PowerShell commands directly to PowerShell so Git Bash never expands `$_` -> `/usr/bin/bash`!
        inner_ps = _extract_inner_powershell_cmd(command)
        if inner_ps is not None:
            return ["powershell", "-NoProfile", "-NonInteractive", "-Command", inner_ps], False
        if _POWERSHELL_HINT_RE.search(command):
            return ["powershell", "-NoProfile", "-NonInteractive", "-Command", command], False
        if _CMD_BUILTIN_RE.search(command):
            return ["cmd", "/c", command], False
        bash = find_git_bash()
        if bash:
            return [bash, "-c", command], False
        return ["powershell", "-NoProfile", "-NonInteractive", "-Command", command], False
    return ["/bin/bash", "-c", command], False
