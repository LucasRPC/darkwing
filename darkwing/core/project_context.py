"""Per-project DARKWING.md auto-discovery, KV-safe loading, and smart scaffolding.

Behavior:
- Always auto-loads an existing `DARKWING.md` (or `AGENTS.md` fallback) walking up to
  the git repository root, frozen into the system prompt at session start (KV-safe).
- When `auto_create=True` (interactive CLI / Web UI) and inside a safe, recognizable
  project directory without a `DARKWING.md`, generates a crisp, accurate `DARKWING.md`
  in <15 ms from deterministic workspace inspection. Never pollutes OS roots, Home,
  Desktop, Downloads, or Temp directories.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import subprocess
from typing import Optional

from darkwing.config import env_flag

_MAX_PROJECT_MD_CHARS = 4_000
_MAX_DESIGN_MD_CHARS = 3_000
_PROJECT_MARKERS = (
    ".git",
    "pyproject.toml",
    "setup.py",
    "requirements.txt",
    "package.json",
    "Cargo.toml",
    "go.mod",
    "CMakeLists.txt",
    "Makefile",
    "pom.xml",
)
_CODE_EXTS = frozenset({
    ".py", ".js", ".ts", ".tsx", ".jsx", ".go", ".rs", ".java", ".cs", ".cpp", ".c", ".h",
})
_IGNORE_DIRS = frozenset({
    ".git", ".venv", "venv", "node_modules", "__pycache__", ".pytest_cache",
    ".ruff_cache", ".mypy_cache", ".worktrees", "dist", "build", "target", ".idea", ".vscode",
})


@dataclass(frozen=True)
class ProjectContextResult:
    content: str
    path: Optional[Path]
    created: bool = False
    source: str = "none"
    design_content: str = ""
    design_path: Optional[Path] = None


def auto_init_project_md_enabled() -> bool:
    return env_flag("DARKWING_AUTO_INIT_MD", default=True)


def find_project_root(cwd: str | Path) -> Path:
    """Return git top-level directory if inside a git repo, else resolved ``cwd``."""
    p = Path(cwd).resolve()
    if p.is_file():
        p = p.parent
    try:
        r = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"],
            cwd=p,
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        if r.returncode == 0 and r.stdout.strip():
            return Path(r.stdout.strip()).resolve()
    except Exception:
        pass
    return p


def is_safe_project_dir(path: Path) -> bool:
    """Reject OS roots, user Home, Desktop, Downloads, Documents, AppData, and Temp dirs."""
    p = path.resolve()
    if not p.is_dir():
        return False
    # Drive root (e.g. C:\ or /)
    if p == p.parent:
        return False
    home = Path.home().resolve()
    blocked = {
        home,
        home / "Desktop",
        home / "Downloads",
        home / "Documents",
        home / "AppData",
    }
    if p in blocked:
        return False
    low = str(p).lower().replace("\\", "/")
    if "/appdata/local/temp" in low or low.startswith("/tmp") or low.startswith("/var/tmp"):
        return False
    return True


def is_recognizable_project(root: Path) -> bool:
    """True if ``root`` contains standard project manifests or source files."""
    if not root.is_dir():
        return False
    for marker in _PROJECT_MARKERS:
        if (root / marker).exists():
            return True
    try:
        for entry in root.iterdir():
            if entry.is_file() and entry.suffix.lower() in _CODE_EXTS:
                return True
    except OSError:
        return False
    return False


def _detect_stack(root: Path) -> tuple[list[str], list[str], list[str]]:
    stacks: list[str] = []
    test_cmds: list[str] = []
    lint_cmds: list[str] = []

    if (root / "pyproject.toml").is_file() or (root / "requirements.txt").is_file() or any(root.glob("*.py")):
        stacks.append("Python")
        if (root / ".venv" / "Scripts" / "pytest.exe").is_file():
            test_cmds.append(r".venv\Scripts\pytest -q")
        elif (root / ".venv" / "bin" / "pytest").is_file():
            test_cmds.append(".venv/bin/pytest -q")
        else:
            test_cmds.append("pytest -q")
        lint_cmds.append("ruff check .")

    if (root / "package.json").is_file():
        stacks.append("Node / TypeScript")
        test_cmds.append("npm test")

    if (root / "Cargo.toml").is_file():
        stacks.append("Rust")
        test_cmds.append("cargo test")
        lint_cmds.append("cargo clippy")

    if (root / "go.mod").is_file():
        stacks.append("Go")
        test_cmds.append("go test ./...")

    if not stacks:
        stacks.append("General")
    return stacks, test_cmds, lint_cmds


def _top_level_layout(root: Path, limit: int = 16) -> list[str]:
    items: list[str] = []
    try:
        entries = sorted(root.iterdir(), key=lambda e: (not e.is_dir(), e.name.lower()))
    except OSError:
        return items
    for entry in entries:
        if entry.name in _IGNORE_DIRS or entry.name.startswith(".") and entry.name not in (".env.example", ".github"):
            continue
        suffix = "/" if entry.is_dir() else ""
        items.append(f"- `{entry.name}{suffix}`")
        if len(items) >= limit:
            break
    return items


def generate_darkwing_md(root: Path) -> str:
    """Deterministically scaffold a clean, human-editable ``DARKWING.md`` in <15 ms."""
    name = root.name or "Project"
    stacks, test_cmds, lint_cmds = _detect_stack(root)
    layout = _top_level_layout(root)

    branch = ""
    try:
        r = subprocess.run(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=root, capture_output=True, text=True, timeout=2, check=False)
        if r.returncode == 0 and r.stdout.strip():
            branch = r.stdout.strip()
    except Exception:
        pass

    lines: list[str] = [
        f"# DARKWING.md — {name}",
        "",
        "Project context automatically loaded by Darkwing at session start. Edit freely to teach Darkwing repo-specific rules.",
        "",
        "## Stack & Verification",
        f"- **Stack:** {', '.join(stacks)}",
    ]
    if branch:
        lines.append(f"- **Git branch:** `{branch}`")
    if test_cmds:
        lines.append(f"- **Test command:** `{test_cmds[0]}`")
    if lint_cmds:
        lines.append(f"- **Lint command:** `{lint_cmds[0]}`")

    if layout:
        lines.extend(["", "## Workspace Layout", *layout])

    lines.extend([
        "",
        "## Project Rules & Notes",
        "- Prefer minimal, atomic edits (`patch`) and verify with the test command above before finishing.",
        "- Do not modify existing test assertions unless explicitly requested.",
        "- Add any repo-specific architecture notes, env vars, or gotchas below:",
        "",
    ])
    return "\n".join(lines)


def _load_design_md(root: Path) -> tuple[str, Optional[Path]]:
    """Load optional project-root ``DESIGN.md`` (KV-safe, capped; zero overhead when absent)."""
    for fname in ("DESIGN.md", "Design.md"):
        cand = root / fname
        if cand.is_file():
            try:
                raw = cand.read_text(encoding="utf-8", errors="replace").strip()
                if not raw:
                    return "", None
                if len(raw) > _MAX_DESIGN_MD_CHARS:
                    raw = raw[:_MAX_DESIGN_MD_CHARS] + "\n...[truncated; read full DESIGN.md with read_file]"
                return raw, cand
            except OSError:
                continue
    return "", None


def ensure_project_darkwing_md(
    cwd: str | Path,
    *,
    auto_create: bool = False,
    force_recreate: bool = False,
) -> ProjectContextResult:
    """Load existing ``DARKWING.md`` (or ``AGENTS.md``) + optional ``DESIGN.md``, or scaffold ``DARKWING.md``."""
    root = find_project_root(cwd)
    target = root / "DARKWING.md"
    design_content, design_path = _load_design_md(root)

    if not force_recreate:
        for fname in ("DARKWING.md", "Darkwing.md", "AGENTS.md"):
            cand = root / fname
            if cand.is_file():
                try:
                    raw = cand.read_text(encoding="utf-8", errors="replace").strip()
                    if len(raw) > _MAX_PROJECT_MD_CHARS:
                        raw = raw[:_MAX_PROJECT_MD_CHARS] + "\n...[truncated]"
                    return ProjectContextResult(
                        content=raw,
                        path=cand,
                        created=False,
                        source=fname,
                        design_content=design_content,
                        design_path=design_path,
                    )
                except OSError:
                    continue

    should_create = force_recreate or (
        auto_create and auto_init_project_md_enabled() and is_safe_project_dir(root) and is_recognizable_project(root)
    )
    if not should_create:
        return ProjectContextResult(
            content="",
            path=None,
            created=False,
            source="none",
            design_content=design_content,
            design_path=design_path,
        )

    body = generate_darkwing_md(root)
    try:
        target.write_text(body, encoding="utf-8")
        return ProjectContextResult(
            content=body.strip(),
            path=target,
            created=True,
            source="DARKWING.md",
            design_content=design_content,
            design_path=design_path,
        )
    except OSError:
        return ProjectContextResult(
            content="",
            path=None,
            created=False,
            source="none",
            design_content=design_content,
            design_path=design_path,
        )


def format_project_context_block(res: ProjectContextResult) -> str:
    blocks: list[str] = []
    if res.content:
        label = str(res.path) if res.path else res.source
        blocks.append(f"## Project Instructions ({label})\n{res.content}")
    if res.design_content:
        dlabel = str(res.design_path) if res.design_path else "DESIGN.md"
        blocks.append(f"## Project Design System ({dlabel})\n{res.design_content}")
    return "\n\n".join(blocks)
