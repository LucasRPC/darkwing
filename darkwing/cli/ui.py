"""Darkwing terminal workspace, prompt, live activity and turn history."""

from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import time
from typing import Any, Callable, Optional

from rich.cells import cell_len, set_cell_size
from rich.console import Console
from rich.live import Live
from rich.markdown import Markdown
from rich.panel import Panel
from rich.rule import Rule
from rich.segment import Segment
from rich.spinner import Spinner
from rich.syntax import Syntax
from rich.table import Table
from rich.text import Text

from darkwing import __version__
from darkwing.core.receipts import decode_tool_receipt, failed
from darkwing.runtime.stream_resilience import tail_from_parts
from darkwing.runtime.local_qwen import ENGINE_ORDER, ENGINE_SPECS

try:
    from prompt_toolkit import PromptSession
    from prompt_toolkit.completion import Completer, Completion
    from prompt_toolkit.filters import Condition
    from prompt_toolkit.formatted_text import FormattedText, HTML
    from prompt_toolkit.history import FileHistory
    from prompt_toolkit.key_binding import KeyBindings
    from prompt_toolkit.keys import Keys
    from prompt_toolkit.styles import Style as PtkStyle
    _HAS_PTK = True
except ImportError:
    _HAS_PTK = False


_MODELS_COMMANDS = (
    ("/setup", "Configure a model provider."),
    ("/models", "Discover local servers and list saved profiles."),
    ("/connect", "Connect to a provider or URL. Add an optional model name."),
    ("/profile list", "List saved profiles."),
    ("/profile save", "Save the current model under a name."),
    ("/profile use", "Switch to a saved profile."),
    ("/profile delete", "Remove a saved profile."),
    ("/load", "List installed models or load one by name."),
    ("/unload", "Release a managed engine."),
    ("/use", "Switch models or profiles."),
)

_ACTIVITY_COMMANDS = (
    ("/status", "Inspect the model, workspace, GPU and session."),
    ("/thoughts", "Show the last reasoning trace."),
    ("/trace", "Inspect tool results, progress notes and timings."),
    ("/bg", "List, inspect, or kill background jobs (/bg [status|kill <id>])."),
    ("/think auto", "Choose effort for the task."),
    ("/think off", "Request an answer without a reasoning phase."),
    ("/think low", "Request brief reasoning."),
    ("/think high", "Request detailed reasoning."),
    ("/think xhigh", "Use the highest reasoning effort."),
    ("/verbose on", "Print progress notes and each tool step."),
    ("/verbose off", "Summarize tools after each turn."),
    ("/paste", "Attach a clipboard image."),
    ("/image", "Attach a file with /image <path> [prompt]."),
)

_ROUTING_COMMANDS = (
    ("/verify", "Verify the last turn in a fresh context."),
    ("/verify auto on", "Verify edits automatically."),
    ("/verify auto off", "Turn off automatic verification."),
    ("/undo", "Revert the last N turns with /undo [N]."),
    ("/diff", "Inspect uncommitted changes."),
    ("/hybrid on", "Allow hybrid routing to a cloud model."),
    ("/hybrid off", "Use the primary model only."),
    ("/local on", "Restrict model routing to local endpoints."),
    ("/local off", "Release the session routing restriction."),
    ("/web on", "Enable web fetching."),
    ("/web off", "Disable web fetching."),
    ("/permissions", "Show destructive command policy (ask | auto | deny)."),
    ("/permissions ask", "Prompt before destructive shell commands (default)."),
    ("/permissions auto", "Auto-approve destructive commands (add --save to persist)."),
    ("/permissions deny", "Block destructive shell commands without prompting."),
)

_WORKSPACE_COMMANDS = (
    ("/init", "Create project instructions. Add --force to refresh."),
    ("/sharpen", "Rewrite a prompt or toggle automatic rewriting."),
    ("/compress", "Compact earlier messages."),
    ("/refine", "Analyze recent traces or export examples."),
    ("/model", "Show or change the model and endpoint."),
    ("/memory", "Read persistent notes."),
    ("/skills", "List available skills."),
    ("/skill", "Run a task with an installed skill: /skill <name> <task>."),
    ("/learn", "Save a lesson from this session."),
    ("/resume", "Search sessions, or use last, row, ID or title."),
    ("/export", "Save the transcript as Markdown."),
    ("/new", "Start a new session."),
    ("/clear", "Redraw the workspace header."),
    ("/help", "Show this reference."),
    ("/exit", "Close Darkwing."),
)

SLASH_COMMANDS = _MODELS_COMMANDS + _ACTIVITY_COMMANDS + _ROUTING_COMMANDS + _WORKSPACE_COMMANDS
_EXACT_SLASH_COMMANDS = frozenset(cmd.lower() for cmd, _ in SLASH_COMMANDS) | frozenset(
    cmd.split()[0].lower() for cmd, _ in SLASH_COMMANDS
) | frozenset({"/quit", "/perm", "/qwen", "/qwen4", "/strata", "/glimmer", "/muse"})
_SLASH_NEEDS_ARG = frozenset({"/skill", "/image", "/connect", "/use", "/profile use", "/profile save", "/profile delete"})


def match_slash_commands(prefix: str, *, limit: int = 5) -> list[tuple[str, str]]:
    """Return top matching ``(command, description)`` pairs for a live ``/...`` draft."""
    s = (prefix or "").strip()
    if not s.startswith("/"):
        return []
    needle = s.lower()
    starts = [(cmd, desc) for cmd, desc in SLASH_COMMANDS if cmd.lower().startswith(needle)]
    if len(starts) < limit:
        seen = {c for c, _ in starts}
        contains = [
            (cmd, desc)
            for cmd, desc in SLASH_COMMANDS
            if cmd not in seen and (needle in cmd.lower() or (len(needle) >= 2 and needle[1:] in desc.lower()))
        ]
        starts.extend(contains)
    return starts[:limit]


def resolve_slash_prefix(raw: str) -> Optional[str]:
    """Expand an unambiguous slash-command prefix (e.g. ``/lear`` -> ``/learn``) when not already exact."""
    s = (raw or "").strip()
    if not s.startswith("/") or len(s) < 2:
        return None
    low = s.lower()
    head = low.split()[0]
    if low in _EXACT_SLASH_COMMANDS or (" " in low and head in _EXACT_SLASH_COMMANDS):
        return None
    matches = [cmd for cmd, _ in SLASH_COMMANDS if cmd.lower().startswith(low)]
    if len(matches) == 1:
        return matches[0]
    # Also handle unique base-command prefix (e.g. `/verb` -> `/verbose`, `/verb on` -> `/verbose on`, `/lear topic` -> `/learn topic`)
    if matches and " " not in low:
        bases = {m.split()[0] for m in matches}
        if len(bases) == 1:
            return next(iter(bases))
    if " " in s:
        first, rest = s.split(None, 1)
        head_matches = {cmd.split()[0] for cmd, _ in SLASH_COMMANDS if cmd.split()[0].lower().startswith(first.lower())}
        if len(head_matches) == 1:
            return f"{next(iter(head_matches))} {rest}"
    return None

_TOOL_ICONS = {
    "write_file": ("+", "#5eead4"),
    "patch": ("~", "#5eead4"),
    "terminal": ("$", "#fbbf24"),
    "code_mode": (">", "#fbbf24"),
    "process_manage": ("$", "#fbbf24"),
}

_SKIP_DIRS = frozenset({
    ".git", ".venv", "venv", "node_modules", "__pycache__", ".pytest_cache",
    ".ruff_cache", ".mypy_cache", "dist", "build", ".next", "target", ".darkwing",
    "AppData", "Application Data", "Local Settings", "Contacts", "Searches",
    "Music", "Pictures", "Videos", "Downloads", "OneDrive", "models", "cuda",
})

_MENTION_RE = re.compile(r"(?:^|\s)@([A-Za-z0-9_./\\-]{1,160})$")
_PASTE_PILL_RE = re.compile(r"\[Pasted text #(\d+) \+\d+ (?:lines?|chars)\]")
PASTE_COLLAPSE_MIN_CHARS = 200
PASTE_COLLAPSE_MIN_LINES = 4
PASTE_COALESCE_WINDOW_S = 0.25


class PasteStore:
    """Collapse long/multiline clipboard pastes into sleek `[Pasted text #N +M lines]` pills and expand on submit.

    Safety invariants:
    - Exact pill-label matching (`pill -> text`): altered line/char counts never match.
    - Scoped to the active prompt/draft (`clear()` / `discard_pill()` / `prune_unreferenced()`):
      deleted pills and previous-session history pills can never expand to stale or unrelated clipboard data.
    - Raw chunks are joined before CRLF normalization so split `\\r` + `\\n` chunks never create phantom blank lines.
    - Immutable pill entries until submit so editor Undo restores the exact earlier chunk.
    """

    def __init__(
        self,
        *,
        min_chars: int = PASTE_COLLAPSE_MIN_CHARS,
        min_lines: int = PASTE_COLLAPSE_MIN_LINES,
        coalesce_window_s: float = PASTE_COALESCE_WINDOW_S,
        max_blocks: int = 64,
    ) -> None:
        self.min_chars = min_chars
        self.min_lines = min_lines
        self.coalesce_window_s = coalesce_window_s
        self.max_blocks = max_blocks
        self._next_id = 1
        self._pills: dict[str, str] = {}       # exact pill label -> normalized text
        self._raw_by_id: dict[int, str] = {}   # block_id -> raw (pre-CRLF-norm) text for chunk coalescing
        self._last_ts = 0.0
        self._last_block_id: Optional[int] = None
        self._last_pill = ""
        self._last_inline_raw = ""
        self._last_inline_norm = ""

    @staticmethod
    def _normalize(raw: str) -> str:
        return (raw or "").replace("\r\n", "\n").replace("\r", "\n")

    @staticmethod
    def format_pill(block_id: int, text: str) -> str:
        n_lines = text.count("\n") + 1
        if n_lines >= 2:
            return f"[Pasted text #{block_id} +{n_lines} lines]"
        return f"[Pasted text #{block_id} +{len(text)} chars]"

    def _should_collapse(self, text: str) -> bool:
        return len(text) >= self.min_chars or (text.count("\n") + 1) >= self.min_lines

    def _alloc(self, raw_text: str) -> tuple[int, str, str]:
        bid = self._next_id
        self._next_id += 1
        norm = self._normalize(raw_text)
        pill = self.format_pill(bid, norm)
        self._raw_by_id[bid] = raw_text
        self._pills[pill] = norm
        return bid, pill, norm

    def record_paste(
        self,
        raw_text: str,
        *,
        before_cursor: str = "",
        now: Optional[float] = None,
    ) -> tuple[int, str, Optional[int], bool]:
        """Register a pasted chunk and return `(delete_before_cursor, insert_text, block_id, collapsed)`.

        Coalesces consecutive rapid chunks (e.g. Windows ConPTY 1024-char splits) into one pill.
        """
        if not raw_text:
            return 0, "", None, False
        ts = time.monotonic() if now is None else now
        within_window = self._last_ts > 0.0 and (ts - self._last_ts) <= self.coalesce_window_s

        # Case 1: Continuation chunk immediately following an existing collapsed pill
        if (
            within_window
            and self._last_block_id is not None
            and self._last_pill
            and before_cursor.endswith(self._last_pill)
            and self._last_block_id in self._raw_by_id
            and self._last_pill in self._pills
        ):
            bid = self._last_block_id
            old_pill = self._last_pill
            merged_raw = self._raw_by_id[bid] + raw_text
            merged_norm = self._normalize(merged_raw)
            new_pill = self.format_pill(bid, merged_norm)
            self._raw_by_id[bid] = merged_raw
            # Keep old_pill entry immutable until submit/prune so Undo still expands the earlier chunk accurately
            self._pills[new_pill] = merged_norm
            self._last_pill = new_pill
            self._last_inline_raw = ""
            self._last_inline_norm = ""
            self._last_ts = ts
            return len(old_pill), new_pill, bid, True

        # Case 2: Rapid continuation chunk following an inline chunk
        if within_window and self._last_inline_norm and before_cursor.endswith(self._last_inline_norm):
            prev_norm = self._last_inline_norm
            merged_raw = self._last_inline_raw + raw_text
            merged_norm = self._normalize(merged_raw)
            if self._should_collapse(merged_norm):
                bid, pill, _ = self._alloc(merged_raw)
                self._last_block_id = bid
                self._last_pill = pill
                self._last_inline_raw = ""
                self._last_inline_norm = ""
                self._last_ts = ts
                return len(prev_norm), pill, bid, True
            self._last_inline_raw = merged_raw
            self._last_inline_norm = merged_norm
            self._last_ts = ts
            return len(prev_norm), merged_norm, None, False

        # Fresh paste
        norm = self._normalize(raw_text)
        if self._should_collapse(norm) and len(self._pills) < self.max_blocks:
            bid, pill, _ = self._alloc(raw_text)
            self._last_block_id = bid
            self._last_pill = pill
            self._last_inline_raw = ""
            self._last_inline_norm = ""
            self._last_ts = ts
            return 0, pill, bid, True

        self._last_block_id = None
        self._last_pill = ""
        self._last_inline_raw = raw_text
        self._last_inline_norm = norm
        self._last_ts = ts
        return 0, norm, None, False

    def trailing_pill(self, before_cursor: str) -> Optional[str]:
        """Return the trailing active paste pill immediately before the cursor, if any."""
        if not before_cursor or not before_cursor.endswith("]"):
            return None
        idx = before_cursor.rfind("[Pasted text #")
        if idx < 0:
            return None
        cand = before_cursor[idx:]
        return cand if cand in self._pills else None

    def discard_pill(self, pill: str) -> None:
        """Invalidate a deleted pill so re-typing it later can never resurrect deleted clipboard contents."""
        self._pills.pop(pill, None)
        if pill == self._last_pill:
            self._last_pill = ""
            self._last_block_id = None

    def clear(self) -> None:
        """Clear all active prompt paste blocks (called on submit / Esc clear / Ctrl+U)."""
        self._pills.clear()
        self._raw_by_id.clear()
        self._last_block_id = None
        self._last_pill = ""
        self._last_inline_raw = ""
        self._last_inline_norm = ""

    def get_pill_text(self, pill: str) -> Optional[str]:
        return self._pills.get(pill)

    def expand(self, text: str, *, clear_after: bool = False) -> str:
        """Replace active exact `[Pasted text #N ...]` pills with their verbatim text (single-pass)."""
        if not text or "[Pasted text #" not in text or not self._pills:
            if clear_after:
                self.clear()
            return text

        def _repl(m: re.Match[str]) -> str:
            token = m.group(0)
            val = self._pills.get(token)
            return val if val is not None else token

        out = _PASTE_PILL_RE.sub(_repl, text)
        if clear_after:
            self.clear()
        return out


def _create_fast_ptk_input() -> Any:
    """On legacy Windows ConHost (without VT100 input), treat >=16-char bursts as BracketedPaste too."""
    if not _HAS_PTK or os.name != "nt" or not sys.stdin.isatty():
        return None
    try:
        from prompt_toolkit.input.win32 import ConsoleInputReader, Win32Input
    except Exception:
        return None

    class _FastWin32Input(Win32Input):
        def __init__(self) -> None:
            super().__init__()
            if isinstance(self.console_input_reader, ConsoleInputReader):
                orig = self.console_input_reader._is_paste

                def _burst_is_paste(keys: list[Any]) -> bool:
                    if orig(keys):
                        return True
                    text_count = sum(1 for k in keys if not isinstance(k.key, Keys))
                    return text_count >= 16

                self.console_input_reader._is_paste = _burst_is_paste  # type: ignore[method-assign]

    try:
        return _FastWin32Input()
    except Exception:
        return None


def _list_workspace_files(cwd: str, limit: int = 500, max_depth: int = 4, budget_s: float = 0.08) -> list[str]:
    root = Path(cwd)
    if not root.is_dir():
        return []
    out: list[str] = []
    deadline = time.monotonic() + budget_s
    root_parts = len(root.parts)
    for dirpath, dirnames, filenames in os.walk(root):
        if time.monotonic() > deadline:
            break
        cur_p = Path(dirpath)
        depth = len(cur_p.parts) - root_parts
        if depth >= max_depth:
            dirnames[:] = []
        else:
            dirnames[:] = sorted(d for d in dirnames if d not in _SKIP_DIRS and not d.startswith("."))
        rel_dir = cur_p.relative_to(root)
        for fn in sorted(filenames):
            if fn.endswith((".pyc", ".pyo", ".exe", ".dll", ".pdb", ".bin", ".gguf")):
                continue
            rel = (rel_dir / fn).as_posix() if str(rel_dir) != "." else fn
            out.append(rel)
            if len(out) >= limit:
                return out
    return out


if _HAS_PTK:
    class _DarkwingCompleter(Completer):
        """Dual-mode fuzzy completer: `/` slash commands and `@path` workspace file mentions."""

        def __init__(self, cwd_getter: Callable[[], str]) -> None:
            self._cwd_getter = cwd_getter
            self._cache_cwd = ""
            self._cache_ts = 0.0
            self._cache_files: list[str] = []

        def _files(self) -> list[str]:
            cwd = self._cwd_getter()
            now = time.monotonic()
            if cwd != self._cache_cwd or (now - self._cache_ts) > 30.0:
                self._cache_cwd = cwd
                self._cache_ts = now
                self._cache_files = _list_workspace_files(cwd)
            return self._cache_files

        def get_completions(self, document, complete_event):
            before = document.text_before_cursor
            stripped = before.lstrip()
            if stripped.startswith("/") and before == stripped:
                low = stripped.lower()
                # Prefix matches first, then substring fuzzy matches
                seen: set[str] = set()
                for cmd, desc in SLASH_COMMANDS:
                    if cmd.lower().startswith(low):
                        seen.add(cmd)
                        yield Completion(cmd, start_position=-len(stripped), display=cmd, display_meta=desc)
                if len(low) > 1:
                    needle = low[1:]
                    for cmd, desc in SLASH_COMMANDS:
                        if cmd not in seen and (needle in cmd.lower() or needle in desc.lower()):
                            yield Completion(cmd, start_position=-len(stripped), display=cmd, display_meta=desc)
                return

            m = _MENTION_RE.search(before)
            if m:
                frag = m.group(1).replace("\\", "/").lower()
                matches = [f for f in self._files() if frag in f.lower()]
                matches.sort(key=lambda p: (not p.lower().startswith(frag), len(p)))
                for rel in matches[:20]:
                    yield Completion(
                        rel,
                        start_position=-len(m.group(1)),
                        display=f"@{rel}",
                        display_meta="workspace file",
                    )


def _in_git_repo(cwd: str) -> bool:
    p = Path(cwd).resolve()
    for cand in (p, *p.parents):
        if (cand / ".git").exists():
            return True
    return False


def _git_info(cwd: str) -> tuple[str, int]:
    """Return `(branch, dirty_file_count)` quickly without blocking."""
    if not _in_git_repo(cwd):
        return "", 0
    branch, files = _git_status(cwd)
    return branch, len(files)


def _git_status(cwd: str) -> tuple[str, dict[str, str]]:
    # NUL delimiters keep spaces, unicode, embedded newlines and rename pairs intact.
    try:
        result = subprocess.run(
            ["git", "--no-optional-locks", "status", "--porcelain=v1", "-bz", "--untracked-files=normal"],
            cwd=cwd, capture_output=True, timeout=1.0, check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return "", {}
    records = iter(result.stdout.decode("utf-8", "replace").split("\0"))
    header = next(records, "").removeprefix("## ")
    branch = header.partition("...")[0].removeprefix("No commits yet on ")
    files = {}
    for record in records:
        if len(record) >= 4:
            files[record[3:]] = record[:2]
            if "R" in record[:2] or "C" in record[:2]:
                next(records, None)
    return branch, files


def git_dirty_snapshot(cwd: str) -> dict[str, str]:
    """Snapshot Git status codes per path for the post-turn change list."""
    return _git_status(cwd)[1] if _in_git_repo(cwd) else {}


def _gpu_metrics() -> Optional[dict[str, Any]]:
    try:
        r = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,memory.total,temperature.gpu,power.draw",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=1.5,
            check=False,
        )
        if r.returncode == 0 and r.stdout.strip():
            parts = [p.strip() for p in r.stdout.strip().splitlines()[0].split(",")]
            if len(parts) >= 3:
                used = int(float(parts[0]))
                total = max(1, int(float(parts[1])))
                temp = int(float(parts[2]))
                power = float(parts[3]) if len(parts) >= 4 and parts[3] not in ("", "[N/A]") else 0.0
                return {
                    "used_mib": used,
                    "total_mib": total,
                    "temp_c": temp,
                    "power_w": power,
                    "pct": round(100.0 * used / total, 1),
                }
    except Exception:
        pass
    return None


def _gpu_brief() -> str:
    g = _gpu_metrics()
    if not g:
        return ""
    return f"{g['used_mib']/1024:.1f}/{g['total_mib']/1024:.0f} GB ({g['temp_c']}°C)"


def _fuel_bar_parts(pct: float, width: int = 10) -> tuple[str, str, str]:
    """Return `(filled_str, empty_str, accent_color)` for a crisp two-tone gauge."""
    clamped = max(0.0, min(100.0, float(pct)))
    filled_n = int(round((clamped / 100.0) * width))
    color = "#f87171" if clamped >= 80.0 else ("#fbbf24" if clamped >= 58.0 else "#38bdf8")
    return "█" * filled_n, "░" * (width - filled_n), color


def _fuel_bar(pct: float, width: int = 10) -> tuple[str, str]:
    """Return `(bar_str, rich_color)` for a 0..100 gauge."""
    filled, empty, color = _fuel_bar_parts(pct, width=width)
    return filled + empty, color


class _LiveTail:
    """Keep the composer on screen when Markdown or tool rows wrap past the viewport."""

    def __init__(self, grid: Table):
        self.grid = grid

    def __rich_console__(self, console, options):
        lines = list(Segment.split_lines(console.render(self.grid, options)))
        for line in lines[-max(1, options.size.height - 1):]:
            yield from line
            yield Segment.line()


class DarkwingUI:
    """Cohesive, high-signal 'Flight Deck' terminal cockpit for standalone Darkwing."""

    def __init__(
        self,
        *,
        history_path: Path,
        verbose_tools: bool = False,
        cwd_getter: Optional[Callable[[], str]] = None,
        on_toggle_think: Optional[Callable[[], str]] = None,
        on_toggle_verbose: Optional[Callable[[], str]] = None,
        on_inspect_trace: Optional[Callable[[], None]] = None,
        on_clear_screen: Optional[Callable[[], None]] = None,
        on_paste_image: Optional[Callable[[], Optional[Path]]] = None,
        on_paste_text: Optional[Callable[[], Optional[str]]] = None,
    ) -> None:
        self.console = Console(highlight=False)
        self.history_path = history_path
        self.verbose_tools = verbose_tools
        self._cwd_getter = cwd_getter or os.getcwd
        self._on_toggle_think = on_toggle_think
        self._on_toggle_verbose = on_toggle_verbose
        self._on_inspect_trace = on_inspect_trace
        self._on_clear_screen = on_clear_screen
        self._on_paste_image = on_paste_image
        self._on_paste_text = on_paste_text

        self._live_lock = threading.RLock()
        self._live: Optional[Live] = None
        self._stream_buf: list[str] = []
        self._reasoning_buf: list[str] = []
        self._last_progress_note: str = ""
        self._tool_steps: list[dict[str, Any]] = []
        self._checklist_items: list[dict[str, str]] = []
        self._bg_jobs_getter: Optional[Callable[[], list[dict[str, Any]]]] = None
        self._next_result = 0
        self._turn_start: float = 0.0
        self._first_tok_ts: float = 0.0
        self._stream_active_s: float = 0.0
        self._stream_seg_start: float = 0.0
        self._last_tok_ts: float = 0.0
        self._usage_decode_s: float = 0.0
        self._usage_decode_tokens: int = 0
        self._stream_chars: int = 0
        self._reasoning_chars: int = 0
        self._phase: str = "idle"  # reason | tools | write | idle
        self._live_kind: str = ""  # "" | "activity" | "stream"
        self._last_status_label: str = "Working..."
        self._last_stream_render_ts: float = 0.0
        self._last_reason_render_ts: float = 0.0
        self._preview = ""
        self._preview_index = 0
        self._preview_clipped = False

        # Pending composer image attachments (Alt+V / Ctrl+V) & live type-ahead queue state
        self.pending_images: list[Path] = []
        self.paste_store = PasteStore()
        self._typeahead_enabled = False
        self._typeahead_draft: str = ""
        self._typeahead_queued: list[str] = []
        self._typeahead_images: int = 0
        self._typeahead_notice: tuple[str, float] = ("", 0.0)

        # Retained X-ray archives from the most recent turn (for /thoughts, /trace, Ctrl+O)
        self.last_reasoning: str = ""
        self.last_tool_steps: list[dict[str, Any]] = []
        self.last_turn_meta: dict[str, Any] = {}
        self._flash_notice: tuple[str, float] = ("", 0.0)

        self._ptk_session = None
        if _HAS_PTK and sys.stdin.isatty() and sys.stdout.isatty():
            style = PtkStyle.from_dict({
                "": "bg:#19212c #e2e8f0",
                "placeholder": "#8896a9",
                "prompt.edge": "bold #5eead4",
                "prompt.arrow": "bold #e2e8f0",
                "bottom-toolbar": "bg:default #94a3b8",
                "bottom-toolbar.key": "bold #f1f5f9",
                "bottom-toolbar.q4": "bold #38bdf8",
                "bottom-toolbar.ok": "bold #4ade80",
                "bottom-toolbar.flash": "bold #c084fc",
                "bottom-toolbar.warn": "bold #fbbf24",
                "bottom-toolbar.off": "#f87171",
                "bottom-toolbar.dim": "#94a3b8",
                "completion-menu.completion": "bg:#0f172a #e2e8f0",
                "completion-menu.completion.current": "bg:#0284c7 #ffffff bold",
                "completion-menu.meta.completion": "bg:#090f1d #94a3b8",
                "completion-menu.meta.completion.current": "bg:#0369a1 #e0f2fe",
            })
            kb = self._build_keybindings()
            ptk_input = _create_fast_ptk_input()
            session_kwargs: dict[str, Any] = {
                "history": FileHistory(str(history_path)),
                "completer": _DarkwingCompleter(self._cwd_getter),
                "complete_while_typing": True,
                "key_bindings": kb,
                "style": style,
            }
            if ptk_input is not None:
                session_kwargs["input"] = ptk_input
            self._ptk_session = PromptSession(**session_kwargs)

    def get_prompt_history(self, limit: int = 200) -> list[str]:
        """Return chronological (oldest -> newest) prompt history for live composer Up/Down recall."""
        items: list[str] = []
        if self._ptk_session is not None:
            try:
                hist = self._ptk_session.history
                loaded = list(hist.get_strings())
                if not loaded:
                    loaded = list(reversed(list(hist.load_history_strings())))
                items = loaded
            except Exception:
                items = []
        if not items and self.history_path and self.history_path.exists():
            try:
                if _HAS_PTK:
                    items = list(reversed(list(FileHistory(str(self.history_path)).load_history_strings())))
            except Exception:
                items = []
        dedup: list[str] = []
        for s in items:
            s_clean = str(s).strip()
            if not s_clean:
                continue
            if not dedup or dedup[-1] != s_clean:
                dedup.append(s_clean)
        return dedup[-limit:]

    def record_prompt_history(self, text: str) -> None:
        """Persist a prompt submitted in the live composer so idle and in-turn Up/Down both recall it."""
        clean = (text or "").strip()
        if not clean:
            return
        try:
            existing = self.get_prompt_history(limit=1)
            if existing and existing[-1] == clean:
                return
            if self._ptk_session is not None:
                self._ptk_session.history.append_string(clean)
            elif _HAS_PTK and self.history_path:
                FileHistory(str(self.history_path)).append_string(clean)
        except Exception:
            pass

    def attach_pending_image(self, img_path: Path) -> int:
        p = Path(img_path)
        self.pending_images.append(p)
        return len(self.pending_images)

    def clear_pending_images(self) -> int:
        n = len(self.pending_images)
        self.pending_images.clear()
        return n

    def pop_pending_images(self) -> list[str]:
        out = [str(p) for p in self.pending_images]
        self.pending_images.clear()
        return out

    def expand_pasted_blocks(self, text: str, *, clear_after: bool = False) -> str:
        return self.paste_store.expand(text, clear_after=clear_after)

    def _insert_pasted_text(self, event: Any, raw_text: str) -> None:
        buf = event.current_buffer
        before = buf.document.text_before_cursor
        del_n, ins_txt, bid, collapsed = self.paste_store.record_paste(raw_text, before_cursor=before)
        if del_n > 0:
            buf.delete_before_cursor(count=del_n)
        if ins_txt:
            buf.insert_text(ins_txt)
        if collapsed and bid is not None:
            full = self.paste_store.get_pill_text(ins_txt) or ""
            n_lines = full.count("\n") + 1
            self._flash_notice = (
                f"Pasted #{bid} ({n_lines} lines, {len(full):,} chars) · expands on Enter · Backspace removes",
                time.monotonic() + 4.0,
            )
        event.app.invalidate()

    def _build_keybindings(self) -> Any:
        kb = KeyBindings()

        @kb.add("c-j")
        @kb.add("escape", "enter")
        def _newline(event) -> None:
            event.current_buffer.insert_text("\n")

        def _should_accept_completion_on_enter() -> bool:
            try:
                from prompt_toolkit.application.current import get_app
                buf = get_app().current_buffer
                st = buf.complete_state
                if st is not None and st.current_completion is not None:
                    return True
                txt = buf.text.strip()
                if txt.startswith("/"):
                    if st is not None and st.completions and txt.lower() not in _EXACT_SLASH_COMMANDS:
                        return True
                    if resolve_slash_prefix(txt) is not None:
                        return True
                return False
            except Exception:
                return False

        @kb.add("enter", filter=Condition(_should_accept_completion_on_enter))
        def _enter_accept_completion(event) -> None:
            buf = event.current_buffer
            st = buf.complete_state
            raw_txt = buf.text.strip()
            if st is not None and st.current_completion is not None:
                comp = st.current_completion
                buf.apply_completion(comp)
                new_txt = buf.text.strip()
                if raw_txt.startswith("/"):
                    if new_txt.lower() in _SLASH_NEEDS_ARG:
                        buf.insert_text(" ")
                    else:
                        buf.validate_and_handle()
                return
            if raw_txt.startswith("/"):
                resolved = resolve_slash_prefix(raw_txt)
                if resolved is not None:
                    buf.text = resolved
                    buf.cursor_position = len(resolved)
                    buf.cancel_completion()
                    if resolved.lower() in _SLASH_NEEDS_ARG:
                        buf.insert_text(" ")
                    else:
                        buf.validate_and_handle()
                    return
                if st is not None and st.completions:
                    comp = st.completions[0]
                    buf.apply_completion(comp)
                    new_txt = buf.text.strip()
                    if new_txt.lower() in _SLASH_NEEDS_ARG:
                        buf.insert_text(" ")
                    else:
                        buf.validate_and_handle()
                    return
            buf.validate_and_handle()

        @kb.add(Keys.BracketedPaste)
        def _bracketed_paste(event) -> None:
            data = getattr(event, "data", "") or ""
            if data:
                self._insert_pasted_text(event, data)

        def _has_trailing_paste_pill() -> bool:
            try:
                from prompt_toolkit.application.current import get_app
                buf = get_app().current_buffer
                if buf.selection_state is not None:
                    return False
                return self.paste_store.trailing_pill(buf.document.text_before_cursor) is not None
            except Exception:
                return False

        @kb.add("c-h", filter=Condition(_has_trailing_paste_pill))
        def _delete_trailing_paste_pill(event) -> None:
            buf = event.current_buffer
            pill = self.paste_store.trailing_pill(buf.document.text_before_cursor)
            if pill:
                buf.delete_before_cursor(count=len(pill))
                # Only invalidate the pill if no other copy remains in the buffer
                if pill not in buf.text:
                    self.paste_store.discard_pill(pill)
                event.app.invalidate()

        @kb.add("c-t")
        def _toggle_think(event) -> None:
            if self._on_toggle_think is not None:
                msg = self._on_toggle_think()
                self._flash_notice = (msg, time.monotonic() + 3.5)
                event.app.invalidate()

        @kb.add("f2")
        @kb.add("escape", "l")
        def _toggle_verbose(event) -> None:
            if self._on_toggle_verbose is not None:
                msg = self._on_toggle_verbose()
                self._flash_notice = (msg, time.monotonic() + 3.5)
                event.app.invalidate()

        def _try_attach_clipboard_image(event, *, fallback_text: bool) -> None:
            img_path = self._on_paste_image() if self._on_paste_image is not None else None
            if img_path is not None:
                cnt = self.attach_pending_image(img_path)
                self._flash_notice = (
                    f"Attached {img_path.name} ({cnt} img) · Enter to send · Alt+X clear",
                    time.monotonic() + 5.0,
                )
                event.app.invalidate()
                return
            if fallback_text:
                txt = self._on_paste_text() if self._on_paste_text is not None else None
                if not txt:
                    try:
                        txt = event.app.clipboard.get_data().text
                    except Exception:
                        txt = None
                if txt:
                    self._insert_pasted_text(event, txt)
                    return
            self._flash_notice = (
                "No image on clipboard (take a screenshot with Win+Shift+S, then press Alt+V)",
                time.monotonic() + 4.0,
            )
            event.app.invalidate()

        @kb.add("escape", "v")
        @kb.add("escape", "V")
        def _paste_image_alt_v(event) -> None:
            _try_attach_clipboard_image(event, fallback_text=False)

        @kb.add("c-v")
        def _smart_paste_ctrl_v(event) -> None:
            _try_attach_clipboard_image(event, fallback_text=True)

        @kb.add("escape", "x")
        @kb.add("escape", "X")
        def _clear_images(event) -> None:
            n = self.clear_pending_images()
            msg = f"Cleared {n} attached image{'s' if n != 1 else ''}" if n else "No attached images"
            self._flash_notice = (msg, time.monotonic() + 3.0)
            event.app.invalidate()

        @kb.add("c-o")
        def _inspect_last(event) -> None:
            if self._on_inspect_trace is not None:
                from prompt_toolkit.application import run_in_terminal
                run_in_terminal(self._on_inspect_trace)

        @kb.add("c-l")
        def _clear(event) -> None:
            if self._on_clear_screen is not None:
                from prompt_toolkit.application import run_in_terminal
                run_in_terminal(self._on_clear_screen)

        return kb

    def render_banner(
        self,
        *,
        model: str,
        cwd: str,
        qwen_state: str = "off",
        engine_statuses: Optional[dict[str, dict[str, Any]]] = None,
        active_engine: Optional[str] = None,
        project_md: Optional[Path] = None,
        project_md_created: bool = False,
        skills_count: int = 0,
        ctx_limit: int = 131072,
        max_output_tokens: int = 12288,
        thinking_on: bool = False,
        thinking_effort: Optional[str] = None,
        hybrid_on: bool = False,
        web_on: bool = False,
        local_only: bool = False,
        managed_engines_available: bool = True,
        engine_catalog: Optional[list[dict[str, Any]]] = None,
    ) -> None:
        branch, dirty = _git_info(cwd)
        width = min(78, self.console.width)
        room = max(8, width - 6)
        accent, ink, muted = "#5eead4", "#e2e8f0", "#94a3b8"
        header = Text(">_  ", style=f"bold {accent}")
        header.append("DARKWING", style=f"bold {ink}")
        header.append(f"  v{__version__}", style=muted)
        if room > 38:
            header.append("Flight Deck".rjust(room - header.cell_len), style=muted)
        header.truncate(room)
        body = Text()
        body.append_text(header)
        body.append("\n")

        def row(label: str, value: str, *, end: bool = False, style: str = ink) -> None:
            size = max(4, room - 11)
            text = Text(" ".join(value.split()), style=style)
            if end and text.cell_len > size:
                text = Text("…" + set_cell_size(text.plain[::-1], size - 1).rstrip()[::-1], style=style)
            text.truncate(size, overflow="ellipsis")
            body.append(f"\n{label:<11}", style=muted)
            body.append_text(text)

        effort = (thinking_effort or ("high" if thinking_on else "auto")).lower()
        limits = f"{ctx_limit // 1024}K ctx" if ctx_limit % 1024 == 0 else f"{ctx_limit:,} ctx"
        row("Model", model, style=f"bold {ink}")
        home = str(Path.home())
        folder = "~" + cwd[len(home):] if cwd.startswith(home + os.sep) else cwd
        row("Workspace", folder, end=True)
        if branch:
            row("Branch", branch + (f"  +{dirty}" if dirty else ""), style=accent)
        access = "LOCAL-ONLY" if local_only else "HYBRID" if hybrid_on else "standard"
        if web_on:
            access += " + WEB"
        row("Mode", f"{access}   ·   {effort} reasoning   ·   {limits}", style=accent)
        if project_md_created:
            row("Project", "Created DARKWING.md", style=muted)
        self.console.print()
        self.console.print(Panel(body, width=width, padding=(0, 2), border_style="#475569"))
        rail = Text("  ")
        for key, meaning in [("/resume", "sessions"), ("/models", "switch"), ("@file", "attach"),
                             ("/help", "commands"), ("/status", "details")]:
            if rail.cell_len + len(key) + len(meaning) + 1 > self.console.width:
                break
            rail.append(key, style=accent)
            rail.append(f" {meaning}   ", style=muted)
        rail.rstrip()
        self.console.print(rail)
        self.console.print()

    def prompt_user(
        self,
        toolbar_fn: Callable[[], Any],
        *,
        default: str = "",
        refresh_interval: Optional[float] = None,
    ) -> str:
        if self._ptk_session is not None:
            def _prompt_msg():
                images = f" [{len(self.pending_images)} img]" if self.pending_images else ""
                return HTML(f"<prompt.edge>  ›{images}  </prompt.edge>")

            if not default or "[Pasted text #" not in default:
                self.paste_store.clear()
            rule_w = max(12, self.console.width - 1)
            self.console.print(Text("─" * rule_w, style="#334155"))
            prompt_kw: dict[str, Any] = {
                "placeholder": "Ask anything, @file for context, / for commands",
                "bottom_toolbar": toolbar_fn,
                "default": default,
            }
            if refresh_interval is not None and refresh_interval > 0:
                prompt_kw["refresh_interval"] = float(refresh_interval)
            raw = self._ptk_session.prompt(_prompt_msg, **prompt_kw)
            return self.expand_pasted_blocks(raw, clear_after=True)
        return input("  >  ")

    def build_toolbar(
        self,
        *,
        model: str,
        qwen_ready: bool = False,
        active_engine: Optional[str] = None,
        last_ctx_tokens: int = 0,
        ctx_limit: int = 131072,
        sharpen_on: bool = False,
        web_on: bool = False,
        thinking_on: bool = False,
        thinking_effort: Optional[str] = None,
        hybrid_on: bool = False,
        local_only: bool = False,
        undo_depth: int = 0,
        bg_running: int = 0,
        bg_ready: int = 0,
        permissions_mode: str = "ask",
        width: Optional[int] = None,
    ) -> Any:
        if not _HAS_PTK:
            return ""
        cols = width if width is not None else shutil.get_terminal_size((120, 30)).columns

        # Use text fragments directly. Model names and notifications are data,
        # and the budget is in terminal cells (including wide characters).
        remaining = max(0, cols - 1)
        parts = FormattedText()

        def add(value: str, style: str, *, clip: bool = False) -> None:
            nonlocal remaining
            value = " ".join(value.split())
            prefix = "  ·  " if parts else "  "
            room = remaining - len(prefix)
            if not value or room <= 0:
                return
            if cell_len(value) > room:
                if not clip:
                    return
                value = set_cell_size(value, max(0, room - 1)).rstrip() + "…"
            parts.append(("class:bottom-toolbar.dim", prefix))
            parts.append(("class:bottom-toolbar." + style, value))
            remaining -= len(prefix) + cell_len(value)

        pct = round(100 * last_ctx_tokens / max(1, ctx_limit))
        eff = (thinking_effort or ("high" if thinking_on else "auto")).lower()
        flags = []
        if local_only:
            flags.append("LOCAL")
        elif hybrid_on:
            flags.append("HYBRID")
        if web_on:
            flags.append("WEB")
        perm = (permissions_mode or "ask").lower()
        if perm == "auto":
            flags.append("AUTO")
        elif perm == "deny":
            flags.append("DENY")
        flash, until = self._flash_notice
        if flags:
            add(" ".join(flags), "warn" if hybrid_on or web_on or perm == "auto" else "ok", clip=True)
        if flash and time.monotonic() < until:
            add(flash, "warn", clip=True)
        if self.pending_images:
            add(f"{len(self.pending_images)} img", "warn")
        if bg_ready > 0:
            add(f"{bg_ready} bg done · Enter", "ok")
        elif bg_running > 0:
            add(f"{bg_running} bg running · /bg", "q4")
        add(f"{max(0, 100 - pct)}% context left", "off" if pct >= 80 else "warn" if pct >= 58 else "key")
        add(eff, "dim")
        if sharpen_on:
            add("sharpen", "key")
        if undo_depth:
            add(f"undo {undo_depth}", "dim")
        add(model, "key", clip=remaining > 8)
        add("/help", "dim")
        return parts

    def start_turn_display(self, *, typeahead: bool = False) -> None:
        with self._live_lock:
            self._typeahead_enabled = typeahead
            self._turn_start = time.monotonic()
            self._first_tok_ts = 0.0
            self._stream_active_s = 0.0
            self._stream_seg_start = 0.0
            self._last_tok_ts = 0.0
            self._usage_decode_s = 0.0
            self._usage_decode_tokens = 0
            self._stream_chars = 0
            self._reasoning_chars = 0
            self._stream_buf = []
            self._reasoning_buf = []
            self._last_progress_note = ""
            self._tool_steps = []
            self._next_result = 0
            self._phase = "reason"
            self._live_kind = ""
            self._last_status_label = "Routing & Thinking"
            self._last_stream_render_ts = 0.0
            self._last_reason_render_ts = 0.0
            self._reset_preview()
            self._typeahead_draft = ""
            self._typeahead_queued = []
            self._typeahead_images = 0
            self._typeahead_notice = ("", 0.0)
            self.console.print()
            self._render_activity_live("Routing & Thinking")

    def _build_typeahead_rows(self) -> list[Text]:
        if not self._typeahead_enabled:
            return []
        width = max(1, self.console.width - 1)
        rows: list[Text] = []
        queued = self._typeahead_queued
        for idx, text in enumerate(queued[-2:]):
            label = f"  Queued ({len(queued)})  " if idx == 0 else "    "
            row = Text(label, style="bold #5eead4")
            row.append(self._clean_brief(text, 86), style="#e2e8f0")
            row.truncate(width, overflow="ellipsis")
            rows.append(row)

        active = bool(self._typeahead_draft or self._typeahead_images)
        notice, until = self._typeahead_notice
        if notice and time.monotonic() < until:
            row = Text("  " + notice, style="#fbbf24")
            row.truncate(width, overflow="ellipsis")
            rows.append(row)

        if self._bg_jobs_getter is not None and self._phase != "bg_wait":
            try:
                running_bg = self._bg_jobs_getter()
            except Exception:
                running_bg = []
            if running_bg:
                first_bg = running_bg[0]
                if len(running_bg) == 1:
                    bg_desc = self._clean_brief(str(first_bg.get("command") or first_bg.get("job_id") or "job"), 44)
                    bg_txt = f"  ⚡ 1 bg running ({first_bg.get('job_id', 'bg')}: {bg_desc})"
                else:
                    bg_txt = f"  ⚡ {len(running_bg)} bg jobs running (/bg)"
                bg_row = Text(bg_txt, style="#38bdf8", no_wrap=True)
                bg_row.truncate(width, overflow="ellipsis")
                rows.append(bg_row)

        if self._typeahead_draft.lstrip().startswith("/"):
            matches = match_slash_commands(self._typeahead_draft, limit=5)
            for idx, (cmd, desc) in enumerate(matches):
                row = Text("  ▸ " if idx == 0 else "    ", style="bold #5eead4" if idx == 0 else "#475569", no_wrap=True)
                row.append(f"{cmd:<18}", style="bold #5eead4" if idx == 0 else "#cbd5e1")
                if width >= 34:
                    row.append(" " + desc, style="#94a3b8")
                row.truncate(width, overflow="ellipsis")
                rows.append(row)

        if width >= 12:
            rows.append(Text("─" * width, style="#334155", no_wrap=True))

        field = Text("  ›  ", style="bold #f8fafc on #1e3347", no_wrap=True)
        field.stylize("#5eead4")
        if self._typeahead_images:
            field.append(f"[{self._typeahead_images} img] ", style="#5eead4")
        if self._typeahead_draft:
            # Show the insertion point and the newest text, even after a multiline paste.
            room = max(1, width - field.cell_len - 2)
            draft = self._typeahead_draft[-width:].replace("\n", "↵").replace("\r", "").replace("\t", " ")
            if cell_len(draft) > room:
                draft = "…" + set_cell_size(draft[::-1], room - 1).rstrip()[::-1]
            field.append(draft)
        field.append("▌", style="#5eead4")
        if not active:
            field.append("Type a follow-up here" if width >= 28 else "Type here", style="#e2e8f0")
        field.truncate(width, pad=True)
        rows.append(field)

        if self._typeahead_draft.lstrip().startswith("/"):
            keys = Text("  Tab complete  Enter run" if width >= 28 else " Tab/Enter", style="#cbd5e1")
            keys.append("  Esc clear")
            keys.truncate(width)
            rows.append(keys)
            return rows

        if self._phase == "bg_wait":
            enter_lbl = "Enter ask now"
        elif self._phase == "reason":
            enter_lbl = "Enter steer"
        else:
            enter_lbl = "Enter queue"
        keys = Text(f"  {enter_lbl}" if width >= 24 else " Enter send", style="#cbd5e1")
        if self._phase == "tools" and width >= 36:
            keys.append("  Ctrl+B bg")
        elif self._phase == "bg_wait" and width >= 40:
            keys.append("  Ctrl+B prompt")
        keys.append("  Esc clear" if active else "  Esc cancel")
        if width >= 52:
            keys.append("  Alt+V image")
        keys.truncate(width)
        rows.append(keys)
        return rows

    def _with_composer(self, grid: Table):
        if not self._typeahead_enabled:
            return grid
        for row in self._build_typeahead_rows():
            grid.add_row(row)
        return _LiveTail(grid)

    def update_typeahead(
        self,
        *,
        draft: str,
        queued: list[str],
        draft_images: int = 0,
        notice: str = "",
    ) -> None:
        """Thread-safely echo live user typing & queued follow-ups while the agent is working."""
        with self._live_lock:
            self._typeahead_draft = draft
            self._typeahead_queued = list(queued)
            self._typeahead_images = int(draft_images or 0)
            if notice:
                self._typeahead_notice = (notice, time.monotonic() + 3.0)
            if self._live is not None:
                if self._live_kind == "stream":
                    self._render_stream_markdown()
                else:
                    self._render_activity_live(self._last_status_label)
            elif self._typeahead_enabled:
                self._render_activity_live(self._last_status_label)

    def _pause_stream_timer(self) -> None:
        if self._stream_seg_start > 0.0:
            end_ts = self._last_tok_ts if self._last_tok_ts >= self._stream_seg_start else time.monotonic()
            self._stream_active_s += max(0.0, end_ts - self._stream_seg_start)
            self._stream_seg_start = 0.0

    def on_usage(self, info: dict[str, Any]) -> None:
        """Record exact server-reported decode tokens/time after each LLM call (includes tool-call JSON tokens)."""
        with self._live_lock:
            self._pause_stream_timer()
            tot_s = float(info.get("total_decode_s") or 0.0)
            tot_tok = int(info.get("total_decode_tokens") or 0)
            if tot_s > 0.05 and tot_tok > 0:
                self._usage_decode_s = tot_s
                self._usage_decode_tokens = tot_tok

    def show_background_wait(self, jobs: list[dict[str, Any]]) -> None:
        """Flush any streamed reply and show a non-blocking live banner while background job(s) run."""
        with self._live_lock:
            self._pause_stream_timer()
            if self._stream_buf:
                self.flush_assistant_block()
            self._phase = "bg_wait"
            n = len(jobs)
            if n == 1:
                j = jobs[0]
                brief = self._clean_brief(str(j.get("command") or j.get("job_id") or "job"), 46)
                lbl = f"Background ({j.get('job_id', 'bg')}: {brief}) · ask anything below"
            elif n > 1:
                lbl = f"Background ({n} jobs running) · ask anything below"
            else:
                lbl = "Waiting on background job · ask anything below"
            self._render_activity_live(lbl)

    def clear_checklist(self) -> None:
        with self._live_lock:
            self._checklist_items = []

    def end_turn_display(self) -> None:
        """Atomically disable typeahead and tear down Live so late watcher callbacks cannot recreate it."""
        with self._live_lock:
            self._typeahead_enabled = False
            self.stop_live()

    def show_steer_injected(self, text: str, image_count: int = 0) -> None:
        with self._live_lock:
            self._pause_stream_timer()
            self.stop_live()
            self._reasoning_buf = []
            self._last_progress_note = ""
            self._phase = "reason"
            row = Text("  ↳ Steered: ", style="bold #22d3ee")
            row.append(self._clean_brief(text, 90), style="#e2e8f0")
            if image_count:
                row.append(f" (+{image_count} img)", style="bold #c084fc")
            self.console.print(row)
            self._render_activity_live("Applying follow-up")

    def _live_tok_s(self) -> float:
        # Prefer exact server-reported completion_tokens / decode_s once at least one call completed
        # (includes tool-call JSON tokens and excludes prefill/tool waits cleanly).
        if self._usage_decode_tokens > 20 and self._usage_decode_s > 0.05:
            return self._usage_decode_tokens / self._usage_decode_s
        total_chars = self._stream_chars + self._reasoning_chars
        if total_chars < 16 or self._first_tok_ts <= 0.0:
            return 0.0
        active_dt = self._stream_active_s
        if self._stream_seg_start > 0.0:
            end_ts = self._last_tok_ts if self._last_tok_ts >= self._stream_seg_start else time.monotonic()
            active_dt += max(0.0, end_ts - self._stream_seg_start)
        dt = max(active_dt if active_dt > 0.05 else (time.monotonic() - self._first_tok_ts), 0.05)
        # ~3.7 chars per token for mixed English + code
        return (total_chars / 3.7) / dt

    def _phase_strip(self, status_label: str) -> Text:
        el = max(0.0, time.monotonic() - self._turn_start)
        tps = self._live_tok_s()
        hdr = Text()
        hdr.append(status_label or "Working", style="bold #5eead4")
        hdr.append(f"   {el:.1f}s", style="#cbd5e1")
        if tps >= 5.0:
            hdr.append(f"   ~{tps:.0f} tok/s", style="#94a3b8")
        if self._tool_steps:
            count = len(self._tool_steps)
            hdr.append(f"   {count} step{'s' if count != 1 else ''}", style="#94a3b8")
        return hdr

    def _checklist_rows(self) -> list[Text]:
        """Render a compact live step checklist (from the `todo` tool) right inside the Flight Deck."""
        items = self._checklist_items
        if not items:
            return []
        width = max(16, self.console.width - 2)
        done_n = sum(1 for it in items if str(it.get("status", "")).lower() == "done")
        rows: list[Text] = []
        visible = items
        if len(items) > 5:
            hdr = Text(f"  Steps ({done_n}/{len(items)})", style="dim #94a3b8", no_wrap=True)
            rows.append(hdr)
            # Prioritize in_progress + pending/blocked items, plus the most recent completed step
            active_items = [it for it in items if str(it.get("status", "")).lower() != "done"]
            done_items = [it for it in items if str(it.get("status", "")).lower() == "done"]
            visible = ([done_items[-1]] if done_items else []) + active_items[:4]
        glyphs = {
            "done": ("✓ ", "#5eead4", "dim #94a3b8"),
            "in_progress": ("● ", "bold #38bdf8", "bold #e2e8f0"),
            "blocked": ("✗ ", "bold #fbbf24", "#fde68a"),
            "pending": ("○ ", "#64748b", "#94a3b8"),
        }
        for it in visible:
            st = str(it.get("status") or "pending").lower()
            sym, sym_style, txt_style = glyphs.get(st, glyphs["pending"])
            row = Text("  ", no_wrap=True)
            row.append(sym, style=sym_style)
            row.append(self._clean_brief(str(it.get("task") or ""), max(12, width - 6)), style=txt_style)
            row.truncate(width, overflow="ellipsis")
            rows.append(row)
        return rows

    def _action_rows(self, *, final: bool = False) -> list[Text]:
        """Share one compact timeline between tool activity, streaming and the final reply."""
        if self.verbose_tools or not self._tool_steps:
            return []
        steps = self._tool_steps
        # Each completed step knows its run length. Even a long turn costs three lookups.
        shown = []
        index = len(steps) - 1
        while index >= 0 and len(shown) < 3:
            step = steps[index]
            shown.append(step)
            index -= step.get("repeat", 1)
        shown.reverse()
        if final:
            errors = [s for s in steps if s["status"] == "err"]
            if errors and not any(s["status"] == "err" for s in shown):
                shown = [errors[-1], *shown[-2:]]

        verbs = {"read_file": "Read", "terminal": "Ran", "search_files": "Searched",
                 "patch": "Edited", "write_file": "Wrote", "code_mode": "Code"}
        rows = []
        for step in shown:
            repeat = step.get("repeat", 1)
            state = step["status"]
            label = verbs.get(step["name"], step["name"]) if state == "ok" else step["name"]
            meta = step["meta"] or {"err": "failed", "run": "running"}.get(state, "")
            if repeat > 1:
                meta = f"{meta}  ×{repeat}".strip()
            color = "#fbbf24" if state == "err" else "#38bdf8" if state == "run" else "#5eead4"
            glyph = "✗" if state == "err" else "●" if state == "run" else "✓"
            row = Text(f"  {glyph} {label:<9} ", style=f"bold {color}", no_wrap=True, overflow="ellipsis")
            space = max(4, self.console.width - row.cell_len - cell_len(meta) - 3)
            target = Text(step["brief"], style="#d5dfeb")
            target.truncate(space, overflow="ellipsis")
            row.append_text(target)
            if meta:
                row.append("  " + meta, style=color if state == "err" else "#a8bbce")
            rows.append(row)
        if final and (len(steps) > len(shown) or any(s.get("note") for s in steps)):
            count = len(steps)
            summary = f"  {count} step{'s' if count != 1 else ''}"
            if errors:
                summary += f"  ·  {len(errors)} failed"
            rows.append(Text(summary + "  ·  /trace for details", style="#94a3b8"))
        return rows

    def _render_activity_live(self, status_label: str = "Working...") -> None:
        """Compact transient Flight Deck live strip: phase pipeline, tok/s, rolling thought glass, tool steps, live type-ahead."""
        with self._live_lock:
            self._last_status_label = status_label
            body = Table.grid(padding=(0, 0))
            body.add_row(Spinner("dots", text=self._phase_strip(status_label), style="#38bdf8"))

            if not self.verbose_tools and self._last_progress_note:
                max_note = max(48, (self.console.width - 6) * 2)
                note_row = Text("  ▸ ", style="bold #5eead4")
                note_row.append(self._clean_brief(self._last_progress_note, max_note), style="#e2e8f0")
                body.add_row(note_row)

            if self._reasoning_buf:
                r_text = tail_from_parts(self._reasoning_buf, 1600).strip()
                if self.verbose_tools:
                    # Clean wrapped paragraph tail in verbose mode (like Code Puppy / agy thinking)
                    para = " ".join(ln.strip() for ln in r_text.splitlines() if ln.strip())
                    if para:
                        clip_chars = max(120, (self.console.width - 8) * 4)
                        view_para = ("…" + para[-clip_chars:]) if len(para) > clip_chars else para
                        thought = Text("  ┄ ", style="#7c3aed")
                        thought.append(view_para, style="italic dim #c4b5fd")
                        body.add_row(thought)
                else:
                    r_lines = [ln.strip() for ln in r_text.splitlines() if ln.strip()][-1:]
                    if r_lines:
                        max_r_cols = max(24, self.console.width - 6)
                        thought = Text("  ┄ ", style="#7c3aed")
                        thought.append(r_lines[0][:max_r_cols], style="italic dim #c4b5fd")
                        body.add_row(thought)

            for row in self._checklist_rows():
                body.add_row(row)

            for row in self._action_rows():
                body.add_row(row)

            body = self._with_composer(body)

            if self._stream_buf:
                self.flush_assistant_block()

            if self._live is None or self._live_kind != "activity":
                self.stop_live()
                self._live = Live(body, console=self.console, refresh_per_second=12, transient=True)
                self._live_kind = "activity"
                self._live.start()
            else:
                self._live.update(body, refresh=True)

    def on_reasoning(self, tok: str) -> None:
        now = time.monotonic()
        with self._live_lock:
            if self._first_tok_ts <= 0.0:
                self._first_tok_ts = now
            if self._stream_seg_start <= 0.0:
                self._stream_seg_start = now
            self._last_tok_ts = now
            self._phase = "reason"
            self._reasoning_buf.append(tok)
            self._reasoning_chars += len(tok)
            # Throttle live redraws to ~14 Hz so 300+ tok/s streaming stays smooth & O(1) CPU per token
            if (now - self._last_reason_render_ts) >= 0.07:
                self._last_reason_render_ts = now
                self._render_activity_live("Reasoning")

    def _reset_preview(self) -> None:
        self._preview = ""
        self._preview_index = 0
        self._preview_clipped = False

    def _window_stream_text(self, text: str) -> tuple[str, bool]:
        """Keep the visible streaming tail inside terminal height so new tokens never freeze below crop."""
        max_lines = max(10, int(getattr(self.console.size, "height", 30) or 30) - 7)
        lines = text.splitlines()
        if len(lines) <= max_lines:
            return text, False
        dropped = lines[:-max_lines]
        tail = lines[-max_lines:]
        in_fence = False
        fence_lang = ""
        for ln in dropped:
            s = ln.strip()
            if s.startswith("```"):
                if not in_fence:
                    in_fence = True
                    fence_lang = s[3:].strip()
                else:
                    in_fence = False
                    fence_lang = ""
        body = "\n".join(tail)
        if text.endswith(("\n", "\r")):
            body += "\n"
        if in_fence:
            body = f"```{fence_lang}\n{body}"
        return body, True

    def _render_stream_markdown(self) -> None:
        with self._live_lock:
            # Keep the complete buffer for final output. Reflow just the
            # previous viewport plus new chunks, including an open code fence.
            delta = "".join(self._stream_buf[self._preview_index:])
            self._preview_index = len(self._stream_buf)
            view_text, clipped = self._window_stream_text(self._preview + delta)
            limit = max(2048, self.console.width * self.console.height)
            if len(view_text) > limit:
                view_text = view_text[-limit:]
                clipped = True
            self._preview = view_text
            self._preview_clipped |= clipped
            grid = Table.grid(padding=(0, 0))
            for row in self._action_rows():
                grid.add_row(row)
            if self._preview_clipped:
                grid.add_row(Text("  Earlier lines hidden during streaming", style="#94a3b8"))
            grid.add_row(Markdown(view_text, code_theme="monokai"))
            grid = self._with_composer(grid)
            if self._live is None or self._live_kind != "stream":
                self.stop_live()
                self._live = Live(
                    grid,
                    console=self.console,
                    auto_refresh=False,
                    transient=True,
                    vertical_overflow="crop",
                )
                self._live_kind = "stream"
                self._live.start(refresh=True)
            else:
                self._live.update(grid, refresh=True)

    def on_token(self, tok: str) -> None:
        now = time.monotonic()
        with self._live_lock:
            if self._first_tok_ts <= 0.0:
                self._first_tok_ts = now
            if self._stream_seg_start <= 0.0:
                self._stream_seg_start = now
            self._last_tok_ts = now
            self._phase = "write"
            self._stream_buf.append(tok)
            self._stream_chars += len(tok)
            if self._live is None or self._live_kind != "stream" or (now - self._last_stream_render_ts) >= 0.075:
                self._last_stream_render_ts = now
                self._render_stream_markdown()

    def stop_live(self) -> None:
        with self._live_lock:
            if self._live is not None:
                try:
                    self._live.stop()
                except Exception:
                    pass
                self._live = None
            self._live_kind = ""

    def flush_assistant_block(self, *, before_tool: bool = False) -> str:
        with self._live_lock:
            text = "".join(self._stream_buf)
            if self._live_kind == "stream":
                self.stop_live()
            self._stream_buf = []
            self._reset_preview()
            if text.strip() and (self.verbose_tools or not before_tool):
                self.console.print(Markdown(text, code_theme="monokai"))
                self.console.print()
            return text.strip()

    @staticmethod
    def _clean_brief(raw: str, limit: int = 76) -> str:
        one_line = " ".join((raw or "").replace("\r", " ").replace("\n", " ↵ ").split())
        return (one_line[: limit - 1] + "…") if len(one_line) > limit else one_line

    def _flush_verbose_reasoning_locked(self) -> None:
        """Archive reasoning and, in verbose mode, print it cleanly wrapped in scrollback."""
        if not self._reasoning_buf:
            return
        r_full = "".join(self._reasoning_buf).strip()
        self._reasoning_buf = []
        if not r_full:
            return
        self.last_reasoning = (
            (self.last_reasoning + "\n\n" if self.last_reasoning else "") + r_full
        ).strip()
        if self.verbose_tools:
            from rich.padding import Padding

            self.stop_live()
            shown = r_full if len(r_full) <= 2400 else (r_full[:1800].rstrip() + "\n… (/thoughts for full trace)")
            self.console.print(Text("  ┄ Thinking", style="bold #a78bfa"))
            for para in [p.strip() for p in shown.split("\n\n") if p.strip()]:
                clean_p = " ".join(ln.strip() for ln in para.splitlines() if ln.strip())
                self.console.print(Padding(Text(clean_p, style="italic dim #c4b5fd"), (0, 0, 0, 4)))

    def show_tool_call(self, name: str, args: dict[str, Any]) -> None:
        note = self.flush_assistant_block(before_tool=True) if self._stream_buf else ""
        if note:
            self._last_progress_note = note
        self._phase = "tools"
        icon, color = _TOOL_ICONS.get(name, (">", "#7dd3fc"))
        raw_brief = ""
        if name == "tool_call":
            inner = str(args.get("name") or "")
            iargs = args.get("arguments")
            if not isinstance(iargs, dict):
                iargs = {}
            b = str(
                iargs.get("path")
                or iargs.get("command")
                or iargs.get("name")
                or iargs.get("job_id")
                or iargs.get("action")
                or iargs.get("digest")
                or iargs.get("url")
                or ""
            )
            raw_brief = f"{inner}({b})"
        elif "path" in args:
            raw_brief = str(args["path"])
            if args.get("edits"):
                raw_brief += f" ({len(args['edits'])} edits)"
        elif "command" in args:
            raw_brief = str(args["command"])
        elif "code" in args:
            first_line = next((ln.strip() for ln in str(args["code"]).splitlines() if ln.strip()), "")
            raw_brief = first_line or "python snippet"
        elif "pattern" in args:
            tgt = args.get("target", "content")
            raw_brief = f"[{tgt}] {args['pattern']}"
        elif "url" in args:
            raw_brief = str(args["url"])
        elif "action" in args:
            raw_brief = str(args["action"])
        brief = self._clean_brief(raw_brief, 78)

        self._tool_steps.append({
            "name": name,
            "icon": icon,
            "color": color,
            "brief": brief,
            "note": note,
            "status": "run",
            "meta": "",
            "started_at": time.monotonic(),
            "elapsed_s": 0.0,
        })

        with self._live_lock:
            self._pause_stream_timer()
            if self.verbose_tools:
                self._flush_verbose_reasoning_locked()
                self.stop_live()
                line = Text("  ")
                line.append("● ", style=f"bold {color}")
                line.append(f"{name}", style=f"bold {color}")
                if brief:
                    line.append(f"  {brief}", style="#cbd5e1")
                self.console.print(line)
            run_lbl = f"Running {name} · {self._clean_brief(brief, 42)}" if brief else f"Running {name}"
            self._render_activity_live(run_lbl)

    def show_tool_result(self, name: str, result_str: str) -> None:
        data = decode_tool_receipt(result_str, history=True)
        # Parallel reads announce the entire batch, then deliver results in request order.
        index = self._next_result
        st_entry = self._tool_steps[index] if index < len(self._tool_steps) else None
        status = "ok"
        meta = ""
        if isinstance(data, dict):
            if data.get("blocked"):
                status, meta = "err", "blocked"
            elif data.get("cancelled"):
                status, meta = "err", "cancelled"
            elif data.get("error"):
                status, meta = "err", self._clean_brief(str(data["error"]).splitlines()[0], 44)
            elif failed(data):
                status = "err"
                meta = f"exit={data['exit_code']}" if data.get("exit_code") else "failed"
            elif name == "terminal" and data.get("status") == "running" and data.get("job_id"):
                status = "ok"
                meta = f"bg {data['job_id']}"
            elif name == "terminal" and "exit_code" in data:
                rc = data["exit_code"]
                el = data.get("elapsed_s", "")
                status = "ok" if str(rc) == "0" else "err"
                meta = f"exit={rc} ({el}s)"
            elif name in ("patch", "write_file") and data.get("success"):
                diags = data.get("diagnostics")
                meta = f"{len(diags)} diagnostics" if diags else "saved"
                check = data.get("verification")
                if isinstance(check, dict):
                    if failed(check):
                        status, meta = "err", "saved, check failed"
                    elif check.get("exit_code") == 0:
                        meta = "saved, check passed"
            elif name == "speculate":
                st = str(data.get("status", ""))
                status = "ok" if st == "passed" else "err"
                meta = f"{st} (promoted={data.get('promoted')})"
            elif (name == "todo" or (name == "tool_call" and isinstance(data.get("items"), list))) and isinstance(data.get("items"), list):
                self._checklist_items = [
                    {
                        "id": str(it.get("id") or i),
                        "task": str(it.get("task") or it.get("title") or ""),
                        "status": str(it.get("status") or "pending"),
                    }
                    for i, it in enumerate(data["items"], 1)
                    if isinstance(it, dict) and (it.get("task") or it.get("title"))
                ]
                done_n = sum(1 for it in self._checklist_items if it["status"].lower() == "done")
                meta = f"{done_n}/{len(self._checklist_items)} done" if self._checklist_items else "cleared"
        if st_entry is not None:
            self._next_result += 1
            st_entry["status"] = status
            st_entry["meta"] = meta
            if index:
                prev = self._tool_steps[index - 1]
                if all(prev[k] == st_entry[k] for k in ("name", "brief", "status", "meta")):
                    st_entry["repeat"] = prev.get("repeat", 1) + 1
            st_entry["elapsed_s"] = round(max(0.0, time.monotonic() - float(st_entry.get("started_at", time.monotonic()))), 2)

        with self._live_lock:
            if self.verbose_tools:
                self.stop_live()
                dur = f" · {st_entry['elapsed_s']:.2f}s" if (st_entry and "(" not in (meta or "")) else ""
                color = "#5eead4" if status == "ok" else "#fbbf24"
                glyph = "✓" if status == "ok" else "✗"
                self.console.print(Text.assemble(("  └ ", "#475569"), (f"{glyph} {meta or status}", color), (dur, "#94a3b8")))
            if self._reasoning_buf:
                self.last_reasoning = (self.last_reasoning + "\n\n" + "".join(self._reasoning_buf)).strip()
                self._reasoning_buf = []
            self._phase = "reason"
            self._render_activity_live("Thinking")

    def finish_turn(
        self,
        res: dict[str, Any],
        *,
        ctx_limit: int,
        touched_files: Optional[list[str]] = None,
        undo_depth: int = 0,
    ) -> None:
        streamed_text = "".join(self._stream_buf)
        with self._live_lock:
            if self.verbose_tools:
                self._flush_verbose_reasoning_locked()
            elif self._reasoning_buf:
                self.last_reasoning = (
                    (self.last_reasoning + "\n\n" if self.last_reasoning else "") + "".join(self._reasoning_buf)
                ).strip()
                self._reasoning_buf = []
        self.last_tool_steps = list(self._tool_steps)
        self.last_turn_meta = dict(res)

        tps = self._live_tok_s()
        self.stop_live()
        self._stream_buf = []
        self._reset_preview()
        self._reasoning_buf = []
        self._last_progress_note = ""
        self._phase = "idle"

        rows = self._action_rows(final=True)
        for row in rows:
            self.console.print(row)
        if rows:
            self.console.print()
        self._tool_steps = []
        self._next_result = 0

        for issue in ("session_conflict", "session_save_error", "checkpoint_error"):
            if res.get(issue):
                self.warn(f"{issue.replace('_', ' ').capitalize()} — {res[issue]}")
        if res.get("cancelled"):
            if streamed_text.strip():
                self.console.print(Markdown(streamed_text, code_theme="monokai"))
            self.warn("Turn cancelled.")
            return
        if res.get("error"):
            self.console.print(Panel(Text(str(res["error"]), style="#f87171"), title="Error", border_style="#f87171"))
        else:
            final_txt = str(res.get("final_response") or "")
            to_render = final_txt if final_txt.strip() else streamed_text
            if to_render.strip():
                self.console.print(Markdown(to_render, code_theme="monokai"))

        # Automatic Changed-Files Delta Ribbon if edits touched workspace files
        if touched_files:
            shown = ", ".join(touched_files[:4])
            more = f" (+{len(touched_files) - 4} more)" if len(touched_files) > 4 else ""
            ribbon = Text("  Touched: ", style="bold #5eead4")
            ribbon.append(f"{shown}{more}", style="#e2e8f0")
            ribbon.append("   ·   /diff · /undo · /verify", style="dim #64748b")
            self.console.print()
            self.console.print(ribbon)

        el = float(res.get("elapsed_s", 0) or 0)
        calls = int(res.get("api_calls", 0) or 0)
        pt = int(res.get("prompt_tokens", 0) or 0)
        ct = int(res.get("cached_tokens", 0) or 0)
        comp_tok = int(res.get("completion_tokens", 0) or 0)
        llm_dec_s = float(res.get("llm_decode_s", 0) or 0)
        llm_dec_tok = int(res.get("llm_decode_tokens", 0) or 0)
        # Prefer pure LLM streaming decode tokens/time (excluding compaction, bash/tool waits & prefill)
        if llm_dec_tok > 20 and llm_dec_s > 0.05:
            eff_tps = llm_dec_tok / llm_dec_s
        elif comp_tok > 20 and llm_dec_s > 0.05 and "llm_decode_tokens" not in res:
            eff_tps = comp_tok / llm_dec_s
        elif comp_tok > 20 and el > 0.1:
            eff_tps = comp_tok / el
        else:
            eff_tps = tps
        tps_s = f" · {eff_tps:.0f} tok/s" if eff_tps >= 5.0 else ""
        kv_s = f" · {int(round(100.0 * ct / pt))}% KV" if pt > 0 and ct > 0 else ""
        ctx_pct = int(round(100.0 * pt / max(1, ctx_limit * max(1, calls)))) if pt > 0 else 0
        undo_s = f" · {undo_depth} undo" if undo_depth > 0 else ""
        bg_n = int(res.get("background_jobs_running", 0) or 0)
        bg_s = f" · {bg_n} bg running" if bg_n > 0 else ""
        extra = " · verification requested" if res.get("prefinish_gate_triggered") else ""
        meta = f" {el:.1f}s{tps_s} · {calls} call{'s' if calls != 1 else ''} · {pt:,} tok{kv_s} · ~{ctx_pct}% ctx{undo_s}{bg_s}{extra} "
        self.console.print()
        self.console.print(" " + meta, style="#94a3b8", markup=False, no_wrap=True, overflow="ellipsis")
        self.console.print()

    def info(self, msg: str, style: str = "#38bdf8") -> None:
        self.console.print(Text(msg, style=style))

    def success(self, msg: str) -> None:
        self.console.print(Text.assemble(("OK  ", "bold #5eead4"), msg))

    def warn(self, msg: str) -> None:
        self.console.print(Text.assemble(("Warning  ", "bold #fbbf24"), msg))

    def error(self, msg: str) -> None:
        self.console.print(Text.assemble(("Error  ", "bold #f87171"), msg))

    def render_help(self) -> None:
        groups = (
            ("Compose", (
                ("@file", "Attach a workspace file. Tab completes paths."),
                ("!command", "Run a shell command in this workspace."),
                ("Alt+Enter / Ctrl+J", "Insert a newline."),
                ("Alt+V / Ctrl+V", "Paste an image. Ctrl+V also accepts text."),
                ("Alt+X", "Clear attached images."),
                ("Ctrl+T / F2 / Ctrl+O", "Change effort, toggle tool details or inspect the last turn."),
                ("During a turn", "Enter steers while thinking or queues next. Ctrl+B backgrounds active shell/wait. Esc clears draft or cancels."),
            )),
            ("Models", _MODELS_COMMANDS),
            ("Activity and input", _ACTIVITY_COMMANDS),
            ("Changes and routing", _ROUTING_COMMANDS),
            ("Workspace and sessions", _WORKSPACE_COMMANDS),
        )
        for title, entries in groups:
            self.console.print(Rule(Text(title, style="bold #5eead4"), style="#334155", align="left"))
            table = Table.grid(padding=(0, 2))
            table.add_column(style="bold #e2e8f0", width=min(21, self.console.width // 3))
            table.add_column(style="#94a3b8")
            for command, description in entries:
                table.add_row(Text(command), Text(description))
            self.console.print(table)
            self.console.print()

    def render_engines(
        self,
        statuses: dict[str, dict[str, Any]],
        active_model: str,
        *,
        catalog: Optional[list[dict[str, Any]]] = None,
    ) -> None:
        tbl = Table(title="Local engines", border_style="#334155", header_style="bold #5eead4")
        tbl.add_column("Model", style="bold #e2e8f0", no_wrap=True)
        tbl.add_column("Command", style="bold #38bdf8", no_wrap=True)
        tbl.add_column("State", no_wrap=True)
        if self.console.width >= 65:
            tbl.add_column("Context / KV", style="#cbd5e1", no_wrap=True)
        if self.console.width >= 100:
            tbl.add_column("Est. speed", style="#5eead4", no_wrap=True)
            tbl.add_column("Notes", style="#94a3b8")
        rows = catalog if catalog is not None else [
            {
                "key": k,
                "label": ENGINE_SPECS[k]["label"],
                "context_length": ENGINE_SPECS[k]["context_length"],
                "kv": ENGINE_SPECS[k]["kv"],
                "speed": ENGINE_SPECS[k]["speed"],
                "note": ENGINE_SPECS[k]["note"],
                "state": (statuses.get(k) or {}).get("state", "off"),
            }
            for k in ENGINE_ORDER
            if k in statuses
        ]
        if not rows:
            self.info("No locally installed managed runtimes detected. Use /models or /setup to connect Ollama, LM Studio, llama.cpp, or a cloud provider.", "dim #94a3b8")
            return
        for item in rows:
            key = str(item["key"])
            st = str(item.get("state") or "off")
            if st == "ready":
                pill = "[bold #4ade80]● READY[/bold #4ade80]"
            elif st == "loading":
                pill = "[bold #fbbf24]◐ LOADING[/bold #fbbf24]"
            elif st == "occupied":
                pill = "[bold #f87171]⊘ PORT BUSY[/bold #f87171]"
            else:
                pill = "[dim #64748b]○ off[/dim #64748b]"
            cmd_lbl = f"/load {key}"
            ctx_lbl = f"{int(item['context_length']) // 1024}K ({item['kv']})"
            cells = [str(item["label"]), cmd_lbl, pill]
            if self.console.width >= 65:
                cells.append(ctx_lbl)
            if self.console.width >= 100:
                cells.extend([str(item["speed"]), str(item["note"])])
            tbl.add_row(*cells)
        self.console.print(tbl)
        gpu = _gpu_brief()
        if gpu:
            self.info(f"  {active_model}   /   GPU {gpu}", "#94a3b8")

    def render_cockpit_status(
        self,
        *,
        agent: Any,
        statuses: dict[str, dict[str, Any]],
        last_ctx_tokens: int,
        sharpen_on: bool,
        web_on: bool,
        hybrid_on: bool,
        local_only: bool,
        permissions_mode: str = "ask",
    ) -> None:
        gpu = _gpu_metrics()
        branch, dirty = _git_info(agent.cwd)
        ctx_limit = int(agent.settings.context_length or 131072)
        pct = round(100.0 * last_ctx_tokens / max(1, ctx_limit), 1) if last_ctx_tokens else 0.0
        cf, ce, ctx_col = _fuel_bar_parts(pct, width=16)

        tbl = Table.grid(padding=(0, 2))
        tbl.add_column(style="dim #64748b", width=16, no_wrap=True)
        tbl.add_column(style="#e2e8f0")

        tbl.add_row("Model", Text.assemble((agent.settings.model, "bold #5eead4"),
                                          (f"  ({agent.settings.base_url})", "#94a3b8")))
        tbl.add_row(
            "Context Gauge",
            f"[{ctx_col}]{cf}[/{ctx_col}][#334155]{ce}[/#334155]  {pct:.1f}%  ({last_ctx_tokens:,} / {ctx_limit:,} tok · max_out={agent.settings.max_output_tokens:,})",
        )
        if gpu:
            vf, ve, vcol = _fuel_bar_parts(gpu["pct"], width=16)
            tbl.add_row(
                "GPU VRAM",
                f"[{vcol}]{vf}[/{vcol}][#334155]{ve}[/#334155]  {gpu['used_mib']/1024:.2f}/{gpu['total_mib']/1024:.0f} GB · {gpu['temp_c']}°C · {gpu['power_w']:.0f}W",
            )
        eng_summary = "  ·  ".join(
            f"{ENGINE_SPECS[k]['short']}: {'● READY' if (statuses.get(k) or {}).get('state') == 'ready' else (statuses.get(k) or {}).get('state', 'off')}"
            for k in ENGINE_ORDER
            if k in statuses
        )
        if eng_summary:
            tbl.add_row("Local Models", eng_summary)
        ws_str = agent.cwd + (f" ({branch}, {dirty} dirty)" if branch else "")
        tbl.add_row("Workspace", Text(ws_str, overflow="fold"))
        undo_depth = int(getattr(agent.undo_mgr, "turn_count", 0) or 0)
        mmu_count = (
            agent.mmu.blob_count()
            if getattr(agent, "mmu", None) is not None and hasattr(agent.mmu, "blob_count")
            else 0
        )
        tbl.add_row("Session / Undo", Text(f"id={agent.settings.session_id}  ·  undo_points={undo_depth}  ·  mmu_blobs={mmu_count}"))
        eff = str(getattr(agent.settings, "thinking_effort", None) or ("high" if agent.settings.enable_thinking else "auto")).upper()
        flags = (
            f"thinking={eff}  ·  "
            f"hybrid={'ON' if hybrid_on else 'off'}  ·  "
            f"local_only={'ON' if local_only else 'off'}  ·  "
            f"web={'ON' if web_on else 'off'}  ·  "
            f"sharpen={'ON' if sharpen_on else 'off'}  ·  "
            f"permissions={(permissions_mode or 'ask').upper()}"
        )
        tbl.add_row("Flags", Text(flags))
        self.console.print(Panel(tbl, title="Darkwing Flight Deck  /  Status", border_style="#334155"))

    def render_thoughts(self) -> None:
        if not self.last_reasoning.strip():
            self.info("No reasoning trace captured from the last turn.", "dim #64748b")
            return
        self.console.print(
            Panel(
                Text(self.last_reasoning[-12000:], style="#ddd6fe"),
                title=f"Last Turn Reasoning ({len(self.last_reasoning):,} chars)",
                border_style="#7c3aed",
            )
        )

    def render_trace(self) -> None:
        if not self.last_tool_steps:
            self.info("No tool steps recorded in the last turn.", "dim #64748b")
            return
        tbl = Table(title="Last Turn Tool Timeline", border_style="#1e3a5f", header_style="bold #38bdf8")
        tbl.add_column("#", style="dim #64748b", justify="right", no_wrap=True)
        tbl.add_column("Tool", style="bold #e2e8f0", no_wrap=True)
        tbl.add_column("Target / Args", style="#cbd5e1")
        tbl.add_column("Status", no_wrap=True)
        tbl.add_column("Time", justify="right", style="dim #94a3b8", no_wrap=True)
        for idx, st in enumerate(self.last_tool_steps, 1):
            ok = st.get("status") == "ok"
            status = Text(str(st.get("meta") or st.get("status") or "unknown"),
                          style="#5eead4" if ok else "#fbbf24")
            target = Text(str(st.get("brief") or ""))
            if st.get("note"):
                target.append("\n" + st["note"], style="#a8bbce")
            tbl.add_row(str(idx), Text(st["name"]), target,
                        status, f"{st.get('elapsed_s', 0.0):.2f}s")
        self.console.print(tbl)

    def render_shell_result(self, command: str, returncode: int, stdout: str, stderr: str, elapsed_s: float) -> None:
        combined = (stdout or "") + (("\n" + stderr) if stderr else "")
        combined = combined.strip() or "(no output)"
        border = "#4ade80" if returncode == 0 else "#f87171"
        title = f"! {self._clean_brief(command, 64)}  ·  exit={returncode} ({elapsed_s:.2f}s)"
        self.console.print(Panel(Text(combined[:8000], style="#e2e8f0"), title=Text(title), border_style=border))

    def render_diff(self, diff_text: str) -> None:
        if not diff_text.strip():
            self.info("No uncommitted git diff in workspace.", "dim #64748b")
            return
        self.console.print(
            Panel(
                Syntax(diff_text[:12000], "diff", theme="monokai", line_numbers=False),
                title="git diff",
                border_style="#1e3a5f",
            )
        )

    def render_qwen_status(self, status: dict[str, Any]) -> None:
        tbl = Table.grid(padding=(0, 2))
        tbl.add_column(style="dim #64748b")
        tbl.add_column(style="#e2e8f0")
        st = str(status.get("state", "off"))
        backend = str(status.get("label") or status.get("backend") or "Local Model")
        pill = "[bold #4ade80]● READY[/bold #4ade80]" if st == "ready" else f"[bold #fbbf24]○ {st.upper()}[/bold #fbbf24]"
        tbl.add_row("Engine", Text(backend, style="bold #5eead4"))
        tbl.add_row("State", pill)
        if status.get("base_url"):
            tbl.add_row("Endpoint", Text(str(status["base_url"])))
        if status.get("pid"):
            tbl.add_row("PID", str(status["pid"]))
        if status.get("n_ctx"):
            tbl.add_row(
                "Context / KV",
                f"{int(status['n_ctx']):,} tokens · {status.get('kv_cache', 'int8')} · Vision={status.get('vision_enabled')}",
            )
        gpu = _gpu_brief()
        if gpu:
            tbl.add_row("GPU VRAM", gpu)
        self.console.print(Panel(tbl, title=Text(f"Local Runtime · {backend}"), border_style="#1e3a5f"))

    def render_verify(self, res: dict[str, Any]) -> None:
        passed = bool(res.get("passed"))
        color = "#4ade80" if passed else "#f87171"
        title = f"Verifier: {res.get('verdict')} ({res.get('elapsed_s', 0)}s · rubric={res.get('rubric_source', 'none')})"
        self.console.print(Panel(Markdown(str(res.get("report") or "")), title=Text(title), border_style=color))

    def pick_session(self, rows, **kwargs):
        from darkwing.cli.resume import pick
        return pick(rows, **kwargs)

    def render_sessions(self, rows: list[dict[str, Any]], *, numbers=None) -> None:
        from darkwing.cli.resume import age, clean
        if not rows:
            self.info("No saved sessions yet.", "dim #64748b")
            return
        self.info("  Resume    /resume 1    /resume last    /resume <search>", "#5eead4")
        table = Table.grid(padding=(0, 2))
        for i, row in enumerate(rows, 1):
            sid = row["session_id"]
            table.add_row(Text(str((numbers or {}).get(sid, i)), style="#5eead4"),
                          Text(clean(row["title"]), overflow="ellipsis", no_wrap=True),
                          Text("here" if row.get("here") else clean(Path(row["cwd"]).name), style="#94a3b8"),
                          Text(age(row["updated_at"]), style="#94a3b8"), Text(clean(sid), style="#94a3b8"))
        self.console.print(table)

    def render_resumed(self, agent, row: dict[str, Any]) -> None:
        from darkwing.cli.resume import clean
        from darkwing.tools.file_safety import redact_secrets

        self.console.print()
        title = clean(redact_secrets(row["title"])[0])
        self.console.print(Text(f"  Resumed  {clean(row['session_id'])}    {title}", style="bold #5eead4"))
        self.console.print(Text("  " + clean(agent.cwd), style="#94a3b8", overflow="ellipsis", no_wrap=True))
        for label, message in (("You", agent._last_user_prompt), ("Darkwing", agent._last_reply)):
            if message:
                preview = clean(redact_secrets(message)[0])
                if len(preview) > 320:
                    preview = preview[:140] + " … " + preview[-160:]
                line = Text(f"  {label:<10}", style="#94a3b8")
                line.append(preview, style="#e2e8f0")
                self.console.print(line)
        for item in row.get("preview", "").splitlines():
            if item.startswith(("Last recorded check:", "Recovery observed for ")):
                self.console.print(Text("  " + clean(item), style="#94a3b8"))
        if row.get("model") and row["model"] != agent.settings.model:
            self.info(f"  Using {agent.settings.model}    Saved with {clean(row['model'])}", "#94a3b8")
        self.console.print()

    def render_skills(self, skills: list[Any]) -> None:
        if not skills:
            self.info("No skills discovered.", "dim #64748b")
            return
        tbl = Table(title="Installed Skills", border_style="#1e3a5f", header_style="bold #38bdf8")
        tbl.add_column("Skill", style="bold #4ade80", no_wrap=True)
        tbl.add_column("Description", style="#e2e8f0")
        for s in skills:
            label = f"{s.name} [manual]" if getattr(s, "disable_model_invocation", False) else s.name
            tbl.add_row(Text(label), Text(s.description[:95]))
        self.console.print(tbl)

    def render_safety_prompt(self, command: str, reason: str) -> None:
        self.stop_live()
        body = Text()
        body.append(f"{reason}\n\n", style="bold #f87171")
        body.append(command, style="bold #e2e8f0")
        self.console.print(Panel(body, title="Confirm destructive command", border_style="#f87171"))
