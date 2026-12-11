"""Next-generation 'Flight Deck' Rich + prompt_toolkit terminal UI for Darkwing.

Harmonizes all Darkwing subsystems into a cohesive, low-noise, tactile cockpit:
- 3-Engine local RTX 3090 fleet strip (Qwen4 35B-A3B · Qwen 27B · Flash-Next 125B) + live VRAM fuel bar
- Multi-trigger smart composer: `/` slash command palette + `@file` fuzzy workspace path completer + `!cmd` shell escape
- Tactile keybindings: Alt+Enter / Ctrl+J newline, Ctrl+T toggle thinking, Ctrl+V toggle verbose, Ctrl+O inspect trace
- Live turn phase pipeline (`REASON -> TOOLS -> WRITE`) with real-time tok/s meter & collapsible thought ticker
- Post-turn telemetry hairline + automatic changed-files git delta ribbon + X-ray `/status`, `/thoughts`, `/trace` views
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import time
from typing import Any, Callable, Optional

from rich.console import Console
from rich.live import Live
from rich.markdown import Markdown
from rich.panel import Panel
from rich.rule import Rule
from rich.spinner import Spinner
from rich.syntax import Syntax
from rich.table import Table
from rich.text import Text

from darkwing import __version__
from darkwing.runtime.local_qwen import ENGINE_SPECS

try:
    from prompt_toolkit import PromptSession
    from prompt_toolkit.completion import Completer, Completion
    from prompt_toolkit.formatted_text import HTML
    from prompt_toolkit.history import FileHistory
    from prompt_toolkit.key_binding import KeyBindings
    from prompt_toolkit.styles import Style as PtkStyle
    _HAS_PTK = True
except ImportError:
    _HAS_PTK = False


SLASH_COMMANDS: tuple[tuple[str, str], ...] = (
    ("/setup", "Interactive model discovery & provider setup wizard (Local + Cloud)"),
    ("/models", "Scan local servers (Ollama, LM Studio, llama.cpp, Strata) & list saved profiles"),
    ("/connect", "Quick-connect any provider/URL: /connect <claude|openai|openrouter|ollama|url> [model]"),
    ("/profile list", "List saved model profiles in ~/.darkwing/config.yaml"),
    ("/profile save", "Save active model as a named profile: /profile save <name>"),
    ("/profile use", "Switch to a saved profile: /profile use <name>"),
    ("/profile delete", "Delete a saved profile: /profile delete <name>"),
    ("/load", "List or load any installed local model / saved profile (/load [name])"),
    ("/unload", "Stop any running local managed model and free GPU VRAM"),
    ("/use", "Switch active model, saved profile, or local engine (/use <name|off>)"),
    ("/status", "Full Flight Deck X-ray: GPU, Context gauge, MMU, Undo & safety flags"),
    ("/thoughts", "Inspect the full <think> reasoning trace from the last turn"),
    ("/trace", "Inspect the full tool-call timeline & timings from the last turn"),
    ("/think auto", "Adaptive sweet spot: off fast lane -> high (code rescue) / xhigh (logic)"),
    ("/think off", "Instant non-thinking mode (0 think tokens, best for quick Q&A)"),
    ("/think low", "Qwen4 native brief thinking (fast + concise planning)"),
    ("/think high", "Qwen4 native default deep thinking (unclipped 32K, coding sweet spot)"),
    ("/think xhigh", "Qwen4 native max reasoning (unclipped 32K, hard logic & audits)"),
    ("/verbose on", "Stream every tool call permanently (F2)"),
    ("/verbose off", "Compact rolling cockpit drawer (clean default) (F2)"),
    ("/paste", "Attach Windows clipboard screenshot to Vision (or press Alt+V / Ctrl+V)"),
    ("/image", "Attach a local image file: /image <path> [prompt]"),
    ("/verify", "Run fresh-context independent verifier on last turn"),
    ("/verify auto on", "Auto-verify after every code-editing turn"),
    ("/verify auto off", "Disable automatic post-turn verifier"),
    ("/undo", "Revert file edits from last N turns (/undo [N])"),
    ("/diff", "Show syntax-highlighted git diff in workspace"),
    ("/hybrid on", "Enable opt-in hybrid cloud escalation router"),
    ("/hybrid off", "Disable hybrid router (strict local routing)"),
    ("/local on", "Lock session to strict air-gapped local-only mode"),
    ("/local off", "Release strict local-only session lock"),
    ("/web on", "Enable opt-in SSRF-safe web_fetch docs tool"),
    ("/web off", "Disable web_fetch (air-gapped local mode)"),
    ("/init", "Create or refresh DARKWING.md in project root (/init --force)"),
    ("/sharpen", "Rewrite a terse prompt or toggle auto-sharpen (on|off)"),
    ("/compress", "Compact older conversation turns cleanly"),
    ("/refine", "Audit recent traces for recurring friction (/refine [export|<dir>])"),
    ("/model", "Show or switch custom model/endpoint: /model <name> [base_url]"),
    ("/memory", "Inspect persistent MEMORY.md & USER.md"),
    ("/skills", "List discovered Markdown skills"),
    ("/learn", "Crystallize session lessons into a reusable skill / DARKWING.md"),
    ("/resume", "List recent sessions or resume by session_id"),
    ("/export", "Export current conversation transcript to Markdown"),
    ("/new", "Start a fresh conversation session"),
    ("/clear", "Clear screen and redraw Flight Deck header (Ctrl+L)"),
    ("/help", "Show commands, @file mentions, !shell escape & shortcuts"),
    ("/exit", "Quit Darkwing"),
)

_TOOL_ICONS: dict[str, tuple[str, str]] = {
    "read_file": ("◇", "#38bdf8"),
    "write_file": ("✎", "#e879f9"),
    "patch": ("✎", "#e879f9"),
    "search_files": ("⌕", "#60a5fa"),
    "terminal": ("⚡", "#fbbf24"),
    "code_mode": ("🐍", "#4ade80"),
    "todo": ("☑", "#22d3ee"),
    "memory": ("◈", "#34d399"),
    "read_archive": ("◈", "#38bdf8"),
    "speculate": ("◈", "#22d3ee"),
    "delegate_task": ("⑂", "#c084fc"),
    "web_fetch": ("◎", "#60a5fa"),
    "process_manage": ("⚡", "#94a3b8"),
    "tool_search": ("⌕", "#94a3b8"),
    "forensic_audit": ("◈", "#fb923c"),
    "save_skill": ("★", "#facc15"),
    "tool_call": ("▸", "#c084fc"),
}

_SKIP_DIRS = frozenset({
    ".git", ".venv", "venv", "node_modules", "__pycache__", ".pytest_cache",
    ".ruff_cache", ".mypy_cache", "dist", "build", ".next", "target", ".darkwing",
    "AppData", "Application Data", "Local Settings", "Contacts", "Searches",
    "Music", "Pictures", "Videos", "Downloads", "OneDrive", "models", "cuda",
})

_MENTION_RE = re.compile(r"(?:^|\s)@([A-Za-z0-9_./\\-]{1,160})$")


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
    branch = ""
    dirty = 0
    try:
        r = subprocess.run(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=1.0,
            check=False,
        )
        if r.returncode == 0:
            branch = r.stdout.strip()
    except Exception:
        return "", 0
    if not branch:
        return "", 0
    try:
        r2 = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=normal"],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=1.0,
            check=False,
        )
        if r2.returncode == 0:
            dirty = sum(1 for ln in r2.stdout.splitlines() if ln.strip())
    except Exception:
        pass
    return branch, dirty


def git_dirty_snapshot(cwd: str) -> dict[str, str]:
    """Snapshot git porcelain status per relative path to compute post-turn touched files."""
    if not _in_git_repo(cwd):
        return {}
    try:
        r = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=normal"],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=1.0,
            check=False,
        )
        if r.returncode != 0:
            return {}
        out: dict[str, str] = {}
        for ln in r.stdout.splitlines():
            if len(ln) >= 4:
                out[ln[3:].strip()] = ln[:2]
        return out
    except Exception:
        return {}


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
        self._tool_steps: list[dict[str, Any]] = []
        self._turn_start: float = 0.0
        self._first_tok_ts: float = 0.0
        self._stream_chars: int = 0
        self._reasoning_chars: int = 0
        self._phase: str = "idle"  # reason | tools | write | idle
        self._live_kind: str = ""  # "" | "activity" | "stream"
        self._last_status_label: str = "Working..."
        self._last_stream_render_ts: float = 0.0
        self._last_reason_render_ts: float = 0.0
        self._stream_dirty: bool = False

        # Pending composer image attachments (Alt+V / Ctrl+V) & live type-ahead queue state
        self.pending_images: list[Path] = []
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
        if _HAS_PTK and sys.stdin.isatty():
            style = PtkStyle.from_dict({
                "prompt.edge": "bold #38bdf8",
                "prompt.arrow": "bold #22d3ee",
                "bottom-toolbar": "bg:#0b1220 #94a3b8",
                "bottom-toolbar.key": "bold #f1f5f9",
                "bottom-toolbar.q4": "bold #38bdf8",
                "bottom-toolbar.ok": "bold #4ade80",
                "bottom-toolbar.flash": "bold #c084fc",
                "bottom-toolbar.warn": "bold #fbbf24",
                "bottom-toolbar.off": "#f87171",
                "bottom-toolbar.dim": "#64748b",
                "completion-menu.completion": "bg:#0f172a #e2e8f0",
                "completion-menu.completion.current": "bg:#0284c7 #ffffff bold",
                "completion-menu.meta.completion": "bg:#090f1d #94a3b8",
                "completion-menu.meta.completion.current": "bg:#0369a1 #e0f2fe",
            })
            kb = self._build_keybindings()
            self._ptk_session = PromptSession(
                history=FileHistory(str(history_path)),
                completer=_DarkwingCompleter(self._cwd_getter),
                complete_while_typing=True,
                key_bindings=kb,
                style=style,
            )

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

    def _build_keybindings(self) -> Any:
        kb = KeyBindings()

        @kb.add("c-j")
        @kb.add("escape", "enter")
        def _newline(event) -> None:
            event.current_buffer.insert_text("\n")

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
                    event.current_buffer.insert_text(txt.replace("\r\n", "\n").replace("\r", "\n"))
                    event.app.invalidate()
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
        gpu = _gpu_metrics()

        # Derive engine statuses gracefully if called with legacy qwen_state-only signature
        if engine_statuses is None:
            engine_statuses = {
                "qwen4": {"state": "off"},
                "qwen": {"state": qwen_state},
                "strata": {"state": "off"},
            }
            if qwen_state == "ready" and active_engine is None:
                active_engine = "qwen"

        self.console.print()
        # Top editorial hairline
        brand = Text()
        brand.append("◈ DARKWING ", style="bold #38bdf8")
        brand.append(f"v{__version__}", style="dim #94a3b8")
        brand.append("  ·  Flight Deck", style="dim #64748b")
        self.console.print(Rule(brand, style="#1e3a5f", align="left"))

        # Local engine fleet strip (dynamic — shows ONLY installed or running local models)
        if managed_engines_available:
            fleet = Text("  Models    ", style="dim #64748b")
            accent_by_key = {"qwen4": "#38bdf8", "qwen35": "#22d3ee", "qwen": "#4ade80", "strata": "#c084fc"}
            if engine_catalog is not None:
                engine_pills = [
                    (
                        str(item["key"]),
                        f"{item['short']} · {int(item['context_length']) // 1024}K",
                        accent_by_key.get(str(item["key"]), "#38bdf8"),
                        str(item.get("state") or "off"),
                    )
                    for item in engine_catalog
                ]
            else:
                engine_pills = [
                    (k, f"{ENGINE_SPECS[k]['short']} · {int(ENGINE_SPECS[k]['context_length']) // 1024}K", accent_by_key.get(k, "#38bdf8"), str((engine_statuses.get(k) or {}).get("state", "off")))
                    for k in ("qwen4", "qwen35", "qwen", "strata")
                    if k in engine_statuses
                ]
            for idx, (_ekey, label, accent, st) in enumerate(engine_pills):
                if idx:
                    fleet.append("   │   ", style="dim #334155")
                if st == "ready":
                    fleet.append("● ", style=f"bold {accent}")
                    fleet.append(label, style=f"bold {accent}")
                elif st == "loading":
                    fleet.append("◐ ", style="bold #fbbf24")
                    fleet.append(f"{label} (loading)", style="#fbbf24")
                else:
                    fleet.append("○ ", style="dim #475569")
                    fleet.append(label, style="dim #64748b")
            if engine_pills:
                self.console.print(fleet)
        else:
            hint = Text("  Providers ", style="dim #64748b")
            hint.append("/setup", style="bold #38bdf8")
            hint.append(" · ", style="dim #334155")
            hint.append("/models", style="bold #4ade80")
            hint.append(" · ", style="dim #334155")
            hint.append("/connect <claude|openai|ollama|url>", style="dim #94a3b8")
            self.console.print(hint)

        # Workspace + GPU Fuel Bar + Safeguards
        meta = Table.grid(padding=(0, 2))
        meta.add_column(style="dim #64748b", width=11, no_wrap=True)
        meta.add_column(style="#e2e8f0")

        ws = Text(cwd, style="#e2e8f0")
        if branch:
            ws.append(f"  ({branch}", style="bold #a78bfa")
            if dirty:
                ws.append(f" · {dirty} dirty", style="#fbbf24")
            else:
                ws.append(" · clean", style="#4ade80")
            ws.append(")", style="bold #a78bfa")
        meta.add_row("  Workspace", ws)

        rt = Text()
        rt.append(model, style="bold #38bdf8")
        rt.append(f"  ({ctx_limit // 1024}K ctx · {max_output_tokens // 1024}K out)", style="dim #94a3b8")
        if gpu:
            f_bar, e_bar, bar_col = _fuel_bar_parts(gpu["pct"], width=8)
            rt.append("   │   VRAM ", style="dim #64748b")
            if f_bar:
                rt.append(f_bar, style=bar_col)
            if e_bar:
                rt.append(e_bar, style="#334155")
            rt.append(f" {gpu['used_mib']/1024:.1f}/{gpu['total_mib']/1024:.0f} GB · {gpu['temp_c']}°C", style="dim #cbd5e1")
        meta.add_row("  Active", rt)

        caps = Text()
        if project_md is not None:
            tag = "created" if project_md_created else "loaded"
            caps.append(f"DARKWING.md ({tag})", style="#4ade80")
        else:
            caps.append("DARKWING.md (none)", style="dim #64748b")
        caps.append(f"  ·  Skills: {skills_count}", style="dim #cbd5e1")
        caps.append("  ·  MMU · Savepoint · Undo", style="dim #94a3b8")
        eff = (thinking_effort or ("high" if thinking_on else "auto")).lower()
        eff_style = {
            "xhigh": "bold #c084fc",
            "high": "bold #38bdf8",
            "low": "bold #22d3ee",
            "off": "dim #94a3b8",
            "auto": "bold #4ade80",
        }.get(eff, "#38bdf8")
        caps.append("  ·  Think: ", style="dim #64748b")
        caps.append(eff.upper(), style=eff_style)
        if local_only:
            caps.append("  ·  LOCAL-ONLY", style="bold #4ade80")
        elif hybrid_on:
            caps.append("  ·  HYBRID", style="bold #fbbf24")
        if web_on:
            caps.append("  ·  WEB", style="bold #60a5fa")
        meta.add_row("  Systems", caps)

        self.console.print(meta)
        rail = Text(
            "  /load · /models · @file · !cmd · Alt+V img · /status · /help   │   ^T think · F2 verbose · ^O trace · type while thinking",
            style="dim #64748b",
        )
        self.console.print(rail)
        self.console.print(Rule(style="#1e293b"))
        self.console.print()

    def prompt_user(self, toolbar_fn: Callable[[], Any], *, default: str = "") -> str:
        if self._ptk_session is not None:
            def _prompt_msg():
                n_img = len(self.pending_images)
                if n_img:
                    return HTML(
                        f"<prompt.edge>◈</prompt.edge> "
                        f"<bottom-toolbar.flash>[📎{n_img}]</bottom-toolbar.flash> "
                        f"<prompt.arrow>❯</prompt.arrow> "
                    )
                return HTML("<prompt.edge>◈</prompt.edge> <prompt.arrow>❯</prompt.arrow> ")

            return self._ptk_session.prompt(
                _prompt_msg,
                bottom_toolbar=toolbar_fn,
                default=default,
            )
        return input("◈ ❯ ")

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
        width: Optional[int] = None,
    ) -> Any:
        if not _HAS_PTK:
            return ""
        cols = width if width is not None else shutil.get_terminal_size((120, 30)).columns

        if active_engine == "qwen4":
            eng_html = "<bottom-toolbar.q4>● Qwen4 35B</bottom-toolbar.q4>"
        elif active_engine == "qwen35":
            eng_html = "<bottom-toolbar.ok>● Qwen3.5 9B</bottom-toolbar.ok>"
        elif active_engine == "strata":
            eng_html = "<bottom-toolbar.flash>● Flash 125B</bottom-toolbar.flash>"
        elif active_engine == "qwen" or qwen_ready:
            eng_html = "<bottom-toolbar.ok>● Qwen 27B</bottom-toolbar.ok>"
        else:
            eng_html = (
                "<bottom-toolbar.off>○ Offline</bottom-toolbar.off>"
                if cols < 105
                else "<bottom-toolbar.off>○ Offline (/load · /models)</bottom-toolbar.off>"
            )

        pct = int(round((last_ctx_tokens / max(1, ctx_limit)) * 100.0)) if last_ctx_tokens else 0
        ctx_tag = "bottom-toolbar.off" if pct >= 80 else ("bottom-toolbar.warn" if pct >= 58 else "bottom-toolbar.key")
        if cols < 96:
            ctx_s = (
                f"<{ctx_tag}>{pct}%</{ctx_tag}> ({last_ctx_tokens/1000:.0f}k/{ctx_limit//1024}k)"
                if last_ctx_tokens
                else f"<bottom-toolbar.dim>0/{ctx_limit//1024}k</bottom-toolbar.dim>"
            )
        else:
            bar, _ = _fuel_bar(pct, width=6 if cols < 125 else 8)
            ctx_s = (
                f"<{ctx_tag}>{bar} {pct}%</{ctx_tag}> ({last_ctx_tokens/1000:.1f}k/{ctx_limit//1024}k)"
                if last_ctx_tokens
                else f"<bottom-toolbar.dim>{bar} 0/{ctx_limit//1024}k</bottom-toolbar.dim>"
            )

        eff = (thinking_effort or ("high" if thinking_on else "auto")).lower()
        pills: list[str] = [f"think:{eff}"]
        if undo_depth > 0:
            pills.append(f"undo:{undo_depth}")
        if local_only:
            pills.append("local")
        elif hybrid_on:
            pills.append("hybrid")
        if sharpen_on:
            pills.append("sharpen")
        if web_on:
            pills.append("web")
        if self.pending_images:
            pills.append(f"📎{len(self.pending_images)} img")

        flash_msg, flash_until = self._flash_notice
        if flash_msg and time.monotonic() < flash_until:
            right = f"<bottom-toolbar.warn>★ {flash_msg}</bottom-toolbar.warn>"
        elif cols >= 140:
            right = "<bottom-toolbar.dim>Alt+V img · @file · !sh · ^T think · F2 verbose · ^O trace</bottom-toolbar.dim>"
        elif cols >= 112:
            right = "<bottom-toolbar.dim>Alt+V img · @file · ^T · F2 · ^O · /help</bottom-toolbar.dim>"
        elif cols >= 96:
            right = "<bottom-toolbar.dim>Alt+V · ^T · ^O · /help</bottom-toolbar.dim>"
        else:
            right = "<bottom-toolbar.dim>Alt+V · /help</bottom-toolbar.dim>"

        return HTML(
            f" {eng_html} │ {ctx_s} │ <bottom-toolbar.key>{' · '.join(pills)}</bottom-toolbar.key> │ {right} "
        )

    def start_turn_display(self) -> None:
        with self._live_lock:
            self._turn_start = time.monotonic()
            self._first_tok_ts = 0.0
            self._stream_chars = 0
            self._reasoning_chars = 0
            self._stream_buf = []
            self._reasoning_buf = []
            self._tool_steps = []
            self._phase = "reason"
            self._live_kind = ""
            self._last_status_label = "Routing & Thinking"
            self._last_stream_render_ts = 0.0
            self._last_reason_render_ts = 0.0
            self._stream_dirty = False
            self._typeahead_draft = ""
            self._typeahead_queued = []
            self._typeahead_images = 0
            self._typeahead_notice = ("", 0.0)
            self.console.print()
            self._render_activity_live("Routing & Thinking")

    def _build_typeahead_rows(self) -> list[Text]:
        rows: list[Text] = []
        if self._typeahead_queued:
            q_cnt = len(self._typeahead_queued)
            for idx, qtxt in enumerate(self._typeahead_queued[-2:], 1):
                qrow = Text("  ↳ ", style="bold #22d3ee")
                lbl = f"Queued ({q_cnt}): " if idx == 1 else "          "
                qrow.append(lbl, style="bold #22d3ee")
                qrow.append(self._clean_brief(qtxt, 86), style="#cbd5e1")
                rows.append(qrow)
        if self._typeahead_draft or self._typeahead_images:
            drow = Text("  ❯ ", style="bold #38bdf8")
            if self._typeahead_images:
                drow.append(f"[📎{self._typeahead_images}] ", style="bold #c084fc")
            shown = self._typeahead_draft[-92:] if len(self._typeahead_draft) > 92 else self._typeahead_draft
            drow.append(shown, style="bold #f1f5f9")
            drow.append("▌", style="bold #38bdf8")
            drow.append("   Enter queue · Esc clear", style="dim #64748b")
            rows.append(drow)
        else:
            n_msg, n_until = self._typeahead_notice
            if n_msg and time.monotonic() < n_until:
                nrow = Text("  · ", style="#fbbf24")
                nrow.append(n_msg, style="#fbbf24")
                rows.append(nrow)
            else:
                hint = Text("  ↳ ", style="dim #334155")
                hint.append("Type anytime to queue/steer · Alt+V img · Esc cancel", style="dim #475569")
                rows.append(hint)
        return rows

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

    def show_steer_injected(self, text: str, image_count: int = 0) -> None:
        with self._live_lock:
            self.stop_live()
            row = Text("  ↳ Steered: ", style="bold #22d3ee")
            row.append(self._clean_brief(text, 90), style="#e2e8f0")
            if image_count:
                row.append(f" (+{image_count} img)", style="bold #c084fc")
            self.console.print(row)
            self._render_activity_live("Applying follow-up")

    def _live_tok_s(self) -> float:
        total_chars = self._stream_chars + self._reasoning_chars
        if total_chars < 16 or self._first_tok_ts <= 0.0:
            return 0.0
        dt = max(time.monotonic() - self._first_tok_ts, 0.05)
        # ~3.7 chars per token for mixed English + code
        return (total_chars / 3.7) / dt

    def _phase_strip(self, status_label: str) -> Text:
        el = max(0.0, time.monotonic() - self._turn_start)
        tps = self._live_tok_s()
        hdr = Text()
        phases = [("reason", "REASON"), ("tools", "TOOLS"), ("write", "WRITE")]
        order = {"reason": 0, "tools": 1, "write": 2, "idle": -1}
        cur_ord = order.get(self._phase, 0)
        for idx, (pk, plabel) in enumerate(phases):
            if idx:
                hdr.append(" › ", style="dim #334155")
            if pk == self._phase:
                col = "#c084fc" if pk == "reason" else ("#fbbf24" if pk == "tools" else "#4ade80")
                hdr.append(f"● {plabel}", style=f"bold {col}")
            elif order[pk] < cur_ord:
                hdr.append(f"✓ {plabel}", style="dim #4ade80")
            else:
                hdr.append(f"○ {plabel}", style="dim #475569")

        hdr.append(f"   {status_label}", style="bold #38bdf8")
        hdr.append(f"  ·  {el:.1f}s", style="dim #cbd5e1")
        if tps >= 5.0:
            hdr.append(f" · ~{tps:.0f} tok/s", style="bold #22d3ee")
        total = len(self._tool_steps)
        if total:
            ok_cnt = sum(1 for s in self._tool_steps if s.get("status") == "ok")
            err_cnt = sum(1 for s in self._tool_steps if s.get("status") == "err")
            hdr.append(f"  ·  {total} step{'s' if total != 1 else ''} (", style="dim #94a3b8")
            hdr.append(f"{ok_cnt}✓", style="#4ade80")
            if err_cnt:
                hdr.append(f" {err_cnt}✗", style="#fbbf24")
            hdr.append(")", style="dim #94a3b8")
        hdr.append("   Esc to cancel", style="dim #475569")
        return hdr

    def _render_activity_live(self, status_label: str = "Working...") -> None:
        """Compact transient Flight Deck live strip: phase pipeline, tok/s, rolling thought glass, tool steps, live type-ahead."""
        with self._live_lock:
            self._last_status_label = status_label
            body = Table.grid(padding=(0, 0))
            body.add_row(Spinner("dots", text=self._phase_strip(status_label), style="#38bdf8"))

            if self._reasoning_buf:
                r_text = "".join(self._reasoning_buf).strip()
                r_lines = [ln.strip() for ln in r_text.splitlines() if ln.strip()][-3:]
                if r_lines:
                    thought = Text()
                    thought.append("  ┄ ", style="#7c3aed")
                    thought.append("\n  ┄ ".join(ln[:108] for ln in r_lines), style="italic dim #c4b5fd")
                    body.add_row(thought)

            if not self.verbose_tools and self._tool_steps:
                for st in self._tool_steps[-4:]:
                    row = Text("  ")
                    st_flag = st.get("status", "run")
                    if st_flag == "ok":
                        row.append("✓ ", style="#4ade80")
                    elif st_flag == "err":
                        row.append("✗ ", style="#fbbf24")
                    else:
                        row.append("▸ ", style="#38bdf8")
                    row.append(f"{st['name']}", style=f"bold {st.get('color', '#fbbf24')}")
                    if st.get("brief"):
                        row.append(f"  {st['brief']}", style="#cbd5e1")
                    if st.get("meta"):
                        row.append(f"  ({st['meta']})", style="dim #64748b")
                    elif st.get("elapsed_s"):
                        row.append(f"  ({st['elapsed_s']:.2f}s)", style="dim #64748b")
                    body.add_row(row)

            for ta_row in self._build_typeahead_rows():
                body.add_row(ta_row)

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
            self._phase = "reason"
            self._reasoning_buf.append(tok)
            self._reasoning_chars += len(tok)
            # Throttle live redraws to ~14 Hz so 300+ tok/s streaming stays smooth & O(1) CPU per token
            if (now - self._last_reason_render_ts) >= 0.07:
                self._last_reason_render_ts = now
                self._render_activity_live("Reasoning")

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
        if in_fence:
            body = f"```{fence_lang}\n{body}"
        return body, True

    def _render_stream_markdown(self) -> None:
        with self._live_lock:
            text = "".join(self._stream_buf)
            view_text, clipped = self._window_stream_text(text)
            grid = Table.grid(padding=(0, 0))
            if clipped:
                grid.add_row(Text("  ↑ earlier lines streaming cleanly — full output prints on completion", style="dim #475569"))
            grid.add_row(Markdown(view_text, code_theme="monokai"))
            for ta_row in self._build_typeahead_rows():
                grid.add_row(ta_row)
            if self._live is None or self._live_kind != "stream":
                self.stop_live()
                self._live = Live(
                    grid,
                    console=self.console,
                    refresh_per_second=12,
                    transient=True,
                    vertical_overflow="crop",
                )
                self._live_kind = "stream"
                self._live.start()
            else:
                self._live.update(grid, refresh=True)
            self._stream_dirty = False

    def on_token(self, tok: str) -> None:
        now = time.monotonic()
        with self._live_lock:
            if self._first_tok_ts <= 0.0:
                self._first_tok_ts = now
            self._phase = "write"
            self._stream_buf.append(tok)
            self._stream_chars += len(tok)
            self._stream_dirty = True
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

    def flush_assistant_block(self) -> None:
        with self._live_lock:
            text = "".join(self._stream_buf)
            if self._live_kind == "stream":
                self.stop_live()
            self._stream_buf = []
            self._stream_dirty = False
            if text.strip():
                self.console.print(Markdown(text, code_theme="monokai"))
                self.console.print()

    @staticmethod
    def _clean_brief(raw: str, limit: int = 76) -> str:
        one_line = " ".join((raw or "").replace("\r", " ").replace("\n", " ↵ ").split())
        return (one_line[: limit - 1] + "…") if len(one_line) > limit else one_line

    def show_tool_call(self, name: str, args: dict[str, Any]) -> None:
        if self._stream_buf:
            self.flush_assistant_block()
        self._phase = "tools"
        icon, color = _TOOL_ICONS.get(name, ("▸", "#c084fc"))
        raw_brief = ""
        if name == "tool_call":
            inner = str(args.get("name") or "")
            iargs = args.get("arguments") or {}
            b = str(iargs.get("path") or iargs.get("command") or iargs.get("digest") or iargs.get("url") or "")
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
            "status": "run",
            "meta": "",
            "started_at": time.monotonic(),
            "elapsed_s": 0.0,
        })

        if self.verbose_tools:
            self.stop_live()
            line = Text("  ")
            line.append(f"{icon} ", style=f"bold {color}")
            line.append(f"{name}", style=f"bold {color}")
            if brief:
                line.append(f"  {brief}", style="#cbd5e1")
            self.console.print(line)
        else:
            self._render_activity_live(f"Running {name}")

    def show_tool_result(self, name: str, result_str: str) -> None:
        try:
            data = json.loads(result_str) if result_str.strip().startswith("{") else {}
        except Exception:
            data = {}
        st_entry = self._tool_steps[-1] if self._tool_steps else None
        status = "ok"
        meta = ""
        if isinstance(data, dict):
            if data.get("blocked"):
                status, meta = "err", "blocked"
            elif data.get("cancelled"):
                status, meta = "err", "cancelled"
            elif data.get("error"):
                status, meta = "err", self._clean_brief(str(data["error"]).splitlines()[0], 44)
            elif name == "terminal" and "exit_code" in data:
                rc = int(data["exit_code"])
                el = data.get("elapsed_s", "")
                status = "ok" if rc == 0 else "err"
                meta = f"exit={rc} ({el}s)"
            elif name in ("patch", "write_file") and data.get("success"):
                diags = data.get("diagnostics")
                meta = f"⚠ {len(diags)} diag(s)" if diags else "saved"
            elif name == "speculate":
                st = str(data.get("status", ""))
                status = "ok" if st == "passed" else "err"
                meta = f"{st} (promoted={data.get('promoted')})"
        if st_entry is not None:
            st_entry["status"] = status
            st_entry["meta"] = meta
            st_entry["elapsed_s"] = round(max(0.0, time.monotonic() - float(st_entry.get("started_at", time.monotonic()))), 2)

        if self.verbose_tools:
            dur = f" · {st_entry['elapsed_s']:.2f}s" if st_entry else ""
            if status == "ok":
                self.console.print(f"    [#4ade80]✓ {meta or 'ok'}[/#4ade80][dim #64748b]{dur}[/dim #64748b]")
            else:
                self.console.print(f"    [#fbbf24]✗ {meta or 'failed'}[/#fbbf24][dim #64748b]{dur}[/dim #64748b]")
        if self._reasoning_buf:
            self.last_reasoning = (self.last_reasoning + "\n\n" + "".join(self._reasoning_buf)).strip()
            self._reasoning_buf = []
        self._phase = "reason"
        self._render_activity_live("Synthesizing")

    def finish_turn(
        self,
        res: dict[str, Any],
        *,
        ctx_limit: int,
        touched_files: Optional[list[str]] = None,
        undo_depth: int = 0,
    ) -> None:
        streamed_text = "".join(self._stream_buf)
        if self._reasoning_buf:
            self.last_reasoning = (
                (self.last_reasoning + "\n\n" if self.last_reasoning else "") + "".join(self._reasoning_buf)
            ).strip()
        self.last_tool_steps = list(self._tool_steps)
        self.last_turn_meta = dict(res)

        tps = self._live_tok_s()
        self.stop_live()
        self._stream_buf = []
        self._stream_dirty = False
        self._reasoning_buf = []
        self._phase = "idle"

        if not self.verbose_tools and self._tool_steps:
            ok_cnt = sum(1 for s in self._tool_steps if s.get("status") == "ok")
            err_cnt = sum(1 for s in self._tool_steps if s.get("status") == "err")
            summary = Text("  ⚡ ", style="#a78bfa")
            summary.append(
                f"{len(self._tool_steps)} tool step{'s' if len(self._tool_steps) != 1 else ''} ",
                style="dim #cbd5e1",
            )
            summary.append(f"({ok_cnt}✓", style="#4ade80")
            if err_cnt:
                summary.append(f" {err_cnt}✗", style="#fbbf24")
            summary.append(")  ", style="dim #94a3b8")
            summary.append("/trace or ^O to inspect", style="dim #64748b")
            self.console.print(summary)
            self.console.print()
        self._tool_steps = []

        if res.get("cancelled"):
            if streamed_text.strip():
                self.console.print(Markdown(streamed_text, code_theme="monokai"))
            self.console.print("\n[#fbbf24]■ Cancelled active turn — session intact.[/#fbbf24]\n")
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
            ribbon = Text("  ✎ Touched: ", style="bold #e879f9")
            ribbon.append(f"{shown}{more}", style="#e2e8f0")
            ribbon.append("   ·   /diff · /undo · /verify", style="dim #64748b")
            self.console.print()
            self.console.print(ribbon)

        el = float(res.get("elapsed_s", 0) or 0)
        calls = int(res.get("api_calls", 0) or 0)
        pt = int(res.get("prompt_tokens", 0) or 0)
        ct = int(res.get("cached_tokens", 0) or 0)
        comp_tok = int(res.get("completion_tokens", 0) or 0)
        # Prefer exact server completion_tokens / elapsed if available
        eff_tps = (comp_tok / el) if (comp_tok > 20 and el > 0.1) else tps
        tps_s = f" · {eff_tps:.0f} tok/s" if eff_tps >= 5.0 else ""
        kv_s = f" · {int(round(100.0 * ct / pt))}% KV" if pt > 0 and ct > 0 else ""
        ctx_pct = int(round(100.0 * pt / max(1, ctx_limit * max(1, calls)))) if pt > 0 else 0
        undo_s = f" · {undo_depth} undo" if undo_depth > 0 else ""
        extra = " · verified" if res.get("prefinish_gate_triggered") else ""
        meta = f" {el:.1f}s{tps_s} · {calls} call{'s' if calls != 1 else ''} · {pt:,} tok{kv_s} · ~{ctx_pct}% ctx{undo_s}{extra} "
        self.console.print()
        self.console.print(Rule(Text(meta, style="dim #64748b"), style="#1e293b", align="right"))
        self.console.print()

    def info(self, msg: str, style: str = "#38bdf8") -> None:
        self.console.print(f"[{style}]{msg}[/{style}]")

    def success(self, msg: str) -> None:
        self.console.print(f"[#4ade80]✓[/#4ade80] {msg}")

    def warn(self, msg: str) -> None:
        self.console.print(f"[#fbbf24]![/#fbbf24] {msg}")

    def error(self, msg: str) -> None:
        self.console.print(f"[#f87171]✗[/#f87171] {msg}")

    def render_help(self) -> None:
        tbl = Table(title="Darkwing Flight Deck — Commands & Shortcuts", border_style="#1e3a5f", header_style="bold #38bdf8")
        tbl.add_column("Command / Syntax", style="bold #e2e8f0", no_wrap=True)
        tbl.add_column("Description", style="#94a3b8")
        tbl.add_row("@path/to/file", "Fuzzy-attach workspace file path directly in any prompt (Tab)")
        tbl.add_row("!<shell cmd>", "Run a local shell command immediately without calling the LLM")
        tbl.add_row("Alt+Enter / Ctrl+J", "Insert newline in multiline prompt")
        tbl.add_row("Alt+V / Ctrl+V", "Paste clipboard screenshot into prompt (Ctrl+V falls back to text)")
        tbl.add_row("Alt+X", "Clear pending attached screenshot(s)")
        tbl.add_row("Type while thinking", "Queue follow-up or steer mid-turn (Enter to queue, Esc to clear/cancel)")
        tbl.add_row("Ctrl+T / F2 / Ctrl+O", "Toggle Thinking / Verbose tools / Inspect last Trace & Thoughts")
        for cmd, desc in SLASH_COMMANDS:
            tbl.add_row(cmd, desc)
        self.console.print(tbl)

    def render_engines(
        self,
        statuses: dict[str, dict[str, Any]],
        active_model: str,
        *,
        catalog: Optional[list[dict[str, Any]]] = None,
    ) -> None:
        tbl = Table(title="Local Managed Models (Auto-Detected)", border_style="#1e3a5f", header_style="bold #38bdf8")
        tbl.add_column("Model", style="bold #e2e8f0", no_wrap=True)
        tbl.add_column("Command", style="bold #38bdf8", no_wrap=True)
        tbl.add_column("State", no_wrap=True)
        tbl.add_column("Context / KV", style="#cbd5e1", no_wrap=True)
        tbl.add_column("Speed", style="#22d3ee", no_wrap=True)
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
            for k in ("qwen4", "qwen35", "qwen", "strata")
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
            tbl.add_row(str(item["label"]), cmd_lbl, pill, ctx_lbl, str(item["speed"]), str(item["note"]))
        self.console.print(tbl)
        gpu = _gpu_brief()
        if gpu:
            self.info(f"  Active model: {active_model}   │   GPU VRAM: {gpu}   │   /unload to free VRAM", "dim #94a3b8")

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
    ) -> None:
        gpu = _gpu_metrics()
        branch, dirty = _git_info(agent.cwd)
        ctx_limit = int(agent.settings.context_length or 131072)
        pct = round(100.0 * last_ctx_tokens / max(1, ctx_limit), 1) if last_ctx_tokens else 0.0
        cf, ce, ctx_col = _fuel_bar_parts(pct, width=16)

        tbl = Table.grid(padding=(0, 2))
        tbl.add_column(style="dim #64748b", width=16, no_wrap=True)
        tbl.add_column(style="#e2e8f0")

        tbl.add_row("Model", f"[bold #38bdf8]{agent.settings.model}[/bold #38bdf8]  [dim]({agent.settings.base_url})[/dim]")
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
            for k in ("qwen4", "qwen35", "qwen", "strata")
            if k in statuses
        )
        if eng_summary:
            tbl.add_row("Local Models", eng_summary)
        ws_str = agent.cwd + (f" ({branch}, {dirty} dirty)" if branch else "")
        tbl.add_row("Workspace", ws_str)
        undo_depth = int(getattr(agent.undo_mgr, "turn_count", 0) or 0)
        mmu_count = (
            agent.mmu.blob_count()
            if getattr(agent, "mmu", None) is not None and hasattr(agent.mmu, "blob_count")
            else 0
        )
        tbl.add_row("Session / Undo", f"id={agent.settings.session_id}  ·  undo_points={undo_depth}  ·  mmu_blobs={mmu_count}")
        eff = str(getattr(agent.settings, "thinking_effort", None) or ("high" if agent.settings.enable_thinking else "auto")).upper()
        flags = (
            f"thinking={eff}  ·  "
            f"hybrid={'ON' if hybrid_on else 'off'}  ·  "
            f"local_only={'ON' if local_only else 'off'}  ·  "
            f"web={'ON' if web_on else 'off'}  ·  "
            f"sharpen={'ON' if sharpen_on else 'off'}"
        )
        tbl.add_row("Flags", flags)
        self.console.print(Panel(tbl, title="◈ Darkwing Flight Deck — Live Status", border_style="#1e3a5f"))

    def render_thoughts(self) -> None:
        if not self.last_reasoning.strip():
            self.info("No reasoning trace captured from the last turn.", "dim #64748b")
            return
        self.console.print(
            Panel(
                Text(self.last_reasoning[-12000:], style="#ddd6fe"),
                title=f"💭 Last Turn Reasoning ({len(self.last_reasoning):,} chars)",
                border_style="#7c3aed",
            )
        )

    def render_trace(self) -> None:
        if not self.last_tool_steps:
            self.info("No tool steps recorded in the last turn.", "dim #64748b")
            return
        tbl = Table(title="⚡ Last Turn Tool Timeline", border_style="#1e3a5f", header_style="bold #38bdf8")
        tbl.add_column("#", style="dim #64748b", justify="right", no_wrap=True)
        tbl.add_column("Tool", style="bold #e2e8f0", no_wrap=True)
        tbl.add_column("Target / Args", style="#cbd5e1")
        tbl.add_column("Status", no_wrap=True)
        tbl.add_column("Time", justify="right", style="dim #94a3b8", no_wrap=True)
        for idx, st in enumerate(self.last_tool_steps, 1):
            ok = st.get("status") == "ok"
            st_lbl = f"[#4ade80]✓ {st.get('meta') or 'ok'}[/#4ade80]" if ok else f"[#fbbf24]✗ {st.get('meta') or 'err'}[/#fbbf24]"
            tbl.add_row(str(idx), f"{st.get('icon', '▸')} {st['name']}", str(st.get("brief") or ""), st_lbl, f"{st.get('elapsed_s', 0.0):.2f}s")
        self.console.print(tbl)

    def render_shell_result(self, command: str, returncode: int, stdout: str, stderr: str, elapsed_s: float) -> None:
        combined = (stdout or "") + (("\n" + stderr) if stderr else "")
        combined = combined.strip() or "(no output)"
        border = "#4ade80" if returncode == 0 else "#f87171"
        title = f"! {self._clean_brief(command, 64)}  ·  exit={returncode} ({elapsed_s:.2f}s)"
        self.console.print(Panel(Text(combined[:8000], style="#e2e8f0"), title=title, border_style=border))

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
        tbl.add_row("Engine", f"[bold #38bdf8]{backend}[/bold #38bdf8]")
        tbl.add_row("State", pill)
        if status.get("base_url"):
            tbl.add_row("Endpoint", str(status["base_url"]))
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
        self.console.print(Panel(tbl, title=f"Local Runtime · {backend}", border_style="#1e3a5f"))

    def render_verify(self, res: dict[str, Any]) -> None:
        passed = bool(res.get("passed"))
        color = "#4ade80" if passed else "#f87171"
        title = f"Verifier: {res.get('verdict')} ({res.get('elapsed_s', 0)}s · rubric={res.get('rubric_source', 'none')})"
        self.console.print(Panel(Markdown(str(res.get("report") or "")), title=title, border_style=color))

    def render_sessions(self, rows: list[dict[str, Any]]) -> None:
        if not rows:
            self.info("No saved sessions yet.", "dim #64748b")
            return
        tbl = Table(title="Recent Sessions", border_style="#1e3a5f", header_style="bold #38bdf8")
        tbl.add_column("Session ID", style="bold #a78bfa", no_wrap=True)
        tbl.add_column("Model", style="#38bdf8", no_wrap=True)
        tbl.add_column("Title", style="#e2e8f0")
        for r in rows:
            tbl.add_row(str(r["session_id"]), str(r["model"]), str(r["title"])[:70])
        self.console.print(tbl)

    def render_skills(self, skills: list[Any]) -> None:
        if not skills:
            self.info("No skills discovered.", "dim #64748b")
            return
        tbl = Table(title="Installed Skills", border_style="#1e3a5f", header_style="bold #38bdf8")
        tbl.add_column("Skill", style="bold #4ade80", no_wrap=True)
        tbl.add_column("Description", style="#e2e8f0")
        for s in skills:
            tbl.add_row(s.name, s.description[:95])
        self.console.print(tbl)

    def render_safety_prompt(self, command: str, reason: str) -> None:
        self.stop_live()
        body = Text()
        body.append(f"{reason}\n\n", style="bold #f87171")
        body.append(command, style="bold #e2e8f0")
        self.console.print(Panel(body, title="⚠ Destructive Command Guard", border_style="#f87171"))
