"""Lean OpenAI tool registry with deferred tool loading for Darkwing.

Core hot tools (`read_file`, `write_file`, `patch`, `search_files`, `terminal`, `memory`)
are always exposed in the OpenAI tool schema list. Cold tools (`read_archive`,
`delegate_task`, `process_manage`) are kept deferred behind `tool_search` / `tool_call`
to keep prompt overhead minimal (~600 tokens total!), while still allowing direct calls
if the model invokes them by name (e.g. from an archive stub hint).
"""

from __future__ import annotations

import json
import os
from typing import Any, Optional

from darkwing.core.epoch_archive import EpochArchiveStore
from darkwing.core.memory_store import MemoryStore
from darkwing.core.mmu import SQLiteMMUStore
from darkwing.tools.archive_tool import read_archive_tool
from darkwing.tools.code_mode import CodeModeKernel
from darkwing.tools.delegate_tool import DelegationManager
from darkwing.tools.file_ops import patch_tool, read_file_tool, read_files_batch_tool, write_file_tool
from darkwing.tools.memory_tool import memory_tool
from darkwing.tools.search_tool import search_files_tool
from darkwing.tools.skill_tool import save_skill_tool
from darkwing.tools.speculate_tool import repair_trial, speculate_patch_tool
from darkwing.tools.terminal_tool import TerminalManager
from darkwing.tools.todo_tool import TodoTracker
from darkwing.tools.turn_undo import TurnUndoManager
from darkwing.tools.view_image import view_image_tool
from darkwing.tools.web_fetch import web_fetch_enabled, web_fetch_tool, web_search_tool
from darkwing.tools.web_inspect import web_inspect_tool


def _tool_def(name: str, description: str, properties: dict[str, Any], required: list[str] | None = None) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required or [],
            },
        },
    }


SINGLE_FILE_READ = _tool_def(
    "read_file", "Read one file.", {"path": {"type": "string"}}, required=["path"],
)


def check_schema(command: str) -> dict[str, Any]:
    return _tool_def(
        "terminal", "Run the requested check and return its exit code.",
        {"command": {"type": "string", "enum": [command]}}, required=["command"],
    )


ALL_TOOL_SCHEMAS: dict[str, dict[str, Any]] = {
    "read_file": _tool_def(
        "read_file",
        "Read one file (`path`) or batch-read up to 8 files (`paths=[...]`) in 1 call. Returns clean verbatim text by default (set line_numbers=true if needed).",
        {
            "path": {"type": "string", "description": "Single file or directory path (relative to cwd or absolute)."},
            "paths": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Batch-read up to 8 files in one tool call instead of separate read_file calls.",
            },
            "offset": {"type": "integer", "description": "1-based start line (default 1)."},
            "limit": {"type": "integer", "description": "Max lines to read per file (default 500)."},
            "line_numbers": {"type": "boolean", "description": "Prefix lines with line numbers (default false for verbatim patching speed)."},
        },
    ),
    "write_file": _tool_def(
        "write_file",
        "Create or overwrite a file with UTF-8 text. Returns instant syntax/lint diagnostics, and can optionally run `verify_command` (e.g. 'pytest -q') in the same turn.",
        {
            "path": {"type": "string", "description": "Target file path."},
            "content": {"type": "string", "description": "Complete file contents."},
            "verify_command": {"type": "string", "description": "Optional shell command to run immediately after a clean write (fuses edit + test into 1 turn)."},
        },
        required=["path", "content"],
    ),
    "patch": _tool_def(
        "patch",
        "Edit an existing file atomically. Preferred call: pass path + old_string + new_string (exact verbatim substring). Also supports multi-edit edits=[{old_string, new_string}] or multi-file V4A patch (mode='patch', patch='...'). Optional verify_command runs tests in the same turn.",
        {
            "mode": {"type": "string", "enum": ["replace", "patch"], "description": "Default 'replace'."},
            "path": {"type": "string", "description": "File path for mode='replace'."},
            "old_string": {"type": "string", "description": "Exact existing text to replace."},
            "new_string": {"type": "string", "description": "Replacement text."},
            "edits": {
                "type": "array",
                "description": "Atomic batch of {old_string, new_string, replace_all?} edits on one file.",
                "items": {
                    "type": "object",
                    "properties": {
                        "old_string": {"type": "string"},
                        "new_string": {"type": "string"},
                        "replace_all": {"type": "boolean"},
                    },
                    "required": ["old_string", "new_string"],
                },
            },
            "replace_all": {"type": "boolean", "description": "Replace every occurrence of old_string."},
            "patch": {"type": "string", "description": "V4A patch text for mode='patch'."},
            "verify_command": {"type": "string", "description": "Optional shell command (e.g. 'pytest -q') to run immediately after a clean patch."},
        },
    ),
    "search_files": _tool_def(
        "search_files",
        "Fast codebase search: target='content' (regex), 'files' (glob), 'files_only', 'outline' (AST file outline), 'symbols' (symbol definitions), or 'impact' (1-call AST callers + affected tests for a symbol).",
        {
            "pattern": {"type": "string", "description": "Regex, glob, or symbol query."},
            "target": {"type": "string", "enum": ["content", "files", "files_only", "outline", "symbols", "impact"], "description": "Default 'content'."},
            "path": {"type": "string", "description": "Root path (default '.')."},
            "file_glob": {"type": "string", "description": "Optional filename glob filter (e.g. '*.py')."},
            "limit": {"type": "integer", "description": "Max results (default 50)."},
            "offset": {"type": "integer", "description": "Pagination offset."},
        },
    ),
    "terminal": _tool_def(
        "terminal",
        "Run a shell/CLI command in the workspace. Run test/build commands directly (e.g. 'pytest -q') without piping to '| tail' or '| head' (output is already smart-distilled and piping masks exit codes). Set background=true for long jobs (auto-notifies on completion; do not poll).",
        {
            "command": {"type": "string", "description": "Command line to execute."},
            "workdir": {"type": "string", "description": "Optional working directory."},
            "timeout": {"type": "integer", "description": "Timeout in seconds (default 120)."},
            "background": {"type": "boolean", "description": "Run asynchronously with automatic completion wakeup."},
            "notify": {"type": "boolean", "description": "Emit reactive wakeup when background job ends (default true)."},
        },
        required=["command"],
    ),
    "code_mode": _tool_def(
        "code_mode",
        (
            "Execute Python in a persistent session kernel (variables stay alive in RAM across turns!). "
            "Has a typed `dw` SDK: dw.read(path), dw.read_bytes(path), dw.write(path, content), dw.patch(path, old, new), "
            "dw.ls(path, glob), dw.search(pattern), dw.sh(cmd), dw.store(k, v), dw.load(k), "
            "dw.llm_query(prompt, text_slice), dw.llm_query_batch(items), dw.emit(...), dw.vars(). "
            "Use this to batch multi-step file/binary/data inspections or map RLM sub-queries over large logs in RAM without bloating context."
        ),
        {
            "code": {"type": "string", "description": "Python code to execute in the persistent kernel."},
            "reset": {"type": "boolean", "description": "Optional: clear persistent kernel variables before running."},
            "max_output_chars": {"type": "integer", "description": "Max output chars before archiving (default 24000)."},
        },
        required=["code"],
    ),
    "todo": _tool_def(
        "todo",
        "Maintain a structured task checklist across long multi-step runs (action='write'|'update'|'read'|'clear').",
        {
            "action": {"type": "string", "enum": ["read", "write", "update", "clear"]},
            "items": {
                "type": "array",
                "description": "Checklist items [{id, task, status: 'pending'|'in_progress'|'done'|'blocked'}].",
                "items": {"type": "object"},
            },
        },
        required=["action"],
    ),
    "memory": _tool_def(
        "memory",
        "Read, search (SQLite FTS5 BM25 across archives, past sessions, and MEMORY.md), or update persistent cross-session notes.",
        {
            "action": {"type": "string", "enum": ["read", "search", "add", "replace", "remove"]},
            "target": {
                "type": "string",
                "enum": ["memory", "user", "archive", "sessions", "all"],
                "description": "Use 'archive' for project/session notes (FTS5-searchable, zero prompt bloat); reserve 'memory'/'user' for brief always-on preferences; default 'all' for search.",
            },
            "content": {"type": "string", "description": "Note text for add/replace, or query string for search."},
            "old_text": {"type": "string", "description": "Unique substring for replace/remove."},
        },
        required=["action"],
    ),
    "read_archive": _tool_def(
        "read_archive",
        "Find archived outputs in the current session by literal text with mode='locate' when the digest is unknown, search verbatim earlier conversation turns/quotes with mode='transcript', or read/search a known digest.",
        {
            "mode": {"type": "string", "enum": ["read", "search", "list", "locate", "transcript"]},
            "digest": {"type": "string", "description": "Full or 12-char digest prefix."},
            "query": {"type": "string", "description": "Literal substring. Locate is case-sensitive; search and transcript lookup are case-insensitive."},
            "before": {"type": "integer", "description": "For locate, continue with next_before until complete is true."},
            "start_line": {"type": "integer", "description": "1-indexed starting line number for line-based mode='read'."},
            "max_lines": {"type": "integer", "description": "Max lines to return for line-based mode='read' (default 200, capped at 24 KB)."},
            "offset": {"type": "integer", "description": "Character offset for char-based mode='read'."},
            "limit": {"type": "integer", "description": "Max chars (read) or matches (search)."},
        },
    ),
    "process_manage": _tool_def(
        "process_manage",
        "List, inspect, wait for, or stop running background terminal jobs.",
        {
            "action": {"type": "string", "enum": ["list", "status", "output", "wait", "kill"]},
            "job_id": {"type": "string", "description": "Background job ID."},
            "timeout": {"type": "number", "description": "Max seconds to block when action='wait' (default 90, max 180)."},
        },
        required=["action"],
    ),
    "delegate_task": _tool_def(
        "delegate_task",
        "Spawn isolated subagents (auto git-worktree for parallel edits) or apply a subagent worktree branch.",
        {
            "action": {"type": "string", "enum": ["spawn", "apply_worktree", "list"]},
            "goal": {"type": "string", "description": "Single subagent goal."},
            "context": {"type": "string", "description": "Optional context."},
            "tasks": {
                "type": "array",
                "description": "Up to 3 parallel subagent tasks [{goal, context?}].",
                "items": {
                    "type": "object",
                    "properties": {"goal": {"type": "string"}, "context": {"type": "string"}},
                    "required": ["goal"],
                },
            },
            "branch": {"type": "string", "description": "Worktree branch name for action='apply_worktree'."},
        },
    ),
    "speculate": _tool_def(
        "speculate",
        "Try-before-commit sandbox: apply a candidate patch in an isolated copy, run verify_command (and optional differential_command comparing baseline vs candidate), and atomically promote to workspace ONLY if verification passes.",
        {
            "verify_command": {"type": "string", "description": "Command that must exit 0 before promoting (e.g. 'pytest -q')."},
            "mode": {"type": "string", "enum": ["replace", "patch"], "description": "Default 'replace'."},
            "path": {"type": "string", "description": "File path for mode='replace'."},
            "old_string": {"type": "string"},
            "new_string": {"type": "string"},
            "edits": {"type": "array", "items": {"type": "object"}},
            "replace_all": {"type": "boolean"},
            "patch": {"type": "string", "description": "V4A patch for mode='patch'."},
            "differential_command": {"type": "string", "description": "Optional command run on baseline vs candidate to diff outputs."},
            "auto_promote": {"type": "boolean", "description": "Promote on pass (default true)."},
        },
        required=["verify_command"],
    ),
    "web_fetch": _tool_def(
        "web_fetch",
        "Opt-in public documentation fetcher (disabled unless DARKWING_WEB_FETCH=1 or /web on; blocked under [local-only]; SSRF-protected).",
        {
            "url": {"type": "string", "description": "Public http:// or https:// documentation URL."},
            "max_chars": {"type": "integer", "description": "Max inline characters (default 12000)."},
        },
        required=["url"],
    ),
    "web_search": _tool_def(
        "web_search",
        "Opt-in authoritative documentation search across Microsoft Learn, MDN, StackOverflow, Wikipedia (and Brave if BRAVE_API_KEY is set). Disabled unless DARKWING_WEB_FETCH=1 or /web on; blocked under [local-only]. Follow up with web_fetch(url=...) to read exact docs.",
        {
            "query": {"type": "string", "description": "Documentation search query (e.g. 'VirtualAlloc PAGE_WRITECOPY')."},
            "source": {
                "type": "string",
                "enum": ["auto", "ms_learn", "mdn", "stackoverflow", "wikipedia", "brave"],
                "description": "Default 'auto' routes Windows/Win32 to ms_learn, web APIs to mdn, general to stackoverflow+wikipedia.",
            },
            "domain": {"type": "string", "description": "Optional domain hint (e.g. 'learn.microsoft.com', 'developer.mozilla.org')."},
            "max_results": {"type": "integer", "description": "Max search results (default 6, max 12)."},
        },
        required=["query"],
    ),
    "web_inspect": _tool_def(
        "web_inspect",
        "Render a local HTML file or localhost URL in headless Chromium at Desktop (1440x900 top + scrolled) and Mobile (390x844), run DOM/a11y/WCAG-contrast/anti-slop audits, and attach screenshots for visual inspection.",
        {
            "target": {"type": "string", "description": "Local HTML file path (relative to cwd or absolute) or localhost http:// URL."},
            "root_dir": {"type": "string", "description": "Optional static root directory when serving a local HTML file (defaults to file parent)."},
            "wait_ms": {"type": "integer", "description": "Optional settle delay in ms after load (default 400)."},
            "capture_screenshots": {"type": "boolean", "description": "Capture desktop + mobile screenshots (default true)."},
        },
        required=["target"],
    ),
    "save_skill": _tool_def(
        "save_skill",
        "Crystallize hard-won debugging fixes, verified API patterns, or incident checks into a reusable SKILL.md (~/.agents/skills/), project DARKWING.md, or diff-filtered reliability check (scope='check').",
        {
            "name": {"type": "string", "description": "Kebab-case slug (e.g. 'd3d11-overlay-hook', 'stripe-raw-body')."},
            "description": {"type": "string", "description": "1-sentence trigger summary of what this skill/check covers."},
            "content": {"type": "string", "description": "Concise markdown playbook or reliability check rule."},
            "scope": {"type": "string", "enum": ["global", "darkwing", "project", "check"], "description": "Default 'global' (~/.agents/skills/); 'check' adds a diff-filtered incident check; 'project' appends to DARKWING.md."},
            "file_exts": {"type": "array", "items": {"type": "string"}, "description": "Optional file extensions for scope='check' (e.g. ['.py', '.tsx'])."},
            "patterns": {"type": "array", "items": {"type": "string"}, "description": "Optional regex patterns in diff for scope='check'."},
            "severity": {"type": "string", "enum": ["CRITICAL", "BUG"], "description": "Severity for scope='check' (default 'BUG')."},
        },
        required=["name", "description", "content"],
    ),
    "forensic_audit": _tool_def(
        "forensic_audit",
        "Run an isolated fresh-context Forensic Audit: mode='crash' (3 narrow crash/race/memory lenses + Skeptic compressor) OR mode='contract' (Anti-Mirage Gate: deterministic host call-site & lifecycle witness scan + 1 Skeptic pass for plugins/mods/integrations).",
        {
            "files": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Target source file paths to audit (up to 6 files).",
            },
            "mode": {
                "type": "string",
                "enum": ["crash", "contract"],
                "description": "'crash' (default) for multi-bug crash/race diagnosis; 'contract' for host call-site, serialization, & reachability verification.",
            },
            "host_dir": {
                "type": "string",
                "description": "Optional host codebase directory to scan for witnesses when mode='contract' (defaults to workspace cwd).",
            },
            "symptom_or_log": {
                "type": "string",
                "description": "Crash log excerpt, stack trace, or failure symptom.",
            },
            "log_file": {
                "type": "string",
                "description": "Optional path to a runtime/crash log file in the workspace.",
            },
        },
        required=["files"],
    ),
    "view_image": _tool_def(
        "view_image",
        "Inspect a local image (.png, .jpg, .webp, .gif, .bmp), rendered PDF page, or video (.mp4, .mkv, .avi, .mov, .webm). "
        "Attaches visually when vision is enabled; on text-only models automatically runs Code-as-Eyes OCR, grid detection, "
        "Unicode Braille plates, ROI crop=[x,y,w,h], or video L1 keyframe extraction.",
        {
            "path": {"type": "string", "description": "Path to a local image, PDF, or video file (relative to cwd or absolute)."},
            "page": {"type": "integer", "description": "1-indexed PDF page number to render (default 1; ignored for images/videos)."},
            "dpi": {"type": "integer", "description": "Render DPI for PDF pages (default 150, range 72-220)."},
            "crop": {
                "type": "array",
                "items": {"type": "integer"},
                "description": "Optional pixel ROI [x, y, width, height] to zoom into a specific image region.",
            },
            "mode": {
                "type": "string",
                "enum": ["auto", "ocr", "braille", "video"],
                "description": "Optional explicit inspection mode (default 'auto').",
            },
        },
        required=["path"],
    ),
    "tool_search": _tool_def(
        "tool_search",
        "Discover deferred Darkwing tools (`code_mode`, `todo`, `read_archive`, `delegate_task`, `process_manage`, `speculate`, `forensic_audit`, `web_search`, `web_fetch`, `web_inspect`, `view_image`, `save_skill`) and inspect their schemas.",
        {
            "query": {"type": "string", "description": "Keyword or '*' to list deferred tools."},
        },
    ),
    "tool_call": _tool_def(
        "tool_call",
        "Invoke a deferred tool by name with JSON arguments.",
        {
            "name": {"type": "string", "description": "Deferred tool name."},
            "arguments": {"type": "object", "description": "Arguments object for the tool."},
        },
        required=["name"],
    ),
}

DEFAULT_DEFERRED = frozenset({
    "code_mode",
    "todo",
    "read_archive",
    "delegate_task",
    "process_manage",
    "speculate",
    "forensic_audit",
    "web_search",
    "web_fetch",
    "web_inspect",
    "view_image",
    "save_skill",
})


def unwrap_deferred_tool_call(args: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """Normalize `tool_call` payloads, rescuing double-wrapped or flattened inner arguments."""
    inner_name = str(args.get("name") or "").strip()
    raw_inner = args.get("arguments")
    if isinstance(raw_inner, str):
        try:
            parsed = json.loads(raw_inner)
            raw_inner = parsed if isinstance(parsed, dict) else {}
        except json.JSONDecodeError:
            raw_inner = {}
    inner_args: dict[str, Any] = dict(raw_inner) if isinstance(raw_inner, dict) else {}
    for _ in range(3):
        nested = inner_args.get("arguments")
        if isinstance(nested, str):
            try:
                parsed_nested = json.loads(nested)
                nested = parsed_nested if isinstance(parsed_nested, dict) else None
            except json.JSONDecodeError:
                nested = None
        if not isinstance(nested, dict):
            break
        nested_name = str(inner_args.get("name") or "").strip()
        extra_keys = set(inner_args.keys()) - {"name", "arguments"}
        if not extra_keys and (not nested_name or nested_name == inner_name):
            inner_args = dict(nested)
            continue
        break
    if not inner_args:
        flat = {k: v for k, v in args.items() if k not in ("name", "arguments")}
        if flat:
            inner_args = flat
    return inner_name, inner_args


class ToolRegistry:
    """Binds live workspace/managers to Darkwing tool schemas and executes tool calls."""

    def __init__(
        self,
        *,
        cwd: str,
        terminal_mgr: TerminalManager,
        archive_store: Optional[EpochArchiveStore] = None,
        memory_store: Optional[MemoryStore] = None,
        undo_mgr: Optional[TurnUndoManager] = None,
        delegation_mgr: Optional[DelegationManager] = None,
        deferred_names: Optional[set[str] | frozenset[str]] = None,
        allow_delegate: bool = True,
        home: Optional[Any] = None,
        on_skill_saved: Optional[Any] = None,
        mmu: Optional[SQLiteMMUStore] = None,
        forensic_runner: Optional[Any] = None,
        llm_query_fn: Optional[Any] = None,
        transcript_getter: Optional[Any] = None,
    ) -> None:
        self.cwd = cwd
        self.repair_tracker = None
        self.terminal_mgr = terminal_mgr
        self.archive_store = archive_store
        self.memory_store = memory_store
        self.undo_mgr = undo_mgr
        self.delegation_mgr = delegation_mgr
        self.allow_delegate = allow_delegate
        self.home = home
        self.on_skill_saved = on_skill_saved
        self.mmu = mmu
        self.forensic_runner = forensic_runner
        self.transcript_getter = transcript_getter
        self.deferred_names = set(DEFAULT_DEFERRED if deferred_names is None else deferred_names)
        cm_env = os.environ.get("DARKWING_CODE_MODE", "").strip().lower()
        self.allow_code_mode = cm_env not in ("0", "false", "off", "no")
        if not self.allow_code_mode:
            self.deferred_names.discard("code_mode")
        elif cm_env in ("1", "true", "on", "yes"):
            # Explicit ON promotes code_mode directly into hot tool schemas for controlled A/B & heavy scripting.
            self.deferred_names.discard("code_mode")
        self.active_user_prompt: str = ""
        self.force_local_only: bool = False
        self.allow_local_only_memory: bool = False
        self.supports_vision: bool = True
        self.todo_tracker = TodoTracker()
        self.code_kernel = CodeModeKernel(
            cwd=cwd,
            terminal_mgr=terminal_mgr,
            undo_mgr=undo_mgr,
            archive_store=archive_store,
            llm_query_fn=llm_query_fn,
        )
        if not allow_delegate:
            self.deferred_names.discard("delegate_task")

    def active_schemas(self) -> list[dict[str, Any]]:
        """Return OpenAI tool schemas with deferred tools hidden behind tool_search/tool_call."""
        active: list[dict[str, Any]] = []
        for name in ("read_file", "write_file", "patch", "search_files", "terminal", "code_mode", "todo", "memory"):
            if name == "code_mode" and not self.allow_code_mode:
                continue
            if name not in self.deferred_names:
                active.append(ALL_TOOL_SCHEMAS[name])
        web_hot = web_fetch_enabled() and not self.force_local_only
        for name in ("read_archive", "process_manage", "delegate_task", "speculate", "forensic_audit", "web_search", "web_fetch", "web_inspect", "view_image", "save_skill"):
            if name == "delegate_task" and not self.allow_delegate:
                continue
            if name not in self.deferred_names or (web_hot and name in ("web_search", "web_fetch")):
                active.append(ALL_TOOL_SCHEMAS[name])
        if self.deferred_names:
            active.append(ALL_TOOL_SCHEMAS["tool_search"])
            active.append(ALL_TOOL_SCHEMAS["tool_call"])
        return active

    def deferred_summary(self) -> str:
        names = sorted(
            n
            for n in self.deferred_names
            if (n != "delegate_task" or self.allow_delegate)
            and (n != "code_mode" or self.allow_code_mode)
        )
        if not names:
            return ""
        return ", ".join(names)

    def _handle_tool_search(self, query: str = "") -> str:
        """Keyword + parameter-aware BM25-style ranking over deferred tools."""
        import re as _re
        q = (query or "").strip().lower()
        q_tokens = [t for t in _re.findall(r"[a-z0-9]+", q) if t]
        scored: list[tuple[float, dict[str, Any]]] = []
        for name in sorted(self.deferred_names):
            if name == "delegate_task" and not self.allow_delegate:
                continue
            schema = ALL_TOOL_SCHEMAS.get(name)
            if not schema:
                continue
            fn = schema["function"]
            if not q or q in ("*", "all"):
                scored.append((1.0, fn))
                continue
            name_low = name.lower()
            name_flat = name_low.replace("_", "")
            desc_low = str(fn.get("description") or "").lower()
            params = fn.get("parameters", {}).get("properties", {})
            param_text = " ".join(
                f"{pk} {pv.get('description', '')}" for pk, pv in params.items() if isinstance(pv, dict)
            ).lower()
            score = 0.0
            q_flat = "".join(q_tokens)
            if q == name_low or (q_flat and q_flat == name_flat):
                score += 10.0
            elif q in name_low or (q_flat and q_flat in name_flat):
                score += 5.0
            for tok in q_tokens:
                if tok in name_low:
                    score += 3.0
                if tok in desc_low:
                    score += 1.5
                if tok in param_text:
                    score += 1.0
            if score > 0:
                scored.append((score, fn))
        scored.sort(key=lambda x: (-x[0], x[1]["name"]))
        return json.dumps({"deferred_tools": [fn for _, fn in scored]}, ensure_ascii=False)

    def dispatch(self, name: str, raw_args: Any) -> str:
        """Execute a tool call (direct or via tool_call bridge)."""
        if isinstance(raw_args, str):
            try:
                args = json.loads(raw_args) if raw_args.strip() else {}
            except json.JSONDecodeError as exc:
                return json.dumps({"error": f"Invalid JSON tool arguments for {name}: {exc}"})
        elif isinstance(raw_args, dict):
            args = raw_args
        else:
            args = {}

        if name == "tool_search":
            return self._handle_tool_search(str(args.get("query") or ""))
        if name == "tool_call":
            inner_name, inner_args = unwrap_deferred_tool_call(args)
            if not inner_name or inner_name in ("tool_call", "tool_search"):
                return json.dumps({"error": f"Invalid deferred tool name: {inner_name}"})
            return self.dispatch(inner_name, inner_args)

        mmu = self.mmu
        mmu_gen = mmu.session_generation if mmu is not None else None
        target_ns = self.code_kernel._ns
        out = self._dispatch_inner(name, args)
        if mmu is not None:
            if mmu_gen is not None and mmu.session_generation != mmu_gen:
                return out
            return mmu.intercept_tool_result(
                name,
                args,
                out,
                code_mode_ns=target_ns,
                expected_generation=mmu_gen,
            )
        return out

    @staticmethod
    def _safe_int(value: Any, default: int, *, minimum: int = 1) -> int:
        if value is None or isinstance(value, bool):
            return default
        try:
            return max(minimum, int(value))
        except (TypeError, ValueError):
            return default

    @staticmethod
    def _safe_float(value: Any, default: Optional[float] = None, *, minimum: float = 0.0) -> Optional[float]:
        if value is None or isinstance(value, bool):
            return default
        try:
            return max(minimum, float(value))
        except (TypeError, ValueError):
            return default

    def _maybe_fuse_verify(self, edit_json: str, verify_command: Any) -> str:
        cmd = verify_command.strip() if isinstance(verify_command, str) else ""
        if not cmd:
            return edit_json
        try:
            data = json.loads(edit_json)
        except json.JSONDecodeError:
            return edit_json
        if not isinstance(data, dict) or not data.get("success") or data.get("diagnostics") or "verification" in data:
            return edit_json
        v_raw = self.terminal_mgr.run_command(cmd, timeout=120, background=False, elastic_detach_s=0)
        try:
            v_obj = json.loads(v_raw)
        except json.JSONDecodeError:
            v_obj = {"output": v_raw}
        if isinstance(v_obj, dict):
            v_obj.setdefault("command", cmd)
        data["verification"] = v_obj
        return json.dumps(data, ensure_ascii=False)

    def _dispatch_inner(self, name: str, args: dict[str, Any]) -> str:

        if name == "read_file":
            paths = args.get("paths")
            offset = self._safe_int(args.get("offset"), 1, minimum=1)
            limit = self._safe_int(args.get("limit"), 500, minimum=1)
            explicit_ln = args.get("line_numbers")
            use_ln = bool(explicit_ln) if explicit_ln is not None else (offset > 1)
            if isinstance(paths, list) and paths:
                return read_files_batch_tool(paths, cwd=self.cwd, limit=limit, line_numbers=use_ln)
            return read_file_tool(
                str(args.get("path") or args.get("file_path") or ""),
                cwd=self.cwd,
                offset=offset,
                limit=limit,
                line_numbers=use_ln,
            )
        if name == "write_file":
            res = write_file_tool(
                str(args.get("path") or args.get("file_path") or ""),
                args.get("content", ""),
                cwd=self.cwd,
                undo_mgr=self.undo_mgr,
            )
            return self._maybe_fuse_verify(res, args.get("verify_command"))
        if name == "patch":
            p_path = args.get("path") if args.get("path") is not None else args.get("file_path")
            p_old = args.get("old_string") if args.get("old_string") is not None else args.get("old_text")
            p_new = args.get("new_string") if args.get("new_string") is not None else args.get("new_text")
            p_diff = args.get("patch") if args.get("patch") is not None else args.get("diff")
            cmd = args.get("verify_command")
            trial = None
            if self.repair_tracker and isinstance(cmd, str) and self.repair_tracker.retrying_check(cmd.strip()):
                trial = repair_trial(self.cwd, cmd.strip(), self.terminal_mgr, self.repair_tracker.rejected_trials)
            res = patch_tool(
                cwd=self.cwd,
                mode=str(args.get("mode") or "replace"),
                path=p_path,
                old_string=p_old,
                new_string=p_new,
                edits=args.get("edits"),
                replace_all=bool(args.get("replace_all", False)),
                patch=p_diff,
                undo_mgr=self.undo_mgr,
                trial=trial,
            )
            return self._maybe_fuse_verify(res, args.get("verify_command"))
        if name == "search_files":
            return search_files_tool(
                str(args.get("pattern") or ""),
                cwd=self.cwd,
                target=str(args.get("target") or "content"),
                path=str(args.get("path") or "."),
                file_glob=args.get("file_glob"),
                limit=self._safe_int(args.get("limit"), 50, minimum=1),
                offset=self._safe_int(args.get("offset"), 0, minimum=0),
                case_sensitive=bool(args.get("case_sensitive", False)),
            )
        if name == "terminal":
            return self.terminal_mgr.run_command(
                str(args.get("command") or ""),
                workdir=args.get("workdir"),
                timeout=self._safe_int(args.get("timeout"), 120, minimum=1),
                background=bool(args.get("background", False)),
                notify=bool(args.get("notify", True)),
            )
        if name == "code_mode":
            if not self.allow_code_mode:
                return json.dumps({"error": "code_mode is disabled (DARKWING_CODE_MODE=0)"})
            return self.code_kernel.execute(
                str(args.get("code") or ""),
                reset=bool(args.get("reset", False)),
                max_output_chars=self._safe_int(args.get("max_output_chars"), 24_000, minimum=200),
            )
        if name == "todo":
            return self.todo_tracker.handle(
                action=str(args.get("action") or "read"),
                items=args.get("items") if isinstance(args.get("items"), list) else None,
            )
        if name == "process_manage":
            return self.terminal_mgr.manage_process(
                str(args.get("action") or "list"),
                job_id=args.get("job_id"),
                timeout=self._safe_float(args.get("timeout"), None, minimum=1.0),
            )
        if name == "memory":
            act = str(args.get("action") or "read").strip().lower()
            default_tgt = "all" if act == "search" else "memory"
            mem_content = str(args.get("content") or args.get("query") or args.get("q") or args.get("text") or "")
            return memory_tool(
                self.memory_store,
                action=act,
                target=str(args.get("target") or default_tgt),
                content=mem_content,
                old_text=str(args.get("old_text") or ""),
                cwd=self.cwd,
                include_local_only=bool(self.allow_local_only_memory or self.force_local_only),
            )
        if name == "read_archive":
            dig = str(args.get("digest") or args.get("job_id") or "").strip()
            if dig.lower().startswith("bg_") and self.terminal_mgr is not None:
                return self.terminal_mgr.manage_process("output", job_id=dig)
            sl = args.get("start_line")
            ml = args.get("max_lines")
            return read_archive_tool(
                self.archive_store,
                mode=str(args.get("mode") or "read"),
                before=args.get("before"),
                digest=dig,
                query=str(args.get("query") or ""),
                offset=self._safe_int(args.get("offset"), 0, minimum=0),
                limit=self._safe_int(args.get("limit"), 4000, minimum=1),
                start_line=self._safe_int(sl, 1, minimum=1) if sl is not None else None,
                max_lines=self._safe_int(ml, 200, minimum=1) if ml is not None else None,
                transcript_getter=self.transcript_getter,
            )
        if name == "delegate_task":
            if not self.allow_delegate or self.delegation_mgr is None:
                return json.dumps({"error": "Subagent delegation is not enabled in this context"})
            return self.delegation_mgr.delegate(
                action=str(args.get("action") or "spawn"),
                goal=args.get("goal"),
                context=args.get("context"),
                tasks=args.get("tasks"),
                branch=args.get("branch"),
                parent_prompt=self.active_user_prompt,
                force_local_only=self.force_local_only,
            )

        if name == "speculate":
            return speculate_patch_tool(
                cwd=self.cwd,
                verify_command=str(args.get("verify_command") or ""),
                mode=str(args.get("mode") or "replace"),
                path=args.get("path"),
                old_string=args.get("old_string"),
                new_string=args.get("new_string"),
                edits=args.get("edits"),
                replace_all=bool(args.get("replace_all", False)),
                patch=args.get("patch"),
                differential_command=args.get("differential_command"),
                auto_promote=bool(args.get("auto_promote", True)),
                undo_mgr=self.undo_mgr,
            )

        if name == "forensic_audit":
            if self.forensic_runner is None:
                return json.dumps({"ok": False, "error": "forensic_audit is not configured in this session."})
            files_arg = args.get("files")
            files_list = [str(f) for f in files_arg] if isinstance(files_arg, list) else ([str(files_arg)] if files_arg else [])
            call_kw: dict[str, Any] = {
                "files": files_list,
                "symptom_or_log": str(args.get("symptom_or_log") or ""),
                "log_file": str(args.get("log_file") or ""),
            }
            if args.get("mode"):
                call_kw["mode"] = str(args["mode"])
            if args.get("host_dir"):
                call_kw["host_dir"] = str(args["host_dir"])
            return str(self.forensic_runner(**call_kw))

        if name == "web_fetch":
            return web_fetch_tool(
                str(args.get("url") or ""),
                archive_store=self.archive_store,
                user_prompt=self.active_user_prompt,
                force_local_only=self.force_local_only,
                max_chars=self._safe_int(args.get("max_chars"), 12_000, minimum=200),
            )

        if name == "web_search":
            return web_search_tool(
                str(args.get("query") or ""),
                source=str(args.get("source") or "auto"),
                domain=str(args.get("domain") or ""),
                max_results=self._safe_int(args.get("max_results"), 6, minimum=1),
                user_prompt=self.active_user_prompt,
                force_local_only=self.force_local_only,
            )

        if name == "web_inspect":
            return web_inspect_tool(
                str(args.get("target") or ""),
                cwd=self.cwd,
                root_dir=str(args["root_dir"]) if args.get("root_dir") else None,
                wait_ms=self._safe_int(args.get("wait_ms"), 400, minimum=50),
                capture_screenshots=bool(args.get("capture_screenshots", True)),
            )

        if name == "view_image":
            return view_image_tool(
                str(args.get("path") or ""),
                cwd=self.cwd,
                page=self._safe_int(args.get("page"), 1, minimum=1),
                dpi=self._safe_int(args.get("dpi"), 150, minimum=72),
                supports_vision=self.supports_vision,
                crop=args.get("crop"),
                mode=str(args.get("mode") or "auto"),
            )

        if name == "save_skill":
            sk_content = str(args.get("content") or args.get("body") or args.get("rule") or "")
            sk_desc = str(args.get("description") or args.get("summary") or args.get("title") or "").strip()
            if not sk_desc and sk_content.strip():
                first_ln = next(
                    (ln.strip().lstrip("#-*• ").strip() for ln in sk_content.splitlines() if ln.strip().lstrip("#-*• ").strip()),
                    "",
                )
                sk_desc = first_ln[:140]
            out = save_skill_tool(
                name=str(args.get("name") or ""),
                description=sk_desc,
                content=sk_content,
                scope=str(args.get("scope") or "global"),
                cwd=self.cwd,
                home=self.home,
                file_exts=args.get("file_exts") if isinstance(args.get("file_exts"), list) else None,
                patterns=args.get("patterns") if isinstance(args.get("patterns"), list) else None,
                severity=str(args.get("severity") or "BUG"),
            )
            if self.on_skill_saved is not None and '"saved": true' in out:
                try:
                    self.on_skill_saved()
                except Exception:
                    pass
            return out

        return json.dumps({"error": f"Unknown tool: {name}"})
