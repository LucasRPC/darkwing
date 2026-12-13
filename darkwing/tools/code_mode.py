"""Indent-inspired Persistent Python Code Mode for Darkwing.

Lets the LLM write one short Python snippet that:
- Keeps variables (binaries, parsed PE/DCX objects, DataFrames, ASTs, API clients) alive in RAM across turns.
- Calls typed ``dw.*`` workspace/tool APIs returning raw structured objects (no pre-truncated display strings).
- Pre-checks syntax + ``dw.<method>(...)`` names & signatures via AST + ``inspect.signature`` BEFORE executing.
- Returns partial ``dw.emit()`` / ``print()`` results + preserved kernel state if an error occurs mid-script.
- Respects Darkwing's ``command_guard`` (via ``TerminalManager``) and ``TurnUndoManager``.
"""

from __future__ import annotations

import ast
from collections import OrderedDict
import contextlib
import inspect
import io
import json
import os
from pathlib import Path
import re
import threading
import time
import traceback
from typing import Any, Callable, Iterable, Optional

from darkwing.core.epoch_archive import EpochArchiveStore
from darkwing.core.verifier import (
    classify_command,
    extract_command_cause,
    invalidates_verification,
    parse_verification_measurement,
)
from darkwing.tools.file_ops import patch_tool, write_file_tool
from darkwing.tools.file_safety import get_read_block_error, resolve_safe_path
from darkwing.tools.search_tool import search_files_tool
from darkwing.tools.terminal_tool import TerminalManager
from darkwing.tools.turn_undo import TurnUndoManager

# Serializes process-global os.chdir() + stdout/stderr redirection across concurrent subagent kernels.
_CODE_MODE_EXEC_LOCK = threading.Lock()


class StrictResult(dict):
    """Dict with attribute access that fails loudly with available keys on typos (Indent-style safety)."""

    def __getattr__(self, key: str) -> Any:
        try:
            return self[key]
        except KeyError:
            avail = ", ".join(sorted(str(k) for k in self.keys()))
            raise AttributeError(f"No field '{key}' on result; available fields: [{avail}]") from None


def _wrap_result(obj: Any) -> Any:
    if isinstance(obj, dict):
        return StrictResult({k: _wrap_result(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return [_wrap_result(x) for x in obj]
    return obj


class DarkwingSDK:
    """Typed Python API exposed as ``dw`` inside the persistent ``code_mode`` kernel."""

    def __init__(
        self,
        *,
        cwd: str,
        terminal_mgr: TerminalManager,
        undo_mgr: Optional[TurnUndoManager],
        emit_buf: list[str],
        ns_getter: Callable[[], dict[str, Any]],
        store_dict: Optional[dict[str, Any]] = None,
        llm_query_fn: Optional[Callable[..., str]] = None,
        max_llm_subcalls: int = 12,
    ) -> None:
        self._cwd = str(Path(cwd).resolve())
        self._terminal_mgr = terminal_mgr
        self._undo_mgr = undo_mgr
        self._emit_buf = emit_buf
        self._ns_getter = ns_getter
        self._store = store_dict if store_dict is not None else {}
        self._llm_query_fn = llm_query_fn
        self._max_llm_subcalls = max(1, int(max_llm_subcalls))
        self._llm_subcalls_used: int = 0
        self._files_modified: list[str] = []
        self._files_read: list[str] = []
        self._write_receipts: list[dict[str, Any]] = []
        self._savepoint_rollbacks: list[str] = []
        self._savepoint_errors: dict[str, str] = {}
        self._diagnostics: dict[str, list[str]] = {}
        self._commands_run: list[dict[str, Any]] = []
        self._commands_before_last_edit: Optional[int] = None

    def _record_file_read(self, resolved: Path) -> None:
        try:
            rel = resolved.resolve().relative_to(Path(self._cwd).resolve()).as_posix()
        except Exception:
            rel = str(resolved).replace("\\", "/")
        if rel not in self._files_read:
            self._files_read.append(rel)

    def _record_file_op(self, parsed: dict[str, Any], fallback_path: str) -> None:
        if not isinstance(parsed, dict) or not (parsed.get("success") or parsed.get("savepoint_rollbacks")):
            return
        self._savepoint_rollbacks.extend(parsed.get("savepoint_rollbacks", []))
        self._savepoint_errors.update(parsed.get("savepoint_errors", {}))
        paths: list[str] = []
        if isinstance(parsed.get("files_modified"), list):
            paths.extend(str(x) for x in parsed["files_modified"])
        elif isinstance(parsed.get("path"), str):
            paths.append(parsed["path"])
        elif fallback_path:
            paths.append(fallback_path)
        if "write_receipt" in parsed:
            self._write_receipts.append({"path": parsed["path"], **parsed["write_receipt"]})
        for raw_p in paths:
            try:
                p = Path(raw_p).resolve().relative_to(Path(self._cwd).resolve()).as_posix()
            except Exception:
                p = str(raw_p).replace("\\", "/")
            if p not in self._files_modified:
                self._files_modified.append(p)
            if invalidates_verification(p):
                self._commands_before_last_edit = len(self._commands_run)
            diags = parsed.get("diagnostics")
            if isinstance(diags, list) and diags:
                self._diagnostics[p] = [str(d) for d in diags[:5]]
            elif isinstance(diags, dict) and diags:
                for k, v in diags.items():
                    self._diagnostics[str(k)] = [str(x) for x in (v or [])[:5]]
            else:
                self._diagnostics.pop(p, None)

    def _resolve(self, path: str) -> Path:
        return resolve_safe_path(path, self._cwd)

    def emit(self, *args: Any, sep: str = " ") -> None:
        """Emit concise text directly into the tool result (survives later exceptions as partial output)."""
        line = sep.join(str(a) for a in args)
        self._emit_buf.append(line + "\n")

    def store(self, key: str, value: Any) -> str:
        """Stash a structured value in persistent session RAM across code_mode turns without printing it."""
        k = str(key or "").strip()
        if not k:
            raise ValueError("store key must be non-empty")
        self._store[k] = value
        return k

    def load(self, key: str, default: Any = None) -> Any:
        """Retrieve a value previously saved with dw.store(key, value)."""
        return self._store.get(str(key or "").strip(), default)

    def store_keys(self) -> list[str]:
        """List keys currently saved in dw.store()."""
        return sorted(self._store.keys())

    def read(self, path: str, start: int = 1, end: Optional[int] = None) -> str:
        """Read a UTF-8 text file cleanly (raw text, no line-number prefixes or silent truncation)."""
        p = self._resolve(path)
        block_err = get_read_block_error(p)
        if block_err:
            raise PermissionError(block_err)
        text = p.read_text(encoding="utf-8", errors="replace")
        self._record_file_read(p)
        if start <= 1 and end is None:
            return text
        lines = text.splitlines(keepends=True)
        s = max(0, int(start) - 1)
        e = None if end is None else max(s, int(end))
        return "".join(lines[s:e])

    def read_bytes(self, path: str, offset: int = 0, length: Optional[int] = None) -> bytes:
        """Read raw bytes from a file (ideal for binary / PE / DCX / archive inspection)."""
        p = self._resolve(path)
        block_err = get_read_block_error(p)
        if block_err:
            raise PermissionError(block_err)
        with p.open("rb") as fh:
            self._record_file_read(p)
            if offset > 0:
                fh.seek(offset)
            return fh.read() if length is None else fh.read(int(length))

    def write(self, path: str, content: str) -> StrictResult:
        """Write a UTF-8 file tracked by Darkwing TurnUndoManager and static diagnostics."""
        raw = write_file_tool(path, content, cwd=self._cwd, undo_mgr=self._undo_mgr)
        parsed = json.loads(raw)
        self._record_file_op(parsed, path)
        return _wrap_result(parsed)

    def patch(
        self,
        path: str,
        old_string: str,
        new_string: str,
        *,
        replace_all: bool = False,
    ) -> StrictResult:
        """Atomically patch a file tracked by TurnUndoManager and static diagnostics."""
        raw = patch_tool(
            cwd=self._cwd,
            mode="replace",
            path=path,
            old_string=old_string,
            new_string=new_string,
            replace_all=replace_all,
            undo_mgr=self._undo_mgr,
        )
        parsed = json.loads(raw)
        self._record_file_op(parsed, path)
        return _wrap_result(parsed)

    def ls(self, path: str = ".", glob: str = "*") -> list[str]:
        """List matching relative file/directory paths."""
        root = self._resolve(path)
        if not root.is_dir():
            raise FileNotFoundError(f"Directory not found: {root}")
        return sorted(str(p.relative_to(root)).replace("\\", "/") for p in root.glob(glob))

    def search(
        self,
        pattern: str,
        *,
        path: str = ".",
        target: str = "content",
        file_glob: Optional[str] = None,
        limit: int = 50,
    ) -> StrictResult:
        """Structured codebase search (content, files, outline, symbols, impact)."""
        raw = search_files_tool(
            pattern,
            cwd=self._cwd,
            target=target,
            path=path,
            file_glob=file_glob,
            limit=limit,
        )
        return _wrap_result(json.loads(raw))

    def sh(
        self,
        command: str,
        *,
        workdir: Optional[str] = None,
        timeout: int = 60,
    ) -> StrictResult:
        """Run a shell command through Darkwing's command_guard & fast-exec runner."""
        raw = self._terminal_mgr.run_command(
            command,
            workdir=workdir or self._cwd,
            timeout=timeout,
            background=False,
        )
        parsed = json.loads(raw)
        if isinstance(parsed, dict) and "exit_code" in parsed:
            raw_out = str(parsed.get("output") or "")
            out_tail = "\n".join(raw_out.splitlines()[-6:])[-400:]
            cmd = command.strip()
            rc = int(parsed["exit_code"])
            run = {
                "command": cmd[:120],
                "exit_code": rc,
                "tail": out_tail,
            }
            if rc != 0 or parsed.get("reported_test_failure"):
                sig, label = extract_command_cause(raw_out[-1600:])
                if sig:
                    run["failure_cause"] = sig
                if label:
                    run["failure_label"] = label
            meas = parsed.get("verification_measurement")
            if not isinstance(meas, dict):
                meas = parse_verification_measurement(raw_out)
            if meas is not None:
                run["verification_measurement"] = meas
            if len(cmd) >= 120:
                run["command_checks"] = classify_command(cmd)
            if parsed.get("reported_test_failure"):
                run["reported_test_failure"] = True
            self._commands_run.append(run)
        return _wrap_result(parsed)

    def llm_query(
        self,
        prompt: str,
        text: str = "",
        *,
        max_tokens: int = 1024,
    ) -> str:
        """Run a stateless RLM sub-query over a Python text slice without polluting main conversation KV cache."""
        if self._llm_query_fn is None:
            raise RuntimeError("dw.llm_query() is unavailable in this kernel (no LLM client configured)")
        q = str(prompt or "").strip()
        if not q:
            raise ValueError("dw.llm_query() requires a non-empty prompt")
        if self._llm_subcalls_used >= self._max_llm_subcalls:
            raise RuntimeError(
                f"dw.llm_query() sub-call cap reached ({self._max_llm_subcalls} per code_mode execution); "
                "combine chunks or aggregate existing sub-query results."
            )
        self._llm_subcalls_used += 1
        chunk = str(text or "")
        if len(chunk) > 60_000:
            chunk = chunk[:60_000] + f"\n... [truncated {len(chunk) - 60_000:,} chars at 60K RLM chunk limit]"
        capped_tok = max(64, min(int(max_tokens or 1024), 4096))
        return str(self._llm_query_fn(prompt=q, text=chunk, max_tokens=capped_tok) or "")

    def llm_query_batch(
        self,
        items: list[tuple[str, str]] | list[dict[str, str]],
        *,
        max_tokens: int = 1024,
    ) -> list[str]:
        """Map dw.llm_query() over a bounded list of (prompt, text) pairs or {'prompt', 'text'} dicts."""
        if not isinstance(items, list):
            raise TypeError("dw.llm_query_batch() expects a list of (prompt, text) pairs or dicts")
        results: list[str] = []
        for item in items:
            if isinstance(item, dict):
                p = str(item.get("prompt") or "")
                t = str(item.get("text") or "")
            elif isinstance(item, (tuple, list)) and len(item) >= 1:
                p = str(item[0] or "")
                t = str(item[1] or "") if len(item) >= 2 else ""
            else:
                raise TypeError("Each batch item must be (prompt, text) or {'prompt': ..., 'text': ...}")
            results.append(self.llm_query(p, t, max_tokens=max_tokens))
        return results

    def vars(self) -> dict[str, str]:
        """Return currently live user variables in the persistent kernel with types & sizes."""
        ns = self._ns_getter()
        out: dict[str, str] = {}
        for k, v in sorted(ns.items()):
            if k.startswith("_") or k in ("dw", "Path", "json", "re", "os"):
                continue
            tname = type(v).__name__
            if isinstance(v, (bytes, bytearray, str, list, dict, set, tuple)):
                out[k] = f"{tname}(len={len(v)})"
            else:
                out[k] = tname
        return out


def _precheck_code(code: str, sdk: DarkwingSDK) -> Optional[str]:
    """Fast (<5ms) AST syntax + ``dw.<method>(...)`` signature validator before execution."""
    try:
        tree = ast.parse(code, filename="<code_mode>", mode="exec")
    except SyntaxError as exc:
        return f"SyntaxError at line {exc.lineno}, col {exc.offset}: {exc.msg}"

    public_methods = {
        name: inspect.signature(getattr(sdk, name))
        for name in dir(sdk)
        if not name.startswith("_") and callable(getattr(sdk, name))
    }

    errors: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        fn = node.func
        if isinstance(fn, ast.Attribute) and isinstance(fn.value, ast.Name) and fn.value.id == "dw":
            mname = fn.attr
            if mname not in public_methods:
                avail = ", ".join(sorted(public_methods))
                errors.append(f"Line {node.lineno}: unknown dw.{mname}(). Available dw methods: {avail}")
                continue
            sig = public_methods[mname]
            # Validate keyword names & positional arity when no *args/**kwargs unpacking is used
            has_star = any(isinstance(a, ast.Starred) for a in node.args)
            has_dstar = any(kw.arg is None for kw in node.keywords)
            if not has_star and not has_dstar:
                pos_placeholders = [object() for _ in node.args]
                kw_placeholders = {kw.arg: object() for kw in node.keywords if kw.arg is not None}
                try:
                    sig.bind(*pos_placeholders, **kw_placeholders)
                except TypeError as exc:
                    errors.append(f"Line {node.lineno}: bad call dw.{mname}{sig}: {exc}")
    if errors:
        return "Pre-execution type/signature check failed (nothing was executed):\n" + "\n".join(errors)
    return None


_BLOB_HANDLE_RE = re.compile(r"_blob_\d+")
_DEFAULT_MMU_RAM_CACHE_BYTES = 8 * 1024 * 1024


def _default_blob_cache_limit() -> int:
    raw = os.environ.get("DARKWING_MMU_RAM_CACHE_BYTES", str(_DEFAULT_MMU_RAM_CACHE_BYTES))
    try:
        return max(64 * 1024, int(raw))
    except (TypeError, ValueError):
        return _DEFAULT_MMU_RAM_CACHE_BYTES


class _TrackedNamespace(dict):
    """Namespace dict that tracks authentic `_blob_N` reads and bounds RAM with lazy SQLite loading."""

    def __init__(self, *args: Any, blob_cache_limit: Optional[int] = None, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._tracking_blobs: bool = False
        self._authentic_blobs: set[str] = set()
        self._blobs_read: set[str] = set()
        self._lazy_blobs: set[str] = set()
        self._blob_loader: Optional[Callable[[str], Optional[str]]] = None
        self._blob_lru: OrderedDict[str, int] = OrderedDict()
        self._blob_cache_bytes: int = 0
        self._blob_cache_limit: int = (
            max(64 * 1024, int(blob_cache_limit)) if blob_cache_limit is not None else _default_blob_cache_limit()
        )
        for k in self:
            if isinstance(k, str) and _BLOB_HANDLE_RE.fullmatch(k):
                self._authentic_blobs.add(k)

    def _drop_lru_entry(self, key: str) -> None:
        sz = self._blob_lru.pop(key, None)
        if sz is not None:
            self._blob_cache_bytes = max(0, self._blob_cache_bytes - sz)

    def _evict_blobs_to_limit(self) -> None:
        while self._blob_cache_bytes > self._blob_cache_limit and self._blob_lru:
            old_key, old_sz = self._blob_lru.popitem(last=False)
            self._blob_cache_bytes = max(0, self._blob_cache_bytes - old_sz)
            if super().__contains__(old_key):
                super().__delitem__(old_key)

    def attach_blob_loader(
        self,
        loader: Optional[Callable[[str], Optional[str]]],
        handles: Iterable[str] = (),
    ) -> None:
        """Attach a SQLite-backed lazy blob loader and register persisted handles without eager RAM loading."""
        self._blob_loader = loader
        for raw_h in handles:
            h = str(raw_h)
            if _BLOB_HANDLE_RE.fullmatch(h):
                self._lazy_blobs.add(h)
                self._authentic_blobs.add(h)

    def register_paged_blob(self, handle: str, content: str) -> None:
        """Register an SQLite-backed `_blob_N`, caching it in RAM only within the byte budget."""
        h = str(handle)
        if not _BLOB_HANDLE_RE.fullmatch(h):
            super().__setitem__(h, content)
            return
        self._lazy_blobs.add(h)
        self._authentic_blobs.add(h)
        self._drop_lru_entry(h)
        size = len(content)
        if size <= self._blob_cache_limit:
            super().__setitem__(h, content)
            self._blob_lru[h] = size
            self._blob_cache_bytes += size
            self._evict_blobs_to_limit()
        elif super().__contains__(h):
            super().__delitem__(h)

    def __contains__(self, key: Any) -> bool:
        if super().__contains__(key):
            return True
        return isinstance(key, str) and key in self._lazy_blobs and self._blob_loader is not None

    def __setitem__(self, key: Any, value: Any) -> None:
        if isinstance(key, str) and _BLOB_HANDLE_RE.fullmatch(key):
            self._drop_lru_entry(key)
            if self._tracking_blobs:
                # User code rebound this handle -> invalidate its MMU provenance immediately!
                self._authentic_blobs.discard(key)
                self._lazy_blobs.discard(key)
                super().__setitem__(key, value)
                return
            self._authentic_blobs.add(key)
            if self._blob_loader is not None and isinstance(value, str):
                self.register_paged_blob(key, value)
                return
        super().__setitem__(key, value)

    def __delitem__(self, key: Any) -> None:
        if isinstance(key, str):
            self._drop_lru_entry(key)
            self._authentic_blobs.discard(key)
            self._lazy_blobs.discard(key)
        if super().__contains__(key):
            super().__delitem__(key)
        elif not isinstance(key, str):
            raise KeyError(key)

    def pop(self, key: Any, *args: Any) -> Any:
        if isinstance(key, str):
            self._drop_lru_entry(key)
            self._authentic_blobs.discard(key)
            self._lazy_blobs.discard(key)
        return super().pop(key, *args)

    def update(self, *args: Any, **kwargs: Any) -> None:
        other = dict(*args, **kwargs)
        for k, v in other.items():
            self[k] = v

    def setdefault(self, key: Any, default: Any = None) -> Any:
        if key not in self:
            self[key] = default
            return default
        return self[key]

    def __getitem__(self, key: Any) -> Any:
        if not super().__contains__(key) and isinstance(key, str) and key in self._lazy_blobs and self._blob_loader is not None:
            val = self._blob_loader(key)
            if val is None:
                self._lazy_blobs.discard(key)
                raise KeyError(key)
            if len(val) <= self._blob_cache_limit:
                super().__setitem__(key, val)
                self._blob_lru[key] = len(val)
                self._blob_cache_bytes += len(val)
                self._evict_blobs_to_limit()
            if self._tracking_blobs and key in self._authentic_blobs:
                self._blobs_read.add(key)
            return val
        val = super().__getitem__(key)
        if isinstance(key, str) and key in self._blob_lru:
            self._blob_lru.move_to_end(key)
        if self._tracking_blobs and isinstance(key, str) and key in self._authentic_blobs:
            self._blobs_read.add(key)
        return val

    def get(self, key: Any, default: Any = None) -> Any:
        if key in self:
            try:
                return self[key]
            except KeyError:
                return default
        return default


class CodeModeKernel:
    """Session-persistent Python execution kernel for Darkwing Code Mode."""

    def __init__(
        self,
        *,
        cwd: str,
        terminal_mgr: TerminalManager,
        undo_mgr: Optional[TurnUndoManager] = None,
        archive_store: Optional[EpochArchiveStore] = None,
        llm_query_fn: Optional[Callable[..., str]] = None,
    ) -> None:
        self.cwd = str(Path(cwd).resolve())
        self.terminal_mgr = terminal_mgr
        self.undo_mgr = undo_mgr
        self.archive_store = archive_store
        self.llm_query_fn = llm_query_fn
        self._ns: _TrackedNamespace = _TrackedNamespace()
        self._store: dict[str, Any] = {}
        self._reset_ns()

    def _reset_ns(self) -> None:
        self._store.clear()
        self._ns = _TrackedNamespace(
            {
                "__builtins__": __builtins__,
                "__name__": "__darkwing_code_mode__",
                "Path": Path,
                "json": json,
                "re": re,
                "os": os,
            }
        )

    def execute(
        self,
        code: str,
        *,
        reset: bool = False,
        max_output_chars: int = 24_000,
    ) -> str:
        """Pre-check and execute Python in the persistent kernel, returning structured JSON."""
        if reset:
            self._reset_ns()
        src = (code or "").strip()
        # Optional first-line budget pragma: `# @exec: {"max_output_tokens": 1000}` or `// @exec: {...}`
        if src:
            first_ln = src.splitlines()[0].strip()
            m_pragma = re.match(r"^(?:#|//)\s*@exec:\s*(\{.*\})\s*$", first_ln)
            if m_pragma:
                try:
                    p_obj = json.loads(m_pragma.group(1))
                    if isinstance(p_obj, dict):
                        if isinstance(p_obj.get("max_output_chars"), int) and p_obj["max_output_chars"] >= 200:
                            max_output_chars = min(max_output_chars, int(p_obj["max_output_chars"]))
                        elif isinstance(p_obj.get("max_output_tokens"), int) and p_obj["max_output_tokens"] >= 50:
                            max_output_chars = min(max_output_chars, int(p_obj["max_output_tokens"]) * 4)
                except Exception:
                    pass
                if first_ln.startswith("//"):
                    src = "\n".join(src.splitlines()[1:]).strip()
        emit_buf: list[str] = []
        sdk = DarkwingSDK(
            cwd=self.cwd,
            terminal_mgr=self.terminal_mgr,
            undo_mgr=self.undo_mgr,
            emit_buf=emit_buf,
            ns_getter=lambda: self._ns,
            store_dict=self._store,
            llm_query_fn=self.llm_query_fn,
        )
        if not src:
            return json.dumps({"ok": True, "output": "", "live_vars": sdk.vars()})

        # 1) Pre-execution AST + dw.* signature check (fails fast before side effects!)
        pre_err = _precheck_code(src, sdk)
        if pre_err is not None:
            return json.dumps({
                "ok": False,
                "error": pre_err,
            }, ensure_ascii=False)

        stdout_buf = io.StringIO()
        stderr_buf = io.StringIO()
        t0 = time.monotonic()
        err_text: Optional[str] = None
        real_open = open

        def _tracked_open(file: Any, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
            fh = real_open(file, mode, *args, **kwargs)
            if isinstance(file, (str, os.PathLike)) and "r" in str(mode):
                try:
                    sdk._record_file_read(sdk._resolve(os.fspath(file)))
                except Exception:
                    pass
            return fh

        with _CODE_MODE_EXEC_LOCK:
            orig_cwd = os.getcwd()
            prev_open = self._ns.get("open")
            self._ns["dw"] = sdk
            self._ns["open"] = _tracked_open
            if isinstance(self._ns, _TrackedNamespace):
                self._ns._blobs_read.clear()
                self._ns._tracking_blobs = True
            try:
                os.chdir(self.cwd)
                compiled = compile(src, "<code_mode>", "exec")
                with contextlib.redirect_stdout(stdout_buf), contextlib.redirect_stderr(stderr_buf):
                    exec(compiled, self._ns, self._ns)
            except Exception:
                tb_lines = traceback.format_exc().splitlines()
                # Keep traceback compact & actionable
                err_text = "\n".join(tb_lines[-12:])
            finally:
                if isinstance(self._ns, _TrackedNamespace):
                    self._ns._tracking_blobs = False
                if prev_open is None:
                    self._ns.pop("open", None)
                else:
                    self._ns["open"] = prev_open
                try:
                    os.chdir(orig_cwd)
                except OSError:
                    pass

        elapsed_s = round(time.monotonic() - t0, 3)
        combined = "".join(emit_buf) + stdout_buf.getvalue()
        err_stream = stderr_buf.getvalue().strip()
        if err_stream:
            combined = (combined + "\n[stderr]\n" + err_stream).strip()

        digest: Optional[str] = None
        cap = max(200, int(max_output_chars or 24_000))
        truncated = False
        if len(combined) > cap:
            truncated = True
            if self.archive_store is not None:
                digest = self.archive_store.put("code_mode", combined)
            half = max(80, cap // 2)
            head = combined[:half]
            tail = combined[-half:]
            omitted = max(0, len(combined) - len(head) - len(tail))
            omitted_tok = (omitted + 3) // 4
            hint = f" [full output archived: read_archive(digest='{digest[:12]}', mode='search'|'read')]" if digest else ""
            combined = f"{head}\n... [truncated {omitted:,} chars (~{omitted_tok:,} tokens){hint}] ...\n{tail}"

        if err_text is not None:
            # Error-focused layout: surface the exact exception first and omit noisy live_vars
            # unless the error actually involves a missing name/key/attribute.
            payload: dict[str, Any] = {
                "ok": False,
                "error": err_text,
                "elapsed_s": elapsed_s,
            }
            if combined:
                payload["output"] = combined
                payload["note"] = "Partial output and variables assigned before the error were preserved in the kernel."
            if any(k in err_text for k in ("NameError", "KeyError", "AttributeError")):
                payload["live_vars"] = sdk.vars()
        else:
            payload = {
                "ok": True,
                "elapsed_s": elapsed_s,
                "output": combined,
                "live_vars": sdk.vars(),
            }
        if sdk._files_modified:
            payload["files_modified"] = list(sdk._files_modified)
        if sdk._write_receipts:
            payload["write_receipts"] = sdk._write_receipts
        if sdk._savepoint_rollbacks:
            payload["savepoint_rollbacks"] = list(sdk._savepoint_rollbacks)
        if sdk._savepoint_errors:
            payload["savepoint_errors"] = dict(sdk._savepoint_errors)
        if sdk._files_read:
            payload["files_read"] = list(sdk._files_read)
        blobs_read = sorted(self._ns._blobs_read) if isinstance(self._ns, _TrackedNamespace) else []
        if blobs_read:
            payload["blobs_read"] = blobs_read
        if sdk._diagnostics:
            payload["diagnostics"] = dict(sdk._diagnostics)
        if sdk._commands_run:
            payload["commands_run"] = list(sdk._commands_run)
            if sdk._commands_before_last_edit is not None:
                payload["commands_before_last_edit"] = sdk._commands_before_last_edit
        if sdk._llm_subcalls_used:
            payload["llm_subcalls"] = sdk._llm_subcalls_used
        if truncated and digest:
            payload["archive_digest"] = digest[:12]
        return json.dumps(payload, ensure_ascii=False)
