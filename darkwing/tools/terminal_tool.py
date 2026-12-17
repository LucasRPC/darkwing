"""Native fast terminal tool with reactive async background job notifications."""

from __future__ import annotations

from collections import deque
import codecs
import ctypes
from dataclasses import dataclass, field
import json
import os
import re
import select
import sqlite3
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, BinaryIO, Callable, Optional
import uuid

from darkwing.config import env_flag
from darkwing.core.epoch_archive import EpochArchiveStore
from darkwing.core.verifier import is_inspection_command, output_shows_test_failure, parse_verification_measurement
from darkwing.tools.command_guard import ApprovalCallback, authorize_command
from darkwing.tools.file_safety import redact_secrets, resolve_safe_path
from darkwing.tools.output_distiller import distill_terminal_output
from darkwing.tools.windows_fast_exec import build_exec_argv, find_git_bash


_POST_EXIT_IDLE_GRACE_S = 0.15
_POST_EXIT_MAX_DRAIN_S = 0.50
_MAX_SERVICE_LOG_BYTES = 4 * 1024 * 1024
_MAX_COMPLETED_JOBS = 32
_COMPLETED_JOB_TAIL_CHARS = 16_384


def _safe_redact(text: str) -> str:
    """Apply secret redaction safely to any model-facing terminal text."""
    if not text:
        return ""
    clean, _ = redact_secrets(text)
    return clean

if os.name == "nt":
    import msvcrt
    from ctypes import wintypes

    _k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _k32.PeekNamedPipe.argtypes = [
        wintypes.HANDLE,
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
        ctypes.POINTER(wintypes.DWORD),
        ctypes.POINTER(wintypes.DWORD),
    ]
    _k32.PeekNamedPipe.restype = wintypes.BOOL
else:
    msvcrt = None  # type: ignore[assignment]
    _k32 = None  # type: ignore[assignment]


def _win_pipe_available(fd: int) -> tuple[int, bool]:
    """Return ``(bytes_available, eof)`` for a Windows pipe fd without blocking."""
    assert msvcrt is not None and _k32 is not None
    try:
        handle = msvcrt.get_osfhandle(fd)
    except OSError:
        return 0, True
    avail = ctypes.c_ulong(0)
    ok = _k32.PeekNamedPipe(handle, None, 0, None, ctypes.byref(avail), None)
    if not ok:
        return 0, True
    return int(avail.value), False


def _start_nonblocking_pipe_reader(
    proc: subprocess.Popen[bytes],
    out_buf: list[str],
    *,
    max_chars: int = 4 * 1024 * 1024,
    idle_grace_s: float = _POST_EXIT_IDLE_GRACE_S,
    max_drain_s: float = _POST_EXIT_MAX_DRAIN_S,
) -> tuple[threading.Thread, dict[str, bool]]:
    """Read raw bytes from `proc.stdout` without blocking on 4 KB buffers or inherited child pipes.

    Once `proc.poll() is not None`:
    - Keeps draining while bytes are present, bounded strictly by `max_drain_s` (500 ms) even if a
      detached descendant writes continuously.
    - If a detached descendant keeps the pipe open with no new bytes for `idle_grace_s` (150 ms)
      or total post-exit drain exceeds `max_drain_s` (500 ms), stops cleanly and closes `proc.stdout`
      with zero handle/thread leaks.
    - When output exceeds `max_chars`, preserves bounded head + rolling tail buffers and tracks
      test-failure markers incrementally so final failure summaries are never silently lost.
    """
    state: dict[str, bool] = {
        "detached_pipe": False,
        "truncated": False,
        "reported_test_failure": False,
    }
    head_limit = max(1024, int(max_chars) // 2)
    tail_limit = max(1024, int(max_chars) - head_limit)

    def _run() -> None:
        pipe = proc.stdout
        if pipe is None:
            return
        try:
            fd = pipe.fileno()
        except Exception:
            return
        decoder = codecs.getincrementaldecoder("utf-8")("replace")
        head_chars = 0
        tail_chunks: deque[str] = deque()
        tail_chars = 0
        dropped_chars = 0
        overlap = ""
        exit_seen_at: Optional[float] = None
        last_data_at = time.monotonic()

        def _record_text(text: str) -> None:
            nonlocal head_chars, tail_chars, dropped_chars, overlap
            if not text:
                return
            if not state["reported_test_failure"]:
                probe = overlap + text
                if output_shows_test_failure(probe):
                    state["reported_test_failure"] = True
                overlap = probe[-256:]
            if not state["truncated"]:
                rem = head_limit - head_chars
                if len(text) <= rem:
                    out_buf.append(text)
                    head_chars += len(text)
                    return
                if rem > 0:
                    out_buf.append(text[:rem])
                    head_chars += rem
                    text = text[rem:]
                state["truncated"] = True
            if text:
                if len(text) >= tail_limit:
                    dropped_chars += tail_chars + (len(text) - tail_limit)
                    tail_chunks.clear()
                    kept = text[-tail_limit:]
                    tail_chunks.append(kept)
                    tail_chars = len(kept)
                else:
                    tail_chunks.append(text)
                    tail_chars += len(text)
                    while tail_chars > tail_limit and tail_chunks:
                        overflow = tail_chars - tail_limit
                        first = tail_chunks[0]
                        if len(first) <= overflow:
                            tail_chunks.popleft()
                            tail_chars -= len(first)
                            dropped_chars += len(first)
                        else:
                            tail_chunks[0] = first[overflow:]
                            tail_chars -= overflow
                            dropped_chars += overflow

        def _post_exit_timed_out(*, got_data: bool) -> bool:
            nonlocal exit_seen_at, last_data_at
            if proc.poll() is None:
                return False
            now = time.monotonic()
            if exit_seen_at is None:
                exit_seen_at = now
                if last_data_at < exit_seen_at:
                    last_data_at = exit_seen_at
            if (now - exit_seen_at) >= max_drain_s:
                state["detached_pipe"] = True
                return True
            if not got_data and (now - last_data_at) >= idle_grace_s:
                state["detached_pipe"] = True
                return True
            return False

        try:
            while True:
                if os.name == "nt":
                    avail, eof = _win_pipe_available(fd)
                    if avail > 0:
                        chunk = os.read(fd, min(65536, avail))
                        if not chunk:
                            break
                        last_data_at = time.monotonic()
                        text = decoder.decode(chunk, final=False).replace("\r\n", "\n")
                        _record_text(text)
                        if _post_exit_timed_out(got_data=True):
                            break
                        continue
                    if eof:
                        break
                    if _post_exit_timed_out(got_data=False):
                        break
                    time.sleep(0.005 if exit_seen_at is not None else 0.001)
                else:
                    ready, _, _ = select.select([fd], [], [], 0.01)
                    if ready:
                        chunk = os.read(fd, 65536)
                        if not chunk:
                            break
                        last_data_at = time.monotonic()
                        text = decoder.decode(chunk, final=False)
                        _record_text(text)
                        if _post_exit_timed_out(got_data=True):
                            break
                        continue
                    if _post_exit_timed_out(got_data=False):
                        break
        except OSError:
            pass
        finally:
            tail = decoder.decode(b"", final=True).replace("\r\n", "\n")
            _record_text(tail)
            if state["truncated"] and tail_chunks:
                marker = (
                    f"\n[... terminal output truncated: {dropped_chars:,} middle chars omitted "
                    f"(kept first {head_chars:,} + last {tail_chars:,} chars) ...]\n"
                )
                out_buf.append(marker)
                out_buf.extend(tail_chunks)
            try:
                pipe.close()
            except Exception:
                pass

    reader = threading.Thread(target=_run, daemon=True)
    reader.start()
    return reader, state


def reactive_wakeup_enabled() -> bool:
    return env_flag("DARKWING_REACTIVE_WAKEUP", default=True)


def _compute_parallel_jobs() -> int:
    """Return a RAM-capped build concurrency count (never OOMing C++/OCaml linkers)."""
    cpus = max(1, int(os.cpu_count() or 2))
    cap = min(cpus, 16)
    try:
        import psutil

        avail_gb = max(1, int(psutil.virtual_memory().available // (1024**3)))
        cap = min(cap, max(1, avail_gb // 2))
    except Exception:
        cap = min(cap, 8)
    return max(1, cap)


def _default_elastic_detach_s() -> float:
    raw = os.environ.get("DARKWING_ELASTIC_DETACH_S", "60")
    try:
        return max(0.0, float(raw))
    except (TypeError, ValueError):
        return 60.0


def _default_interactive_detach_s() -> float:
    raw = os.environ.get("DARKWING_INTERACTIVE_DETACH_S", "10")
    try:
        return max(0.0, float(raw))
    except (TypeError, ValueError):
        return 10.0


_SLEEP_ONLY_RE = None
_LEADING_SLEEP_RE = None


def _is_sleep_only_command(cmd: str) -> bool:
    """True for pure sleep/wait commands that must never be elastic-detached into zombie bg jobs."""
    global _SLEEP_ONLY_RE
    if _SLEEP_ONLY_RE is None:
        import re as _re

        _SLEEP_ONLY_RE = _re.compile(
            r"^\s*(?:sleep\s+\d+(?:\.\d+)?(?:\s*(?:&&|;)\s*(?:echo\b.*|true))?|"
            r"timeout\s+/t\s+\d+.*|start-sleep\b.*)$",
            _re.IGNORECASE,
        )
    return bool(_SLEEP_ONLY_RE.match((cmd or "").strip()))


def _starts_with_sleep_delay(cmd: str) -> bool:
    """True when a command begins with a sleep/Start-Sleep delay (including inside powershell -Command / bash -c)."""
    global _LEADING_SLEEP_RE
    if _LEADING_SLEEP_RE is None:
        import re as _re

        _LEADING_SLEEP_RE = _re.compile(
            r"^\s*(?:"
            r"(?:(?:powershell|pwsh)(?:\.exe)?\s+(?:-[a-z]+\s+\S+\s+|-[a-z]+\s+)*-(?:c|cmd|command)\s+['\"]?)"
            r"|(?:(?:bash|sh)(?:\.exe)?\s+-[a-z]*c\s+['\"]?)"
            r"|(?:cmd(?:\.exe)?\s+(?:/[a-z]\s+)*/c\s+['\"]?)"
            r")?\s*(?:start-sleep\b|sleep\s+\d|timeout\s+/t\s+\d)",
            _re.IGNORECASE,
        )
    return bool(_LEADING_SLEEP_RE.match((cmd or "").strip()))


_PERSISTENT_SERVICE_RE = None
_TEST_RUNNER_RE = None
_SCRIPT_SERVER_RE = None
_DEBUGGER_CMD_RE = None


def _is_test_runner_command(cmd: str) -> bool:
    """True for test runners / test scripts whose temporary fixture servers must never suppress completion notifications."""
    global _TEST_RUNNER_RE
    if _TEST_RUNNER_RE is None:
        import re as _re

        _TEST_RUNNER_RE = _re.compile(
            r"(?:^|[;&|])\s*(?:[^\s;&|]*[/\\])?(?:pytest|unittest|jest|vitest|mocha)(?:\.exe)?(?:\s|$)|"
            r"\b(?:(?:uv\s+run|poetry\s+run|pipenv\s+run)\s+(?:pytest|unittest)(?:\s|$)|"
            r"python(?:\d+(?:\.\d+)?)?(?:\.exe)?\s+-m\s+(?:pytest|unittest)(?:\s|$)|"
            r"cargo\s+test\b|go\s+test\b|(?:npm|pnpm|yarn|bun)\s+(?:run\s+)?test\b|dotnet\s+test\b|"
            r"(?:^|[\s/\\'\"])(?:test_[A-Za-z0-9_]+\.py|[A-Za-z0-9_]+_test\.(?:py|js|ts|go))(?:\s|['\"]|$))",
            _re.IGNORECASE,
        )
    return bool(_TEST_RUNNER_RE.search(cmd or ""))


def _is_explicit_script_server_command(cmd: str) -> bool:
    """True only when a command explicitly launches an interpreter server script (e.g. `python cloudsrv.py`),
    NEVER for debuggers (cdb/windbg/gdb), shell harnesses, or GUI apps whose children happen to open IPC sockets."""
    global _SCRIPT_SERVER_RE, _DEBUGGER_CMD_RE
    if _DEBUGGER_CMD_RE is None:
        import re as _re
        _DEBUGGER_CMD_RE = _re.compile(r"\b(?:cdb|windbg|ntsd|kd|gdb|lldb|x64dbg|procdump)(?:\.exe)?\b", _re.IGNORECASE)
    if _SCRIPT_SERVER_RE is None:
        import re as _re
        _SCRIPT_SERVER_RE = _re.compile(
            r"^\s*(?:[\"']?(?:[^\s\"']*[/\\])?(?:python(?:\d+(?:\.\d+)?)?|node|deno|bun|ruby|go)(?:\.exe)?[\"']?\s+)"
            r"(?:-[a-zA-Z0-9]+\s+)*"
            r"[\"']?(?:[^\s\"']*[/\\])?[A-Za-z0-9._-]*(?:server|serve|srv|daemon|proxy|listener|webhook)[A-Za-z0-9._-]*\.(?:py|js|mjs|cjs|ts|rb|go)[\"']?(?:\s|$)",
            _re.IGNORECASE,
        )
    s = (cmd or "").strip()
    if not s or _is_test_runner_command(s) or _DEBUGGER_CMD_RE.search(s):
        return False
    return bool(_SCRIPT_SERVER_RE.match(s))


def _process_tree_listen_ports(pid: int, *, max_procs: int = 24, include_children: bool = True) -> list[int]:
    """Return sorted TCP listening ports bound by ``pid`` (and optionally live descendants, bounded & fault-isolated)."""
    try:
        import psutil
    except ImportError:
        return []
    try:
        root = psutil.Process(pid)
    except (psutil.Error, OSError, PermissionError):
        return []
    procs = [root]
    if include_children:
        try:
            procs.extend(root.children(recursive=True)[: max(0, max_procs - 1)])
        except (psutil.Error, OSError, PermissionError):
            pass
    ports: set[int] = set()
    for proc in procs:
        try:
            conns = proc.net_connections(kind="inet")
        except AttributeError:
            try:
                conns = proc.connections(kind="inet")
            except (psutil.Error, OSError, PermissionError):
                continue
        except (psutil.Error, OSError, PermissionError):
            continue
        for conn in conns:
            if getattr(conn, "status", None) == psutil.CONN_LISTEN and getattr(conn, "laddr", None):
                port = getattr(conn.laddr, "port", None)
                if isinstance(port, int) and port > 0:
                    ports.add(port)
    return sorted(ports)


def _is_persistent_service_command(cmd: str) -> bool:
    """True for explicit server/daemon commands meant to keep serving after Darkwing exits."""
    global _PERSISTENT_SERVICE_RE
    if _PERSISTENT_SERVICE_RE is None:
        import re as _re

        _PERSISTENT_SERVICE_RE = _re.compile(
            # Match the launched executable or Python module, not a word
            # inside an argument such as "rg uvicorn" or "echo nginx".
            r"(?:^|[;&|])\s*(?:"
            r"(?:\"[^\"]+\"|'[^']+'|[^\s;&|]+)(?:\s+-[a-z]+)*\s+-m\s+(?:http\.server|uvicorn|gunicorn)"
            r"|[\"']?(?:[^\s;|&]*[/\\])?(?:"
            r"nginx|apache2|httpd|caddy|fcgiwrap|gunicorn|uvicorn|supervisord|redis-server|mongod|postgres|sshd"
            r"|nohup|setsid"
            r"|flask\s+run|service\s+\S+\s+start|systemctl\s+start"
            r"))\b",
            _re.IGNORECASE,
        )
    return bool(_PERSISTENT_SERVICE_RE.search(cmd or ""))


def _local_file_argv(command: str, cwd: str) -> Optional[list[str]]:
    """Route a single literal file operand without passing Windows separators through Bash."""
    match = re.fullmatch(r"(dir|ls|cat|type)\s+(.+)", command)
    if not match:
        return None
    verb, operand = match.groups()
    if operand[0] in ("'", '"') and operand.endswith(operand[0]) and operand.count(operand[0]) == 2:
        operand = operand[1:-1]
    elif re.search(r"""[;&|<>'"\x60$*()]""", operand):
        return None
    if not (operand[:5].lower() == "file:" or (os.name == "nt" and re.match(r"^[a-zA-Z]:[\\/]", operand))):
        return None
    path = str(resolve_safe_path(operand, cwd))
    if os.name == "nt" and verb in ("ls", "cat"):
        bash = find_git_bash()
        if bash:
            return [bash, "-c", f'{verb} -- "$1"', "darkwing", Path(path).as_posix()]
        verb = "dir" if verb == "ls" else "type"
    if os.name == "nt" and verb in ("dir", "type"):
        if re.search(r'["%!\r\n]', path):
            raise ValueError("Use read_file for this literal path.")
        return ["cmd", "/c", f'{verb} "{path}"']
    if verb != "type":
        return [verb, path]
    return None


def _service_tail(log: BinaryIO, limit: int = 16384) -> str:
    """Read independently of the service's write cursor, even while it logs."""
    log.seek(max(0, log.seek(0, os.SEEK_END) - limit))
    return log.read(limit).decode("utf-8", "replace")


def _open_persistent_service_log() -> tuple[Any, BinaryIO]:
    """Open a bounded-rotatable append-only temporary log pair ``(writer, reader_rw)``."""
    if os.name == "nt" and msvcrt is not None and _k32 is not None:
        class _SecAttrs(ctypes.Structure):
            _fields_ = [
                ("nLength", wintypes.DWORD),
                ("lpSecurityDescriptor", wintypes.LPVOID),
                ("bInheritHandle", wintypes.BOOL),
            ]

        path = os.path.join(tempfile.gettempdir(), f"dw_svc_{uuid.uuid4().hex}.log")
        sa = _SecAttrs(ctypes.sizeof(_SecAttrs), None, True)
        # FILE_APPEND_DATA (0x0004) forces kernel-atomic append so ftruncate(0) never creates sparse holes.
        handle = _k32.CreateFileW(
            path,
            0x0004,
            0x0001 | 0x0002 | 0x0004,
            ctypes.byref(sa),
            2,  # CREATE_ALWAYS
            0x0100 | 0x04000000,  # FILE_ATTRIBUTE_TEMPORARY | FILE_FLAG_DELETE_ON_CLOSE
            None,
        )
        invalid = ctypes.c_void_p(-1).value
        if handle and handle != invalid:
            w_fd = msvcrt.open_osfhandle(handle, os.O_WRONLY | os.O_BINARY)
            writer = os.fdopen(w_fd, "wb", buffering=0)
            try:
                r_flags = os.O_RDWR | getattr(os, "O_TEMPORARY", 0) | getattr(os, "O_BINARY", 0)
                service_log = os.fdopen(os.open(path, r_flags), "r+b", buffering=0)
                return writer, service_log
            except OSError:
                writer.close()
                raise
    writer = tempfile.NamedTemporaryFile(mode="ab", buffering=0, delete=os.name == "nt")
    try:
        flags = os.O_RDWR | getattr(os, "O_TEMPORARY", 0) | getattr(os, "O_BINARY", 0)
        service_log = os.fdopen(os.open(writer.name, flags), "r+b", buffering=0)
    finally:
        if os.name != "nt":
            try:
                os.unlink(writer.name)
            except OSError:
                pass
    return writer, service_log


def _cap_service_log_if_needed(job: "BackgroundJob") -> None:
    """Truncate a persistent service's append-only temp log if it exceeds `_MAX_SERVICE_LOG_BYTES`."""
    log = job.service_log
    if log is None:
        return
    try:
        size = log.seek(0, os.SEEK_END)
        if size > _MAX_SERVICE_LOG_BYTES:
            tail = _service_tail(log, _COMPLETED_JOB_TAIL_CHARS)
            if tail:
                job.output_chunks = [tail]
            os.ftruncate(log.fileno(), 0)
    except OSError:
        pass


@dataclass
class BackgroundJob:
    job_id: str
    command: str
    cwd: str
    proc: Optional[subprocess.Popen]
    started_at: float
    session_id: str = ""
    notification: Optional[dict[str, Any]] = None
    notify: bool = True
    persist_on_exit: bool = False
    output_chunks: list[str] = field(default_factory=list)
    done: bool = False
    exit_code: Optional[int] = None
    finished_at: Optional[float] = None
    notified: bool = False
    service_log: Optional[BinaryIO] = None
    deadline: Optional[float] = None
    timeout_s: Optional[int] = None
    timed_out: bool = False
    archive_digest: Optional[str] = None
    listening_ports: list[int] = field(default_factory=list)
    _orig_notify: bool = False
    _orig_deadline: Optional[float] = None
    _orig_timeout_s: Optional[int] = None

    def output(self) -> str:
        if self.service_log is not None:
            return _service_tail(self.service_log)
        return "".join(self.output_chunks)


class TerminalManager:
    """Per-agent terminal runner supporting fast native exec + reactive background jobs."""

    def __init__(
        self,
        cwd: str | Path,
        *,
        session_id: str = "",
        archive_store: Optional[EpochArchiveStore] = None,
        confirm_destructive: Optional[ApprovalCallback] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> None:
        self.cwd = str(Path(cwd).resolve())
        self.session_id = session_id
        self.archive_store = archive_store
        self.confirm_destructive = confirm_destructive
        self.cancel_event = cancel_event
        self._lock = threading.Condition()
        self._jobs: dict[str, BackgroundJob] = {}
        self._bg_request_event = threading.Event()
        self._active_fg_count = 0
        self._active_wait_count = 0
        self._user_wake_fn: Optional[Callable[[], bool]] = None
        self._interactive_detach_s: Optional[float] = None

    def set_interactive_mode(
        self,
        *,
        user_wake_fn: Optional[Callable[[], bool]] = None,
        interactive_detach_s: Optional[float] = None,
    ) -> None:
        with self._lock:
            self._user_wake_fn = user_wake_fn
            self._interactive_detach_s = interactive_detach_s
            self._bg_request_event.clear()
            self._lock.notify_all()

    def set_user_wake_fn(self, fn: Optional[Callable[[], bool]]) -> None:
        self.set_interactive_mode(user_wake_fn=fn, interactive_detach_s=None)

    def notify_waiters(self) -> None:
        with self._lock:
            self._lock.notify_all()

    def active_background_count(self, session_id: Optional[str] = None) -> int:
        owner = self.session_id if session_id is None else session_id
        with self._lock:
            return sum(1 for j in self._jobs.values() if j.session_id == owner and not j.done)

    def ready_notification_count(self, session_id: Optional[str] = None) -> int:
        owner = self.session_id if session_id is None else session_id
        with self._lock:
            return sum(1 for j in self._jobs.values() if j.session_id == owner and j.notification is not None)

    def list_running_jobs(self, session_id: Optional[str] = None) -> list[dict[str, Any]]:
        owner = self.session_id if session_id is None else session_id
        now = time.time()
        with self._lock:
            return [
                {
                    "job_id": j.job_id,
                    "command": j.command[:100],
                    "elapsed_s": round(max(0.0, now - j.started_at), 1),
                }
                for j in self._jobs.values()
                if j.session_id == owner and not j.done
            ]

    def request_background_active(self) -> str:
        """Ask an active foreground command or blocking wait to detach to background without killing it."""
        with self._lock:
            if self._active_fg_count > 0:
                self._bg_request_event.set()
                self._lock.notify_all()
                return "foreground"
            if self._active_wait_count > 0:
                self._bg_request_event.set()
                self._lock.notify_all()
                return "wait"
            return ""

    def bind_session(self, session_id: str, cwd: str, archive_store: Optional[EpochArchiveStore]) -> None:
        with self._lock:
            self.session_id = session_id
            self.cwd = cwd
            self.archive_store = archive_store
            self._lock.notify_all()

    def _build_env(self) -> dict[str, str]:
        env = os.environ.copy()
        venv_bin = str(Path(sys.executable).parent)
        path_val = env.get("PATH", "")
        if not path_val.startswith(venv_bin):
            path_val = venv_bin + os.pathsep + path_val
        if os.name == "nt":
            git_usr_bin = r"C:\Program Files\Git\usr\bin"
            if os.path.isdir(git_usr_bin) and git_usr_bin.lower() not in path_val.lower():
                path_val = path_val + os.pathsep + git_usr_bin
        env["PATH"] = path_val
        if env_flag("DARKWING_AUTO_PARALLEL_BUILD", default=True):
            jobs = _compute_parallel_jobs()
            env.setdefault("MAKEFLAGS", f"-j{jobs}")
            env.setdefault("CMAKE_BUILD_PARALLEL_LEVEL", str(jobs))
            env.setdefault("OPAMJOBS", str(jobs))
            env.setdefault("OPENBLAS_NUM_THREADS", str(min(jobs, 8)))
            env.setdefault("OMP_NUM_THREADS", str(min(jobs, 8)))
        return env

    def _evict_completed_jobs_locked(self) -> None:
        """Keep completed background job history bounded so long runs never leak RAM."""
        evictable = [
            j for j in self._jobs.values()
            if j.done and (not j.notify or j.notified) and j.notification is None
        ]
        if len(evictable) <= _MAX_COMPLETED_JOBS:
            return
        evictable.sort(key=lambda j: j.finished_at or 0.0)
        for old in evictable[: len(evictable) - _MAX_COMPLETED_JOBS]:
            self._jobs.pop(old.job_id, None)

    def _watch_job(
        self,
        job: BackgroundJob,
        store: Optional[EpochArchiveStore],
        *,
        existing_reader: Optional[threading.Thread] = None,
    ) -> None:
        proc = job.proc
        can_auto_demote_server = _is_explicit_script_server_command(job.command)
        if not job._orig_notify and job.notify:
            job._orig_notify = True
        if job._orig_deadline is None and job.deadline is not None:
            job._orig_deadline = job.deadline
            job._orig_timeout_s = job.timeout_s
        next_server_probe = time.monotonic() + 1.5
        try:
            reader = existing_reader
            if reader is None and job.service_log is None and proc is not None:
                reader, _ = _start_nonblocking_pipe_reader(proc, job.output_chunks)
            while proc is not None and proc.poll() is None:
                if not job.persist_on_exit and job.deadline is not None and time.monotonic() >= job.deadline:
                    job.timed_out = True
                    self._kill_proc_tree(proc)
                    break
                if job.service_log is not None:
                    with self._lock:
                        _cap_service_log_if_needed(job)
                if (
                    can_auto_demote_server
                    and not job.persist_on_exit
                    and (job.notify or job.listening_ports)
                    and time.monotonic() >= next_server_probe
                ):
                    next_server_probe = time.monotonic() + 2.0
                    try:
                        ports = _process_tree_listen_ports(proc.pid)
                    except Exception:
                        ports = []
                    # Recheck liveness & deadline after probing so completion/timeout always take precedence.
                    if proc.poll() is None and not (job.deadline is not None and time.monotonic() >= job.deadline):
                        with self._lock:
                            if ports and not job.listening_ports:
                                job.listening_ports = ports
                                if job.notify:
                                    job.notify = False
                                    job.notified = True
                                    job.deadline = None
                                    job.timeout_s = None
                                self._lock.notify_all()
                            elif ports and ports != job.listening_ports:
                                job.listening_ports = ports
                            elif not ports and job.listening_ports:
                                # Temporary fixture closed its listener while still running -> restore original notification & deadline.
                                job.listening_ports = []
                                if job._orig_notify:
                                    job.notify = True
                                    job.notified = False
                                if job._orig_deadline is not None:
                                    job.deadline = job._orig_deadline
                                    job.timeout_s = job._orig_timeout_s
                wait_slice = 0.25
                if not job.persist_on_exit and job.deadline is not None:
                    rem = job.deadline - time.monotonic()
                    if rem <= 0:
                        continue
                    wait_slice = min(wait_slice, rem)
                try:
                    proc.wait(timeout=wait_slice)
                except subprocess.TimeoutExpired:
                    pass
            if proc is not None:
                try:
                    proc.wait(timeout=2)
                except Exception:
                    pass
            if reader is not None:
                reader.join(timeout=_POST_EXIT_MAX_DRAIN_S + 0.5)
            with self._lock:
                if job.service_log is not None:
                    with job.service_log as log:
                        job.service_log = None
                        job.output_chunks.append(_service_tail(log))
            if job.timed_out:
                job.exit_code = 124
                if job.timeout_s is not None:
                    job.output_chunks.append(f"\n[Command timed out after {job.timeout_s}s]")
                else:
                    job.output_chunks.append("\n[Command timed out]")
            else:
                job.exit_code = int((proc.returncode if proc is not None else 0) or 0)
        except Exception as exc:
            job.output_chunks.append(f"\n[job watcher error: {exc}]")
            job.exit_code = -1
        finally:
            job.finished_at = time.time()
            raw = "".join(job.output_chunks)
            event = None
            digest: Optional[str] = None
            if job.notify or (store is not None and len(raw) > _COMPLETED_JOB_TAIL_CHARS):
                try:
                    text, digest = distill_terminal_output(job.command, raw, job.exit_code or 0, store=store)
                except (OSError, sqlite3.Error):
                    text, digest = _safe_redact(raw[-4000:]), None
                if job.notify:
                    event = {
                        "job_id": job.job_id,
                        "command": job.command,
                        "exit_code": job.exit_code,
                        "elapsed_s": round((job.finished_at - job.started_at), 2),
                        "output": text,
                        "digest": digest[:12] if digest else None,
                    }
                    if job.timed_out:
                        event["timed_out"] = True
            bounded_tail = _safe_redact(raw[-_COMPLETED_JOB_TAIL_CHARS:])
            with self._lock:
                job.archive_digest = digest[:12] if digest else None
                job.output_chunks = [bounded_tail] if bounded_tail else []
                job.proc = None
                job.listening_ports = []
                job.notification = event
                job.done = True
                self._evict_completed_jobs_locked()
                self._lock.notify_all()

    def drain_notifications(self, session_id: Optional[str] = None) -> list[dict[str, Any]]:
        owner = self.session_id if session_id is None else session_id
        with self._lock:
            if owner != self.session_id:
                return []
            ready = sorted((j for j in self._jobs.values() if j.session_id == owner and j.notification is not None),
                           key=lambda j: j.finished_at or 0)
            events = []
            for job in ready:
                events.append(job.notification)
                job.notification = None
                job.notified = True
            if ready:
                self._evict_completed_jobs_locked()
            return events

    def has_pending_notifying_jobs(self, session_id: Optional[str] = None) -> bool:
        owner = self.session_id if session_id is None else session_id
        with self._lock:
            return any(j.session_id == owner and j.notify and not j.notified for j in self._jobs.values())

    def wait_for_next_notification(
        self,
        timeout: float = 30.0,
        *,
        session_id: Optional[str] = None,
        should_wake: Optional[Callable[[], bool]] = None,
    ) -> list[dict[str, Any]]:
        """Block reactively until at least one notifying background job finishes (cancel- and user-wake-aware)."""
        owner = self.session_id if session_id is None else session_id
        deadline = time.monotonic() + max(0.1, float(timeout))
        with self._lock:
            cancel_ev = self.cancel_event
            while self.session_id == owner:
                ready = self.drain_notifications(owner)
                if ready or not self.has_pending_notifying_jobs(owner):
                    return ready
                remaining = deadline - time.monotonic()
                if (
                    remaining <= 0
                    or (cancel_ev is not None and cancel_ev.is_set())
                    or self._bg_request_event.is_set()
                    or (should_wake is not None and should_wake())
                ):
                    return []
                self._lock.wait(min(remaining, 0.1))
            return []

    def run_command(
        self,
        command: str,
        *,
        workdir: Optional[str] = None,
        timeout: int = 120,
        background: bool = False,
        notify: bool = True,
        elastic_detach_s: Optional[float] = None,
        persist: Optional[bool] = None,
        allow_user_background: Optional[bool] = None,
    ) -> str:
        with self._lock:
            owner, cwd, store, cancel_ev = self.session_id, self.cwd, self.archive_store, self.cancel_event
            interactive_detach = self._interactive_detach_s
        cmd = (command or "").strip()
        if not cmd:
            return json.dumps({"error": "command is required"})
        allowed, block_reason = authorize_command(cmd, confirm_fn=self.confirm_destructive)
        if not allowed:
            return json.dumps({"error": block_reason, "blocked": True, "exit_code": 126})
        if not background and _starts_with_sleep_delay(cmd) and self.has_pending_notifying_jobs(owner):
            running_jobs = self.list_running_jobs(owner)
            ids = ", ".join(str(j.get("job_id") or "") for j in running_jobs[:4])
            return json.dumps({
                "blocked_redundant_sleep": True,
                "running_background_jobs": running_jobs,
                "note": (
                    f"Blocked redundant sleep/Start-Sleep command because notifying background job(s) "
                    f"are already running ({ids}). Do NOT spawn sleep loops — waiting automatically for completion."
                ),
            }, ensure_ascii=False)
        run_cwd = str((Path(cwd) / workdir).resolve()) if workdir else cwd
        if not os.path.isdir(run_cwd):
            return json.dumps({"error": f"Working directory not found: {run_cwd}"})

        try:
            literal = _local_file_argv(cmd, run_cwd)
            argv, used_fast = (literal, True) if literal else build_exec_argv(cmd)
        except (ValueError, OSError) as exc:
            return json.dumps({"error": str(exc), "exit_code": 2})
        # On Windows, passing ["cmd", "/c", "..."] through list2cmdline escapes inner quotes as \",
        # which breaks cmd.exe paths containing spaces. Pass a raw string when invoking cmd.exe.
        popen_arg: Any = f"cmd.exe /d /c {argv[2]}" if (os.name == "nt" and len(argv) == 3 and argv[0].lower() == "cmd" and argv[1].lower() == "/c") else argv
        env = self._build_env()

        used_interactive_detach = False
        if elastic_detach_s is None:
            if interactive_detach is not None and interactive_detach > 0.0:
                detach_after = float(interactive_detach)
                used_interactive_detach = True
            else:
                detach_after = _default_elastic_detach_s()
                if detach_after > 0.0 and float(timeout) >= 180.0:
                    detach_after = max(detach_after, min(120.0, float(timeout) * 0.4))
        else:
            detach_after = max(0.0, float(elastic_detach_s))
        eff_allow_user_bg = (
            bool(allow_user_background)
            if allow_user_background is not None
            else (elastic_detach_s is None or float(elastic_detach_s) > 0.0)
        )
        can_elastic_detach = (
            not background and detach_after > 0.0
            and float(timeout) > detach_after
            and not _is_sleep_only_command(cmd)
        )
        if persist is None:
            is_persistent = (background or can_elastic_detach) and _is_persistent_service_command(cmd)
        else:
            is_persistent = bool(persist)
        t0 = time.monotonic()
        service_log = None
        writer = None
        try:
            launch = subprocess.Popen
            if is_persistent:
                # A pipe loses its reader on harness exit. An append-only temporary file
                # stays writable until the last inherited handle closes and can be truncated safely.
                writer, service_log = _open_persistent_service_log()
            elif os.name == "nt" and not background:
                from darkwing.tools.windows_foreground import start_foreground
                launch = start_foreground
            proc = launch(
                popen_arg, cwd=run_cwd, env=env, stdin=subprocess.DEVNULL,
                stdout=writer if is_persistent else subprocess.PIPE,
                stderr=subprocess.STDOUT, bufsize=0,
                start_new_session=is_persistent and os.name != "nt",
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except OSError as exc:
            if service_log is not None:
                service_log.close()
            return json.dumps({"error": f"Failed to execute command: {exc}", "exit_code": 127})
        finally:
            if writer is not None:
                writer.close()

        if background:
            eff_notify = bool(notify) and not is_persistent
            jid = f"bg_{uuid.uuid4().hex[:8]}"
            job = BackgroundJob(
                job_id=jid,
                command=cmd,
                cwd=run_cwd,
                proc=proc,
                started_at=time.time(),
                session_id=owner,
                notify=eff_notify,
                persist_on_exit=is_persistent,
                service_log=service_log,
            )
            with self._lock:
                self._jobs[jid] = job
            threading.Thread(target=self._watch_job, args=(job, store), daemon=True).start()
            note = (
                "Persistent background service started (will stay running after Darkwing exits; stop explicitly via process_manage if needed)."
                if is_persistent
                else (
                    "Background job started with automatic reactive completion notification. "
                    "Do independent work or end your turn without polling — you will be woken automatically when it finishes."
                    if eff_notify
                    else "Background job started."
                )
            )
            return json.dumps({
                "job_id": jid,
                "pid": proc.pid,
                "status": "running",
                "notify": eff_notify,
                "persist_on_exit": is_persistent,
                "note": note,
            })

        out_buf: list[str] = []
        reader = None
        pipe_state: dict[str, bool] = {"detached_pipe": False, "truncated": False, "reported_test_failure": False}
        if service_log is None:
            reader, pipe_state = _start_nonblocking_pipe_reader(proc, out_buf)

        def _kill_tree(pid: int) -> None:
            try:
                import psutil
                parent = psutil.Process(pid)
                for ch in parent.children(recursive=True):
                    try:
                        ch.kill()
                    except Exception:
                        pass
                parent.kill()
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass

        eff_timeout = max(1, int(timeout))
        deadline = t0 + eff_timeout
        detach_at = (t0 + detach_after) if can_elastic_detach else None
        timed_out = False
        cancelled = False
        elastic_detached = False
        user_backgrounded = False
        if eff_allow_user_bg:
            with self._lock:
                self._bg_request_event.clear()
                self._active_fg_count += 1
        try:
            while proc.poll() is None:
                if cancel_ev is not None and cancel_ev.is_set():
                    cancelled = True
                    _kill_tree(proc.pid)
                    break
                if eff_allow_user_bg and self._bg_request_event.is_set():
                    self._bg_request_event.clear()
                    user_backgrounded = True
                    break
                now = time.monotonic()
                remaining = deadline - now
                if remaining <= 0:
                    timed_out = True
                    _kill_tree(proc.pid)
                    break
                if detach_at is not None and now >= detach_at:
                    elastic_detached = True
                    break
                # Wake immediately on completion, while still checking Stop / Ctrl+B on a bounded cadence.
                try:
                    proc.wait(timeout=min(0.05, remaining))
                except subprocess.TimeoutExpired:
                    pass
        finally:
            if eff_allow_user_bg:
                with self._lock:
                    self._active_fg_count = max(0, self._active_fg_count - 1)

        if (elastic_detached or user_backgrounded) and proc.poll() is None:
            jid = f"bg_{uuid.uuid4().hex[:8]}"
            elapsed_now = round(time.monotonic() - t0, 2)
            listen_ports: list[int] = []
            if not is_persistent and _is_explicit_script_server_command(cmd):
                try:
                    listen_ports = _process_tree_listen_ports(proc.pid)
                except Exception:
                    listen_ports = []
            # Re-verify liveness after socket probe so a process that just exited isn't misclassified
            if proc.poll() is None:
                detected_server = bool(listen_ports)
                eff_notify = not is_persistent and not detected_server
                eff_deadline = None if (is_persistent or detected_server) else deadline
                eff_timeout_s = None if (is_persistent or detected_server) else eff_timeout
                job = BackgroundJob(
                    job_id=jid,
                    command=cmd,
                    cwd=run_cwd,
                    proc=proc,
                    started_at=time.time() - elapsed_now,
                    session_id=owner,
                    notify=eff_notify,
                    notified=not eff_notify,
                    persist_on_exit=is_persistent,
                    service_log=service_log,
                    output_chunks=out_buf,
                    deadline=eff_deadline,
                    timeout_s=eff_timeout_s,
                    listening_ports=listen_ports,
                    _orig_notify=not is_persistent,
                    _orig_deadline=None if is_persistent else deadline,
                    _orig_timeout_s=None if is_persistent else eff_timeout,
                )
                with self._lock:
                    self._jobs[jid] = job
                threading.Thread(
                    target=self._watch_job,
                    args=(job, store),
                    kwargs={"existing_reader": reader},
                    daemon=True,
                ).start()
                with self._lock:
                    tail_so_far = _safe_redact(job.output()[-2000:])
                if is_persistent:
                    prefix = "User pressed Ctrl+B — moved" if user_backgrounded else f"Service still running after {elapsed_now:.1f}s — auto-detached"
                    note_txt = (
                        f"{prefix} as persistent service `{jid}` (pid={proc.pid}); "
                        f"it will stay running after Darkwing exits (stop explicitly via process_manage if needed)."
                    )
                elif detected_server:
                    note_txt = (
                        f"Detected active listening server on port(s) {listen_ports} after {elapsed_now:.1f}s — "
                        f"moved to non-blocking background server `{jid}` (pid={proc.pid}; notify=false; no timeout). "
                        f"It will keep serving without blocking your turn; stop explicitly via process_manage(action='kill', job_id='{jid}')."
                    )
                elif user_backgrounded:
                    note_txt = (
                        f"User pressed Ctrl+B to move this command to background job `{jid}` "
                        f"(pid={proc.pid}; timeout={eff_timeout}s) so they can keep chatting. "
                        f"Do NOT block waiting on it — respond to the user or end your turn; completion will be delivered automatically."
                    )
                elif used_interactive_detach:
                    note_txt = (
                        f"Command still running after {elapsed_now:.1f}s — automatically moved to background job `{jid}` "
                        f"(pid={proc.pid}; timeout={eff_timeout}s). Do NOT call process_manage(action='wait'), poll, "
                        f"or launch another sleep/Start-Sleep command — either do independent work or briefly tell the user "
                        f"it is running in the background and end your reply now; you will be woken automatically when it finishes, "
                        f"and the user can ask questions while it runs."
                    )
                else:
                    note_txt = (
                        f"Command still running after {elapsed_now:.1f}s — auto-detached to background job `{jid}` "
                        f"(pid={proc.pid}; timeout={eff_timeout}s). To wait cleanly in ONE call (do NOT use `sleep` loops), call "
                        f"process_manage(action='wait', job_id='{jid}', timeout=120); or check progress via "
                        f"action='status', kill & retune if stuck, or end your turn to wait reactively."
                    )
                detach_payload: dict[str, Any] = {
                    "status": "running",
                    "elastic_detached": elastic_detached,
                    "notify": eff_notify,
                    "persist_on_exit": is_persistent,
                    "timeout_s": eff_timeout_s,
                    "job_id": jid,
                    "pid": proc.pid,
                    "elapsed_s": elapsed_now,
                    "output": tail_so_far,
                    "note": note_txt,
                }
                if detected_server:
                    detach_payload["detected_server"] = True
                    detach_payload["listening_ports"] = listen_ports
                if user_backgrounded:
                    detach_payload["backgrounded_by_user"] = True
                return json.dumps(detach_payload, ensure_ascii=False)

        try:
            proc.wait(timeout=2)
        except Exception:
            pass
        if reader is not None:
            reader.join(timeout=_POST_EXIT_MAX_DRAIN_S + 0.5)
        if service_log is not None:
            with service_log:
                out_buf.append(_service_tail(service_log, 4 * 1024 * 1024))
        detached_child_pipe = bool(pipe_state["detached_pipe"])
        raw_out = "".join(out_buf)

        if cancelled:
            return json.dumps({
                "output": _safe_redact(raw_out[-1000:]) + "\n[Command cancelled by user]",
                "exit_code": 130,
                "cancelled": True,
            })
        if timed_out:
            return json.dumps({
                "output": _safe_redact(raw_out[-2000:]) + f"\n[Command timed out after {eff_timeout}s]",
                "exit_code": 124,
                "timed_out": True,
            })
        rc = int(proc.returncode or 0)

        display_out, digest = distill_terminal_output(cmd, raw_out, rc, store=store)
        import re as _re
        if rc == 0 and not display_out.strip() and _re.match(r"^\s*(?:export\s+\w+=|set\s+\w+=|cd\s+)[^|&]+$", cmd, _re.IGNORECASE):
            display_out = (
                "[note: each terminal call runs in a fresh shell, so standalone export/cd does not persist "
                "to the next call. Combine `export VAR=... && your_command` in one call or pass `workdir`.]"
            )
        payload: dict[str, Any] = {
            "output": display_out,
            "exit_code": rc,
            "elapsed_s": round(time.monotonic() - t0, 2),
        }
        if rc == 0 and (pipe_state.get("reported_test_failure") or output_shows_test_failure(raw_out)):
            payload["reported_test_failure"] = True
        meas = None if is_inspection_command(cmd) else parse_verification_measurement(raw_out)
        if meas is not None:
            payload["verification_measurement"] = meas
        if pipe_state.get("truncated"):
            payload["output_truncated"] = True
        if used_fast:
            payload["fast_exec"] = True
        if detached_child_pipe:
            payload["detached_child_pipe"] = True
        if digest:
            payload["archive_digest"] = digest[:12]
        return json.dumps(payload, ensure_ascii=False)

    def manage_process(
        self,
        action: str,
        job_id: Optional[str] = None,
        timeout: Optional[float] = None,
    ) -> str:
        act = (action or "list").strip().lower()
        with self._lock:
            cancel_ev = self.cancel_event
            if act == "list":
                rows = [
                    {
                        "job_id": j.job_id,
                        "command": j.command[:100],
                        "done": j.done,
                        "exit_code": j.exit_code,
                        "elapsed_s": round((j.finished_at or time.time()) - j.started_at, 2),
                        **({"listening_ports": list(j.listening_ports)} if (not j.done and j.listening_ports) else {}),
                    }
                    for j in self._jobs.values() if j.session_id == self.session_id
                ]
                return json.dumps({"jobs": rows}, ensure_ascii=False)
            job = self._jobs.get(str(job_id or ""))
            if job is None or job.session_id != self.session_id:
                return json.dumps({"error": f"Unknown job_id: {job_id}"})
            if act == "wait":
                wait_s = max(1.0, min(180.0, float(timeout if timeout is not None else 90.0)))
                wait_deadline = time.monotonic() + wait_s
                cancelled = False
                user_detached = False
                server_detected = False
                self._bg_request_event.clear()
                self._active_wait_count += 1
                try:
                    while not job.done:
                        if cancel_ev is not None and cancel_ev.is_set():
                            cancelled = True
                            break
                        if self._bg_request_event.is_set():
                            self._bg_request_event.clear()
                            user_detached = True
                            break
                        if self._user_wake_fn is not None and self._user_wake_fn():
                            user_detached = True
                            break
                        if job.listening_ports:
                            server_detected = True
                            break
                        rem = wait_deadline - time.monotonic()
                        if rem <= 0:
                            break
                        self._lock.wait(min(rem, 0.1))
                finally:
                    self._active_wait_count = max(0, self._active_wait_count - 1)
                raw = _safe_redact(job.output()[-4000:])
                elapsed_now = round((job.finished_at or time.time()) - job.started_at, 2)
                if job.done:
                    # Consume pending notification so the agent does not receive a duplicate event next turn.
                    job.notification = None
                    job.notified = True
                    res_payload: dict[str, Any] = {
                        "job_id": job.job_id,
                        "done": True,
                        "exit_code": job.exit_code,
                        "elapsed_s": elapsed_now,
                        "output": raw,
                    }
                    if job.timed_out:
                        res_payload["timed_out"] = True
                    if job.archive_digest:
                        res_payload["archive_digest"] = job.archive_digest
                    self._evict_completed_jobs_locked()
                    return json.dumps(res_payload, ensure_ascii=False)
                wait_payload: dict[str, Any] = {
                    "job_id": job.job_id,
                    "done": False,
                    "still_running": True,
                    "cancelled": cancelled,
                    "elapsed_s": elapsed_now,
                    "output": raw,
                    "note": (
                        "Wait cancelled."
                        if cancelled
                        else (
                            f"Job `{job.job_id}` is an active listening server on port(s) {job.listening_ports} — stop waiting and interact with it or kill via action='kill'."
                            if server_detected
                            else (
                                f"Detached wait while job `{job.job_id}` keeps running in the background — respond to the user without blocking."
                                if user_detached
                                else f"Job `{job.job_id}` is still running after waiting {wait_s:.0f}s. Call action='wait' again or action='kill' if stuck."
                            )
                        )
                    ),
                }
                if server_detected:
                    wait_payload["detected_server"] = True
                    wait_payload["listening_ports"] = list(job.listening_ports)
                if user_detached:
                    wait_payload["backgrounded_by_user"] = True
                return json.dumps(wait_payload, ensure_ascii=False)
            if act in ("output", "poll", "status"):
                raw = _safe_redact(job.output()[-4000:])
                res_payload = {
                    "job_id": job.job_id,
                    "done": job.done,
                    "exit_code": job.exit_code,
                    "elapsed_s": round((job.finished_at or time.time()) - job.started_at, 2),
                    "output": raw,
                }
                if job.timed_out:
                    res_payload["timed_out"] = True
                if job.archive_digest:
                    res_payload["archive_digest"] = job.archive_digest
                if not job.done and job.listening_ports:
                    res_payload["listening_ports"] = list(job.listening_ports)
                return json.dumps(res_payload, ensure_ascii=False)
            if act in ("kill", "stop"):
                target_proc = job.proc
                job.done = True
                job.listening_ports = []
                # Release lock before terminating process tree and waiting
            else:
                return json.dumps({"error": f"Unknown action: {action}"})
        if target_proc is not None:
            self._kill_proc_tree(target_proc)
        return json.dumps({"job_id": job.job_id, "stopped": True})

    @staticmethod
    def _kill_proc_tree(proc: subprocess.Popen[str]) -> None:
        try:
            import psutil
            parent = psutil.Process(proc.pid)
            children = parent.children(recursive=True)
            for ch in reversed(children):
                try:
                    ch.terminate()
                except Exception:
                    pass
            parent.terminate()
            _, alive = psutil.wait_procs([*children, parent], timeout=2.5)
            for p in alive:
                try:
                    p.kill()
                except Exception:
                    pass
        except Exception:
            try:
                proc.terminate()
                proc.wait(timeout=2)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass

    def cleanup(self, *, kill_persistent: bool = False) -> None:
        with self._lock:
            jobs = list(self._jobs.values())
            self._jobs.clear()
        for j in jobs:
            if j.done:
                continue
            if j.persist_on_exit and not kill_persistent:
                # Preserve intentionally started daemons/web servers after Darkwing exits.
                continue
            if j.proc is not None:
                self._kill_proc_tree(j.proc)
            j.done = True
