"""Native fast terminal tool with reactive async background job notifications."""

from __future__ import annotations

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
from typing import Any, BinaryIO, Optional
import uuid

from darkwing.config import env_flag
from darkwing.core.epoch_archive import EpochArchiveStore
from darkwing.core.verifier import output_shows_test_failure
from darkwing.tools.command_guard import ApprovalCallback, authorize_command
from darkwing.tools.file_safety import resolve_safe_path
from darkwing.tools.output_distiller import distill_terminal_output
from darkwing.tools.windows_fast_exec import build_exec_argv, find_git_bash


_POST_EXIT_IDLE_GRACE_S = 0.15
_POST_EXIT_MAX_DRAIN_S = 0.50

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
    - Keeps draining immediately while bytes are present (zero truncation on burst output).
    - If a detached descendant keeps the pipe open with no new bytes for `idle_grace_s` (150 ms)
      or total post-exit drain exceeds `max_drain_s` (500 ms), stops cleanly and closes `proc.stdout`
      with zero handle/thread leaks.
    """
    state = {"detached_pipe": False}

    def _run() -> None:
        pipe = proc.stdout
        if pipe is None:
            return
        try:
            fd = pipe.fileno()
        except Exception:
            return
        decoder = codecs.getincrementaldecoder("utf-8")("replace")
        chars = 0
        exit_seen_at: Optional[float] = None
        last_data_at = time.monotonic()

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
                        if text and chars < max_chars:
                            out_buf.append(text)
                            chars += len(text)
                        continue
                    if eof:
                        break
                    exited = proc.poll() is not None
                    if exited:
                        now = time.monotonic()
                        if exit_seen_at is None:
                            exit_seen_at = now
                            if last_data_at < exit_seen_at:
                                last_data_at = exit_seen_at
                        if (now - exit_seen_at) >= max_drain_s or (now - last_data_at) >= idle_grace_s:
                            state["detached_pipe"] = True
                            break
                        time.sleep(0.005)
                    else:
                        time.sleep(0.001)
                else:
                    exited = proc.poll() is not None
                    ready, _, _ = select.select([fd], [], [], 0.01)
                    if ready:
                        chunk = os.read(fd, 65536)
                        if not chunk:
                            break
                        last_data_at = time.monotonic()
                        text = decoder.decode(chunk, final=False)
                        if text and chars < max_chars:
                            out_buf.append(text)
                            chars += len(text)
                        continue
                    if exited:
                        now = time.monotonic()
                        if exit_seen_at is None:
                            exit_seen_at = now
                            if last_data_at < exit_seen_at:
                                last_data_at = exit_seen_at
                        if (now - exit_seen_at) >= max_drain_s or (now - last_data_at) >= idle_grace_s:
                            state["detached_pipe"] = True
                            break
        except OSError:
            pass
        finally:
            tail = decoder.decode(b"", final=True).replace("\r\n", "\n")
            if tail and chars < max_chars:
                out_buf.append(tail)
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


_SLEEP_ONLY_RE = None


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


_PERSISTENT_SERVICE_RE = None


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


@dataclass
class BackgroundJob:
    job_id: str
    command: str
    cwd: str
    proc: subprocess.Popen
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

    def _watch_job(
        self,
        job: BackgroundJob,
        store: Optional[EpochArchiveStore],
        *,
        existing_reader: Optional[threading.Thread] = None,
    ) -> None:
        try:
            reader = existing_reader
            if reader is None and job.service_log is None:
                reader, _ = _start_nonblocking_pipe_reader(job.proc, job.output_chunks)
            job.proc.wait()
            if reader is not None:
                reader.join(timeout=_POST_EXIT_MAX_DRAIN_S + 0.5)
            with self._lock:
                if job.service_log is not None:
                    with job.service_log as log:
                        job.service_log = None
                        job.output_chunks.append(_service_tail(log))
            job.exit_code = int(job.proc.returncode or 0)
        except Exception as exc:
            job.output_chunks.append(f"\n[job watcher error: {exc}]")
            job.exit_code = -1
        finally:
            job.finished_at = time.time()
            event = None
            if job.notify:
                raw = "".join(job.output_chunks)
                try:
                    text, digest = distill_terminal_output(job.command, raw, job.exit_code or 0, store=store)
                except (OSError, sqlite3.Error):
                    text, digest = raw[-4000:], None
                event = {
                    "job_id": job.job_id,
                    "command": job.command,
                    "exit_code": job.exit_code,
                    "elapsed_s": round((job.finished_at - job.started_at), 2),
                    "output": text,
                    "digest": digest[:12] if digest else None,
                }
            with self._lock:
                job.notification = event
                job.done = True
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
            return events

    def has_pending_notifying_jobs(self, session_id: Optional[str] = None) -> bool:
        owner = self.session_id if session_id is None else session_id
        with self._lock:
            return any(j.session_id == owner and j.notify and not j.notified for j in self._jobs.values())

    def wait_for_next_notification(self, timeout: float = 30.0, *, session_id: Optional[str] = None) -> list[dict[str, Any]]:
        """Block reactively until at least one notifying background job finishes (cancel-aware)."""
        owner = self.session_id if session_id is None else session_id
        deadline = time.monotonic() + max(0.1, float(timeout))
        with self._lock:
            while self.session_id == owner:
                ready = self.drain_notifications(owner)
                if ready or not self.has_pending_notifying_jobs(owner):
                    return ready
                remaining = deadline - time.monotonic()
                if remaining <= 0 or (self.cancel_event is not None and self.cancel_event.is_set()):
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
    ) -> str:
        with self._lock:
            owner, cwd, store = self.session_id, self.cwd, self.archive_store
        cmd = (command or "").strip()
        if not cmd:
            return json.dumps({"error": "command is required"})
        allowed, block_reason = authorize_command(cmd, confirm_fn=self.confirm_destructive)
        if not allowed:
            return json.dumps({"error": block_reason, "blocked": True, "exit_code": 126})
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

        if elastic_detach_s is None:
            detach_after = _default_elastic_detach_s()
            if detach_after > 0.0 and float(timeout) >= 180.0:
                detach_after = max(detach_after, min(120.0, float(timeout) * 0.4))
        else:
            detach_after = max(0.0, float(elastic_detach_s))
        can_elastic_detach = (
            not background and detach_after > 0.0
            and float(timeout) > detach_after
            and not _is_sleep_only_command(cmd)
        )
        persist = (background and not notify) or (
            (background or can_elastic_detach) and _is_persistent_service_command(cmd)
        )
        t0 = time.monotonic()
        service_log = None
        writer = None
        try:
            launch = subprocess.Popen
            if persist:
                # A pipe loses its reader on harness exit. A temporary file
                # stays writable until the last inherited handle is closed.
                writer = tempfile.NamedTemporaryFile(buffering=0, delete=os.name == "nt")
                try:
                    flags = os.O_RDONLY | getattr(os, "O_TEMPORARY", 0) | getattr(os, "O_BINARY", 0)
                    service_log = os.fdopen(os.open(writer.name, flags), "rb", buffering=0)
                finally:
                    if os.name != "nt":
                        os.unlink(writer.name)
            elif os.name == "nt" and not background:
                from darkwing.tools.windows_foreground import start_foreground
                launch = start_foreground
            proc = launch(
                popen_arg, cwd=run_cwd, env=env, stdin=subprocess.DEVNULL,
                stdout=writer if persist else subprocess.PIPE,
                stderr=subprocess.STDOUT, bufsize=0,
                start_new_session=persist and os.name != "nt",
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
            eff_notify = not persist
            jid = f"bg_{uuid.uuid4().hex[:8]}"
            job = BackgroundJob(
                job_id=jid,
                command=cmd,
                cwd=run_cwd,
                proc=proc,
                started_at=time.time(),
                session_id=owner,
                notify=eff_notify,
                persist_on_exit=persist,
                service_log=service_log,
            )
            with self._lock:
                self._jobs[jid] = job
            threading.Thread(target=self._watch_job, args=(job, store), daemon=True).start()
            note = (
                "Persistent background service started (will stay running after Darkwing exits; stop explicitly via process_manage if needed)."
                if persist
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
                "persist_on_exit": persist,
                "note": note,
            })

        out_buf: list[str] = []
        reader = None
        pipe_state = {"detached_pipe": False}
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

        deadline = t0 + max(1, int(timeout))
        detach_at = (t0 + detach_after) if can_elastic_detach else None
        timed_out = False
        cancelled = False
        elastic_detached = False
        while proc.poll() is None:
            if self.cancel_event is not None and self.cancel_event.is_set():
                cancelled = True
                _kill_tree(proc.pid)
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
            # Wake immediately on completion, while still checking Stop on a bounded cadence.
            try:
                proc.wait(timeout=min(0.05, remaining))
            except subprocess.TimeoutExpired:
                pass

        if elastic_detached and proc.poll() is None:
            jid = f"bg_{uuid.uuid4().hex[:8]}"
            elapsed_now = round(time.monotonic() - t0, 2)
            eff_notify = not persist
            job = BackgroundJob(
                job_id=jid,
                command=cmd,
                cwd=run_cwd,
                proc=proc,
                started_at=time.time() - elapsed_now,
                session_id=owner,
                notify=eff_notify,
                persist_on_exit=persist,
                service_log=service_log,
                output_chunks=out_buf,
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
                tail_so_far = job.output()[-2000:]
            note_txt = (
                f"Service still running after {elapsed_now:.1f}s — auto-detached as persistent service `{jid}` "
                f"(pid={proc.pid}); it will stay running after Darkwing exits."
                if persist
                else (
                    f"Command still running after {elapsed_now:.1f}s — auto-detached to background job `{jid}` "
                    f"(pid={proc.pid}). To wait cleanly in ONE call (do NOT use `sleep` loops), call "
                    f"process_manage(action='wait', job_id='{jid}', timeout=120); or check progress via "
                    f"action='status', kill & retune if stuck, or end your turn to wait reactively."
                )
            )
            return json.dumps({
                "status": "running",
                "elastic_detached": True,
                "persist_on_exit": persist,
                "job_id": jid,
                "pid": proc.pid,
                "elapsed_s": elapsed_now,
                "output": tail_so_far,
                "note": note_txt,
            }, ensure_ascii=False)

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
                "output": raw_out[-1000:] + "\n[Command cancelled by user]",
                "exit_code": 130,
                "cancelled": True,
            })
        if timed_out:
            return json.dumps({
                "output": raw_out[-2000:] + f"\n[Command timed out after {timeout}s]",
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
        if rc == 0 and output_shows_test_failure(raw_out):
            payload["reported_test_failure"] = True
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
            if act == "list":
                rows = [
                    {
                        "job_id": j.job_id,
                        "command": j.command[:100],
                        "done": j.done,
                        "exit_code": j.exit_code,
                        "elapsed_s": round((j.finished_at or time.time()) - j.started_at, 2),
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
                while not job.done:
                    if self.cancel_event is not None and self.cancel_event.is_set():
                        cancelled = True
                        break
                    rem = wait_deadline - time.monotonic()
                    if rem <= 0:
                        break
                    self._lock.wait(min(rem, 0.1))
                raw = job.output()
                elapsed_now = round((job.finished_at or time.time()) - job.started_at, 2)
                if job.done:
                    # Consume pending notification so the agent does not receive a duplicate event next turn.
                    job.notification = None
                    job.notified = True
                    return json.dumps({
                        "job_id": job.job_id,
                        "done": True,
                        "exit_code": job.exit_code,
                        "elapsed_s": elapsed_now,
                        "output": raw[-4000:],
                    }, ensure_ascii=False)
                return json.dumps({
                    "job_id": job.job_id,
                    "done": False,
                    "still_running": True,
                    "cancelled": cancelled,
                    "elapsed_s": elapsed_now,
                    "output": raw[-4000:],
                    "note": (
                        "Wait cancelled."
                        if cancelled
                        else f"Job `{job.job_id}` is still running after waiting {wait_s:.0f}s. Call action='wait' again or action='kill' if stuck."
                    ),
                }, ensure_ascii=False)
            if act in ("output", "poll", "status"):
                raw = job.output()
                return json.dumps({
                    "job_id": job.job_id,
                    "done": job.done,
                    "exit_code": job.exit_code,
                    "elapsed_s": round((job.finished_at or time.time()) - job.started_at, 2),
                    "output": raw[-4000:],
                }, ensure_ascii=False)
            if act in ("kill", "stop"):
                target_proc = job.proc
                job.done = True
                # Release lock before terminating process tree and waiting
            else:
                return json.dumps({"error": f"Unknown action: {action}"})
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
            self._kill_proc_tree(j.proc)
            j.done = True
