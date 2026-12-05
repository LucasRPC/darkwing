"""Official OpenAI Codex App-Server JSON-RPC 2.0 transport & harmonized adapter.

Lets ChatGPT Plus/Pro subscribers use Darkwing-Open with ZERO API key by
spawning OpenAI's official ``codex app-server`` subprocess (``codex >= 0.125``)
after the user signs in with ``codex login``.

Exposes the exact ``client.chat.completions.create(**kwargs)`` interface so
``DarkwingAgent``, CLI, Web UI, verifier, and compactor work seamlessly.
"""

from __future__ import annotations

import contextlib
import json
import os
from pathlib import Path
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
from types import SimpleNamespace
from typing import Any, Callable, Iterator, Optional

import psutil

from darkwing import __version__

MIN_CODEX_VERSION: tuple[int, int, int] = (0, 125, 0)
_TRANSPORT_LOST_CODE = -32000


def _windows_creation_flags() -> int:
    if sys.platform == "win32":
        return int(getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000))
    return 0


def resolve_codex_binary(codex_bin: str = "codex") -> Optional[str]:
    """Locate the ``codex`` executable (resolving ``.cmd`` / ``.exe`` on Windows)."""
    raw = (codex_bin or "codex").strip()
    if not raw:
        return None
    if Path(raw).is_file():
        return str(Path(raw).resolve())
    found = shutil.which(raw)
    if found:
        return found
    if sys.platform == "win32" and raw.lower() == "codex":
        for candidate in ("codex.cmd", "codex.exe"):
            found = shutil.which(candidate)
            if found:
                return found
    return None


def parse_codex_version(output: str) -> Optional[tuple[int, int, int]]:
    match = re.search(r"(\d+)\.(\d+)\.(\d+)", output or "")
    if not match:
        return None
    return (int(match.group(1)), int(match.group(2)), int(match.group(3)))


def check_codex_binary(
    codex_bin: str = "codex",
    min_version: tuple[int, int, int] = MIN_CODEX_VERSION,
) -> tuple[bool, str]:
    """Verify ``codex`` CLI is installed and meets minimum version for ``app-server``."""
    resolved = resolve_codex_binary(codex_bin)
    if not resolved:
        return False, "codex CLI not found. Install with: npm i -g @openai/codex && codex login"
    try:
        proc = subprocess.run(
            [resolved, "--version"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
            stdin=subprocess.DEVNULL,
            creationflags=_windows_creation_flags(),
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, f"codex --version failed: {exc}"
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip()
        return False, f"codex --version exited {proc.returncode}: {err}"
    ver = parse_codex_version(proc.stdout or proc.stderr)
    if ver is None:
        return False, f"Could not parse codex version from: {(proc.stdout or '').strip()!r}"
    have = ".".join(str(x) for x in ver)
    if ver < min_version:
        need = ".".join(str(x) for x in min_version)
        return False, f"codex {have} is older than required {need}. Upgrade: npm i -g @openai/codex"
    return True, have


def codex_auth_file_present(codex_home: str | None = None) -> bool:
    """Return True if ``~/.codex/auth.json`` (created by ``codex login``) exists."""
    base = Path(codex_home).expanduser() if codex_home else Path(os.environ.get("CODEX_HOME") or (Path.home() / ".codex"))
    return (base / "auth.json").is_file()


class CodexAppServerError(RuntimeError):
    def __init__(self, code: int, message: str, data: Any = None) -> None:
        super().__init__(f"codex app-server error {code}: {message}")
        self.code = code
        self.message = message
        self.data = data


class CodexAppServerTransportError(CodexAppServerError):
    pass


def _terminate_process_tree(pid: int, timeout: float = 3.0) -> None:
    try:
        parent = psutil.Process(pid)
        children = parent.children(recursive=True)
        for ch in reversed(children):
            with contextlib.suppress(psutil.Error):
                ch.terminate()
        with contextlib.suppress(psutil.Error):
            parent.terminate()
        _gone, alive = psutil.wait_procs([*children, parent], timeout=timeout)
        for p in alive:
            with contextlib.suppress(psutil.Error):
                p.kill()
    except psutil.Error:
        pass


class CodexAppServerClient:
    """Synchronous JSON-RPC 2.0 client over stdio for OpenAI's ``codex app-server``."""

    def __init__(
        self,
        *,
        codex_bin: str = "codex",
        codex_home: Optional[str] = None,
        extra_args: Optional[list[str]] = None,
        env: Optional[dict[str, str]] = None,
    ) -> None:
        resolved = resolve_codex_binary(codex_bin)
        if not resolved:
            raise CodexAppServerTransportError(
                _TRANSPORT_LOST_CODE,
                "codex CLI not found. Install with: npm i -g @openai/codex && codex login",
            )
        self._codex_bin = resolved
        spawn_env = dict(os.environ)
        spawn_env.setdefault("RUST_LOG", "warn")
        if codex_home:
            spawn_env["CODEX_HOME"] = codex_home
        if env:
            spawn_env.update(env)

        cmd = [resolved, "app-server", *(extra_args or [])]
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
            env=spawn_env,
            creationflags=_windows_creation_flags(),
        )
        self._next_id = 1
        self._send_lock = threading.Lock()
        self._pending: dict[int, queue.Queue[dict[str, Any]]] = {}
        self._pending_lock = threading.Lock()
        self._notifications: queue.Queue[dict[str, Any]] = queue.Queue()
        self._server_requests: queue.Queue[dict[str, Any]] = queue.Queue()
        self._stderr_lines: list[str] = []
        self._stderr_lock = threading.Lock()
        self._closed = False
        self._initialized = False

        self._reader = threading.Thread(target=self._read_stdout, daemon=True)
        self._stderr_reader = threading.Thread(target=self._read_stderr, daemon=True)
        self._reader.start()
        self._stderr_reader.start()

    def initialize(self, *, timeout: float = 15.0) -> dict[str, Any]:
        if self._initialized:
            return {}
        params = {
            "clientInfo": {
                "name": "darkwing",
                "title": "Darkwing",
                "version": __version__,
            },
            "capabilities": {},
        }
        result = self.request("initialize", params, timeout=timeout)
        self.notify("initialized")
        self._initialized = True
        return result

    def is_alive(self) -> bool:
        return (not self._closed) and (self._proc.poll() is None)

    def stderr_tail(self, n: int = 15) -> list[str]:
        with self._stderr_lock:
            return list(self._stderr_lines[-n:])

    def close(self, timeout: float = 2.5) -> None:
        if self._closed:
            return
        self._closed = True
        self._fail_pending("codex app-server client closed")
        with contextlib.suppress(Exception):
            if self._proc.stdin and not self._proc.stdin.closed:
                self._proc.stdin.close()
        if self._proc.poll() is None:
            _terminate_process_tree(self._proc.pid, timeout=timeout)

    def __enter__(self) -> "CodexAppServerClient":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def request(self, method: str, params: Optional[dict[str, Any]] = None, *, timeout: float = 30.0) -> dict[str, Any]:
        with self._pending_lock:
            rid = self._next_id
            self._next_id += 1
            q: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=1)
            self._pending[rid] = q
        try:
            self._send({"id": rid, "method": method, "params": params or {}})
        except CodexAppServerTransportError:
            with self._pending_lock:
                self._pending.pop(rid, None)
            raise
        try:
            msg = q.get(timeout=timeout)
        except queue.Empty as exc:
            with self._pending_lock:
                self._pending.pop(rid, None)
            raise TimeoutError(f"codex app-server '{method}' timed out after {timeout}s") from exc
        if "error" in msg:
            err = msg["error"] or {}
            cls = CodexAppServerTransportError if msg.get("transportLost") else CodexAppServerError
            raise cls(int(err.get("code", -1)), str(err.get("message", "")), err.get("data"))
        res = msg.get("result")
        return res if isinstance(res, dict) else {"value": res}

    def notify(self, method: str, params: Optional[dict[str, Any]] = None) -> None:
        self._send({"method": method, "params": params or {}})

    def respond(self, request_id: Any, result: dict[str, Any]) -> None:
        self._send({"id": request_id, "result": result})

    def respond_error(self, request_id: Any, code: int, message: str) -> None:
        self._send({"id": request_id, "error": {"code": code, "message": message}})

    def take_notification(self, timeout: float = 0.0) -> Optional[dict[str, Any]]:
        try:
            return self._notifications.get_nowait() if timeout <= 0 else self._notifications.get(timeout=timeout)
        except queue.Empty:
            return None

    def take_server_request(self, timeout: float = 0.0) -> Optional[dict[str, Any]]:
        try:
            return self._server_requests.get_nowait() if timeout <= 0 else self._server_requests.get(timeout=timeout)
        except queue.Empty:
            return None

    def _send(self, obj: dict[str, Any]) -> None:
        if self._closed or self._proc.stdin is None:
            raise CodexAppServerTransportError(_TRANSPORT_LOST_CODE, "codex app-server stdin unavailable")
        payload = (json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8")
        with self._send_lock:
            try:
                self._proc.stdin.write(payload)
                self._proc.stdin.flush()
            except (OSError, ValueError) as exc:
                raise CodexAppServerTransportError(_TRANSPORT_LOST_CODE, f"codex app-server write failed: {exc}") from exc

    def _fail_pending(self, reason: str) -> None:
        with self._pending_lock:
            items = list(self._pending.items())
            self._pending.clear()
        synthetic = {"error": {"code": _TRANSPORT_LOST_CODE, "message": reason}, "transportLost": True}
        for _rid, q in items:
            with contextlib.suppress(queue.Full):
                q.put_nowait(synthetic)

    def _append_stderr(self, line: str) -> None:
        with self._stderr_lock:
            self._stderr_lines.append(line)
            if len(self._stderr_lines) > 200:
                self._stderr_lines = self._stderr_lines[-200:]

    def _read_stdout(self) -> None:
        if self._proc.stdout is None:
            return
        try:
            for raw in iter(self._proc.stdout.readline, b""):
                line = raw.strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except ValueError:
                    self._append_stderr(f"<non-json stdout> {line[:180]!r}")
                    continue
                if isinstance(msg, dict):
                    self._dispatch(msg)
        except Exception as exc:
            self._append_stderr(f"<stdout reader error> {exc}")
        finally:
            self._fail_pending("codex app-server stdout closed")

    def _dispatch(self, msg: dict[str, Any]) -> None:
        if "id" in msg and ("result" in msg or "error" in msg):
            with self._pending_lock:
                q = self._pending.pop(msg["id"], None)
            if q is not None:
                with contextlib.suppress(queue.Full):
                    q.put_nowait(msg)
        elif "method" in msg:
            (self._server_requests if "id" in msg else self._notifications).put(msg)

    def _read_stderr(self) -> None:
        if self._proc.stderr is None:
            return
        with contextlib.suppress(Exception):
            for raw in iter(self._proc.stderr.readline, b""):
                self._append_stderr(raw.decode("utf-8", errors="replace").rstrip())


def _extract_thread_id(res: dict[str, Any]) -> Optional[str]:
    if not isinstance(res, dict):
        return None
    if res.get("threadId"):
        return str(res["threadId"])
    th = res.get("thread")
    if isinstance(th, dict) and th.get("id"):
        return str(th["id"])
    return None


def _openai_messages_to_codex_inputs(messages: list[dict[str, Any]]) -> tuple[str, list[dict[str, Any]]]:
    """Extract system developer instructions and latest user turn input (text + vision images)."""
    system_parts: list[str] = []
    last_user_content: Any = ""
    for msg in messages or []:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role") or "")
        if role == "system":
            c = msg.get("content")
            if isinstance(c, str) and c.strip():
                system_parts.append(c)
        elif role == "user":
            last_user_content = msg.get("content")

    inputs: list[dict[str, Any]] = []
    if isinstance(last_user_content, str):
        inputs.append({"type": "text", "text": last_user_content})
    elif isinstance(last_user_content, list):
        texts: list[str] = []
        images: list[dict[str, Any]] = []
        for part in last_user_content:
            if not isinstance(part, dict):
                continue
            ptype = part.get("type")
            if ptype in ("text", "input_text"):
                t = str(part.get("text") or "")
                if t:
                    texts.append(t)
            elif ptype in ("image_url", "image", "input_image"):
                ref = part.get("image_url") or part.get("url") or part.get("path")
                if isinstance(ref, dict):
                    ref = ref.get("url") or ref.get("path")
                url = str(ref or "").strip()
                if url.startswith(("data:", "http://", "https://")):
                    images.append({"type": "image", "url": url})
                elif url:
                    images.append({"type": "localImage", "path": url.removeprefix("file://")})
        if texts:
            inputs.append({"type": "text", "text": "\n\n".join(texts)})
        elif images:
            inputs.append({"type": "text", "text": "Inspect this image."})
        inputs.extend(images)
    else:
        inputs.append({"type": "text", "text": str(last_user_content or "")})

    return "\n\n".join(system_parts), inputs


def _map_codex_effort(effort: str) -> Optional[str]:
    low = (effort or "").strip().lower()
    if low in ("off", "low"):
        return "low"
    if low == "high":
        return "high"
    if low == "xhigh":
        return "xhigh"
    return None


def _extract_usage_from_codex(params: dict[str, Any]) -> Optional[SimpleNamespace]:
    usage = params.get("tokenUsage") or params.get("usage")
    if isinstance(usage, dict) and isinstance(usage.get("last"), dict):
        usage = usage["last"]
    if not isinstance(usage, dict):
        return None
    inp = int(usage.get("inputTokens") or usage.get("input_tokens") or usage.get("prompt_tokens") or 0)
    cached = int(usage.get("cachedInputTokens") or usage.get("cached_input_tokens") or usage.get("cached_tokens") or 0)
    out = int(usage.get("outputTokens") or usage.get("output_tokens") or usage.get("completion_tokens") or 0)
    if inp == 0 and out == 0:
        return None
    return SimpleNamespace(
        prompt_tokens=inp,
        completion_tokens=out,
        total_tokens=inp + out,
        prompt_tokens_details=SimpleNamespace(cached_tokens=cached),
    )


class _CodexTurnStream:
    """Iterate ``codex app-server`` turn notifications as OpenAI-compatible stream chunks."""

    def __init__(
        self,
        owner: "HarmonizedCodexAppServerClient",
        client: CodexAppServerClient,
        thread_id: str,
        turn_id: Optional[str],
        *,
        timeout: float = 300.0,
    ) -> None:
        self._owner = owner
        self._client = client
        self._thread_id = thread_id
        self._turn_id = turn_id
        self._timeout = timeout
        self._closed = False

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._turn_id and self._client.is_alive():
            with contextlib.suppress(Exception):
                self._client.request(
                    "turn/interrupt",
                    {"threadId": self._thread_id, "turnId": self._turn_id},
                    timeout=5.0,
                )

    def _handle_server_request(self, req: dict[str, Any]) -> None:
        method = str(req.get("method") or "")
        rid = req.get("id")
        if method in ("item/commandExecution/requestApproval", "item/fileChange/requestApproval"):
            decision = "accept" if self._owner.auto_approve else "decline"
            self._client.respond(rid, {"decision": decision})
        elif method == "item/permissions/requestApproval":
            self._client.respond(rid, {"decision": "decline"})
        else:
            self._client.respond_error(rid, -32601, f"Unsupported server request: {method}")

    def __iter__(self) -> Iterator[Any]:
        deadline = time.monotonic() + self._timeout
        saw_text_delta = False
        saw_reason_delta = False

        while time.monotonic() < deadline and not self._closed:
            if not self._client.is_alive():
                tail = "\n".join(self._client.stderr_tail(8))
                raise RuntimeError(f"codex app-server exited unexpectedly. {tail}".strip())

            sreq = self._client.take_server_request(timeout=0.0)
            if sreq is not None:
                self._handle_server_request(sreq)
                continue

            note = self._client.take_notification(timeout=0.15)
            if note is None:
                continue

            method = str(note.get("method") or "")
            params = note.get("params") or {}
            if not isinstance(params, dict):
                continue

            # Scope check if notification carries explicit threadId
            note_tid = params.get("threadId") or (params.get("turn") or {}).get("threadId")
            if note_tid and str(note_tid) != str(self._thread_id):
                continue

            if method in ("item/agentMessage/delta", "item/agentMessage/textDelta"):
                delta_txt = str(params.get("delta") or params.get("text") or "")
                if delta_txt:
                    saw_text_delta = True
                    yield SimpleNamespace(
                        choices=[SimpleNamespace(delta=SimpleNamespace(content=delta_txt, reasoning_content=None, tool_calls=None))],
                        usage=None,
                        timings=None,
                    )
            elif method in ("item/reasoning/summaryTextDelta", "item/reasoning/textDelta", "item/reasoning/delta"):
                r_txt = str(params.get("delta") or params.get("text") or "")
                if r_txt:
                    saw_reason_delta = True
                    yield SimpleNamespace(
                        choices=[SimpleNamespace(delta=SimpleNamespace(content=None, reasoning_content=r_txt, tool_calls=None))],
                        usage=None,
                        timings=None,
                    )
            elif method == "item/completed":
                item = params.get("item") or {}
                itype = str(item.get("type") or "")
                if itype == "agentMessage" and not saw_text_delta:
                    full_txt = str(item.get("text") or "")
                    if full_txt:
                        yield SimpleNamespace(
                            choices=[SimpleNamespace(delta=SimpleNamespace(content=full_txt, reasoning_content=None, tool_calls=None))],
                            usage=None,
                            timings=None,
                        )
                elif itype == "reasoning" and not saw_reason_delta:
                    parts = [*(item.get("summary") or []), *(item.get("content") or [])]
                    full_r = "\n".join(str(x) for x in parts if x)
                    if full_r:
                        yield SimpleNamespace(
                            choices=[SimpleNamespace(delta=SimpleNamespace(content=None, reasoning_content=full_r, tool_calls=None))],
                            usage=None,
                            timings=None,
                        )
            elif method == "thread/tokenUsage/updated":
                usage_obj = _extract_usage_from_codex(params)
                if usage_obj is not None:
                    yield SimpleNamespace(choices=[], usage=usage_obj, timings=None)
            elif method == "turn/completed":
                turn_obj = params.get("turn") or {}
                usage_obj = _extract_usage_from_codex(params) or _extract_usage_from_codex(turn_obj)
                if usage_obj is not None:
                    yield SimpleNamespace(choices=[], usage=usage_obj, timings=None)
                status = str(turn_obj.get("status") or "completed")
                err = turn_obj.get("error")
                if status not in ("completed", "interrupted") and err:
                    msg = err.get("message") if isinstance(err, dict) else str(err)
                    raise RuntimeError(f"codex turn {status}: {msg}")
                return


class _HarmonizedCodexCompletions:
    def __init__(self, owner: "HarmonizedCodexAppServerClient") -> None:
        self._owner = owner

    def create(self, **kwargs: Any) -> Any:
        messages = kwargs.get("messages") or []
        model = str(kwargs.get("model") or self._owner.default_model or "gpt-5.4")
        effort = _map_codex_effort(str(kwargs.get("_thinking_effort") or ""))
        system_text, user_inputs = _openai_messages_to_codex_inputs(messages)

        client, thread_id = self._owner._ensure_thread(model=model, developer_instructions=system_text)
        turn_params: dict[str, Any] = {
            "threadId": thread_id,
            "input": user_inputs,
            "model": model,
        }
        if effort:
            turn_params["effort"] = effort

        ts = client.request("turn/start", turn_params, timeout=20.0)
        turn_id = str((ts.get("turn") or {}).get("id") or ts.get("turnId") or "") or None
        stream = _CodexTurnStream(self._owner, client, thread_id, turn_id, timeout=self._owner.timeout)

        if kwargs.get("stream"):
            return stream

        # Non-streaming: collect stream into an OpenAI-compatible ChatCompletion response
        content_parts: list[str] = []
        reason_parts: list[str] = []
        usage_obj = None
        for chunk in stream:
            if getattr(chunk, "usage", None) is not None:
                usage_obj = chunk.usage
            choices = getattr(chunk, "choices", None) or []
            if choices:
                d = choices[0].delta
                if getattr(d, "content", None):
                    content_parts.append(d.content)
                if getattr(d, "reasoning_content", None):
                    reason_parts.append(d.reasoning_content)
        msg = SimpleNamespace(
            role="assistant",
            content="".join(content_parts),
            reasoning_content="".join(reason_parts) or None,
            tool_calls=None,
        )
        return SimpleNamespace(
            choices=[SimpleNamespace(message=msg, finish_reason="stop")],
            usage=usage_obj,
            timings=None,
        )


class HarmonizedCodexAppServerClient:
    """OpenAI-interface harmonized wrapper around ``codex app-server``."""

    def __init__(
        self,
        *,
        spec: Any,
        model: str = "gpt-5.4",
        cwd: Optional[str] = None,
        codex_bin: str = "codex",
        codex_home: Optional[str] = None,
        auto_approve: bool = True,
        timeout: float = 300.0,
        client_factory: Callable[..., CodexAppServerClient] = CodexAppServerClient,
    ) -> None:
        self.spec = spec
        self.base_url = "codex://app-server"
        self.default_model = model
        self.cwd = str(Path(cwd or os.getcwd()).resolve())
        self.codex_bin = codex_bin
        self.codex_home = codex_home
        self.auto_approve = auto_approve
        self.timeout = timeout
        self._client_factory = client_factory
        self._client: Optional[CodexAppServerClient] = None
        self._thread_id: Optional[str] = None
        self._lock = threading.Lock()
        self.chat = SimpleNamespace(completions=_HarmonizedCodexCompletions(self))

    def _ensure_thread(self, *, model: str, developer_instructions: str = "") -> tuple[CodexAppServerClient, str]:
        with self._lock:
            if self._client is None or not self._client.is_alive():
                self._thread_id = None
                self._client = self._client_factory(codex_bin=self.codex_bin, codex_home=self.codex_home)
                self._client.initialize(timeout=15.0)
            if self._thread_id is None:
                params: dict[str, Any] = {
                    "cwd": self.cwd,
                    "personality": "none",
                    "model": model,
                }
                if developer_instructions.strip():
                    params["developerInstructions"] = developer_instructions
                res = self._client.request("thread/start", params, timeout=20.0)
                tid = _extract_thread_id(res)
                if not tid:
                    raise CodexAppServerError(-32603, f"codex thread/start returned no thread id: {sorted(res.keys())}")
                self._thread_id = tid
            return self._client, self._thread_id

    def reset_thread(self) -> None:
        """Start a fresh Codex thread on the next turn (called on ``/new``)."""
        with self._lock:
            self._thread_id = None

    def close(self) -> None:
        with self._lock:
            self._thread_id = None
            if self._client is not None:
                with contextlib.suppress(Exception):
                    self._client.close()
                self._client = None


def probe_codex_app_server(
    *,
    codex_bin: str = "codex",
    codex_home: Optional[str] = None,
    timeout: float = 10.0,
) -> dict[str, Any]:
    """Verify ``codex`` binary + live ``codex app-server`` JSON-RPC ``initialize`` handshake."""
    t0 = time.perf_counter()
    ok, info = check_codex_binary(codex_bin)
    if not ok:
        return {"ok": False, "installed": False, "error": info}

    has_auth = codex_auth_file_present(codex_home)
    try:
        with CodexAppServerClient(codex_bin=codex_bin, codex_home=codex_home) as cli:
            init_res = cli.initialize(timeout=timeout)
            models: list[str] = []
            with contextlib.suppress(Exception):
                mres = cli.request("model/list", {}, timeout=min(timeout, 5.0))
                raw_list = mres.get("data") or mres.get("models") or []
                if isinstance(raw_list, list):
                    for item in raw_list:
                        if isinstance(item, dict) and (item.get("id") or item.get("model")):
                            models.append(str(item.get("id") or item.get("model")))
                        elif isinstance(item, str):
                            models.append(item)
            elapsed_ms = int((time.perf_counter() - t0) * 1000)
            return {
                "ok": True,
                "installed": True,
                "version": info,
                "logged_in": has_auth,
                "elapsed_ms": elapsed_ms,
                "provider": "codex",
                "protocol": "codex-app-server",
                "auth_source": "codex-cli:~/.codex/auth.json" if has_auth else "codex-cli:needs-login",
                "server_info": init_res.get("serverInfo") if isinstance(init_res, dict) else None,
                "models": models[:50] or ["gpt-5.4", "gpt-5.3-codex", "gpt-5.4-mini", "o3"],
            }
    except Exception as exc:
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        return {
            "ok": False,
            "installed": True,
            "version": info,
            "logged_in": has_auth,
            "elapsed_ms": elapsed_ms,
            "error": f"codex app-server handshake failed: {exc}",
        }
