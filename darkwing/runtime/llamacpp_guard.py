"""Exact local llama.cpp context admission, slot-idle wait, and dead-loopback fail-fast."""

from __future__ import annotations

from dataclasses import dataclass
import http.client
import json
import socket
import time
from typing import Any, Optional
from urllib.parse import urlsplit

# Negative cache for llama.cpp-only probe endpoints (/props, /slots, /apply-template, /tokenize)
# on engines like Strata that return HTTP 404/405/501, eliminating repeated per-iteration 404 storms.
_PROBE_PATHS = frozenset({"/props", "/slots", "/apply-template", "/tokenize"})
_UNSUPPORTED_TTL_S = 120.0
_UNSUPPORTED_ENDPOINTS: dict[tuple[str, int, str], float] = {}


def clear_probe_cache() -> None:
    """Reset the negative probe cache (for tests or immediate engine swaps on the same port)."""
    _UNSUPPORTED_ENDPOINTS.clear()


@dataclass(frozen=True)
class ExactLocalContext:
    prompt_tokens: int
    n_ctx: int
    model_path: str = ""


def parse_loopback_base(base_url: str | None) -> Optional[tuple[str, int]]:
    """Return ``(host, port)`` only for explicit ``http://127.0.0.1:<port>[/v1]`` URLs."""
    if not isinstance(base_url, str) or not base_url.strip():
        return None
    try:
        parsed = urlsplit(base_url.strip())
        port = parsed.port
    except ValueError:
        return None
    if (
        parsed.scheme != "http"
        or parsed.hostname not in ("127.0.0.1", "localhost")
        or not port
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
        or parsed.path.rstrip("/") not in ("", "/v1")
    ):
        return None
    host = "127.0.0.1" if parsed.hostname == "localhost" else parsed.hostname
    return host, port


def is_loopback_listening(base_url: str | None, *, timeout: float = 0.25) -> Optional[bool]:
    """Return True/False if ``base_url`` is loopback, or None if not loopback."""
    ep = parse_loopback_base(base_url)
    if ep is None:
        return None
    host, port = ep
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def _request_json(
    host: str,
    port: int,
    method: str,
    path: str,
    *,
    body: Optional[dict[str, Any]] = None,
    api_key: str = "",
    timeout: float = 2.0,
    max_bytes: int = 8 * 1024 * 1024,
) -> Optional[Any]:
    cache_key = (host, port, path)
    if path in _PROBE_PATHS:
        expiry = _UNSUPPORTED_ENDPOINTS.get(cache_key)
        if expiry is not None:
            if time.monotonic() < expiry:
                return None
            _UNSUPPORTED_ENDPOINTS.pop(cache_key, None)
    conn: Optional[http.client.HTTPConnection] = None
    try:
        conn = http.client.HTTPConnection(host, port, timeout=timeout)
        headers: dict[str, str] = {}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        payload = None
        if body is not None:
            payload = json.dumps(body, ensure_ascii=False, allow_nan=False).encode("utf-8")
            headers["Content-Type"] = "application/json"
            headers["Content-Length"] = str(len(payload))
        conn.request(method, path, body=payload, headers=headers)
        resp = conn.getresponse()
        if resp.status != 200:
            if path in _PROBE_PATHS and resp.status in (404, 405, 501):
                _UNSUPPORTED_ENDPOINTS[cache_key] = time.monotonic() + _UNSUPPORTED_TTL_S
            return None
        raw = resp.read(max_bytes + 1)
        if len(raw) > max_bytes:
            return None
        return json.loads(raw.decode("utf-8"))
    except Exception:
        return None
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass


def measure_exact_local_context(
    base_url: str | None,
    messages: list[dict[str, Any]],
    *,
    tools: Optional[list[dict[str, Any]]] = None,
    api_key: str = "",
    timeout: float = 2.0,
) -> Optional[ExactLocalContext]:
    """Query loopback llama.cpp ``/props``, ``/apply-template``, and ``/tokenize`` for exact token counts."""
    ep = parse_loopback_base(base_url)
    if ep is None or is_loopback_listening(base_url, timeout=0.25) is False:
        return None
    host, port = ep
    props = _request_json(host, port, "GET", "/props", api_key=api_key, timeout=timeout)
    if not isinstance(props, dict):
        return None
    dgs = props.get("default_generation_settings")
    n_ctx = dgs.get("n_ctx") if isinstance(dgs, dict) else None
    if type(n_ctx) is not int or n_ctx <= 0:
        return None

    tpl_body: dict[str, Any] = {"messages": messages}
    if tools:
        tpl_body["tools"] = tools
    rendered = _request_json(host, port, "POST", "/apply-template", body=tpl_body, api_key=api_key, timeout=timeout)
    if not isinstance(rendered, dict) or not isinstance(rendered.get("prompt"), str):
        return None
    tok = _request_json(
        host, port, "POST", "/tokenize",
        body={"content": rendered["prompt"], "add_special": False, "parse_special": True},
        api_key=api_key,
        timeout=timeout,
    )
    if not isinstance(tok, dict) or not isinstance(tok.get("tokens"), list):
        return None
    return ExactLocalContext(
        prompt_tokens=len(tok["tokens"]),
        n_ctx=n_ctx,
        model_path=str(props.get("model_path") or ""),
    )


def detect_local_context_length(
    base_url: str | None,
    *,
    api_key: str = "",
    timeout: float = 1.5,
) -> Optional[int]:
    """Detect the true active context length of a local server (llama.cpp `/props` or Strata/vLLM `/v1/models`)."""
    ep = parse_loopback_base(base_url)
    if ep is None or is_loopback_listening(base_url, timeout=0.2) is False:
        return None
    host, port = ep
    props = _request_json(host, port, "GET", "/props", api_key=api_key, timeout=timeout)
    if isinstance(props, dict):
        dgs = props.get("default_generation_settings")
        n_ctx = dgs.get("n_ctx") if isinstance(dgs, dict) else None
        if isinstance(n_ctx, int) and n_ctx > 0:
            return n_ctx
    models = _request_json(host, port, "GET", "/v1/models", api_key=api_key, timeout=timeout)
    if isinstance(models, dict) and isinstance(models.get("data"), list):
        for entry in models["data"]:
            if not isinstance(entry, dict):
                continue
            for key in ("context_length", "max_model_len", "n_ctx", "max_context"):
                val = entry.get(key)
                if isinstance(val, int) and val > 0:
                    return val
            meta = entry.get("meta")
            if isinstance(meta, dict):
                for mkey in ("n_ctx", "context_length", "max_model_len", "n_ctx_train"):
                    mval = meta.get(mkey)
                    if isinstance(mval, int) and mval > 0:
                        return int(mval)
    return None


def wait_for_slot_idle(
    base_url: str | None,
    *,
    api_key: str = "",
    timeout: float = 10.0,
    poll_interval: float = 0.1,
) -> bool:
    """Wait until loopback llama.cpp ``/slots`` reports all slots idle."""
    ep = parse_loopback_base(base_url)
    if ep is None:
        return True
    host, port = ep
    deadline = time.monotonic() + max(0.0, float(timeout))
    while True:
        slots = _request_json(host, port, "GET", "/slots", api_key=api_key, timeout=1.0)
        if not isinstance(slots, list) or not slots:
            return True
        if all(isinstance(s, dict) and s.get("is_processing") is False for s in slots):
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(max(0.02, float(poll_interval)))


def is_dead_loopback_connection_error(
    base_url: str | None,
    api_error: Any,
    *,
    probe_timeout: float = 0.15,
) -> bool:
    """True iff ``base_url`` is loopback, ``api_error`` is a connect/refused error (not timeout),
    and an instant TCP connect probe confirms nothing is listening."""
    if not isinstance(base_url, str) or not base_url.strip() or api_error is None:
        return False
    ep = parse_loopback_base(base_url)
    if ep is None:
        return False
    host, port = ep

    seen: set[int] = set()
    cur: Any = api_error
    is_connect = False
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        cname = type(cur).__name__
        if cname in ("APITimeoutError", "ReadTimeout", "TimeoutError", "WriteTimeout", "PoolTimeout"):
            return False
        msg = str(cur).lower()
        if (
            cname in ("APIConnectionError", "ConnectError", "ConnectionRefusedError")
            or "connection refused" in msg
            or "winerror 10061" in msg
            or "econnrefused" in msg
            or "connection error" in msg
        ):
            is_connect = True
        cur = getattr(cur, "__cause__", None) or getattr(cur, "__context__", None)

    if not is_connect:
        return False

    try:
        with socket.create_connection((host, port), timeout=probe_timeout):
            return False
    except OSError:
        return True
