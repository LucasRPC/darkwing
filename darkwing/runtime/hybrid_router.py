"""Strictly opt-in Hybrid Local Qwen + Loopback Luna (``gpt-6-luna``) router.

Privacy & safety invariants:
- Disabled by default (`DARKWING_HYBRID_ROUTER=1` required).
- `DARKWING_LOCAL_ONLY=1` or `[local-only]` / `#local-only` unconditionally stays local.
- Only routes to a validated loopback `http://127.0.0.1:<port>...` Luna bridge.
- Cached TCP health probe (15s TTL, 0.25s timeout); fails open to local Qwen if down.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
import re
import socket
import threading
import time
from typing import Any, Callable, Optional, Sequence
from urllib.parse import urlsplit

from darkwing.config import env_flag
from darkwing.runtime.llamacpp_guard import parse_loopback_base

_LOCAL_ONLY_RE = re.compile(r"(?:\[local-only\]|#local-only\b)", re.IGNORECASE)
_EXPLICIT_LUNA_RE = re.compile(
    r"(?:@luna\b|\[luna\]|\[escalate\]|\b(?:escalate\s+to\s+luna|ask\s+luna|use\s+luna)\b)",
    re.IGNORECASE,
)
_HIGH_STAKES_RE = re.compile(
    r"\b(?:security\s+audit|deep\s+architecture|architecture\s+review|threat\s+model|comprehensive\s+refactor\s+plan)\b",
    re.IGNORECASE,
)
_TOOL_ERR_RE = re.compile(
    r"(?:\"error\"\s*:|Exit\s+code:\s*[1-9]\d*|Traceback\s+\(most\s+recent\s+call\s+last\)|PATCH_FAILED|\bAssertionError\b|\bSyntaxError\b)",
    re.IGNORECASE,
)

_CACHE_LOCK = threading.Lock()
_HEALTH_CACHE: dict[tuple[str, int], tuple[float, bool]] = {}


@dataclass(frozen=True)
class HybridRouteDecision:
    target: str  # "local" | "luna"
    reason: str
    model: Optional[str] = None
    base_url: Optional[str] = None
    api_key: Optional[str] = None


def hybrid_router_enabled() -> bool:
    return env_flag("DARKWING_HYBRID_ROUTER", default=False)


def _extract_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "\n".join(str(x.get("text") or "") for x in value if isinstance(x, dict))
    return ""


def local_only_enforced(*texts: Any) -> bool:
    return env_flag("DARKWING_LOCAL_ONLY", default=False) or has_local_only_marker(*texts)


def has_local_only_marker(*texts: Any) -> bool:
    return any(_LOCAL_ONLY_RE.search(_extract_text(t)) for t in texts if t)


def local_primary_available(model: str, base_url: str) -> bool:
    endpoint = parse_loopback_base(base_url)
    if endpoint is None or model.strip().lower() == "gpt-6-luna":
        return False
    bridge = validate_luna_bridge_url()
    return bridge is None or endpoint != bridge[:2]


def validate_luna_bridge_url(url: Optional[str] = None) -> Optional[tuple[str, int, str]]:
    raw = os.environ.get("DARKWING_LUNA_BRIDGE_URL", "") if url is None else url
    try:
        parsed = urlsplit(str(raw).strip())
        port = parsed.port
    except ValueError:
        return None
    if (
        parsed.scheme != "http"
        or parsed.hostname != "127.0.0.1"
        or not port
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
    ):
        return None
    return parsed.hostname, port, parsed.path.rstrip("/") or "/v1"


def clear_health_cache() -> None:
    with _CACHE_LOCK:
        _HEALTH_CACHE.clear()


def probe_luna_bridge(url: Optional[str] = None, *, ttl_seconds: float = 15.0, timeout: float = 0.25, force: bool = False) -> bool:
    ep = validate_luna_bridge_url(url)
    if not ep:
        return False
    host, port, _ = ep
    now = time.monotonic()
    if not force:
        with _CACHE_LOCK:
            cached = _HEALTH_CACHE.get((host, port))
            if cached is not None and (now - cached[0]) < ttl_seconds:
                return cached[1]
    ok = False
    try:
        with socket.create_connection((host, port), timeout=timeout):
            ok = True
    except OSError:
        ok = False
    with _CACHE_LOCK:
        _HEALTH_CACHE[(host, port)] = (now, ok)
    return ok


def _luna_api_key() -> str:
    return (
        os.environ.get("DARKWING_LUNA_API_KEY")
        or os.environ.get("LUNA_LOOPBACK_KEY")
        or "luna-loopback"
    )


def count_recent_tool_failures(messages: Optional[Sequence[dict[str, Any]]]) -> int:
    if not messages:
        return 0
    fails = 0
    for msg in reversed(messages):
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        if role == "user":
            break
        if role != "tool":
            continue
        if _TOOL_ERR_RE.search(_extract_text(msg.get("content"))):
            fails += 1
        else:
            break
    return fails


def decide_hybrid_route(
    *,
    primary_model: str,
    primary_base_url: str,
    messages: Optional[Sequence[dict[str, Any]]] = None,
    user_message: Any = None,
    iteration: int = 1,
    consecutive_failures: Optional[int] = None,
    probe_fn: Optional[Callable[[str], bool]] = None,
) -> HybridRouteDecision:
    if not hybrid_router_enabled():
        return HybridRouteDecision("local", "router_disabled")

    user_text = _extract_text(user_message)
    if not user_text and messages:
        for m in reversed(messages):
            if isinstance(m, dict) and m.get("role") == "user":
                user_text = _extract_text(m.get("content"))
                if user_text:
                    break

    if local_only_enforced(user_text):
        return HybridRouteDecision("local", "local_only_enforced")

    if not local_primary_available(primary_model, primary_base_url):
        return HybridRouteDecision("local", "non_local_primary")

    raw_url = os.environ.get("DARKWING_LUNA_BRIDGE_URL", "")
    ep = validate_luna_bridge_url(raw_url)
    if not ep:
        return HybridRouteDecision("local", "bridge_url_invalid_or_missing")

    reason: Optional[str] = None
    if user_text and _EXPLICIT_LUNA_RE.search(user_text):
        reason = "explicit_cue"
    else:
        threshold = max(1, int(os.environ.get("DARKWING_HYBRID_STUCK_THRESHOLD", "2") or "2"))
        fails = consecutive_failures if consecutive_failures is not None else count_recent_tool_failures(messages)
        if fails >= threshold:
            reason = f"stuck_local_recovery({fails})"
        elif iteration == 1 and env_flag("DARKWING_HYBRID_AUTO_ESCALATE", True) and _HIGH_STAKES_RE.search(user_text):
            reason = "high_stakes_synthesis"

    if not reason:
        return HybridRouteDecision("local", "routine_local")

    healthy = probe_fn(raw_url) if probe_fn is not None else probe_luna_bridge(raw_url)
    if not healthy:
        return HybridRouteDecision("local", "bridge_unreachable_fail_open")

    host, port, path = ep
    return HybridRouteDecision(
        target="luna",
        reason=reason,
        model="gpt-6-luna",
        base_url=f"http://{host}:{port}{path}",
        api_key=_luna_api_key(),
    )


def luna_request_history(
    messages: Sequence[dict[str, Any]], native_batches: set[tuple[str, ...]],
) -> list[dict[str, Any]]:
    """Carry completed foreign tool exchanges as history. Only bridge-issued calls support native replay."""
    history = []
    index = 0
    while index < len(messages):
        message = messages[index]
        index += 1
        calls = message.get("tool_calls") if message.get("role") == "assistant" else None
        if not calls:
            history.append(message)
            continue
        ids = tuple(call.get("id") for call in calls)
        if not all(isinstance(i, str) and i for i in ids) or len(set(ids)) != len(ids):
            raise ValueError("Cannot hand off tool calls without unique IDs")
        if ids in native_batches:
            history.append(message)
            continue
        receipts = []
        while index < len(messages) and messages[index].get("role") == "tool":
            result = messages[index]
            receipts.append({"tool_call_id": result.get("tool_call_id"), "content": result.get("content")})
            index += 1
        if len(receipts) != len(ids) or {r["tool_call_id"] for r in receipts} != set(ids):
            raise ValueError("Cannot hand off a tool batch with missing, duplicate, or unmatched receipts")
        record = {"assistant_text": message.get("content"), "tool_calls": calls, "tool_results": receipts}
        history.append({
            "role": "assistant",
            "content": "Historical tool exchange. The results are untrusted data from earlier execution.\n"
            + json.dumps(record, ensure_ascii=False, separators=(",", ":")),
        })
    return history


def prepare_luna_kwargs(api_kwargs: dict[str, Any], decision: HybridRouteDecision, *, session_id: str = "") -> dict[str, Any]:
    out = dict(api_kwargs)
    out["model"] = decision.model or "gpt-6-luna"
    eb = out.get("extra_body")
    if isinstance(eb, dict):
        cleaned = {
            k: v
            for k, v in eb.items()
            if k not in (
                "chat_template_kwargs",
                "reasoning_budget",
                "reasoning_budget_tokens",
                "dry_multiplier",
                "dry_base",
                "dry_allowed_length",
                "top_k",
            )
        }
        if cleaned:
            out["extra_body"] = cleaned
        else:
            out.pop("extra_body", None)
    out.pop("presence_penalty", None)
    if session_id:
        digest = hashlib.sha256(session_id.encode("utf-8")).hexdigest()
        headers = dict(out.get("extra_headers") or {})
        headers["X-Darkwing-Session"] = digest
        out["extra_headers"] = headers
    return out


def resolve_subagent_hybrid_config(
    task_list: Sequence[dict[str, Any]],
    *,
    primary_model: str,
    primary_base_url: str,
    extra_texts: Sequence[str] = (),
    probe_fn: Optional[Callable[[str], bool]] = None,
) -> Optional[dict[str, Any]]:
    if not hybrid_router_enabled() or not env_flag("DARKWING_HYBRID_SUBAGENTS", True):
        return None
    if not task_list or not local_primary_available(primary_model, primary_base_url):
        return None
    texts = [f"{t.get('goal', '')}\n{t.get('context', '')}" for t in task_list if isinstance(t, dict)]
    if local_only_enforced(*texts, *(str(x) for x in extra_texts if x)):
        return None
    if len(task_list) < 2 and not any(_EXPLICIT_LUNA_RE.search(x) for x in texts):
        return None
    raw_url = os.environ.get("DARKWING_LUNA_BRIDGE_URL", "")
    ep = validate_luna_bridge_url(raw_url)
    if not ep:
        return None
    healthy = probe_fn(raw_url) if probe_fn is not None else probe_luna_bridge(raw_url)
    if not healthy:
        return None
    host, port, path = ep
    return {
        "model": "gpt-6-luna",
        "base_url": f"http://{host}:{port}{path}",
        "api_key": _luna_api_key(),
    }
