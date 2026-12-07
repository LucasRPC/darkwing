"""Streaming resilience & KV-cache hygiene helpers for Darkwing.

Provides three lightweight, provider-agnostic safeguards:
1. Real-time reasoning loop / rumination detection (`detect_reasoning_loop`):
   catches runaway repetitive `<think>` / `reasoning_content` streams in <1 ms
   so Darkwing aborts and recovers cleanly instead of burning 12K+ tokens.
2. Transparent HTTP 400 reply-token clamping (`extract_available_reply_tokens`):
   when `prompt_tokens + max_tokens > context_window` but plenty of reply room
   remains (`>= 1024` tokens), clamps `max_tokens` to fit without compacting
   and invalidating the KV prefix cache.
3. KV-prefix request canonicalization (`canonicalize_tools`, `canonicalize_messages_for_kv`):
   stabilizes dict key ordering in tool schemas and historical `tool_calls`
   arguments so KV prefix caches stay warm across turns and restarts.
"""

from __future__ import annotations

import json
import re
from typing import Any, Optional
import zlib

_CTX_MAX_REPLY_RE = re.compile(r"request at most (\d+) reply tokens", re.IGNORECASE)
_CTX_MAX_LEN_RE = re.compile(r"maximum context length is (\d+) tokens", re.IGNORECASE)
_CTX_MSG_TOK_RE = re.compile(
    r"(?:(\d+)\s+in the messages|(?:rendered\s+)?prompt\s+has\s+(\d+)\s+tokens)",
    re.IGNORECASE,
)
_CTX_LLAMACPP_RE = re.compile(
    r"request\s*\((\d+)\s+tokens\)\s+exceeds the available context size\s*\((\d+)\s+tokens\)",
    re.IGNORECASE,
)
_CTX_OVERFLOW_RE = re.compile(
    r"(?:exceeds the context window|context_length_exceeded|maximum context length|leaves no room for a reply|exceeds the available context size)",
    re.IGNORECASE,
)


def tail_from_parts(parts: list[str], max_chars: int = 3000) -> str:
    """Collect the last ``max_chars`` from streamed text chunks in O(tail) time."""
    if not parts or max_chars <= 0:
        return ""
    buf: list[str] = []
    total = 0
    for chunk in reversed(parts):
        if not chunk:
            continue
        buf.append(chunk)
        total += len(chunk)
        if total >= max_chars:
            break
    joined = "".join(reversed(buf))
    return joined[-max_chars:] if len(joined) > max_chars else joined


def detect_reasoning_loop(reas_tail: str) -> bool:
    """Detect pathological repetition loops in a sliding window of reasoning text.

    Triggers when either:
    - The last 1,500 chars compress with zlib (level 1) to ratio < 0.14
      (extreme short-period repetition), OR
    - Any 64-char slice with >= 32 non-whitespace chars repeats >= 6 times
      inside the last 3,000 chars (longer sentence/paragraph rumination).
    """
    if not reas_tail or len(reas_tail) < 384:
        return False
    win = reas_tail[-3000:]
    if len(win) >= 1500:
        tail_bytes = win[-1500:].encode("utf-8", "ignore")
        if len(tail_bytes) >= 1500:
            ratio = len(zlib.compress(tail_bytes, 1)) / len(tail_bytes)
            if ratio < 0.14:
                return True
    if len(win) >= 64 * 6:
        seen: set[str] = set()
        limit = len(win) - 63
        for idx in range(0, limit, 16):
            sub = win[idx : idx + 64]
            if sub in seen:
                continue
            seen.add(sub)
            if len("".join(sub.split())) < 32:
                continue
            if win.count(sub) >= 6:
                return True
    return False


def is_context_overflow_error(error_text: str) -> bool:
    """Return True if an upstream exception message indicates a context-window overflow."""
    return bool(error_text and (_CTX_OVERFLOW_RE.search(error_text) or _CTX_MAX_REPLY_RE.search(error_text)))


def extract_available_reply_tokens(error_text: str, *, safety_margin: int = 64) -> Optional[int]:
    """Parse remaining reply-token headroom from an HTTP 400 context-window error, if known."""
    if not error_text:
        return None
    m_direct = _CTX_MAX_REPLY_RE.search(error_text)
    if m_direct:
        avail = int(m_direct.group(1))
        return max(0, avail)

    m_max = _CTX_MAX_LEN_RE.search(error_text)
    m_msg = _CTX_MSG_TOK_RE.search(error_text)
    if m_max and m_msg:
        ctx_max = int(m_max.group(1))
        prompt_toks = int(m_msg.group(1) or m_msg.group(2))
        return max(0, ctx_max - prompt_toks - max(0, safety_margin))

    m_llama = _CTX_LLAMACPP_RE.search(error_text)
    if m_llama:
        req_toks = int(m_llama.group(1))
        ctx_max = int(m_llama.group(2))
        if req_toks >= ctx_max:
            return 0
    return None


def _canon_obj(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _canon_obj(value[k]) for k in sorted(value.keys())}
    if isinstance(value, list):
        return [_canon_obj(v) for v in value]
    return value


def canonicalize_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return tool schemas with recursively sorted dict keys while preserving tool list order."""
    if not tools:
        return tools
    return [_canon_obj(t) for t in tools]


def canonicalize_messages_for_kv(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Stabilize historical assistant tool_call argument JSON for KV prefix cache reuse.

    Does not mutate input message dicts; returns a shallow-copied list with any
    normalized assistant messages replaced only when their JSON formatting changes.
    """
    if not messages:
        return messages
    out: Optional[list[dict[str, Any]]] = None
    for i, msg in enumerate(messages):
        if not isinstance(msg, dict) or msg.get("role") != "assistant":
            continue
        tcs = msg.get("tool_calls")
        if not isinstance(tcs, list) or not tcs:
            continue
        new_tcs: Optional[list[dict[str, Any]]] = None
        for j, tc in enumerate(tcs):
            if not isinstance(tc, dict):
                continue
            fn = tc.get("function")
            if not isinstance(fn, dict):
                continue
            args = fn.get("arguments")
            if isinstance(args, str):
                try:
                    parsed = json.loads(args)
                except Exception:
                    continue
                if isinstance(parsed, dict):
                    canon_args = json.dumps(parsed, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
                    if canon_args != args:
                        if new_tcs is None:
                            new_tcs = list(tcs)
                        ntc = dict(tc)
                        nfn = dict(fn)
                        nfn["arguments"] = canon_args
                        ntc["function"] = nfn
                        new_tcs[j] = ntc
        if new_tcs is not None:
            if out is None:
                out = list(messages)
            nm = dict(msg)
            nm["tool_calls"] = new_tcs
            out[i] = nm
    return out if out is not None else messages
