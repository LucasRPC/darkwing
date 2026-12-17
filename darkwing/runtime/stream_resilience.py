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

from collections.abc import Collection
import json
import re
from typing import Any, Optional
import uuid
import zlib

from darkwing.core.answer import stalled_calculation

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

    Triggers when any of the following hold:
    - Repeated stalled arithmetic equations (`stalled_calculation`), OR
    - Short-period collapse: last 1,500 chars compress with zlib (level 1) to ratio < 0.14, OR
    - Medium-period rumination: any 64-char slice (>= 32 non-ws) repeats >= 6 times in the last 3,000 chars, OR
    - Paragraph-level loop (period 150-2,000 chars): any 128-char slice (>= 80 non-ws) repeats >= 4 times
      in the last 9,000 chars.
    """
    if not reas_tail or len(reas_tail) < 120:
        return False
    win = reas_tail[-3000:]
    if stalled_calculation(win):
        return True
    # Short-line mantra/stutter collapse (e.g. "Let me do it. / OK. / Let me run it. / I'll do it."
    # when Qwen4 fails to emit </think> at 100K+ context). Exclude any partial trailing line mid-stream.
    mantra_win = win[-1800:]
    raw_lines = mantra_win.splitlines()
    if raw_lines and not mantra_win.endswith(("\n", "\r")):
        raw_lines = raw_lines[:-1]
    recent_lines = [
        re.sub(r"\s+", " ", ln).strip().lower()
        for ln in raw_lines
        if ln.strip() and not ln.strip().startswith(("|", "```"))
    ][-20:]
    if (
        len(recent_lines) >= 12
        and max(len(ln) for ln in recent_lines) <= 80
        and sum(len(ln) for ln in recent_lines) >= 60
        and len(set(recent_lines)) <= max(5, (len(recent_lines) * 2) // 5)
    ):
        return True
    if len(reas_tail) < 384:
        return False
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
    # Paragraph-level rumination detector (catches 150-2,000 char repeating blocks missed by 3K window
    # without false-positiving on legitimate structured/enumerated reasoning or shared short prefixes).
    wide = reas_tail[-9000:]
    if len(wide) >= 128 * 4:
        seen_wide: set[str] = set()
        w_limit = len(wide) - 127
        # Require either a 256-char verbatim repeat (>= 4x) or a single 128-char repeat (>= 5x)
        # so four distinct analyses sharing a <=200-char boilerplate header never false-positive.
        for idx in range(0, w_limit, 64):
            sub = wide[idx : idx + 128]
            if sub in seen_wide:
                continue
            seen_wide.add(sub)
            if len("".join(sub.split())) < 80:
                continue
            cnt = wide.count(sub)
            if cnt >= 5:
                return True
            if cnt >= 4 and idx + 256 <= len(wide):
                sub256 = wide[idx : idx + 256]
                if len("".join(sub256.split())) >= 160 and wide.count(sub256) >= 4:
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


def _json_literal_type(val: Any) -> Optional[str]:
    if val is None:
        return "null"
    if isinstance(val, bool):
        return "boolean"
    if isinstance(val, int):
        return "integer"
    if isinstance(val, float):
        return "number"
    if isinstance(val, str):
        return "string"
    if isinstance(val, list):
        return "array"
    if isinstance(val, dict):
        return "object"
    return None


def make_literal_types_explicit(schema: Any) -> Any:
    """Inject explicit JSON Schema ``type`` on untyped ``const``/``enum`` nodes (prevents local string-coercion errors)."""
    if not isinstance(schema, dict):
        return schema
    out: dict[str, Any] = {}
    for k, v in schema.items():
        if k in ("default", "examples", "const", "enum"):
            out[k] = v
        elif k in ("properties", "$defs", "definitions", "patternProperties") and isinstance(v, dict):
            out[k] = {pk: make_literal_types_explicit(pv) for pk, pv in v.items()}
        elif k in ("anyOf", "oneOf", "allOf", "prefixItems") and isinstance(v, list):
            out[k] = [make_literal_types_explicit(item) for item in v]
        elif k in ("items", "additionalProperties", "not", "if", "then", "else") and isinstance(v, dict):
            out[k] = make_literal_types_explicit(v)
        elif k == "function" and isinstance(v, dict):
            fn_cp = dict(v)
            if isinstance(fn_cp.get("parameters"), dict):
                fn_cp["parameters"] = make_literal_types_explicit(fn_cp["parameters"])
            out[k] = fn_cp
        else:
            out[k] = v

    if "type" not in out:
        if "const" in out:
            t = _json_literal_type(out["const"])
            if t is not None:
                out["type"] = t
        elif isinstance(out.get("enum"), list) and out["enum"]:
            types = {_json_literal_type(x) for x in out["enum"]}
            types.discard(None)
            if len(types) == 1:
                out["type"] = next(iter(types))
            elif types == {"integer", "number"}:
                out["type"] = "number"
    return out


def _canon_obj(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _canon_obj(value[k]) for k in sorted(value.keys())}
    if isinstance(value, list):
        return [_canon_obj(v) for v in value]
    return value


def canonicalize_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return tool schemas with explicit literal types and recursively sorted dict keys while preserving tool list order."""
    if not tools:
        return tools
    return [_canon_obj(make_literal_types_explicit(t)) for t in tools]


def strata_prefix_length(messages: list[dict[str, Any]]) -> int:
    """Save a large pasted document for alternate questions about the same input."""
    if len(messages) < 4 or messages[-1].get("role") != "user" or not isinstance(messages[-1].get("content"), str):
        return 1
    user, reply = messages[-3], messages[-2]
    text, answer = user.get("content"), reply.get("content")
    if (user.get("role") != "user" or not isinstance(text, str) or len(text) < 16_384 or "\n" not in text
            or reply.get("role") != "assistant" or reply.get("tool_calls")
            or not isinstance(answer, str) or not answer or answer.endswith("[Cancelled by user]")):
        return 1
    # Stop before the model's response. The next ordinary turn returns to the system prefix.
    return len(messages) - 2


_SURROGATE_RE = re.compile(r"[\ud800-\udfff]")


def sanitize_utf8_text(text: str) -> str:
    """Replace lone UTF-16 surrogates (`\\ud800-\\udfff`) so UTF-8 HTTP/SQLite encoding can never crash."""
    if not text or not _SURROGATE_RE.search(text):
        return text
    return text.encode("utf-8", errors="replace").decode("utf-8")


def sanitize_utf8_obj(obj: Any) -> Any:
    """Recursively sanitize lone UTF-16 surrogates in nested JSON-like objects (zero-copy fast path when clean)."""
    if isinstance(obj, str):
        return sanitize_utf8_text(obj)
    if isinstance(obj, list):
        changed = False
        out_list = None
        for idx, item in enumerate(obj):
            clean = sanitize_utf8_obj(item)
            if clean is not item:
                if not changed:
                    out_list = list(obj)
                    changed = True
                out_list[idx] = clean
        return out_list if changed else obj
    if isinstance(obj, dict):
        changed = False
        out_dict = None
        for k, v in obj.items():
            ck = sanitize_utf8_text(k) if isinstance(k, str) else k
            cv = sanitize_utf8_obj(v)
            if ck is not k or cv is not v:
                if not changed:
                    out_dict = dict(obj)
                    changed = True
                if ck is not k and k in out_dict:
                    del out_dict[k]
                out_dict[ck] = cv
        return out_dict if changed else obj
    return obj


def canonicalize_messages_for_kv(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Stabilize historical assistant tool_call argument JSON for KV prefix cache reuse
    and strip any lone UTF-16 surrogates that would crash strict UTF-8 HTTP serialization.

    Does not mutate input message dicts; returns a shallow-copied list with any
    normalized messages replaced only when their JSON formatting or UTF-8 safety changes.
    """
    if not messages:
        return messages
    out: Optional[list[dict[str, Any]]] = None
    for i, msg in enumerate(messages):
        clean_msg = sanitize_utf8_obj(msg)
        if clean_msg is not msg:
            if out is None:
                out = list(messages)
            out[i] = clean_msg
            msg = clean_msg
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


_FENCED_CODE_RE = re.compile(r"```.*?```", re.DOTALL)
_TOOL_CALL_BLOCK_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL | re.IGNORECASE)
_XML_FUNC_RE = re.compile(r"<function\s*=\s*([A-Za-z0-9_.-]+)\s*>(.*?)</function>", re.DOTALL | re.IGNORECASE)
_XML_PARAM_RE = re.compile(r"<parameter\s*=\s*([A-Za-z0-9_.-]+)\s*>(.*?)</parameter>", re.DOTALL | re.IGNORECASE)
_INT_LITERAL_RE = re.compile(r"^-?(?:0|[1-9]\d*)$")


def _coerce_xml_param_value(raw: str) -> Any:
    # Strip a single wrapper newline that Qwen4 emits around parameter bodies without eating code indentation.
    val = raw
    if val.startswith("\r\n"):
        val = val[2:]
    elif val.startswith("\n"):
        val = val[1:]
    if val.endswith("\r\n"):
        val = val[:-2]
    elif val.endswith("\n"):
        val = val[:-1]
    stripped = val.strip()
    if stripped in ("true", "false", "null"):
        return json.loads(stripped)
    if _INT_LITERAL_RE.fullmatch(stripped):
        return int(stripped)
    if (stripped.startswith("{") and stripped.endswith("}")) or (stripped.startswith("[") and stripped.endswith("]")):
        try:
            return json.loads(stripped)
        except Exception:
            pass
    return val


def rescue_leaked_xml_tool_calls(
    content: str,
    *,
    allowed_names: Optional[Collection[str]] = None,
) -> tuple[str, list[dict[str, Any]]]:
    """Rescue Qwen/XML or JSON `<tool_call>` blocks leaked into plain assistant content.

    Some local inference servers (e.g. Strata/llama.cpp streaming) occasionally leak a raw
    `<tool_call><function=NAME><parameter=K>V</parameter></function></tool_call>` block into
    `delta.content` instead of `delta.tool_calls`. This rescues valid calls outside fenced code
    blocks while preserving surrounding prose.
    """
    if not content or "<tool_call>" not in content.lower():
        return content, []

    fenced_spans = [m.span() for m in _FENCED_CODE_RE.finditer(content)]

    def _in_fence(pos: int) -> bool:
        return any(s <= pos < e for s, e in fenced_spans)

    allowed = set(allowed_names) if allowed_names is not None else None
    rescued: list[dict[str, Any]] = []
    remove_spans: list[tuple[int, int]] = []

    for match in _TOOL_CALL_BLOCK_RE.finditer(content):
        if _in_fence(match.start()):
            continue
        inner = match.group(1).strip()
        if not inner:
            continue

        parsed_calls: list[tuple[str, dict[str, Any]]] = []
        fm = _XML_FUNC_RE.search(inner)
        if fm:
            fname = fm.group(1).strip()
            body = fm.group(2)
            params: dict[str, Any] = {}
            for pm in _XML_PARAM_RE.finditer(body):
                params[pm.group(1).strip()] = _coerce_xml_param_value(pm.group(2))
            parsed_calls.append((fname, params))
        elif inner.startswith("{"):
            try:
                obj = json.loads(inner)
            except Exception:
                obj = None
            if isinstance(obj, dict) and isinstance(obj.get("name"), str):
                args_obj = obj.get("arguments")
                if isinstance(args_obj, str):
                    try:
                        args_obj = json.loads(args_obj)
                    except Exception:
                        args_obj = {}
                if isinstance(args_obj, dict):
                    parsed_calls.append((obj["name"].strip(), args_obj))

        valid_for_block = [
            (fname, args_dict)
            for fname, args_dict in parsed_calls
            if fname and (allowed is None or fname in allowed)
        ]
        if valid_for_block:
            remove_spans.append(match.span())
            for fname, args_dict in valid_for_block:
                rescued.append({
                    "id": f"call_xml_{uuid.uuid4().hex[:12]}",
                    "type": "function",
                    "function": {
                        "name": fname,
                        "arguments": json.dumps(args_dict, sort_keys=True, ensure_ascii=False, separators=(",", ":")),
                    },
                })

    if not rescued:
        return content, []

    pieces: list[str] = []
    cursor = 0
    for s, e in remove_spans:
        pieces.append(content[cursor:s])
        cursor = e
    pieces.append(content[cursor:])
    cleaned = "".join(pieces).strip()
    return cleaned, rescued

