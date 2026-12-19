"""Model-aware adaptive thinking & native reasoning effort routing for Darkwing.

On Qwen4-35B-A3B (`chat_template.jinja` native levels: `off | low | high | xhigh`),
Darkwing avoids artificial 2K thinking caps and routes cleanly:
- Explicit modes: `off`, `low`, `high`, `xhigh` -> sent natively via `chat_template_kwargs.reasoning_effort`
  with full unclipped `max_output_tokens` slack (32K on Qwen4 256K).
- `auto` (Safe-by-Default Cost-to-Outcome Router):
  - Whitelist-only `off` fast lane for unmistakably trivial greetings, tiny status lookups,
    and single-line mechanical edits (typo/rename/comment).
  - Defaults all real coding, reasoning, constraint-following, and tool-use turns to `high`
    (zero accuracy regression vs. always-high on contested suites).
  - Monotonically escalates hard architecture/security/concurrency/proof cues or loop/failure
    recovery to `xhigh` while keeping per-turn effort KV-cache-pinned.
  - Supports temporary 1-turn step-down recovery (`step_down_effort`) ONLY when a turn hits
    thinking starvation (`finish_reason=length` / empty content) or a reasoning-loop abort.

On legacy llama.cpp models (e.g. Qwen3.8-27B @ ~72 tok/s), preserves bounded `enable_thinking`
budgets so interactive latency remains snappy.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Sequence

from darkwing.config import env_flag
from darkwing.runtime.llamacpp_guard import parse_loopback_base

THINKING_EFFORT_LEVELS: tuple[str, ...] = ("auto", "off", "low", "high", "xhigh")
_EFFORT_RANK: dict[str, int] = {"off": 0, "low": 1, "medium": 2, "high": 3, "xhigh": 4}

_HARD_CUE_RE = re.compile(
    r"\b(?:architect(?:ure)?|security\s+audit|threat\s+model|race\s+condition|deadlock|"
    r"root\s+cause|reverse\s+engineer|disassemble|decompile|complex\s+refactor|debug\s+deeply|"
    r"prove\s+(?:why|that)|formal\s+proof|mathematical\s+proof|olympiad|cryptograph\w*|"
    r"memory\s+corruption|lock[- ]free|undefined\s+behavior)\b",
    re.IGNORECASE,
)
_GREETING_ONLY_RE = re.compile(
    r"^\s*(?:hi|hello|hey|yo|sup|hiya|howdy|good\s+(?:morning|afternoon|evening)|"
    r"thanks?(?:\s+you)?|thx|ty|ok(?:ay)?|k|cool|nice|great|awesome|got\s+it|"
    r"sounds?\s+good|sure|yes|yep|yeah|nope|no|bye|goodbye|see\s+ya|cheers|ping|test)"
    r"(?:[\s,!.\?]+(?:there|darkwing|mate|bro|man|dude|all|everyone))?[\s!.\?]*$",
    re.IGNORECASE,
)
_TRIVIAL_EDIT_CUE_RE = re.compile(
    r"^\s*(?:please\s+)?(?:rename|fix\s+(?:a\s+|the\s+)?typo|typo|format|lint|"
    r"add\s+(?:a\s+)?comment|remove\s+(?:unused\s+)?import|run\s+git\s+status|git\s+status)\b",
    re.IGNORECASE,
)
_SIMPLE_LOOKUP_RE = re.compile(
    r"^\s*(?:what(?:'s|\s+is)\s+(?:the\s+)?(?:version|port|path|branch|cwd|status|name|url|model)|"
    r"which\s+(?:file|port|branch|model)|where\s+is\s+\S+|show\s+(?:me\s+)?(?:line|lines|git\s+status|the\s+version)|"
    r"list\s+(?:files|branches|models))\b",
    re.IGNORECASE,
)
_CODE_STUB_RE = re.compile(
    r"(?:^\s*(?:def|async\s+def|class|fn|func|function|struct|impl)\s+[A-Za-z_]\w*|```)",
    re.MULTILINE,
)
_STRUCTURED_REASONING_CUE_RE = re.compile(
    r"(?:\b(?:multiple\s+choice|exactly\s+\d+|at\s+least\s+\d+|at\s+most\s+\d+|no\s+more\s+than\s+\d+|"
    r"all\s+(?:lowercase|uppercase|capital)|without\s+(?:using|any)|must\s+(?:include|contain|not)|"
    r"do\s+not\s+(?:use|include|mention)|json\s+format|valid\s+json|bullet\s+points?|"
    r"\d+\s+paragraphs?|\d+\s+sentences?|\d+\s+words?|\d+\s+sections?|step[- ]by[- ]step)\b|"
    r"^\s*[A-D]\)\s+.+\n\s*[B-D]\)\s+)",
    re.IGNORECASE | re.MULTILINE,
)
_FILE_REF_RE = re.compile(
    r"\b[A-Za-z0-9_./-]+\.(?:py|js|ts|tsx|jsx|go|rs|c|cpp|h|hpp|java|cs|html|css|json|toml|yaml|yml|sql)\b"
)
_FAILURE_RE = re.compile(
    r"(?:Traceback\s+\(most\s+recent\s+call\s+last\)|Exit\s+code:\s*[1-9]|PATCH_FAILED|AssertionError|SyntaxError)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ThinkingDecision:
    enable_thinking: bool
    reason: str
    thinking_budget: int | None = None
    reasoning_effort: str | None = None  # off | low | medium | high | xhigh


_AMBIENT_BLOCK_RE = re.compile(
    r"\s*<(?:workspace_files|workspace_overview)\b[^>]*>.*?</(?:workspace_files|workspace_overview)>",
    re.DOTALL | re.IGNORECASE,
)


def step_down_effort(current_effort: str | None, *, strike: int = 1, qwen4: bool = False) -> str:
    """Return a temporarily lowered effort level for thinking-starvation / loop-abort recovery.

    Never returns ``off`` unless already ``off`` — keeps reasoning concise enough to emit a
    concrete tool call or answer without starving the output token budget.
    """
    cur = normalize_thinking_effort(current_effort)
    if cur == "auto":
        cur = "high"
    if cur == "off":
        return "off"
    if strike >= 2:
        return "low"
    if cur == "xhigh":
        return "high"
    if cur == "high":
        return "low" if qwen4 else "medium"
    return "low"


def classify_task_effort(
    user_text: str,
    *,
    qwen4: bool = False,
    glimmer: bool = False,
    has_tools: bool = False,
) -> tuple[str, str]:
    """Deterministic (<0.2ms) Safe-by-Default Cost-to-Outcome classifier returning ``(effort, reason)``.

    - On Qwen4 (`off | low | high | xhigh`):
      - ``xhigh``: security audits, race/deadlock/memory bugs, formal proofs, deep architecture.
      - ``off`` (Whitelist-Only Fast Lane): greetings, trivial 1-file typo/rename/lint, tiny lookups.
      - ``high`` (Safe Default): real coding, reasoning, constraints, and tool use.
    - On Muse Glimmer 1.5 (`low=8 | medium=32 | high=256 | xhigh=512`, 8x jump at `high`):
      - ``low`` (Pareto Default): everyday coding, tool calls, and reasoning (still thinks; 4.7x faster than `high`).
      - ``medium``: traceback / error / failure recovery cues.
      - ``high``: hard architecture, security, concurrency, or formal proof cues.
    """
    text = _AMBIENT_BLOCK_RE.sub("", user_text or "").strip()
    if glimmer:
        if not text:
            return "low", "glimmer_fast_lane"
        if _HARD_CUE_RE.search(text):
            return "high", "hard_reasoning_cue"
        if _FAILURE_RE.search(text):
            return "medium", "failure_cue"
        if _GREETING_ONLY_RE.match(text):
            return "low", "glimmer_fast_lane_greeting"
        return "low", "glimmer_pareto_low"

    if not text:
        return "off", "fast_lane"
    if _HARD_CUE_RE.search(text):
        return "xhigh", "hard_reasoning_cue"
    if _FAILURE_RE.search(text):
        return "high", "failure_cue"
    if _GREETING_ONLY_RE.match(text):
        return "off", "fast_lane_greeting"

    file_refs = set(_FILE_REF_RE.findall(text))
    has_structured = bool(_STRUCTURED_REASONING_CUE_RE.search(text) or _CODE_STUB_RE.search(text))

    # Whitelist-only trivial mechanical edit or tiny lookup (never triggers on multi-file, code stubs, or constraints)
    if not has_structured and len(file_refs) <= 1 and "\n" not in text:
        if len(text) <= 120 and _TRIVIAL_EDIT_CUE_RE.match(text):
            return "off", "fast_lane_trivial_edit"
        if not has_tools and len(text) <= 100 and _SIMPLE_LOOKUP_RE.match(text):
            return "off", "fast_lane_lookup"

    if qwen4:
        return "high", "safe_default_high"
    # Legacy slower local models (e.g. Qwen3.8-27B @ ~72 tok/s): keep high for tool/code/complex turns,
    # bounded low for short conversational questions so interactive latency stays snappy.
    if has_tools or has_structured or len(file_refs) >= 1 or len(text) >= 140:
        return "high", "safe_default_high"
    return "low", "legacy_concise_default"


def _budget_for_effort(effort: str, *, qwen4: bool) -> int | None:
    if qwen4 or effort == "off":
        return None
    return {"low": 768, "medium": 1024, "high": 1536, "xhigh": 2048}.get(effort, 1024)


def _decision_for(effort: str, reason: str, *, qwen4: bool) -> ThinkingDecision:
    return ThinkingDecision(
        enable_thinking=(effort != "off"),
        reason=reason,
        thinking_budget=_budget_for_effort(effort, qwen4=qwen4),
        reasoning_effort=effort,
    )


def normalize_thinking_effort(raw: str | None, *, base_enabled: bool = False) -> str:
    val = (raw or "").strip().lower()
    if val in ("on", "deep", "default"):
        return "high"
    if val in ("none", "no_think", "false", "0"):
        return "off"
    if val in ("max",):
        return "xhigh"
    if val == "medium":
        return "medium"
    if val in THINKING_EFFORT_LEVELS:
        if val == "auto" and base_enabled:
            return "high"
        return val
    return "high" if base_enabled else "auto"


def next_thinking_effort(current: str | None) -> str:
    """Cycle thinking modes cleanly on Ctrl+T: auto -> low -> high -> xhigh -> off -> auto."""
    order = ("auto", "low", "high", "xhigh", "off")
    cur = normalize_thinking_effort(current)
    try:
        idx = order.index(cur)
        return order[(idx + 1) % len(order)]
    except ValueError:
        return "auto"


def adaptive_thinking_enabled() -> bool:
    return env_flag("DARKWING_ADAPTIVE_THINKING", default=True)


def is_qwen4_model(model: str | None) -> bool:
    return "qwen4" in (model or "").strip().lower()


def is_glimmer_model(model: str | None) -> bool:
    low = (model or "").strip().lower()
    return "glimmer" in low or "muse-glimmer" in low


def _normalize_glimmer_effort(effort: str | None, *, default: str = "low") -> str:
    """Clamp to Meta Muse Glimmer 1.5's strict Jinja enum: ('low', 'medium', 'high', 'xhigh')."""
    val = (effort or "").strip().lower()
    if val in ("low", "medium", "high", "xhigh"):
        return val
    return default


def _extract_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(str(x.get("text") or "") for x in content if isinstance(x, dict))
    return ""


def decide_thinking(
    messages: Sequence[dict[str, Any]],
    *,
    iteration: int = 1,
    base_enabled: bool = False,
    effort_mode: str = "auto",
    qwen4: bool = False,
    glimmer: bool = False,
    pinned_effort: str | None = None,
    has_tools: bool = False,
    recovery_effort_override: str | None = None,
) -> ThinkingDecision:
    """Decide thinking enablement, native effort level (Qwen4/Glimmer), and optional legacy budget.

    When ``pinned_effort`` is supplied under ``mode == 'auto'``, effort is held byte-frozen
    across iterations (protecting Qwen4/Glimmer byte-0 system-prompt KV cache) and only ratchets
    monotonically upward on loop-guard or repeated tool failures.

    When ``recovery_effort_override`` is supplied (only after a thinking-starvation empty
    turn or reasoning-loop abort), temporarily steps effort down for that single recovery call.
    """
    unclipped = qwen4 or glimmer
    if recovery_effort_override in _EFFORT_RANK:
        if glimmer:
            eff = _normalize_glimmer_effort(str(recovery_effort_override), default="low")
        else:
            eff = "low" if (qwen4 and recovery_effort_override == "medium") else str(recovery_effort_override)
        return _decision_for(eff, "recovery_step_down", qwen4=unclipped)

    mode = normalize_thinking_effort(effort_mode, base_enabled=base_enabled)

    if mode == "off":
        if glimmer:
            return ThinkingDecision(True, "explicit_off_clamped_low", thinking_budget=None, reasoning_effort="low")
        return ThinkingDecision(False, "explicit_off", thinking_budget=None, reasoning_effort="off")
    if mode == "low":
        return ThinkingDecision(True, "explicit_low", thinking_budget=None if unclipped else 1024, reasoning_effort="low")
    if mode == "medium":
        return ThinkingDecision(
            True,
            "explicit_medium",
            thinking_budget=None if unclipped else 1536,
            reasoning_effort="low" if (qwen4 and not glimmer) else "medium",
        )
    if mode == "high":
        return ThinkingDecision(True, "explicit_high", thinking_budget=None if unclipped else 2048, reasoning_effort="high")
    if mode == "xhigh":
        return ThinkingDecision(True, "explicit_xhigh", thinking_budget=None if unclipped else 4096, reasoning_effort="xhigh")

    # mode == "auto" (Safe-by-Default Cost-to-Outcome Router)
    if not adaptive_thinking_enabled():
        if glimmer:
            return ThinkingDecision(True, "adaptive_disabled_glimmer_low", thinking_budget=None, reasoning_effort="low")
        return ThinkingDecision(False, "adaptive_disabled", thinking_budget=None, reasoning_effort="off")

    failures = 0
    loop_rescue = False
    recent_tools_seen = 0
    latest_user = ""
    for msg in reversed(messages):
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        if role == "user":
            if not latest_user:
                latest_user = _extract_text(msg.get("content"))
            break
        if role == "tool":
            txt = _extract_text(msg.get("content"))
            recent_tools_seen += 1
            if recent_tools_seen <= 2 and "[loop_guard:" in txt:
                loop_rescue = True
            if _FAILURE_RE.search(txt):
                failures += 1
            elif recent_tools_seen > 2:
                break

    pinned = pinned_effort if pinned_effort in _EFFORT_RANK else None
    if glimmer and pinned is not None:
        pinned = _normalize_glimmer_effort(pinned, default="low")
    pinned_rank = _EFFORT_RANK[pinned] if pinned is not None else -1

    if loop_rescue:
        if glimmer:
            target = "xhigh" if pinned == "high" else "high"
        else:
            target = "xhigh" if (qwen4 and pinned == "high") else "high"
        if pinned is not None and _EFFORT_RANK[target] <= pinned_rank:
            return _decision_for(pinned, "pinned_kv_stable", qwen4=unclipped)
        return ThinkingDecision(
            True,
            "loop_rescue",
            thinking_budget=None if unclipped else 1024,
            reasoning_effort=target,
        )
    if failures >= 2:
        if glimmer:
            target = "high" if (failures >= 3 or pinned == "medium") else "medium"
        else:
            target = "xhigh" if (qwen4 and pinned == "high" and failures >= 3) else "high"
        if pinned is not None and _EFFORT_RANK[target] <= pinned_rank:
            return _decision_for(pinned, "pinned_kv_stable", qwen4=unclipped)
        return ThinkingDecision(
            True,
            f"failure_recovery({failures})",
            thinking_budget=None if unclipped else 768,
            reasoning_effort=target,
        )

    if pinned is not None and iteration > 1:
        # Preserve KV-cache prefix stability: never downgrade effort mid-turn!
        return _decision_for(pinned, "pinned_kv_stable", qwen4=unclipped)

    if iteration == 1 and latest_user:
        effort, reason = classify_task_effort(latest_user, qwen4=qwen4, glimmer=glimmer, has_tools=has_tools)
        return _decision_for(effort, reason, qwen4=unclipped)

    if glimmer:
        return _decision_for("low", "glimmer_pareto_low", qwen4=True)
    if qwen4 or has_tools:
        return _decision_for("high", "safe_default_high", qwen4=qwen4)
    return ThinkingDecision(False, "fast_lane", thinking_budget=None, reasoning_effort="off")


def is_llamacpp_model(model: str | None) -> bool:
    """True unless ``model`` is clearly a cloud/bridge frontier model (e.g. gpt-*, claude-*, o1/o3/o4, gemini-*)."""
    m = (model or "").strip().lower()
    if not m:
        return True
    return not m.startswith(("gpt-", "claude-", "o1", "o3", "o4", "gemini-"))


def build_auxiliary_thinking_kwargs(
    model: str | None,
    *,
    base_url: str | None = None,
    enable_thinking: bool = False,
    effort: str | None = None,
    reasoning_budget: int | None = None,
) -> dict[str, Any]:
    """Build model-appropriate ``extra_body`` for auxiliary LLM passes (compactor, verifier, forensic, distiller).

    - Cloud/frontier models or explicit non-loopback ``base_url``: returns ``{}``.
    - Qwen4 models: returns native ``chat_template_kwargs={"reasoning_effort": ...}`` with no budget cap.
    - Legacy local llama.cpp/Strata models: returns ``enable_thinking`` + optional ``reasoning_budget*``.
    """
    if not is_llamacpp_model(model):
        return {}
    if base_url is not None and parse_loopback_base(base_url) is None:
        return {}
    if is_qwen4_model(model):
        resolved_effort = effort or ("high" if enable_thinking else "off")
        return {"chat_template_kwargs": {"reasoning_effort": resolved_effort}}
    if is_glimmer_model(model):
        resolved_effort = _normalize_glimmer_effort(effort or ("high" if enable_thinking else "low"), default="low")
        return {"chat_template_kwargs": {"reasoning_effort": resolved_effort}}
    eb: dict[str, Any] = {"chat_template_kwargs": {"enable_thinking": bool(enable_thinking)}}
    if reasoning_budget is not None:
        eb["reasoning_budget"] = int(reasoning_budget)
        eb["reasoning_budget_tokens"] = int(reasoning_budget)
    return eb


def apply_adaptive_thinking_kwargs(
    api_kwargs: dict[str, Any],
    messages: Sequence[dict[str, Any]],
    *,
    base_url: str,
    iteration: int = 1,
    base_enabled: bool = False,
    effort_mode: str = "auto",
    pinned_effort: str | None = None,
    has_tools: bool | None = None,
    recovery_effort_override: str | None = None,
) -> ThinkingDecision:
    """Apply native Qwen4 `reasoning_effort` or legacy llama.cpp `enable_thinking` kwargs."""
    model_name = str(api_kwargs.get("model") or "")
    tools_attached = bool(api_kwargs.get("tools")) if has_tools is None else bool(has_tools)
    if parse_loopback_base(base_url) is None or not is_llamacpp_model(model_name):
        if recovery_effort_override in _EFFORT_RANK:
            return _decision_for(str(recovery_effort_override), "recovery_step_down", qwen4=False)
        if normalize_thinking_effort(effort_mode, base_enabled=base_enabled) == "auto":
            return decide_thinking(
                messages,
                iteration=iteration,
                base_enabled=base_enabled,
                effort_mode=effort_mode,
                qwen4=True,
                pinned_effort=pinned_effort,
                has_tools=tools_attached,
            )
        return ThinkingDecision(base_enabled, "non_llamacpp_endpoint", reasoning_effort=effort_mode)

    q4 = is_qwen4_model(model_name)
    glimmer = is_glimmer_model(model_name)
    decision = decide_thinking(
        messages,
        iteration=iteration,
        base_enabled=base_enabled,
        effort_mode=effort_mode,
        qwen4=q4,
        glimmer=glimmer,
        pinned_effort=pinned_effort,
        has_tools=tools_attached,
        recovery_effort_override=recovery_effort_override,
    )
    eb = dict(api_kwargs.get("extra_body") or {})
    ctk = dict(eb.get("chat_template_kwargs") or {})
    if q4:
        # Qwen4's native template validates reasoning_effort in ('off', 'low', 'high', 'xhigh')
        # and raises if enable_thinking conflicts; send clean reasoning_effort with zero 2K guillotine.
        ctk.pop("enable_thinking", None)
        q4_eff = decision.reasoning_effort or ("high" if decision.enable_thinking else "off")
        if q4_eff == "medium":
            q4_eff = "low"
        ctk["reasoning_effort"] = q4_eff
        eb.pop("reasoning_budget", None)
        eb.pop("reasoning_budget_tokens", None)
    elif glimmer:
        # Meta Muse Glimmer 1.5's Jinja template strictly validates reasoning_effort in
        # ('low', 'medium', 'high', 'xhigh') (strength 8/32/256/512) and HTTP 500s on 'off'/'none'.
        ctk.pop("enable_thinking", None)
        g_eff = _normalize_glimmer_effort(
            decision.reasoning_effort or "low",
            default="low",
        )
        ctk["reasoning_effort"] = g_eff
        eb.pop("reasoning_budget", None)
        eb.pop("reasoning_budget_tokens", None)
        if decision.reasoning_effort != g_eff or not decision.enable_thinking:
            decision = ThinkingDecision(
                enable_thinking=True,
                reason=decision.reason,
                thinking_budget=None,
                reasoning_effort=g_eff,
            )
    else:
        ctk["enable_thinking"] = decision.enable_thinking
        if decision.enable_thinking and decision.thinking_budget:
            eb.setdefault("reasoning_budget", decision.thinking_budget)
            eb.setdefault("reasoning_budget_tokens", decision.thinking_budget)
    eb["chat_template_kwargs"] = ctk
    api_kwargs["extra_body"] = eb
    return decision
