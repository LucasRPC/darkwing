"""Model-aware adaptive thinking & native reasoning effort routing for local Qwen on Darkwing.

On Qwen4-35B-A3B (`chat_template.jinja` native levels: `off | low | high | xhigh`),
Darkwing avoids artificial 2K thinking caps and routes cleanly:
- Explicit modes: `off`, `low`, `high`, `xhigh` -> sent natively via `chat_template_kwargs.reasoning_effort`
  with full unclipped `max_output_tokens` slack (32K on Qwen4 256K).
- `auto` (Adaptive): keeps routine/fast tool turns on `off`, escalates failure/loop recovery
  to native `high` (coding sweet spot), and hard architecture/proof/logic cues to native `xhigh`.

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

_HARD_CUE_RE = re.compile(
    r"\b(?:architect(?:ure)?|security\s+audit|race\s+condition|deadlock|root\s+cause|"
    r"reverse\s+engineer|disassemble|complex\s+refactor|debug\s+deeply|prove\s+why)\b",
    re.IGNORECASE,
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
    reasoning_effort: str | None = None  # off | low | high | xhigh


def normalize_thinking_effort(raw: str | None, *, base_enabled: bool = False) -> str:
    val = (raw or "").strip().lower()
    if val in ("on", "deep", "default"):
        return "high"
    if val in ("none", "no_think", "false", "0"):
        return "off"
    if val in ("max",):
        return "xhigh"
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
) -> ThinkingDecision:
    """Decide thinking enablement, native Qwen4 effort level, and optional legacy budget."""
    mode = normalize_thinking_effort(effort_mode, base_enabled=base_enabled)

    if mode == "off":
        return ThinkingDecision(False, "explicit_off", thinking_budget=None, reasoning_effort="off")
    if mode == "low":
        return ThinkingDecision(True, "explicit_low", thinking_budget=None if qwen4 else 1024, reasoning_effort="low")
    if mode == "high":
        return ThinkingDecision(True, "explicit_high", thinking_budget=None if qwen4 else 2048, reasoning_effort="high")
    if mode == "xhigh":
        return ThinkingDecision(True, "explicit_xhigh", thinking_budget=None if qwen4 else 4096, reasoning_effort="xhigh")

    # mode == "auto" (Adaptive)
    if not adaptive_thinking_enabled():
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

    if loop_rescue:
        return ThinkingDecision(
            True,
            "loop_rescue",
            thinking_budget=None if qwen4 else 1024,
            reasoning_effort="high",
        )
    if failures >= 2:
        return ThinkingDecision(
            True,
            f"failure_recovery({failures})",
            thinking_budget=None if qwen4 else 768,
            reasoning_effort="high",
        )
    if iteration == 1 and latest_user and _HARD_CUE_RE.search(latest_user):
        return ThinkingDecision(
            True,
            "hard_reasoning_cue",
            thinking_budget=None if qwen4 else 768,
            reasoning_effort="xhigh",
        )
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
) -> ThinkingDecision:
    """Apply native Qwen4 `reasoning_effort` or legacy llama.cpp `enable_thinking` kwargs."""
    model_name = str(api_kwargs.get("model") or "")
    if parse_loopback_base(base_url) is None or not is_llamacpp_model(model_name):
        return ThinkingDecision(base_enabled, "non_llamacpp_endpoint")

    q4 = is_qwen4_model(model_name)
    decision = decide_thinking(
        messages,
        iteration=iteration,
        base_enabled=base_enabled,
        effort_mode=effort_mode,
        qwen4=q4,
    )
    eb = dict(api_kwargs.get("extra_body") or {})
    ctk = dict(eb.get("chat_template_kwargs") or {})
    if q4:
        # Qwen4's native template validates reasoning_effort in ('off', 'low', 'high', 'xhigh')
        # and raises if enable_thinking conflicts; send clean reasoning_effort with zero 2K guillotine.
        ctk.pop("enable_thinking", None)
        ctk["reasoning_effort"] = decision.reasoning_effort or ("high" if decision.enable_thinking else "off")
        eb.pop("reasoning_budget", None)
        eb.pop("reasoning_budget_tokens", None)
    else:
        ctk["enable_thinking"] = decision.enable_thinking
        if decision.enable_thinking and decision.thinking_budget:
            eb.setdefault("reasoning_budget", decision.thinking_budget)
            eb.setdefault("reasoning_budget_tokens", decision.thinking_budget)
    eb["chat_template_kwargs"] = ctk
    api_kwargs["extra_body"] = eb
    return decision
