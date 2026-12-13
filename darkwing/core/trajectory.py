"""Publish a single, consistent transcript for checkpoints and final CLI output."""
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from darkwing.config import AgentSettings


def write_trajectory(path: Path, settings: AgentSettings, result: dict, finish_reason: str) -> None:
    tools = result.get("tools_used") or []
    payload = {
        "schema_version": "darkwing-trajectory-v1",
        "session_id": result.get("session_id"),
        "model": settings.model,
        "provider": settings.provider,
        "thinking_effort": settings.thinking_effort,
        "temperature": settings.temperature,
        "context_length": settings.context_length,
        "max_output_tokens": settings.max_output_tokens,
        "supports_vision": settings.supports_vision,
        "finish_reason": finish_reason,
        "elapsed_s": result.get("elapsed_s"),
        "api_calls": result.get("api_calls"),
        "tool_call_count": len(tools),
        "prompt_tokens": result.get("prompt_tokens"),
        "completion_tokens": result.get("completion_tokens"),
        "cached_tokens": result.get("cached_tokens"),
        "wait_iterations_refunded": result.get("wait_iterations_refunded", 0),
        "landing_gear_triggered": bool(result.get("landing_gear_triggered")),
        "strategy_checkpoints_emitted": result.get("strategy_checkpoints_emitted", 0),
        "tools_used": tools,
        "effort_route": result.get("effort_route"),
        "error": result.get("error"),
        "final_response": result.get("final_response"),
        "messages": result.get("messages"),
    }
    for key in ("session_conflict", "session_save_error", "checkpoint_error", "verification_gap", "progress_stop"):
        if key in result:
            payload[key] = result[key]
    # Compact checkpoints use the fast JSON encoder. Preserve readable final exports.
    data = json.dumps(payload, ensure_ascii=False, indent=None if finish_reason == "in_progress" else 2)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)
    try:
        with tmp:
            tmp.write(data)
        os.replace(tmp.name, path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)
