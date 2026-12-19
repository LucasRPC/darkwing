"""Standalone DarkwingAgent: OpenAI-compatible local-first coding & vision agent loop."""

from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
import functools
import json
import mimetypes
import os
from pathlib import Path
import random
import sqlite3
import sys
import threading
import time
from typing import Any, Callable, Optional
import uuid

from openai import OpenAI

from darkwing.config import AgentSettings, env_flag, get_darkwing_home, load_config
from darkwing.core.compactor import compact_conversation
from darkwing.core.trajectory import write_trajectory
from darkwing.core.epoch_archive import (
    EpochArchiveStore,
    default_archive_path,
    epoch_archive_enabled,
    pack_aged_tool_results,
)
from darkwing.core.forensic_audit import (
    check_workspace_write_provenance,
    forensic_audit_tool,
    run_contract_audit,
)
from darkwing.core.skill_distiller import distill_session_skill
from darkwing.core.memory_store import MemoryStore
from darkwing.core.micro_compact import mask_aged_observations, micro_compact_superseded_reads, relevant_read
from darkwing.core.mmu import SQLiteMMUStore, decode_tool_receipt
from darkwing.core.project_context import (
    ProjectContextResult,
    ensure_project_darkwing_md,
    format_project_context_block,
)
from darkwing.core.prompt_builder import (
    build_ambient_repo_map,
    build_system_prompt,
    luna_handoff_prompt,
    qwen_handoff_prompt,
)
from darkwing.core.sessions import COMPACTION_HEADERS, SessionConflictError, SessionStore, history_text, is_rejected_draft
from darkwing.core.skills import discover_skills
from darkwing.core.verifier import (
    SPEC_FIRST_PROTOCOL_BLOCK,
    TurnEvidenceTracker,
    auto_verify_enabled,
    check_fabricated_evidence_claim,
    check_pre_finish_gate,
    format_live_hud_footer,
    format_wall_clock_footer,
    is_greenfield_build,
    missing_prompt_deliverables,
    prefinish_gate_enabled,
    run_fresh_verifier,
    should_run_fresh_audit,
)
from darkwing.providers import (
    HarmonizedAnthropicClient,
    HarmonizedCodexAppServerClient,
    HarmonizedOpenAIClient,
    build_harmonized_client,
    get_provider_spec,
)
from darkwing.runtime.adaptive_thinking import (
    apply_adaptive_thinking_kwargs,
    build_auxiliary_thinking_kwargs,
    is_glimmer_model,
    is_llamacpp_model,
    is_qwen4_model,
    step_down_effort,
)
from darkwing.runtime.local_qwen import QWEN_ALIAS, QWEN4_PREFIX_TARGET
from darkwing.runtime.hybrid_router import (
    HybridRouteDecision,
    decide_hybrid_route,
    hybrid_router_enabled,
    local_only_enforced,
    local_primary_available,
    luna_request_history,
    prepare_luna_kwargs,
)
from darkwing.runtime.llamacpp_guard import (
    detect_local_context_length,
    is_dead_loopback_connection_error,
    is_loopback_listening,
    measure_exact_local_context,
    parse_loopback_base,
    wait_for_slot_idle,
)
from darkwing.runtime.stream_resilience import (
    canonicalize_messages_for_kv,
    canonicalize_tools,
    detect_reasoning_loop,
    extract_available_reply_tokens,
    is_context_overflow_error,
    rescue_leaked_xml_tool_calls,
    sanitize_utf8_text,
    strata_prefix_length,
    tail_from_parts,
)
from darkwing.tools.command_guard import ApprovalCallback
from darkwing.tools.delegate_tool import DelegationManager
from darkwing.tools.file_ops import patch_receipt_sink
from darkwing.tools.patch_publication import prepared_write_journal
from darkwing.tools.registry import ALL_TOOL_SCHEMAS, DEFAULT_DEFERRED, ToolRegistry, unwrap_deferred_tool_call
from darkwing.tools.terminal_tool import TerminalManager, _default_interactive_detach_s, reactive_wakeup_enabled
from darkwing.tools.todo_tool import TodoTracker, last_checklist_receipt
from darkwing.tools.turn_undo import TurnUndoManager

_READ_ONLY_TOOLS = frozenset({"read_file", "search_files", "read_archive", "tool_search", "view_image"})
_WRITE_TOOLS = frozenset({"write_file", "patch"})


def _bench_event(stage: str, **counts: int) -> None:
    """Opt-in timing only. Never send the model prompt, replies, arguments or tool output."""
    if not env_flag("DARKWING_BENCH_PROGRESS", False):
        return
    try:
        # Emit one short line to stderr, leaving headless stdout machine-readable.
        fields = " ".join(f"{key}={value}" for key, value in counts.items())
        print(f"[dw-bench] t={time.monotonic():.2f} stage={stage} {fields}".rstrip(),
              file=sys.stderr, flush=True)
    except (OSError, ValueError):
        pass  # A closed stderr should not change the outcome of a run.


class _ReasoningLoopAbort(RuntimeError):
    """Raised internally when real-time SSE loop-guard aborts runaway reasoning repetition."""


class _UserSteerInterrupt(RuntimeError):
    """Raised internally when the user submits a live redirect while the model is still reasoning."""


def _format_exploration_nudge(no_write_streak: int) -> str:
    """Short KV-cache-safe tail nudge after long read/analysis streaks with zero file edits."""
    return (
        f"\n[exploration_nudge: {no_write_streak} consecutive tool calls with 0 file writes in this turn. "
        "If you already have enough verified evidence, transition to writing deliverables or presenting your final answer now; "
        "if this is purely a research/inspection question, ignore this note and continue cleanly.]"
    )


def encode_image_data_url(image_path: str | Path) -> str:
    """Encode a local image file as a base64 ``data:image/...`` URI for native multimodal LLMs."""
    p = Path(image_path).expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")
    mime, _ = mimetypes.guess_type(str(p))
    if not mime or not mime.startswith("image/"):
        mime = "image/png"
    b64 = base64.b64encode(p.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def build_user_content(text: str, image_paths: Optional[list[str | Path]] = None) -> Any:
    if not image_paths:
        return text
    parts: list[dict[str, Any]] = []
    for img in image_paths:
        parts.append({"type": "image_url", "image_url": {"url": encode_image_data_url(img)}})
    parts.append({"type": "text", "text": text or "Describe this image."})
    return parts


def _prune_superseded_web_inspect_images(messages: list[dict[str, Any]]) -> int:
    """Replace older ``web_inspect`` base64 screenshot payloads with compact text placeholders.

    Keeps user-pasted screenshots and ``view_image`` reference images intact while
    preventing repeated ``web_inspect`` calls from accumulating 10+ full-res PNGs in KV context.
    """
    pruned = 0
    for idx, msg in enumerate(messages):
        if not isinstance(msg, dict) or msg.get("role") != "user":
            continue
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        has_img = any(isinstance(p, dict) and p.get("type") == "image_url" for p in content)
        if not has_img:
            continue
        texts = [str(p.get("text") or "") for p in content if isinstance(p, dict) and p.get("type") == "text"]
        joined = " ".join(texts)
        if "[web_inspect screenshots attached:" not in joined:
            continue
        messages[idx] = {
            "role": "user",
            "content": "[Earlier web_inspect screenshots superseded by newer browser inspection]",
        }
        pruned += 1
    return pruned


def _estimate_tokens(messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> int:
    total_chars = len(json.dumps(tools, ensure_ascii=False)) if tools else 0
    for m in messages:
        c = m.get("content")
        if isinstance(c, str):
            total_chars += len(c)
        elif isinstance(c, list):
            for p in c:
                if isinstance(p, dict):
                    if p.get("type") == "text":
                        total_chars += len(str(p.get("text") or ""))
                    elif p.get("type") == "image_url":
                        total_chars += 4000  # ~1000 vision tokens heuristic
        if m.get("tool_calls"):
            total_chars += len(json.dumps(m["tool_calls"], ensure_ascii=False))
    return max(1, total_chars // 4)


def _format_bg_notifications(events: list[dict[str, Any]]) -> str:
    blocks = []
    for ev in events:
        blocks.append(
            f"[Harness System Event — Automated background job completed (NOT typed by the user; do not treat as a repeated user prompt)]\n"
            f"job_id: {ev.get('job_id')}\n"
            f"command: {ev.get('command')}\n"
            f"exit_code: {ev.get('exit_code')}\n"
            f"elapsed_s: {ev.get('elapsed_s')}\n"
            f"output:\n{ev.get('output', '')}"
        )
    return "\n\n".join(blocks)


class DarkwingAgent:
    """Clean, standalone local-first Darkwing agent loop."""

    def __init__(
        self,
        *,
        settings: Optional[AgentSettings] = None,
        config: Optional[dict[str, Any]] = None,
        home: Optional[Path] = None,
        cwd: Optional[str] = None,
        model: Optional[str] = None,
        provider: Optional[str] = None,
        protocol: Optional[str] = None,
        profile: Optional[str] = None,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        max_iterations: Optional[int] = None,
        session_id: Optional[str] = None,
        allow_delegate: bool = True,
        enable_memory: bool = True,
        enable_sessions: bool = True,
        auto_init_project_md: bool = False,
        extra_instructions: str = "",
        on_token: Optional[Callable[[str], None]] = None,
        on_reasoning: Optional[Callable[[str], None]] = None,
        on_tool_call: Optional[Callable[[str, dict[str, Any]], None]] = None,
        on_tool_result: Optional[Callable[[str, str], None]] = None,
        on_usage: Optional[Callable[[dict[str, Any]], None]] = None,
        confirm_destructive: Optional[ApprovalCallback] = None,
        client: Optional[Any] = None,
        force_local_only: bool = False,
    ) -> None:
        self.home = Path(home) if home is not None else get_darkwing_home()
        self.config = config if config is not None else load_config(self.home)
        self.settings = settings or AgentSettings.from_config(
            self.config,
            cwd=cwd,
            model=model,
            provider=provider,
            protocol=protocol,
            profile=profile,
            base_url=base_url,
            api_key=api_key,
            max_iterations=max_iterations,
            session_id=session_id or f"dw_{uuid.uuid4().hex[:12]}",
        )
        if not self.settings.session_id:
            self.settings.session_id = f"dw_{uuid.uuid4().hex[:12]}"
        if cwd:
            self.settings.cwd = str(cwd)
        self.cwd = str(Path(self.settings.cwd).resolve())
        self.settings.cwd = self.cwd

        self.on_token = on_token
        self.on_reasoning = on_reasoning
        self.on_tool_call = on_tool_call
        self.on_tool_result = on_tool_result
        self.on_usage = on_usage
        self.extra_instructions = extra_instructions
        self._confirm_destructive = confirm_destructive

        self._client = client or build_harmonized_client(
            provider=self.settings.provider,
            base_url=self.settings.base_url,
            api_key=self.settings.api_key,
            api_key_env=self.settings.api_key_env,
            profile_name=self.settings.profile,
            model=self.settings.model,
            protocol=self.settings.protocol,
            cwd=self.cwd,
            approval_callback=self._confirm_destructive,
            timeout=_build_http_timeout(),
            openai_cls=OpenAI,
        )
        self._force_local_only: bool = bool(force_local_only)
        self._luna_clients: dict[tuple[str, str], OpenAI] = {}
        self._luna_batches: dict[str, set[tuple[str, ...]]] = {}

        # Per-session stores & managers
        self.archive_store = (
            EpochArchiveStore(default_archive_path(self.home, self.settings.session_id))
            if epoch_archive_enabled()
            else None
        )
        mem_cfg = self.config.get("memory") or {}
        self.memory_store = (
            MemoryStore(
                home=self.home,
                memory_char_limit=int(mem_cfg.get("memory_char_limit") or 2400),
                user_char_limit=int(mem_cfg.get("user_char_limit") or 1400),
            )
            if (enable_memory and mem_cfg.get("enabled", True))
            else None
        )
        self.session_store = SessionStore(self.home / "sessions.sqlite3") if enable_sessions else None
        self._recover_tool_intent = env_flag("DARKWING_EXPERIMENTAL_TOOL_RECOVERY")
        feat_cfg = self.config.get("features") or {}
        if not any(
            os.environ.get(k, "").strip()
            for k in ("DARKWING_PERMISSIONS", "DARKWING_AUTO_APPROVE", "DARKWING_COMMAND_GUARD")
        ):
            cfg_perm = str(feat_cfg.get("permissions_mode") or "").strip().lower()
            if cfg_perm and cfg_perm != "ask":
                from darkwing.tools.command_guard import normalize_permission_mode, set_permission_mode

                if normalize_permission_mode(cfg_perm):
                    set_permission_mode(cfg_perm)
        mmu_enabled = env_flag("DARKWING_MMU_PAGING", bool(feat_cfg.get("mmu_paging", True)))
        _default_mmu_log_limit = (
            10000
            if (int(self.settings.context_length or 0) >= 100000 and is_qwen4_model(self.settings.model))
            else 2800
        )
        _mmu_log_limit = int(os.environ.get("DARKWING_MMU_LOG_PAGE_LIMIT", str(_default_mmu_log_limit)) or _default_mmu_log_limit)
        self.mmu: Optional[SQLiteMMUStore] = (
            SQLiteMMUStore(
                session_db_path=(self.home / "archives" / f"mmu_{self.settings.session_id}.sqlite3") if enable_sessions else None,
                scar_db_path=(self.home / "memories" / "scar_tissue.sqlite3") if enable_memory else None,
                log_page_limit=_mmu_log_limit,
            )
            if mmu_enabled
            else None
        )
        self._detected_local_ctx: Optional[int] = None
        self._last_actual_prompt_tokens: int = 0
        self._cancel_event = threading.Event()
        self._bg_detach_requested = threading.Event()
        self._user_backgrounded_turn = False
        self._in_bg_reactive_wait = False
        self._active_stream: Any = None
        self.undo_mgr = TurnUndoManager(savepoint_rollback=bool(feat_cfg.get("savepoint_rollback", True)))
        self.terminal_mgr = TerminalManager(
            self.cwd,
            session_id=self.settings.session_id,
            archive_store=self.archive_store,
            confirm_destructive=confirm_destructive,
            cancel_event=self._cancel_event,
        )

        def _child_factory(**kw: Any) -> "DarkwingAgent":
            return DarkwingAgent(
                config=self.config,
                home=self.home,
                cwd=kw.get("cwd", self.cwd),
                model=kw.get("model", self.settings.model),
                provider=kw.get("provider", self.settings.provider),
                protocol=kw.get("protocol", self.settings.protocol),
                profile=kw.get("profile", self.settings.profile),
                base_url=kw.get("base_url", self.settings.base_url),
                api_key=kw.get("api_key", self.settings.api_key),
                max_iterations=kw.get("max_iterations", 50),
                allow_delegate=False,
                enable_memory=False,
                enable_sessions=False,
                force_local_only=bool(kw.get("force_local_only", False)) or self._force_local_only,
            )

        self.delegation_mgr = (
            DelegationManager(
                cwd=self.cwd,
                primary_model=self.settings.model,
                primary_base_url=self.settings.base_url,
                agent_factory=_child_factory,
                undo_mgr=self.undo_mgr,
            )
            if allow_delegate
            else None
        )

        def _run_forensic(
            *,
            files: list[str],
            symptom_or_log: str = "",
            log_file: str = "",
            mode: str = "crash",
            host_dir: str = "",
        ) -> str:
            return forensic_audit_tool(
                client=self._client,
                model=self.settings.model,
                cwd=self.cwd,
                files=files,
                symptom_or_log=symptom_or_log,
                log_file=log_file,
                mode=mode,
                host_dir=host_dir,
            )

        def _run_rlm_subquery(*, prompt: str, text: str = "", max_tokens: int = 1024) -> str:
            """Stateless non-thinking auxiliary sub-call for RLM map/extract inside code_mode."""
            user_body = f"{prompt}\n\n<data>\n{text}\n</data>" if text else prompt
            req: dict[str, Any] = {
                "model": self.settings.model,
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "You are a concise, factual data-extraction sub-call invoked from Python code. "
                            "Answer ONLY based on the provided data slice with no filler."
                        ),
                    },
                    {"role": "user", "content": user_body},
                ],
                "temperature": 0.1,
                "max_tokens": max(64, min(int(max_tokens or 1024), 4096)),
            }
            eb = build_auxiliary_thinking_kwargs(
                self.settings.model,
                enable_thinking=False,
                effort="off",
                reasoning_budget=0,
            )
            if eb:
                req["extra_body"] = eb
            resp = self._client.chat.completions.create(**req)
            if resp and getattr(resp, "choices", None):
                return str(resp.choices[0].message.content or "").strip()
            return ""

        deferred_cfg = self.config.get("deferred_tools")
        deferred_set = set(deferred_cfg) if isinstance(deferred_cfg, list) else set(DEFAULT_DEFERRED)
        self.registry = ToolRegistry(
            cwd=self.cwd,
            terminal_mgr=self.terminal_mgr,
            archive_store=self.archive_store,
            memory_store=self.memory_store,
            undo_mgr=self.undo_mgr,
            delegation_mgr=self.delegation_mgr,
            deferred_names=deferred_set,
            allow_delegate=allow_delegate,
            home=self.home,
            on_skill_saved=self.reload_skills,
            mmu=self.mmu,
            forensic_runner=_run_forensic,
            llm_query_fn=_run_rlm_subquery,
            transcript_getter=self._get_transcript_snapshot,
        )
        if self.mmu is not None:
            self.mmu.hydrate_blobs_into(self.registry.code_kernel._ns)

        self.skills = discover_skills(self.home)
        self.project_context: ProjectContextResult = ensure_project_darkwing_md(
            self.cwd,
            auto_create=auto_init_project_md,
        )
        self.system_prompt = self._build_system_prompt()
        self.messages: list[dict[str, Any]] = []
        self._bind_checklist()
        self._session_epoch: int = 0
        self._resume_pending = False
        self._session_revision: int = 0
        self._session_base_len: int = 0
        self._turn_counter = 0
        self._last_turn_tracker: Optional[TurnEvidenceTracker] = None
        self._open_pages: set[str] = set()
        self._last_user_prompt: str = ""
        self._last_reply: str = ""
        self._tainted_local_only: bool = False
        self._session_compactions: int = 0
        self._verbatim_turns: list[dict[str, Any]] = []

    def _record_verbatim_turn(self, role: str, text: str) -> None:
        clean = (text or "").strip()
        if not clean:
            return
        self._verbatim_turns.append({
            "turn": self._verbatim_turns[-1]["turn"] + 1 if self._verbatim_turns else 1,
            "clipped": len(clean) > 8000,
            "role": role,
            "text": clean[:8000],
        })
        if len(self._verbatim_turns) > 500:
            self._verbatim_turns = self._verbatim_turns[-500:]

    def _hydrate_verbatim_from_messages(self, msgs: list[dict[str, Any]]) -> None:
        self._verbatim_turns = []
        compacted_markers = 0
        for idx, m in enumerate(msgs):
            if not isinstance(m, dict) or m.get("role") not in ("user", "assistant"):
                continue
            if m.get("tool_calls") or is_rejected_draft(msgs, idx):
                continue
            txt = history_text(m)
            if m["role"] == "user" and txt.startswith(COMPACTION_HEADERS):
                compacted_markers += 1
                continue
            if txt:
                self._record_verbatim_turn(m["role"], txt)
        self._session_compactions = compacted_markers

    def _get_transcript_snapshot(self) -> tuple[list[dict[str, Any]], int]:
        return list(self._verbatim_turns), int(self._session_compactions)

    def switch_backend(
        self,
        *,
        base_url: str,
        model: str,
        provider: Optional[str] = None,
        protocol: Optional[str] = None,
        api_key: Optional[str] = None,
        api_key_env: Optional[str] = None,
        profile: Optional[str] = None,
        context_length: Optional[int] = None,
        max_output_tokens: Optional[int] = None,
        supports_vision: Optional[bool] = None,
        thinking_effort: Optional[str] = None,
    ) -> dict[str, Any]:
        """Hot-switch the active local or cloud backend via the provider harmonization layer."""
        spec = get_provider_spec(provider, base_url=base_url, model=model)
        # Keep the current backend usable if constructing the replacement fails.
        candidate = replace(self.settings)
        candidate.provider = spec.id
        candidate.protocol = (protocol or spec.protocol or "openai").strip().lower()
        candidate.base_url = str(base_url or spec.default_base_url).rstrip("/")
        candidate.model = str(model)
        if api_key is not None:
            candidate.api_key = str(api_key)
        if api_key_env is not None:
            candidate.api_key_env = str(api_key_env)
        if profile is not None:
            candidate.profile = str(profile)
        if context_length and int(context_length) > 0:
            candidate.context_length = int(context_length)
        if max_output_tokens is not None and int(max_output_tokens) >= 0:
            candidate.max_output_tokens = int(max_output_tokens)
        if supports_vision is not None:
            candidate.supports_vision = bool(supports_vision)
        if thinking_effort:
            candidate.thinking_effort = str(thinking_effort)
            candidate.enable_thinking = candidate.thinking_effort in ("low", "medium", "high", "xhigh", "max")
        if (candidate.base_url, candidate.provider) != (self.settings.base_url, self.settings.provider):
            candidate.api_key = api_key or ""
            candidate.api_key_env = api_key_env or ""
            candidate.profile = profile or ""
        new_client = build_harmonized_client(
            provider=candidate.provider,
            base_url=candidate.base_url,
            api_key=candidate.api_key,
            api_key_env=candidate.api_key_env,
            profile_name=candidate.profile,
            model=candidate.model,
            protocol=candidate.protocol,
            cwd=self.cwd,
            approval_callback=self._confirm_destructive,
            timeout=_build_http_timeout(),
            openai_cls=OpenAI,
        )
        old_client = self._client
        self.settings = candidate
        self._client = new_client
        self._detected_local_ctx = None
        self._last_actual_prompt_tokens = 0
        self._luna_batches.clear()
        if old_client is not new_client and callable(getattr(old_client, "close", None)):
            try:
                old_client.close()
            except Exception:
                pass
        if getattr(self, "registry", None) is not None:
            self.registry.supports_vision = bool(self.settings.supports_vision)
        if self.delegation_mgr is not None:
            self.delegation_mgr.primary_model = self.settings.model
            self.delegation_mgr.primary_base_url = self.settings.base_url
        return {
            "provider": self.settings.provider,
            "protocol": self.settings.protocol,
            "profile": self.settings.profile,
            "base_url": self.settings.base_url,
            "model": self.settings.model,
            "context_length": int(self.settings.context_length),
            "max_output_tokens": int(self.settings.max_output_tokens),
            "supports_vision": bool(self.settings.supports_vision),
        }

    def distill_skill(
        self,
        *,
        save: bool = True,
        skills_root: Optional[Path] = None,
    ) -> dict[str, Any]:
        """Distill the current session's compact MMU trace into a reusable SKILL.md."""
        policy_error = self._primary_policy_error(self._requires_local(self.messages))
        if policy_error:
            return {"ok": False, "error": policy_error}
        res = distill_session_skill(
            client=self._client,
            model=self.settings.model,
            messages=self.messages,
            mmu=self.mmu,
            cwd=self.cwd,
            skills_root=skills_root,
            save=save,
        )
        if res.get("ok") and save:
            try:
                self.reload_skills()
            except Exception:
                pass
        return res

    def _build_system_prompt(self, *, include_tools: bool = True) -> str:
        return build_system_prompt(
            cwd=self.cwd,
            memory_store=self.memory_store,
            skills=self.skills,
            project_context_block=format_project_context_block(self.project_context),
            deferred_tools_summary=self.registry.deferred_summary() if include_tools else "",
            include_tools=include_tools,
            extra_instructions=self.extra_instructions,
        )

    def _primary_request_messages(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if (self.settings.model != QWEN_ALIAS or hybrid_router_enabled() or parse_loopback_base(self.settings.base_url) is None
                or not messages or messages[0].get("role") != "system"
                or messages[0].get("content") != self.system_prompt):
            return messages
        return [{**messages[0], "content": qwen_handoff_prompt(self.system_prompt)}, *messages[1:]]

    def cancel(self) -> None:
        """Signal the active turn to abort IMMEDIATELY (closes live HTTP stream + kills active shell cmd)."""
        self._cancel_event.set()
        st = self._active_stream
        if st is not None and hasattr(st, "close"):
            try:
                st.close()
            except Exception:
                pass

    def request_background_active(self) -> str:
        """Move an active foreground command or blocking wait to the background (Ctrl+B) without killing it."""
        if self._in_bg_reactive_wait:
            self._bg_detach_requested.set()
            self.terminal_mgr.notify_waiters()
            return "bg_wait"
        return self.terminal_mgr.request_background_active()

    def init_project_md(self, *, force: bool = False) -> ProjectContextResult:
        """Create or refresh ``DARKWING.md`` in the project root and reload the frozen system prompt."""
        self.project_context = ensure_project_darkwing_md(
            self.cwd,
            auto_create=True,
            force_recreate=force,
        )
        self.system_prompt = self._build_system_prompt()
        return self.project_context

    def _get_luna_client(self, base_url: str, api_key: str) -> OpenAI:
        key = (base_url, api_key)
        cli = self._luna_clients.get(key)
        if cli is None:
            cli = OpenAI(base_url=base_url, api_key=api_key, timeout=_build_http_timeout(), max_retries=0)
            self._luna_clients[key] = cli
        return cli

    def _bind_workspace_cwd(self, new_cwd: str) -> None:
        """Rebind agent & all workspace-scoped tools/clients to `new_cwd` (e.g., when resuming a session from another repo)."""
        resolved = str(Path(new_cwd).resolve())
        self.cwd = resolved
        self.settings.cwd = resolved
        self.registry.cwd = resolved
        self.registry.code_kernel.cwd = resolved
        if self.delegation_mgr is not None:
            self.delegation_mgr.cwd = resolved
        rebind_fn = getattr(self._client, "rebind_workspace", None)
        if callable(rebind_fn):
            rebind_fn(resolved)
        self.project_context = ensure_project_darkwing_md(self.cwd, auto_create=False)
        self.system_prompt = self._build_system_prompt()

    def _switch_archive_store(self, session_id: str) -> None:
        """Bind EpochArchiveStore to the active session so archives never leak across /new or /resume."""
        if self.archive_store is not None:
            self.archive_store = EpochArchiveStore(default_archive_path(self.home, session_id))
            self.registry.archive_store = self.archive_store
            self.registry.code_kernel.archive_store = self.archive_store
        self.terminal_mgr.bind_session(session_id, self.cwd, self.archive_store)

    def _bind_checklist(self) -> None:
        store = self.session_store
        sid = self.settings.session_id
        self.registry.todo_tracker = TodoTracker(functools.partial(store.checklist_items, sid) if store else None)
        if store and self.messages:
            legacy = last_checklist_receipt(self.messages)
            if legacy is not None:
                store.seed_checklist(sid, legacy)

    def _reset_turn_context(self) -> None:
        self._resume_pending = False
        self._open_pages = set()
        self._last_turn_tracker = None
        self.registry.repair_tracker = None
        self._last_user_prompt = ""
        self._last_reply = ""
        self._tainted_local_only = self._history_contains_local_only_memory(self.messages)
        self.registry.active_user_prompt = ""
        self.registry.force_local_only = self._requires_local(self.messages)
        self.undo_mgr.reset()
        self.registry.code_kernel._reset_ns()
        self._bind_checklist()

    def reset_conversation(self) -> None:
        self.cancel()
        self._cancel_event = threading.Event()
        self.terminal_mgr.cancel_event = self._cancel_event
        reset_thread_fn = getattr(self._client, "reset_thread", None)
        if callable(reset_thread_fn):
            reset_thread_fn()
        self._luna_batches.clear()
        self._session_epoch += 1
        # Rebind to a brand-new list (never .clear() in place) so any unwinding prior turn stays isolated!
        self.messages = []
        self.settings.session_id = f"dw_{uuid.uuid4().hex[:12]}"
        self._session_revision = 0
        self._session_base_len = 0
        self._session_compactions = 0
        self._verbatim_turns = []
        self._reset_turn_context()
        self._switch_archive_store(self.settings.session_id)
        if self.mmu is not None:
            if self.session_store is not None:
                self.mmu.switch_session_db(self.home / "archives" / f"mmu_{self.settings.session_id}.sqlite3")
            else:
                self.mmu.reset_session()
            self.mmu.hydrate_blobs_into(self.registry.code_kernel._ns)
        self._last_actual_prompt_tokens = 0
        if self.memory_store is not None:
            self.memory_store.load_from_disk()
            self.memory_store.capture_system_prompt_snapshot()
        self.project_context = ensure_project_darkwing_md(self.cwd, auto_create=False)
        self.system_prompt = self._build_system_prompt()

    def load_session(self, session_id: str) -> bool:
        if self.session_store is None:
            return False
        if self._recover_tool_intent:
            archive_path = default_archive_path(self.home, session_id) if self.archive_store is not None else None
            self.session_store.recover_interrupted(session_id, archive_path=archive_path)
        open_pages: set[str] = set()
        msgs, rev, saved_cwd = self.session_store.load_snapshot(session_id, open_pages=open_pages)
        if not msgs:
            return False
        saved_cwd = saved_cwd.strip()
        if saved_cwd:
            if not Path(saved_cwd).is_dir():
                return False
        self.cancel()
        self._cancel_event = threading.Event()
        self.terminal_mgr.cancel_event = self._cancel_event
        reset_thread_fn = getattr(self._client, "reset_thread", None)
        if callable(reset_thread_fn):
            reset_thread_fn()
        self._session_epoch += 1
        self.settings.session_id = session_id
        self._luna_batches.clear()
        self.messages = msgs
        self._session_revision = rev
        self._session_base_len = len(self.messages)
        self._hydrate_verbatim_from_messages(self.messages)
        self._reset_turn_context()
        self._open_pages = open_pages
        if saved_cwd:
            self._bind_workspace_cwd(saved_cwd)
        self._switch_archive_store(session_id)
        if self.mmu is not None:
            self.mmu.switch_session_db(self.home / "archives" / f"mmu_{session_id}.sqlite3")
            self.mmu.hydrate_blobs_into(self.registry.code_kernel._ns)
        self._last_actual_prompt_tokens = 0
        from darkwing.core.sessions import latest_exchange
        self._last_user_prompt, self._last_reply = latest_exchange(self.messages)
        self._resume_pending = True
        return True

    def _auto_verify_active(self) -> bool:
        env_raw = os.environ.get("DARKWING_AUTO_VERIFY")
        if env_raw is not None and env_raw.strip() != "":
            return auto_verify_enabled()
        feats = self.config.get("features") or {}
        return bool(feats.get("auto_verify", False))

    def _host_provenance_active(self) -> bool:
        env_raw = os.environ.get("DARKWING_HOST_PROVENANCE")
        if env_raw is not None and env_raw.strip() != "":
            return env_flag("DARKWING_HOST_PROVENANCE", True)
        feats = self.config.get("features") or {}
        return bool(feats.get("host_provenance", True))

    def reload_skills(self) -> list:
        """Re-scan SKILL.md directories and refresh the system prompt."""
        self.skills = discover_skills(self.home)
        self.system_prompt = self._build_system_prompt()
        return self.skills

    @staticmethod
    def _receipt_has_local_only_memory(result_str: str) -> bool:
        if not result_str or "local_only" not in result_str:
            return False
        data = decode_tool_receipt(result_str)
        if not isinstance(data, dict):
            return False
        if data.get("local_only") is True:
            return True
        results = data.get("results")
        if isinstance(results, list):
            return any(isinstance(item, dict) and item.get("local_only") is True for item in results)
        return False

    @classmethod
    def _history_contains_local_only_memory(cls, messages: list[dict[str, Any]]) -> bool:
        for msg in messages:
            if not isinstance(msg, dict) or msg.get("role") != "tool":
                continue
            content = msg.get("content")
            if isinstance(content, str) and cls._receipt_has_local_only_memory(content):
                return True
        return False

    def _requires_local(self, messages: list[dict[str, Any]], user_message: str = "") -> bool:
        return (
            self._force_local_only
            or self._tainted_local_only
            or self._history_contains_local_only_memory(messages)
            or local_only_enforced(
                user_message, *(m.get("content") for m in messages if isinstance(m, dict) and m.get("role") == "user")
            )
        )

    def _primary_policy_error(self, requires_local: bool) -> str:
        if requires_local and not local_primary_available(self.settings.model, self.settings.base_url):
            return "This conversation requires local inference. Select a local model to continue."
        return ""

    def verify_last_turn(self, target_files: Optional[list[str]] = None) -> dict[str, Any]:
        """Run a fresh-context independent bug & rubric auditor against the last turn's real evidence."""
        if not self._last_user_prompt and not target_files:
            return {"verdict": "SKIP", "passed": True, "report": "No turn has run yet."}
        policy_error = self._primary_policy_error(self._requires_local(self.messages, self._last_user_prompt))
        if policy_error:
            return {"verdict": "ERROR", "passed": False, "report": policy_error}
        return run_fresh_verifier(
            client=self._client,
            model=self.settings.model,
            base_url=self.settings.base_url,
            cwd=self.cwd,
            user_prompt=self._last_user_prompt or "Audit these modified code files for real bugs.",
            assistant_reply=self._last_reply,
            tracker=self._last_turn_tracker,
            undo_mgr=self.undo_mgr,
            target_files=target_files,
        )

    def compress_now(self) -> dict[str, Any]:
        policy_error = self._primary_policy_error(self._requires_local(self.messages))
        if policy_error:
            return {"compacted": False, "removed_count": 0, "summary_chars": 0, "error": policy_error}
        comp_cfg = self.config.get("compression") or {}
        mmu_snap = self.mmu.compile_world_state(self._last_user_prompt) if self.mmu is not None else ""
        strat_line = self._last_turn_tracker.strategy_summary_line() if self._last_turn_tracker is not None else ""
        res = compact_conversation(
            self.messages,
            client=self._client,
            model=self.settings.model,
            base_url=self.settings.base_url,
            protect_tail=int(comp_cfg.get("protect_tail_messages") or 6),
            mmu_snapshot=mmu_snap,
            strategy_context=strat_line,
            archive_store=self.archive_store if self._recover_tool_intent else None,
        )
        if res.compacted:
            self.messages = res.messages
            self._session_compactions += 1
        out = {
            "compacted": res.compacted,
            "removed_count": res.removed_count,
            "summary_chars": res.summary_chars,
        }
        if res.error:
            out["error"] = res.error
        return out

    def _apply_context_hygiene(
        self,
        tools: list[dict[str, Any]],
        stats: dict[str, Any],
        *,
        messages: Optional[list[dict[str, Any]]] = None,
        system_prompt: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        """Keep KV cache hot via SQLite MMU (when active), else micro-compact/epoch-archive, then hybrid compact."""
        msgs = self.messages if messages is None else messages
        if self.mmu is None:
            mc = micro_compact_superseded_reads(msgs)
            if mc.compacted_count > 0:
                msgs[:] = mc.messages
                stats["micro_compactions"] += mc.compacted_count

            if self.archive_store is not None:
                ep = pack_aged_tool_results(msgs, self.archive_store)
                if ep.archived_count > 0:
                    msgs[:] = ep.messages
                    stats["epoch_archives"] += ep.archived_count

        comp_cfg = self.config.get("compression") or {}
        if not comp_cfg.get("enabled", True):
            return msgs
        threshold_pct = float(comp_cfg.get("threshold_percent") or 0.72)

        full_msgs = self._primary_request_messages([{"role": "system", "content": system_prompt or self.system_prompt}, *msgs])
        exact = None
        if env_flag("DARKWING_EXACT_LOCAL_ADMISSION", True) and parse_loopback_base(self.settings.base_url) is not None:
            exact = measure_exact_local_context(
                self.settings.base_url,
                full_msgs,
                tools=tools,
                api_key=self.settings.api_key,
            )
        if exact is not None:
            ctx_limit = min(exact.n_ctx, int(self.settings.context_length or exact.n_ctx))
            used_tokens = exact.prompt_tokens
        else:
            if self._detected_local_ctx is None and parse_loopback_base(self.settings.base_url) is not None:
                detected = detect_local_context_length(
                    self.settings.base_url,
                    api_key=self.settings.api_key,
                )
                self._detected_local_ctx = int(detected) if detected else 0
            cfg_ctx = int(self.settings.context_length or 131072)
            ctx_limit = min(cfg_ctx, self._detected_local_ctx) if self._detected_local_ctx else cfg_ctx
            est_all = _estimate_tokens(full_msgs, tools)
            tail_est = _estimate_tokens(msgs[-2:], []) if len(msgs) >= 2 else 0
            used_tokens = max(est_all, self._last_actual_prompt_tokens + tail_est)

        if used_tokens >= int(ctx_limit * threshold_pct):
            protect_tail = int(comp_cfg.get("protect_tail_messages") or 6)
            # Stage 1 (<1ms, 0 LLM calls, zero hallucination): lossless observation masking before LLM summarization
            if env_flag("DARKWING_OBSERVATION_MASKING", default=True):
                masked = mask_aged_observations(
                    msgs,
                    archive_store=self.archive_store,
                    protect_tail=protect_tail,
                )
                if masked.compacted_count > 0:
                    msgs[:] = masked.messages
                    self._last_actual_prompt_tokens = 0
                    stats["observation_masks"] = stats.get("observation_masks", 0) + masked.compacted_count
                    re_msgs = self._primary_request_messages([{"role": "system", "content": system_prompt or self.system_prompt}, *msgs])
                    if exact is not None:
                        re_exact = measure_exact_local_context(
                            self.settings.base_url,
                            re_msgs,
                            tools=tools,
                            api_key=self.settings.api_key,
                        )
                        used_tokens = (
                            re_exact.prompt_tokens
                            if re_exact is not None
                            else max(0, used_tokens - (masked.chars_reclaimed // 4))
                        )
                    else:
                        used_tokens = _estimate_tokens(re_msgs, tools)
            if used_tokens >= int(ctx_limit * threshold_pct):
                mmu_snap = self.mmu.compile_world_state(self._last_user_prompt) if self.mmu is not None else ""
                strat_line = self._last_turn_tracker.strategy_summary_line() if self._last_turn_tracker is not None else ""
                res = compact_conversation(
                    msgs,
                    client=self._client,
                    model=self.settings.model,
                    base_url=self.settings.base_url,
                    protect_tail=protect_tail,
                    mmu_snapshot=mmu_snap,
                    strategy_context=strat_line,
                    archive_store=self.archive_store if self._recover_tool_intent else None,
                )
                if res.api_calls:
                    stats["api_calls"] += res.api_calls
                    stats["prompt_tokens"] += res.prompt_tokens
                    stats["completion_tokens"] += res.completion_tokens
                    stats["cached_tokens"] += res.cached_tokens
                    stats["fresh_input_tokens"] += max(0, res.prompt_tokens - res.cached_tokens)
                if res.compacted:
                    msgs[:] = res.messages
                    self._last_actual_prompt_tokens = 0
                    stats["compactions"] += 1
                    self._session_compactions += 1
                    if self._last_turn_tracker is not None:
                        self._last_turn_tracker.session_compactions = self._session_compactions
        return msgs

    def _call_model(
        self,
        *,
        full_messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        iteration: int,
        user_text: str,
        force_local_only: bool = False,
        max_tokens_override: Optional[int] = None,
        allow_reasoning_loop_guard: bool = True,
        pinned_effort: Optional[str] = None,
        effort_sink: Optional[list[str]] = None,
        recovery_effort_override: Optional[str] = None,
        anti_rut: int | bool = 0,
        has_queued_message: Optional[Callable[[], bool]] = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        _non_llama_providers = frozenset({
            "custom", "custom-openai", "custom-anthropic",
            "openai", "anthropic", "openrouter", "deepseek", "gemini", "xai", "groq", "codex",
        })
        prov_id = str(self.settings.provider or "").strip().lower()
        is_local_llama = (
            prov_id not in _non_llama_providers
            and parse_loopback_base(self.settings.base_url) is not None
            and is_llamacpp_model(self.settings.model)
        )
        is_qwen4 = is_qwen4_model(self.settings.model)
        is_glimmer = is_glimmer_model(self.settings.model)
        raw_max_out = self.settings.max_output_tokens
        effective_max_tokens: Optional[int] = (
            int(max_tokens_override)
            if (max_tokens_override is not None and int(max_tokens_override) > 0)
            else (int(raw_max_out) if (raw_max_out is not None and int(raw_max_out) > 0) else None)
        )
        api_kwargs: dict[str, Any] = {
            "model": self.settings.model,
            "messages": full_messages,
        }
        if tools:
            api_kwargs.update(tools=canonicalize_tools(tools), tool_choice="auto")
        if effective_max_tokens is not None:
            api_kwargs["max_tokens"] = effective_max_tokens
        if is_local_llama and not is_qwen4 and not is_glimmer:
            # Balanced Qwen 3.8 anti-repetition sampling (llama.cpp); Qwen4 & Glimmer use official settings below.
            api_kwargs["temperature"] = 0.6
            api_kwargs["top_p"] = 0.9
            api_kwargs["presence_penalty"] = 0.1
        if self.settings.extra_body:
            api_kwargs["extra_body"] = dict(self.settings.extra_body)
        if is_local_llama and not is_qwen4 and not is_glimmer:
            eb = dict(api_kwargs.get("extra_body") or {})
            eb.setdefault("dry_multiplier", 0.2)
            eb.setdefault("dry_base", 1.75)
            eb.setdefault("dry_allowed_length", 4)
            api_kwargs["extra_body"] = eb

        thinking_decision = apply_adaptive_thinking_kwargs(
            api_kwargs,
            full_messages,
            base_url=self.settings.base_url if is_local_llama else "https://openai-compat.proxy/v1",
            iteration=iteration,
            base_enabled=self.settings.enable_thinking,
            effort_mode=self.settings.thinking_effort,
            pinned_effort=pinned_effort,
            has_tools=bool(tools),
            recovery_effort_override=recovery_effort_override,
        )
        if effort_sink is not None and thinking_decision.reasoning_effort and recovery_effort_override is None:
            if not effort_sink or effort_sink[-1] != thinking_decision.reasoning_effort:
                effort_sink.append(thinking_decision.reasoning_effort)
        if is_local_llama and is_qwen4:
            # Empirically tuned Qwen4-35B-A3B sampling (FAST54 5-point sweep on Strata):
            # - Thinking ON (low/high/xhigh): temp=0.3, top_p=0.90, top_k=20, presence_penalty=0.0
            #   (Pareto winner: 76.0% macro vs 65.4% at HF-card 1.0, 18/18 ARC, 4/5 HE+, -19% wall)
            # - Thinking OFF (off/fast_lane): temp=0.7, top_p=0.80, top_k=20, presence_penalty=1.5
            eb = dict(api_kwargs.get("extra_body") or {})
            eb.setdefault("top_k", 20)
            if thinking_decision.enable_thinking:
                # KindlingAI Qwen4-35B-A3B anti-loop escape hatch: min_p=0.0 prevents pruning the token that exits a loop.
                eb.setdefault("min_p", 0.0)
            api_kwargs["extra_body"] = eb
            anti_rut_lvl = int(anti_rut) if not isinstance(anti_rut, bool) else (1 if anti_rut else 0)
            if thinking_decision.enable_thinking:
                est_prompt_tokens = max(self._last_actual_prompt_tokens, _estimate_tokens(full_messages, tools))
                if anti_rut_lvl >= 2:
                    # Strike-2 escape hatch (0.001s KV-checkpoint reuse on Seppia): KindlingAI 0/48-loop settings.
                    api_kwargs["temperature"] = 1.0
                    api_kwargs["top_p"] = 0.95
                    api_kwargs["presence_penalty"] = 1.2 if est_prompt_tokens >= 100000 else 1.0
                elif anti_rut_lvl == 1:
                    # Break out of deterministic repetition ruts after a loop abort or stuck-tool warning.
                    api_kwargs["temperature"] = 1.0 if est_prompt_tokens >= 100000 else 0.6
                    api_kwargs["top_p"] = 0.95
                    api_kwargs["presence_penalty"] = 1.0 if est_prompt_tokens >= 100000 else 0.6
                elif est_prompt_tokens >= 100000:
                    # Empirically proven on live 150K-186K Qwen4 sessions: temp=0.3/0.6 loop repeatedly above 100K
                    # while KindlingAI's temp=1.0, top_p=0.95, min_p=0.0 exits cleanly at 305-355 tok/s.
                    api_kwargs["temperature"] = 1.0
                    api_kwargs["top_p"] = 0.95
                    api_kwargs["presence_penalty"] = 0.6
                else:
                    api_kwargs["temperature"] = 0.3
                    api_kwargs["top_p"] = 0.90
                    if est_prompt_tokens >= 32768:
                        # Suppress long-context self-doubt rumination loops without hurting short-context Pareto speed.
                        api_kwargs["presence_penalty"] = 0.25
            else:
                api_kwargs["temperature"] = 0.7
                api_kwargs["top_p"] = 0.80
                api_kwargs["presence_penalty"] = 1.5
        elif is_local_llama and is_glimmer:
            # Official Meta Muse Glimmer 1.5 30B sampling recommendations (temp=1.0, top_p=0.95, top_k=64).
            eb = dict(api_kwargs.get("extra_body") or {})
            eb.setdefault("top_k", 64)
            api_kwargs["extra_body"] = eb
            api_kwargs["temperature"] = 1.0
            api_kwargs["top_p"] = 0.95
            anti_rut_lvl = int(anti_rut) if not isinstance(anti_rut, bool) else (1 if anti_rut else 0)
            if anti_rut_lvl >= 2:
                api_kwargs["presence_penalty"] = 0.8
            elif anti_rut_lvl == 1:
                api_kwargs["presence_penalty"] = 0.4
        if self.settings.temperature is not None:
            api_kwargs["temperature"] = float(self.settings.temperature)
        raw_min_p = (os.environ.get("DARKWING_MIN_P") or "").strip()
        if raw_min_p:
            try:
                mp = float(raw_min_p)
                if 0.0 <= mp <= 1.0:
                    eb = dict(api_kwargs.get("extra_body") or {})
                    eb["min_p"] = mp
                    api_kwargs["extra_body"] = eb
            except ValueError:
                pass

        # Strictly opt-in hybrid Luna route check (enforces inherited/turn local-only unconditionally!)
        if self._force_local_only or force_local_only:
            route = HybridRouteDecision(target="local", reason="local_only_enforced")
        else:
            route = decide_hybrid_route(
                primary_model=self.settings.model,
                primary_base_url=self.settings.base_url,
                messages=full_messages,
                user_message=user_text,
                iteration=iteration,
            )
        local_api_kwargs = dict(api_kwargs)
        active_client = self._client
        active_base_url = self.settings.base_url
        if route.target == "luna" and route.base_url and route.api_key:
            active_client = self._get_luna_client(route.base_url, route.api_key)
            active_base_url = route.base_url
            api_kwargs = prepare_luna_kwargs(api_kwargs, route, session_id=self.settings.session_id)

        native_batches = None
        if api_kwargs["model"] == "gpt-6-luna" and parse_loopback_base(active_base_url) is not None:
            native_batches = self._luna_batches.setdefault(active_base_url, set())
            try:
                history = luna_request_history(full_messages, native_batches)
            except ValueError:
                if route.target != "luna":
                    raise
                # Opportunistic hybrid offload saw an incomplete/malformed foreign tool batch: stay on local primary!
                native_batches = None
                active_client = self._client
                active_base_url = self.settings.base_url
                api_kwargs = local_api_kwargs
            else:
                if history and history[0].get("role") == "system" and history[0].get("content") == self.system_prompt:
                    history[0] = {**history[0], "content": luna_handoff_prompt(self.system_prompt)}
                api_kwargs["messages"] = history

        endpoint = parse_loopback_base(active_base_url) if active_client is self._client else None
        if endpoint is not None:
            if native_batches is None:
                api_kwargs["messages"] = self._primary_request_messages(full_messages)
            if is_local_llama and is_qwen4 and (self.settings.model, endpoint[1]) == QWEN4_PREFIX_TARGET:
                if (len(full_messages) > 1 and full_messages[0].get("role") == "system"
                        and "strata_prefix" not in api_kwargs["extra_body"]):
                    document = os.environ.get("DARKWING_STRATA_PREFIX", "").strip().lower() == "document"
                    if document or env_flag("DARKWING_STRATA_PREFIX", default=True):
                        count = strata_prefix_length(api_kwargs["messages"]) if document else 1
                        api_kwargs["extra_body"]["strata_prefix"] = {"messages": count}
                # Strata already reserves answer room at >=1024 tokens. Intervene
                # only below that floor or on a temporary recovery / anti-rut attempt.
                cap = effective_max_tokens
                if (thinking_decision.enable_thinking and cap and cap > 1 and (cap < 1024 or recovery_effort_override or anti_rut)
                        and not any(k in api_kwargs["extra_body"] for k in ("thinking_token_budget", "thinking_budget", "thinking_budget_tokens"))):
                    _ar_lvl = int(anti_rut) if not isinstance(anti_rut, bool) else (1 if anti_rut else 0)
                    _rb_cap = 1024 if _ar_lvl >= 2 else (2048 if _ar_lvl == 1 else 4096)
                    api_kwargs["extra_body"]["reasoning_budget_tokens"] = min(_rb_cap, cap // 2)
            if is_loopback_listening(active_base_url, timeout=0.25) is False:
                raise RuntimeError(
                    f"Local LLM endpoint {active_base_url} is not listening (connection refused). "
                    "Run `/setup` or `/models` to select a running local server (Ollama, LM Studio, llama.cpp, Strata, or `/qwen load`) "
                    "or connect Claude / GPT / Codex, and retry."
                )
            if is_local_llama:
                wait_for_slot_idle(active_base_url, api_key=self.settings.api_key, timeout=8.0)

        stream_mode = self.on_token is not None or self.on_reasoning is not None
        if stream_mode:
            api_kwargs["stream"] = True
            api_kwargs["stream_options"] = {"include_usage": True}

        if isinstance(active_client, (HarmonizedOpenAIClient, HarmonizedAnthropicClient, HarmonizedCodexAppServerClient)):
            eff = str(recovery_effort_override or self.settings.thinking_effort or "auto")
            if eff == "auto" and thinking_decision.reasoning_effort:
                eff = thinking_decision.reasoning_effort
            api_kwargs["_thinking_effort"] = eff

        if isinstance(api_kwargs.get("messages"), list):
            api_kwargs["messages"] = canonicalize_messages_for_kv(api_kwargs["messages"])

        _bench_event("request", iteration=iteration, stream=int(stream_mode))
        try:
            if not stream_mode:
                resp = active_client.chat.completions.create(**api_kwargs)
                choice_wrap = resp.choices[0]
                if getattr(choice_wrap, "finish_reason", None) == "interrupted":
                    self._cancel_event.set()
                choice = choice_wrap.message
                msg_dict: dict[str, Any] = {"role": "assistant", "content": choice.content or ""}
                r_txt = getattr(choice, "reasoning_content", None) or getattr(choice, "reasoning", None)
                if r_txt:
                    msg_dict["reasoning_content"] = str(r_txt)
                    if self.on_reasoning is not None:
                        self.on_reasoning(str(r_txt))
                if getattr(choice, "tool_calls", None):
                    msg_dict["tool_calls"] = [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.function.name,
                                "arguments": tc.function.arguments or "{}",
                            },
                        }
                        for tc in choice.tool_calls
                    ]
                    if native_batches is not None:
                        native_batches.add(tuple(tc.id for tc in choice.tool_calls))
                usage = getattr(resp, "usage", None)
                usage_dict: dict[str, Any] = _extract_usage(usage)
                usage_dict["finish_reason"] = getattr(choice_wrap, "finish_reason", None)
                return msg_dict, usage_dict

            # Streaming path for responsive interactive CLI
            cancel_event = self._cancel_event
            stream = active_client.chat.completions.create(**api_kwargs)
            self._active_stream = stream
            monitor_stream = env_flag("DARKWING_BENCH_PROGRESS", False)
            next_progress = 0.0
            chunk_count = 0
            _bench_event("stream_open", iteration=iteration)
            content_parts: list[str] = []
            reasoning_parts: list[str] = []
            tc_acc: dict[int, dict[str, Any]] = {}
            usage_obj = None
            stream_finish_reason: Optional[str] = None
            cancelled_mid_stream = False
            loop_aborted = False
            steered_mid_stream = False
            stream_first_tok_ts = 0.0
            stream_last_tok_ts = 0.0
            reas_chars = 0
            last_loop_check = 0
            loop_guard_on = allow_reasoning_loop_guard and env_flag("DARKWING_REASONING_LOOP_GUARD", True)
            # Don't stream an unsupported completion before the evidence gate
            # has reviewed it. Tool activity and reasoning still stream live.
            tracker = self._last_turn_tracker
            hold_reply = bool(tracker and (
                tracker.strict_evidence or tracker.reply_constraint or tracker.reply_gap() or tracker.pages.findings
            ))
            try:
                for chunk in stream:
                    if cancel_event.is_set():
                        cancelled_mid_stream = True
                        break
                    if getattr(chunk, "usage", None) is not None:
                        usage_obj = chunk.usage
                    if not getattr(chunk, "choices", None):
                        continue
                    c_finish = getattr(chunk.choices[0], "finish_reason", None)
                    if c_finish:
                        stream_finish_reason = str(c_finish)
                    if c_finish == "interrupted":
                        cancel_event.set()
                    delta = chunk.choices[0].delta
                    rtok = getattr(delta, "reasoning_content", None) or getattr(delta, "reasoning", None)
                    tok = getattr(delta, "content", None)
                    incoming_tcs = getattr(delta, "tool_calls", None) or []
                    if rtok or tok or incoming_tcs:
                        now_tok = time.monotonic()
                        if stream_first_tok_ts <= 0.0:
                            stream_first_tok_ts = now_tok
                        stream_last_tok_ts = now_tok
                        if monitor_stream:
                            chunk_count += 1
                            if now_tok >= next_progress:
                                _bench_event("stream_active", iteration=iteration, chunks=chunk_count)
                                next_progress = now_tok + 5.0
                    if rtok:
                        reasoning_parts.append(rtok)
                        reas_chars += len(rtok)
                        if self.on_reasoning is not None:
                            self.on_reasoning(rtok)
                        if (
                            loop_guard_on
                            and not content_parts
                            and not tc_acc
                            and not tok
                            and not incoming_tcs
                            and (reas_chars >= 320 or (reas_chars >= 384 and "=" in rtok))
                            and (reas_chars - last_loop_check >= 192)
                        ):
                            last_loop_check = reas_chars
                            if detect_reasoning_loop(tail_from_parts(reasoning_parts, 9000)):
                                loop_aborted = True
                                break
                    if tok:
                        content_parts.append(tok)
                        if self.on_token is not None and not hold_reply:
                            self.on_token(tok)
                    for tc in incoming_tcs:
                        idx = int(getattr(tc, "index", 0) or 0)
                        if idx not in tc_acc:
                            tc_acc[idx] = {"id": "", "name": [], "arguments": []}
                        slot = tc_acc[idx]
                        if getattr(tc, "id", None):
                            slot["id"] = tc.id
                        fn = getattr(tc, "function", None)
                        if fn is not None:
                            if getattr(fn, "name", None):
                                slot["name"].append(fn.name)
                            if getattr(fn, "arguments", None):
                                slot["arguments"].append(fn.arguments)
                    # Cooperative mid-reasoning steering: only interrupt while the model is purely
                    # inside <think> (zero visible answer tokens and zero tool calls started).
                    if (
                        has_queued_message is not None
                        and bool(reasoning_parts)
                        and not content_parts
                        and not tc_acc
                        and not tok
                        and not incoming_tcs
                        and not c_finish
                        and not cancel_event.is_set()
                        and has_queued_message()
                    ):
                        steered_mid_stream = True
                        break
            except Exception:
                if cancel_event.is_set():
                    cancelled_mid_stream = True
                else:
                    raise
            finally:
                self._active_stream = None
                if hasattr(stream, "close"):
                    try:
                        stream.close()
                    except Exception:
                        pass

            if steered_mid_stream and not cancel_event.is_set():
                raise _UserSteerInterrupt("user steered mid-reasoning")

            if loop_aborted:
                raise _ReasoningLoopAbort("runaway reasoning repetition detected mid-stream")

            msg_dict = {"role": "assistant", "content": sanitize_utf8_text("".join(content_parts))}
            if reasoning_parts:
                msg_dict["reasoning_content"] = sanitize_utf8_text("".join(reasoning_parts))
            # Never emit half-streamed tool_calls on mid-stream cancel (protects message history integrity!)
            if tc_acc and not cancelled_mid_stream and not cancel_event.is_set():
                msg_dict["tool_calls"] = [
                    {"id": slot["id"], "type": "function", "function": {
                        "name": sanitize_utf8_text("".join(slot["name"])),
                        "arguments": sanitize_utf8_text("".join(slot["arguments"])),
                    }}
                    for _, slot in sorted(tc_acc.items())
                ]
                if native_batches is not None:
                    native_batches.add(tuple(tc["id"] for tc in msg_dict["tool_calls"]))
            stream_usage: dict[str, Any] = _extract_usage(usage_obj)
            stream_usage["finish_reason"] = stream_finish_reason
            stream_usage["held_reply"] = hold_reply
            if stream_first_tok_ts > 0.0 and stream_last_tok_ts > stream_first_tok_ts:
                stream_usage["decode_s"] = round(stream_last_tok_ts - stream_first_tok_ts, 4)
            return msg_dict, stream_usage
        except Exception as exc:
            if is_dead_loopback_connection_error(active_base_url, exc):
                raise RuntimeError(
                    f"Local LLM endpoint {active_base_url} is not listening (connection refused). "
                    "Run `/setup` or `/models` to select a running local server (Ollama, LM Studio, llama.cpp, Strata, or `/qwen load`) "
                    "or connect Claude / GPT / Codex, and retry."
                ) from exc
            raise

    def run(
        self,
        user_message: str,
        *,
        image_paths: Optional[list[str | Path]] = None,
        max_iterations: Optional[int] = None,
        trajectory_out: Optional[str | Path] = None,
        wall_budget_s: Optional[float] = None,
        pop_queued_message: Optional[Callable[[], Optional[tuple[str, list[str]]]]] = None,
        has_queued_message: Optional[Callable[[], bool]] = None,
        on_steer_injected: Optional[Callable[[str, int], None]] = None,
        on_bg_wait: Optional[Callable[[list[dict[str, Any]]], None]] = None,
    ) -> dict[str, Any]:
        """Run one user turn to completion (including multi-step tool loops & reactive wakeups)."""
        t0 = time.monotonic()
        self._cancel_event.clear()
        # Bind this turn strictly to the session & message list that started it (prevents /api/new mid-turn races!)
        turn_session_id = self.settings.session_id
        turn_cwd = self.cwd
        pending_turn_id = None
        turn_epoch = self._session_epoch
        turn_expected_rev = self._session_revision
        turn_base_len = self._session_base_len
        turn_msgs = self.messages
        previous_cancelled = bool(turn_msgs and turn_msgs[-1].get("role") == "assistant"
                                  and str(turn_msgs[-1].get("content") or "").endswith("[Cancelled by user]"))
        turn_local_only = self._requires_local(turn_msgs, user_message)
        self.registry.active_user_prompt = user_message
        self.registry.force_local_only = turn_local_only
        # Privacy boundary: local-only digests may ONLY be retrieved on a verified local primary (never Luna bridge or cloud).
        is_loopback_primary = parse_loopback_base(self.settings.base_url) is not None
        is_real_local_primary = local_primary_available(self.settings.model, self.settings.base_url)
        self.registry.allow_local_only_memory = bool(
            turn_local_only or (is_real_local_primary and not hybrid_router_enabled())
        )
        if self.mmu is not None:
            self.mmu.set_local_only(turn_local_only)
            self.mmu.set_workspace_cwd(turn_cwd)
        self.registry.supports_vision = bool(self.settings.supports_vision)
        self._turn_counter += 1
        self.undo_mgr.begin_turn(f"turn-{self._turn_counter}", label=user_message[:100])

        spec_first_active = (
            env_flag(
                "DARKWING_SPEC_FIRST",
                bool((self.config.get("features") or {}).get("spec_first", True)),
            )
            and is_greenfield_build(self.cwd, user_message)
        )
        tracker = TurnEvidenceTracker(
            cwd=self.cwd,
            user_prompt=user_message,
            session_compactions=self._session_compactions,
        )
        tracker.pages.prior = self._open_pages.copy()
        tracker.strict_evidence = prefinish_gate_enabled() and env_flag("DARKWING_STRICT_EVIDENCE", False)
        # Freeze references before the question itself can supply a purported earlier quote.
        prior_turns = tuple(self._verbatim_turns) if tracker.strict_evidence else ()
        self._record_verbatim_turn("user", user_message)
        adaptive_tools = (
            env_flag("DARKWING_INLINE_ANSWERS", False) and is_loopback_primary
            and is_qwen4_model(self.settings.model) and not hybrid_router_enabled()
        )
        scope = None
        if adaptive_tools and not turn_msgs and not image_paths and not spec_first_active:
            from darkwing.core.capabilities import AnswerScope
            scope = AnswerScope.select(tracker)
        inline_prompt = self._build_system_prompt(include_tools=False) if scope else None
        effective_user_msg = (user_message + SPEC_FIRST_PROTOCOL_BLOCK) if spec_first_active else user_message
        if inline_prompt is None and len(turn_msgs) == 0 and env_flag("DARKWING_AMBIENT_REPO_MAP", True):
            repo_map = build_ambient_repo_map(self.cwd)
            if repo_map:
                effective_user_msg += repo_map
        content = build_user_content(effective_user_msg, image_paths=image_paths)
        turn_msgs.append({"role": "user", "content": content})

        tools = scope.schemas(self.registry) if scope else self.registry.active_schemas()
        verifying = False
        raw_limit = max_iterations if max_iterations is not None else self.settings.max_iterations
        limit_iters = int(raw_limit) if raw_limit is not None else 0  # 0 = unlimited
        tracker.previous_cancelled = previous_cancelled
        self._last_turn_tracker = tracker
        self.registry.repair_tracker = tracker
        self._last_user_prompt = user_message
        stats: dict[str, Any] = {
            "api_calls": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "cached_tokens": 0,
            "fresh_input_tokens": 0,
            "llm_decode_s": 0.0,
            "llm_decode_tokens": 0,
            "compactions": 0,
            "micro_compactions": 0,
            "epoch_archives": 0,
            "prefinish_gate_triggered": False,
            "provenance_warnings_emitted": 0,
            "provenance_auto_audit_fired": False,
            "savepoint_rollbacks": 0,
            "spec_first_active": spec_first_active,
            "loop_guards_triggered": 0,
            "reasoning_loop_aborts": 0,
            "starvation_recoveries": 0,
            "transient_retries": 0,
            "context_clamps": 0,
            "exploration_nudges": 0,
            "strategy_checkpoints_emitted": 0,
            "cancelled": False,
            "max_iterations_reached": False,
            "tools_used": [],
            "effort_route": [],
        }

        final_response = ""
        last_turn_text = ""
        error_msg: Optional[str] = None
        last_prompt_tokens = 0
        last_cached_tokens = 0
        consecutive_loop_guards = 0
        clean_after_loop = 0
        empty_thought_recoveries = 0
        audit_strikes = 0
        provenance_audit_fired = False
        max_audit_strikes = max(1, int(os.environ.get("DARKWING_MAX_AUDIT_STRIKES", "3") or 3))
        explore_nudge_step = max(0, int(os.environ.get("DARKWING_EXPLORATION_NUDGE", "28") or 0))
        no_write_streak = 0
        next_explore_nudge_at = explore_nudge_step
        landing_gear_fired = False
        try:
            eff_wall_budget_s = (
                float(wall_budget_s)
                if wall_budget_s is not None
                else float(os.environ.get("DARKWING_WALL_BUDGET_S", "0") or 0)
            )
        except (TypeError, ValueError):
            eff_wall_budget_s = 0.0
        traj_checkpoint_path = Path(trajectory_out).expanduser() if trajectory_out else None
        wait_credits = 0
        max_wait_credits = max(20, limit_iters // 2) if limit_iters > 0 else 0

        def _flush_trajectory_checkpoint() -> None:
            if traj_checkpoint_path is None:
                return
            try:
                snapshot = dict(stats, session_id=turn_session_id, messages=turn_msgs,
                                elapsed_s=round(time.monotonic() - t0, 2))
                write_trajectory(traj_checkpoint_path, self.settings, snapshot, "in_progress")
            except OSError as exc:
                stats["checkpoint_error"] = str(exc)
        turn_pinned_effort: Optional[str] = None
        effort_sink: list[str] = stats["effort_route"]
        next_recovery_effort: Optional[str] = None
        transient_waits = _TRANSIENT_RETRY_WAITS if env_flag("DARKWING_TRANSIENT_RETRIES", True) else ()

        def _drain_steered_messages() -> int:
            nonlocal scope, inline_prompt, tools, turn_local_only, consecutive_loop_guards
            if pop_queued_message is None or self._cancel_event.is_set() or self._session_epoch != turn_epoch:
                return 0
            injected = 0
            while True:
                queued_item = pop_queued_message()
                if not queued_item:
                    break
                q_text, q_imgs = queued_item
                q_text = (q_text or "").strip()
                q_imgs = list(q_imgs or [])
                if not q_text and not q_imgs:
                    continue
                steer_text = q_text or "Inspect the newly attached image."
                turn_msgs.append({
                    "role": "user",
                    "content": build_user_content(steer_text, image_paths=q_imgs or None),
                })
                injected += 1
                stats["steered_messages"] = int(stats.get("steered_messages") or 0) + 1
                tracker.steer(steer_text)
                self._record_verbatim_turn("user", steer_text)
                if scope:
                    scope = inline_prompt = None
                    tools = self.registry.active_schemas()
                self._last_user_prompt = self.registry.active_user_prompt = tracker.user_prompt
                if not turn_local_only and self._requires_local([], steer_text):
                    turn_local_only = self.registry.force_local_only = True
                    if policy_error := self._primary_policy_error(True):
                        raise ValueError(policy_error)
                    self.registry.allow_local_only_memory = True
                    if self.mmu is not None:
                        self.mmu.set_local_only(True)
                consecutive_loop_guards = 0
                if on_steer_injected is not None:
                    on_steer_injected(steer_text, len(q_imgs))
            return injected

        effective_has_queued = (
            has_queued_message
            if (has_queued_message is not None and pop_queued_message is not None)
            else None
        )
        self._user_backgrounded_turn = False
        self._in_bg_reactive_wait = False
        self._bg_detach_requested.clear()
        self.terminal_mgr.set_interactive_mode(
            user_wake_fn=effective_has_queued,
            interactive_detach_s=_default_interactive_detach_s() if pop_queued_message is not None else None,
        )
        try:
            policy_error = self._primary_policy_error(turn_local_only)
            if policy_error:
                raise ValueError(policy_error)
            iteration = 0
            while limit_iters <= 0 or iteration < limit_iters:
                iteration += 1
                if self._cancel_event.is_set() or self._session_epoch != turn_epoch:
                    stats["cancelled"] = True
                    final_response = "[Cancelled by user]"
                    break

                # Drain any already-finished background notifications before next LLM call
                ready_bg = self.terminal_mgr.drain_notifications(turn_session_id)
                if ready_bg:
                    turn_msgs.append({"role": "user", "content": _format_bg_notifications(ready_bg)})

                _bench_event("context", iteration=iteration)
                if inline_prompt is not None:
                    self._apply_context_hygiene(tools, stats, messages=turn_msgs, system_prompt=inline_prompt)
                else:
                    self._apply_context_hygiene(tools, stats, messages=turn_msgs)
                _sanitize_history_tool_calls(turn_msgs)
                full_messages = [{"role": "system", "content": inline_prompt or self.system_prompt}, *turn_msgs]
                if self._resume_pending and self._session_epoch == turn_epoch:
                    self._resume_pending = False
                    try:
                        recall = relevant_read(turn_msgs, user_message, archive_store=self.archive_store, mmu=self.mmu)
                    except (OSError, sqlite3.Error):
                        recall = None
                    if recall:
                        index, excerpt = recall
                        # Leave the persisted transcript, user prompt and live verification untouched.
                        source = turn_msgs[index]
                        full_messages[index + 1] = {**source, "content": source["content"] + "\n" + excerpt}

                assistant_msg = None
                usage: dict[str, Any] = {"prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0}
                clamped_max_tokens: Optional[int] = None
                reasoning_loop_retries = 0
                ephemeral_nudge: Optional[dict[str, Any]] = None
                call_recovery_effort = next_recovery_effort
                transient_attempt = 0
                parse_retry = 0

                def _rebuild_full_messages() -> list[dict[str, Any]]:
                    msgs_out = [{"role": "system", "content": inline_prompt or self.system_prompt}, *turn_msgs]
                    if ephemeral_nudge is not None:
                        msgs_out.append(ephemeral_nudge)
                    return msgs_out

                steered_restart = False
                while parse_retry < 5:
                    try:
                        call_kw: dict[str, Any] = {
                            "full_messages": full_messages,
                            "tools": tools,
                            "iteration": iteration,
                            "user_text": tracker.user_prompt,
                            "force_local_only": turn_local_only,
                            "max_tokens_override": clamped_max_tokens,
                            "allow_reasoning_loop_guard": True,
                            "pinned_effort": turn_pinned_effort,
                            "effort_sink": effort_sink,
                            "recovery_effort_override": call_recovery_effort,
                        }
                        if effective_has_queued is not None:
                            call_kw["has_queued_message"] = effective_has_queued
                        if reasoning_loop_retries >= 2:
                            call_kw["anti_rut"] = 2
                        elif reasoning_loop_retries == 1 or consecutive_loop_guards > 0:
                            call_kw["anti_rut"] = 1
                        _bench_event("model_start", iteration=iteration, retry=parse_retry)
                        assistant_msg, usage = self._call_model(**call_kw)
                        _bench_event("model_return", iteration=iteration)
                        if effort_sink:
                            turn_pinned_effort = effort_sink[-1]
                        break
                    except _UserSteerInterrupt:
                        if self._cancel_event.is_set() or self._session_epoch != turn_epoch:
                            stats["cancelled"] = True
                            final_response = "[Cancelled by user]"
                            break
                        if _drain_steered_messages() > 0:
                            steered_restart = True
                            iteration = max(0, iteration - 1)
                            break
                        parse_retry += 1
                        continue
                    except Exception as exc:
                        _bench_event("call_interrupted", iteration=iteration)
                        if isinstance(exc, _ReasoningLoopAbort):
                            stats["reasoning_loop_aborts"] += 1
                            stats["api_calls"] += 1
                        exc_str = str(exc)
                        cur_cap = int(clamped_max_tokens or self.settings.max_output_tokens or 4096)
                        est_prompt_tok = max(self._last_actual_prompt_tokens, _estimate_tokens(full_messages, tools))
                        q4_high_ctx = is_qwen4_model(self.settings.model) and est_prompt_tok >= 16384
                        decision = decide_turn_recovery(
                            exc,
                            cancelled=self._cancel_event.is_set(),
                            session_switched=self._session_epoch != turn_epoch,
                            parse_retry=parse_retry,
                            max_parse_retries=4 if q4_high_ctx else 2,
                            reasoning_loop_retries=reasoning_loop_retries,
                            max_reasoning_loop_retries=3 if q4_high_ctx else 1,
                            transient_attempt=transient_attempt,
                            transient_waits=transient_waits,
                            has_image_parts=_messages_have_image_parts(turn_msgs),
                            avail_reply_tokens=extract_available_reply_tokens(exc_str) if is_context_overflow_error(exc_str) else None,
                            current_max_tokens=cur_cap,
                        )
                        if decision.action == "stop_cancelled":
                            break
                        if decision.action == "retry_reasoning_loop":
                            reasoning_loop_retries += 1
                            parse_retry += 1
                            cur_eff = (
                                call_recovery_effort
                                or (effort_sink[-1] if effort_sink else None)
                                or turn_pinned_effort
                                or self.settings.thinking_effort
                            )
                            clamped_max_tokens = min(cur_cap, 4096)
                            # On large local Qwen4 contexts (>=16K tok), keep full_messages and recall excerpts
                            # byte-for-byte identical so Seppia/Strata reuse the parked GDN/KV checkpoint (~0.001s):
                            # - Strike 1-2: escalate anti_rut sampling (0.6/0.6 -> 1.0/1.0/min_p=0) at same effort.
                            # - Strike 3: force reasoning_effort="off" (<think>\n\n</think>\n = 3-token KV extend)
                            #   to guarantee escape from Qwen4 </think>-collapse traps without crashing the turn!
                            if q4_high_ctx:
                                if reasoning_loop_retries >= 3:
                                    call_recovery_effort = "off"
                                elif cur_eff and cur_eff != "auto":
                                    call_recovery_effort = cur_eff
                                continue
                            call_recovery_effort = step_down_effort(
                                cur_eff,
                                strike=1,
                                qwen4=is_qwen4_model(self.settings.model),
                            )
                            # Keep the retry nudge ephemeral so failed loop prompts never pollute persisted session history.
                            ephemeral_nudge = {
                                "role": "user",
                                "content": (
                                    "[system_nudge: Your previous reasoning stream entered a repetition loop and was "
                                    "aborted early. Skip repetitive re-checking and emit your next concrete tool call "
                                    "or concise final answer immediately.]"
                                ),
                            }
                            full_messages = _rebuild_full_messages()
                            continue
                        if decision.action == "clamp_max_tokens" and decision.clamped_max_tokens is not None:
                            parse_retry += 1
                            clamped_max_tokens = decision.clamped_max_tokens
                            stats["context_clamps"] += 1
                            continue
                        if decision.action == "compact_and_retry":
                            parse_retry += 1
                            mmu_snap = self.mmu.compile_world_state(self._last_user_prompt) if self.mmu is not None else ""
                            strat_line = tracker.strategy_summary_line()
                            cres = compact_conversation(
                                turn_msgs,
                                client=self._client,
                                model=self.settings.model,
                                base_url=self.settings.base_url,
                                protect_tail=4,
                                mmu_snapshot=mmu_snap,
                                strategy_context=strat_line,
                                allow_deterministic_fallback=True,
                                archive_store=self.archive_store if self._recover_tool_intent else None,
                            )
                            if cres.api_calls:
                                stats["api_calls"] += cres.api_calls
                                stats["prompt_tokens"] += cres.prompt_tokens
                                stats["completion_tokens"] += cres.completion_tokens
                                stats["cached_tokens"] += cres.cached_tokens
                                stats["fresh_input_tokens"] += max(0, cres.prompt_tokens - cres.cached_tokens)
                            if cres.compacted:
                                turn_msgs[:] = cres.messages
                                self._last_actual_prompt_tokens = 0
                                clamped_max_tokens = None
                                stats["compactions"] += 1
                                self._session_compactions += 1
                                tracker.session_compactions = self._session_compactions
                                full_messages = _rebuild_full_messages()
                                continue
                            raise
                        if decision.action == "strip_vision_and_retry":
                            if _strip_image_parts(turn_msgs):
                                parse_retry += 1
                                self.settings.supports_vision = False
                                self.registry.supports_vision = False
                                full_messages = _rebuild_full_messages()
                                continue
                            raise
                        if decision.action == "retry_tool_json" and inline_prompt is None:
                            parse_retry += 1
                            recovery_note = (
                                "[System recovery: your previous tool call JSON was malformed or truncated due to repetition. "
                                "Keep tool arguments short and valid JSON — for multi-line Python scripts or long regexes, "
                                "write a `.py` file with `write_file` and execute `python script.py` instead of inline `python -c`.]"
                            )
                            turn_msgs.append({"role": "user", "content": recovery_note})
                            full_messages = _rebuild_full_messages()
                            continue
                        if decision.action == "retry_transient":
                            base_wait = decision.wait_s
                            transient_attempt += 1
                            stats["transient_retries"] += 1
                            jittered = max(0.05, base_wait * random.uniform(0.85, 1.15))
                            if self._cancel_event.wait(jittered):
                                break
                            continue
                        raise
                if steered_restart:
                    continue
                if assistant_msg is None:
                    stats["cancelled"] = True
                    final_response = "[Cancelled by user]"
                    break
                stats["api_calls"] += 1
                last_prompt_tokens = usage["prompt_tokens"]
                if last_prompt_tokens > 0 and self._session_epoch == turn_epoch:
                    self._last_actual_prompt_tokens = last_prompt_tokens
                last_cached_tokens = usage["cached_tokens"]
                stats["prompt_tokens"] += usage["prompt_tokens"]
                stats["completion_tokens"] += usage["completion_tokens"]
                stats["cached_tokens"] += usage["cached_tokens"]
                stats["fresh_input_tokens"] += max(0, usage["prompt_tokens"] - usage["cached_tokens"])
                call_decode_s = float(usage.get("decode_s") or 0.0)
                if call_decode_s > 0.05 and int(usage.get("completion_tokens") or 0) > 0:
                    stats["llm_decode_s"] = round(float(stats.get("llm_decode_s") or 0.0) + call_decode_s, 4)
                    stats["llm_decode_tokens"] = int(stats.get("llm_decode_tokens") or 0) + int(usage["completion_tokens"])
                if self.on_usage is not None and self._session_epoch == turn_epoch:
                    self.on_usage({
                        "iteration": iteration,
                        "prompt_tokens": last_prompt_tokens,
                        "cached_tokens": last_cached_tokens,
                        "completion_tokens": usage["completion_tokens"],
                        "decode_s": call_decode_s,
                        "total_decode_s": float(stats.get("llm_decode_s") or 0.0),
                        "total_decode_tokens": int(stats.get("llm_decode_tokens") or 0),
                        "context_length": int(self.settings.context_length or 131072),
                        "total_completion_tokens": stats["completion_tokens"],
                    })

                if self._session_epoch != turn_epoch:
                    # User switched to a new/different session mid-reply: keep this reply ONLY in its original session!
                    stats["cancelled"] = True
                    stats["session_switched"] = True
                    partial = "" if tracker.strict_evidence else tracker.checked_reply(str(assistant_msg.get("content") or "").strip(), complete=False)
                    if usage.get("held_reply") and partial and self.on_token is not None:
                        self.on_token(partial)
                    final_response = partial or "[Cancelled by session switch]"
                    turn_msgs.append({"role": "assistant", "content": final_response})
                    break

                if self._cancel_event.is_set():
                    stats["cancelled"] = True
                    partial = "" if tracker.strict_evidence else tracker.checked_reply(str(assistant_msg.get("content") or "").strip(), complete=False)
                    if usage.get("held_reply") and partial and self.on_token is not None:
                        self.on_token(partial)
                    final_response = (partial + "\n[Cancelled by user]").strip()
                    turn_msgs.append({"role": "assistant", "content": final_response})
                    break

                if not assistant_msg.get("tool_calls"):
                    raw_content = str(assistant_msg.get("content") or "")
                    if "<tool_call>" in raw_content.lower():
                        allowed_tool_names = {
                            str((t.get("function") or {}).get("name") or "")
                            for t in tools
                            if isinstance(t, dict)
                        }
                        cleaned_content, rescued_calls = rescue_leaked_xml_tool_calls(
                            raw_content,
                            allowed_names=allowed_tool_names or None,
                        )
                        if rescued_calls:
                            assistant_msg["content"] = cleaned_content
                            assistant_msg["tool_calls"] = rescued_calls

                _sanitize_tool_calls_in_message(assistant_msg)
                if scope:
                    scope.validate(assistant_msg, tools, self.cwd)
                turn_msgs.append(assistant_msg)
                if text := str(assistant_msg.get("content") or "").strip():
                    last_turn_text = text
                tool_calls = assistant_msg.get("tool_calls") or []

                if not tool_calls:
                    finish_reason = str(usage.get("finish_reason") or "").lower()
                    # Guard against silent empty-reply termination when reasoning exhausts max_tokens!
                    # Temporarily steps effort down (PLE-1b) so hidden thinking cannot starve the recovery turn.
                    if (
                        not str(assistant_msg.get("content") or "").strip()
                        and (assistant_msg.get("reasoning_content") or finish_reason == "length")
                        and empty_thought_recoveries < 3
                    ):
                        empty_thought_recoveries += 1
                        stats["starvation_recoveries"] += 1
                        cur_eff = call_recovery_effort or turn_pinned_effort or self.settings.thinking_effort
                        est_prompt_tok = max(self._last_actual_prompt_tokens, _estimate_tokens(full_messages, tools))
                        if (
                            is_qwen4_model(self.settings.model)
                            and est_prompt_tok >= 16384
                            and empty_thought_recoveries == 1
                            and cur_eff
                            and cur_eff != "auto"
                        ):
                            next_recovery_effort = cur_eff
                        else:
                            next_recovery_effort = step_down_effort(
                                cur_eff,
                                strike=empty_thought_recoveries,
                                qwen4=is_qwen4_model(self.settings.model),
                            )
                        turn_msgs.append({
                            "role": "user",
                            "content": (
                                "[system_nudge: Your reasoning hit the output token limit before emitting a tool call "
                                "or final answer. Keep your reasoning brief and emit your next concrete tool call "
                                "or final answer immediately now.]"
                            ),
                        })
                        continue
                    next_recovery_effort = None
                    # Reactive wakeup: if a notifying background job is still running, wait for it
                    # (never silently exit mid-job in headless runs), EXCEPT:
                    # - if the user already queued a follow-up question, wake immediately and answer it;
                    # - if the user pressed Ctrl+B in interactive mode, return to the REPL prompt while the job runs!
                    if (
                        reactive_wakeup_enabled()
                        and self.terminal_mgr.has_pending_notifying_jobs(turn_session_id)
                        and not (pop_queued_message is not None and self._user_backgrounded_turn)
                    ):
                        if effective_has_queued is not None and effective_has_queued():
                            if _drain_steered_messages() > 0:
                                iteration = max(0, iteration - 1)
                                continue
                        if on_bg_wait is not None:
                            on_bg_wait(self.terminal_mgr.list_running_jobs(turn_session_id))
                        wait_start = time.monotonic()
                        events: list[dict[str, Any]] = []
                        detached_wait = False
                        user_woke_wait = False
                        def _should_wake_bg_wait() -> bool:
                            return self._bg_detach_requested.is_set() or (
                                effective_has_queued is not None and effective_has_queued()
                            )

                        self._in_bg_reactive_wait = True
                        try:
                            while (
                                not events
                                and self.terminal_mgr.has_pending_notifying_jobs(turn_session_id)
                                and not self._cancel_event.is_set()
                                and self._session_epoch == turn_epoch
                            ):
                                if self._bg_detach_requested.is_set():
                                    self._bg_detach_requested.clear()
                                    detached_wait = True
                                    break
                                if effective_has_queued is not None and effective_has_queued():
                                    user_woke_wait = True
                                    break
                                _bench_event("waiting_for_job", iteration=iteration)
                                events = self.terminal_mgr.wait_for_next_notification(
                                    timeout=60.0,
                                    session_id=turn_session_id,
                                    should_wake=_should_wake_bg_wait,
                                )
                                if events:
                                    break
                                if self._bg_detach_requested.is_set():
                                    self._bg_detach_requested.clear()
                                    detached_wait = True
                                    break
                                if effective_has_queued is not None and effective_has_queued():
                                    user_woke_wait = True
                                    break
                                # After 120s without completion, wake the model with a live status snapshot so it can
                                # inspect progress, tune parallelism, or kill a hung job instead of spinning blind.
                                if time.monotonic() - wait_start >= 120.0:
                                    jobs_snap = self.terminal_mgr.manage_process("list")
                                    turn_msgs.append({
                                        "role": "user",
                                        "content": (
                                            "[Harness System Event — Background Job Progress Heartbeat (NOT typed by the user; still running after 120s)]\n"
                                            f"{jobs_snap}\n"
                                            "Inspect live output via process_manage(action='status', job_id=...), "
                                            "kill & retune if progress is stalled, or wait again."
                                        ),
                                    })
                                    events = [{"_heartbeat": True}]
                                    break
                        finally:
                            self._in_bg_reactive_wait = False
                        if self._cancel_event.is_set() or self._session_epoch != turn_epoch:
                            stats["cancelled"] = True
                            final_response = "[Cancelled by user]"
                            break
                        if user_woke_wait and _drain_steered_messages() > 0:
                            iteration = max(0, iteration - 1)
                            continue
                        if events:
                            if not events[0].get("_heartbeat"):
                                turn_msgs.append({"role": "user", "content": _format_bg_notifications(events)})
                            continue
                        if detached_wait:
                            self._user_backgrounded_turn = True
                            stats["background_detached_by_user"] = True
                    # Pre-finish verification gate (fires at most ONCE per turn if edits are unverified/broken)
                    if limit_iters <= 0 or iteration < limit_iters:
                        gate_nudge = check_pre_finish_gate(tracker)
                        if gate_nudge:
                            stats["prefinish_gate_triggered"] = True
                            if adaptive_tools and not scope and tracker.ready_for_verification():
                                # One request focused on gathering evidence. A failure can require more edits.
                                tools = [ALL_TOOL_SCHEMAS[name] for name in
                                         ("read_file", "search_files", "terminal", "web_inspect")]
                                verifying = True
                            turn_msgs.append({"role": "user", "content": gate_nudge})
                            continue
                    retry_allowed = limit_iters <= 0 or iteration < limit_iters
                    if tracker.strict_evidence or (retry_allowed and not scope):
                        tracker.session_compactions = self._session_compactions
                        _bench_event("evidence_check", iteration=iteration, strict=int(tracker.strict_evidence))
                        already_retried = tracker.evidence_claim_gate_fired
                        claim_nudge = check_fabricated_evidence_claim(
                            str(assistant_msg.get("content") or ""), tracker, prior_turns=prior_turns,
                        )
                        if claim_nudge:
                            stats["evidence_claim_gate_triggered"] = True
                            if retry_allowed and not already_retried:
                                _bench_event("evidence_retry", iteration=iteration)
                                turn_msgs.append({"role": "user", "content": claim_nudge})
                                continue
                            # Strict mode never spends an unbounded number of model calls.
                            _bench_event("evidence_withheld", iteration=iteration)
                            stats["evidence_claim_withheld"] = True
                            assistant_msg["content"] = (
                                "Darkwing withheld this draft because a claim about a tool, "
                                "quotation or context history could not be verified."
                            )
                            last_turn_text = assistant_msg["content"]
                    # Epistemic Auto-Trigger (Exp I): fire 1 contract audit ONLY if unresolved host-provenance warnings remain
                    if (
                        self._host_provenance_active()
                        and self.mmu is not None
                        and not provenance_audit_fired
                        and (limit_iters <= 0 or iteration < limit_iters)
                    ):
                        unresolved_prov = self.mmu.get_unresolved_provenance()
                        if unresolved_prov:
                            provenance_audit_fired = True
                            stats["provenance_auto_audit_fired"] = True
                            prov_files = list(unresolved_prov.keys())[:4]
                            prov_summary = "\n".join(
                                f"- {fp}: {w['message']}"
                                for fp, ws in unresolved_prov.items()
                                for w in ws[:3]
                            )
                            if self.on_tool_call is not None:
                                self.on_tool_call("forensic_audit", {"mode": "contract", "files": prov_files})
                            cres = run_contract_audit(
                                client=self._client,
                                model=self.settings.model,
                                cwd=self.cwd,
                                files=prov_files,
                                symptom_or_log=f"Unresolved write-time host provenance warnings:\n{prov_summary}",
                            )
                            plan_txt = str(cres.get("verified_fix_plan") or "").strip()
                            if self.on_tool_result is not None:
                                self.on_tool_result(
                                    "forensic_audit",
                                    json.dumps({
                                        "mode": "contract",
                                        "ok": cres.get("ok"),
                                        "host_files_scanned": cres.get("host_files_scanned", 0),
                                        "elapsed_s": cres.get("total_elapsed_s", 0.0),
                                    }),
                                )
                            if cres.get("ok") and plan_txt and "ALL_CONTRACTS_VERIFIED" not in plan_txt:
                                tracker.gate_fired = False
                                turn_msgs.append({
                                    "role": "user",
                                    "content": (
                                        "[Host Provenance Contract Audit — Unresolved Integration Defects Found]\n"
                                        f"{plan_txt}\n\n"
                                        "Fix every real defect above against the cited host witnesses, re-verify, and then report back."
                                    ),
                                })
                                continue
                    # Pre-finish Fresh-Context Diff Audit (Anthropic 3-strike cap: fix bugs or escalate cleanly!)
                    if (
                        self._auto_verify_active()
                        and audit_strikes < max_audit_strikes
                        and (tracker.edited_code_files or tracker.edited_files or len(tracker.terminal_runs) >= 15)
                        and (limit_iters <= 0 or iteration < limit_iters)
                        and should_run_fresh_audit(
                            cwd=self.cwd,
                            tracker=tracker,
                            undo_mgr=self.undo_mgr,
                            target_files=tracker.edited_code_files or tracker.edited_files,
                            home=self.home,
                        )
                    ):
                        audit_strikes += 1
                        candidate_reply = str(assistant_msg.get("content") or "").strip()
                        audit_targets = tracker.edited_code_files or tracker.edited_files
                        if self.on_tool_call is not None:
                            self.on_tool_call(
                                "fresh_audit",
                                {"files": ", ".join(audit_targets[-4:]) or "(shell/artifacts)", "strike": f"{audit_strikes}/{max_audit_strikes}"},
                            )
                        vres = run_fresh_verifier(
                            client=self._client,
                            model=self.settings.model,
                            base_url=self.settings.base_url,
                            cwd=self.cwd,
                            user_prompt=tracker.user_prompt,
                            assistant_reply=candidate_reply,
                            tracker=tracker,
                            undo_mgr=self.undo_mgr,
                            target_files=audit_targets,
                            home=self.home,
                        )
                        if self.on_tool_result is not None:
                            self.on_tool_result(
                                "fresh_audit",
                                json.dumps({
                                    "verdict": vres.get("verdict"),
                                    "passed": vres.get("passed"),
                                    "elapsed_s": vres.get("elapsed_s"),
                                    "matched_checks": vres.get("matched_checks", []),
                                }),
                            )
                        stats["verification"] = vres
                        stats["audit_strikes"] = audit_strikes
                        if vres.get("verdict") == "FAIL":
                            if audit_strikes < max_audit_strikes:
                                # Re-arm Pre-Finish Gate so audit-driven edits also get test-verified!
                                tracker.gate_fired = False
                                turn_msgs.append({
                                    "role": "user",
                                    "content": (
                                        f"[Fresh-Context Bug Audit — FAIL (strike {audit_strikes}/{max_audit_strikes})]\n"
                                        f"{vres.get('report', '')}\n\n"
                                        "Fix every [CRITICAL]/[BUG] issue above in your code, re-verify at runtime/tests, and then report back."
                                    ),
                                })
                                continue
                            # 3-Strike Escalation: stop spinning blindly and hand compiled evidence to the user!
                            escalation = (
                                f"\n\n---\n**[3-Strike Escalation — Needs Human Review]**\n"
                                f"Fresh-Context Bug Audit still flagged issues after {audit_strikes} rounds:\n\n"
                                f"{vres.get('report', '')}"
                            )
                            final_response = (tracker.checked_reply(candidate_reply, complete=False) + escalation).strip()
                            assistant_msg["content"] = final_response
                            break
                    final_response = tracker.checked_reply(
                        str(assistant_msg.get("content") or "").strip(), complete=finish_reason in ("", "stop"),
                    )
                    if scope and scope.mode != "answer" and not scope.observed and tracker.reply_status in {"valid", "normalized"}:
                        turn_msgs.pop()
                        need = f"a complete read of {scope.source}" if scope.source else "the requested check"
                        raise RuntimeError(f"Cannot confirm the answer without {need}.")
                    if tracker.reply_status:
                        stats["reply_check"] = tracker.reply_status
                    assistant_msg["content"] = final_response
                    if usage.get("held_reply") and self.on_token is not None:
                        self.on_token(final_response)
                    break

                if verifying:
                    tools = self.registry.active_schemas()
                    verifying = False

                # Surface any 1-sentence interim status note emitted alongside tool calls even when hold_reply is active
                if not tracker.strict_evidence and usage.get("held_reply") and self.on_token is not None and not self._cancel_event.is_set():
                    interim_txt = str(assistant_msg.get("content") or "").strip()
                    if interim_txt:
                        self.on_token(interim_txt)

                # Execute requested tool calls (parallelize pure read-only batches; pair call/result cleanly when sequential)
                prepared: list[tuple[dict[str, Any], str, Any, dict[str, Any]]] = []
                for tc in tool_calls:
                    fn = tc.get("function") or {}
                    tname = str(fn.get("name") or "")
                    raw_args = fn.get("arguments") or "{}"
                    try:
                        parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else (raw_args or {})
                    except Exception:
                        parsed_args = {}
                    prepared.append((tc, tname, raw_args, parsed_args if isinstance(parsed_args, dict) else {}))

                _bench_event("tool_batch", iteration=iteration, count=len(prepared))
                all_read_only = len(prepared) > 1 and all(tname in _READ_ONLY_TOOLS for _, tname, _, _ in prepared)
                def stopped() -> bool:
                    return self._cancel_event.is_set() or self._session_epoch != turn_epoch

                def _safe_dispatch(tool_name: str, tool_raw_args: Any) -> str:
                    try:
                        return sanitize_utf8_text(self.registry.dispatch(tool_name, tool_raw_args))
                    except Exception as exc:
                        return sanitize_utf8_text(json.dumps(
                            {"error": f"Tool `{tool_name}` failed ({type(exc).__name__}): {exc}"},
                            ensure_ascii=False,
                        ))

                def read_if_active(item):
                    return None if stopped() else _safe_dispatch(item[1], item[2])

                results_list = []
                if all_read_only and not stopped():
                    for _, tname, _, parsed_args in prepared:
                        if stopped():
                            break
                        if self.on_tool_call is not None:
                            self.on_tool_call(tname, parsed_args)
                    if not stopped():
                        with ThreadPoolExecutor(max_workers=min(4, len(prepared))) as pool:
                            results_list = list(pool.map(read_if_active, prepared))

                last_idx = len(prepared) - 1
                cancelled_mid_batch = False
                blocked_sleep_only = bool(prepared)
                empty_thought_recoveries = 0
                next_recovery_effort = None
                pending_vision_shots: list[tuple[str, str]] = []
                pending_vision_sources: set[str] = set()
                for idx, (tc, tname, raw_args, parsed_args) in enumerate(prepared):
                    if tracker.stop_reason and not stopped() and not all_read_only:
                        turn_msgs.append({
                            "role": "tool", "tool_call_id": tc.get("id"), "name": tname,
                            "content": json.dumps({"error": "Skipped after repeated unsuccessful repairs."}),
                        })
                        continue
                    if not all_read_only and not stopped() and not parsed_args.get("_corrupted_arguments"):
                        if tname == "tool_call":
                            inner_tool, tool_args = unwrap_deferred_tool_call(parsed_args)
                            inner_tool = inner_tool or tname
                        else:
                            inner_tool = tname
                            tool_args = parsed_args
                        checklist_write = inner_tool == "todo" and isinstance(tool_args, dict) and str(
                            tool_args.get("action", "")
                        ).strip().lower() in {"write", "update", "clear"}
                        if self._recover_tool_intent and self.session_store is not None and pending_turn_id is None and (
                            checklist_write or inner_tool in ("terminal", "code_mode", "patch", "write_file")
                        ):
                            intent = tracker.user_prompt
                            if turn_local_only:
                                intent = "[local-only] " + intent
                            if image_paths:
                                intent += "\n[The interrupted request also included image attachments.]"
                            pending_turn_id = self.session_store.checkpoint_intent(
                                turn_session_id, intent, inner_tool, model=self.settings.model, cwd=turn_cwd,
                            )
                        if self.on_tool_call is not None:
                            self.on_tool_call(tname, parsed_args)
                    # An observer can synchronously cancel or resume a different workspace.
                    if stopped():
                        cancelled_mid_batch = True
                        stats["cancelled"] = True
                        for offset, (rem_tc, rem_name, _, _) in enumerate(prepared[idx:], idx):
                            ran = bool(results_list) and results_list[offset] is not None
                            if ran:
                                stats["tools_used"].append(rem_name)
                            turn_msgs.append({
                                "role": "tool",
                                "tool_call_id": str(rem_tc.get("id") or f"call_{uuid.uuid4().hex[:8]}"),
                                "name": rem_name,
                                "content": json.dumps({"cancelled": True, "error": (
                                    "Read completed during cancellation; result discarded" if ran else "Cancelled by user before execution"
                                )}),
                            })
                        final_response = "[Cancelled by user]"
                        turn_msgs.append({"role": "assistant", "content": final_response})
                        break
                    if parsed_args.get("_corrupted_arguments"):
                        if self.on_tool_call is not None and not all_read_only:
                            self.on_tool_call(tname, {"_error": "truncated JSON arguments"})
                        result_str = json.dumps({
                            "error": (
                                f"Your `{tname}` tool call arguments were truncated or invalid JSON and could not be executed. "
                                "Keep tool arguments short and valid JSON — for multi-line Python scripts or long regexes, "
                                "write a `.py` file via `write_file` and run `python script.py` instead of inline `python -c`."
                            )
                        })
                    elif all_read_only:
                        result_str = results_list[idx]
                    else:
                        if pending_turn_id is not None and self.session_store is not None and inner_tool in ("patch", "code_mode", "write_file"):
                            token = patch_receipt_sink.set(functools.partial(self.session_store.record_patch_receipt, pending_turn_id))
                            prepared_token = prepared_write_journal.set(functools.partial(self.session_store.journal_prepared_write, pending_turn_id))
                            try:
                                result_str = _safe_dispatch(tname, raw_args)
                            finally:
                                prepared_write_journal.reset(prepared_token)
                                patch_receipt_sink.reset(token)
                        else:
                            result_str = _safe_dispatch(tname, raw_args)
                    stats["tools_used"].append(tname)
                    # Record real evidence + check for semantic repetition loop
                    if tname == "tool_call":
                        inner_name, inner_args = unwrap_deferred_tool_call(parsed_args)
                        inner_name = inner_name or tname
                    else:
                        inner_name = tname
                        inner_args = parsed_args
                    if not isinstance(inner_args, dict):
                        inner_args = {}
                    if inner_name == "memory" and self._receipt_has_local_only_memory(result_str):
                        turn_local_only = True
                        if self._session_epoch == turn_epoch:
                            self._tainted_local_only = True
                            self.registry.force_local_only = True
                            if self.mmu is not None:
                                self.mmu.set_local_only(True)
                    if scope:
                        scope.observe(result_str, self.cwd)
                    loop_note = tracker.record_tool_result(inner_name, inner_args, result_str)
                    if inner_name in ("write_file", "patch") and '"verification"' in result_str:
                        v_rec = decode_tool_receipt(result_str).get("verification")
                        if isinstance(v_rec, dict) and v_rec.get("command"):
                            verify_note = tracker.record_tool_result(
                                "terminal",
                                {"command": str(v_rec["command"])},
                                json.dumps(v_rec, ensure_ascii=False),
                            )
                            loop_note = verify_note or loop_note
                    if inner_name in _WRITE_TOOLS or tracker.last_write_paths:
                        no_write_streak = 0
                        next_explore_nudge_at = explore_nudge_step
                    else:
                        no_write_streak += 1
                    content_out = result_str
                    if tracker.goal_note:
                        content_out += "\n" + tracker.goal_note
                    if tracker.strategy_note:
                        stats["strategy_checkpoints_emitted"] += 1
                        s_note = tracker.strategy_note
                        elapsed_strat = time.monotonic() - t0
                        if eff_wall_budget_s >= 60.0 and elapsed_strat >= (eff_wall_budget_s * 0.5):
                            s_note = s_note[:-1] + " Over 50% of wall-clock budget is used — prioritize a clean structural pivot now.]"
                        content_out += "\n" + s_note
                    if inner_name in ("write_file", "patch", "code_mode") and "savepoint_rollbacks" in result_str:
                        stats["savepoint_rollbacks"] += len(decode_tool_receipt(result_str).get("savepoint_rollbacks", []))
                    if tracker.last_write_paths and self._host_provenance_active() and self.mmu is not None:
                        read_files = self.mmu.get_read_files()
                        warnings = []
                        for path in tracker.last_write_paths:
                            observed = check_workspace_write_provenance(self.cwd, path, read_files)
                            if observed is not None:
                                self.mmu.record_provenance_warnings(path, observed)
                                warnings.extend(observed)
                        if warnings:
                            stats["provenance_warnings_emitted"] += len(warnings)
                            content_out += "\n[host_provenance: deterministic host-contract warnings]\n" + "\n".join(
                                f"- {w['message']}" for w in warnings
                            )
                    if loop_note:
                        stats["loop_guards_triggered"] += 1
                        consecutive_loop_guards += 1
                        clean_after_loop = 0
                        content_out = content_out + "\n" + loop_note
                    elif consecutive_loop_guards > 0:
                        clean_after_loop += 1
                        if clean_after_loop >= 2:
                            consecutive_loop_guards = 0
                            clean_after_loop = 0
                    # Hard circuit breaker: if model keeps repeating calls >= 4 times in a row without recovering, abort!
                    if consecutive_loop_guards >= 4:
                        content_out = (
                            content_out
                            + "\n[loop_guard: HARD STOP — repeated stuck tool call 4+ times; aborting loop]"
                        )
                    # Append KV-cache-safe MMU Information-Gain Thermostat + live self-telemetry HUD ONLY on newest tool message
                    if idx == last_idx:
                        if self.mmu is not None and explore_nudge_step > 0:
                            t_note = self.mmu.check_information_gain(
                                window=12,
                                breadth_cap=max(36, explore_nudge_step),
                            )
                            if t_note:
                                stats["exploration_nudges"] += 1
                                content_out = content_out + t_note
                        elif explore_nudge_step > 0 and no_write_streak >= next_explore_nudge_at:
                            stats["exploration_nudges"] += 1
                            content_out = content_out + _format_exploration_nudge(no_write_streak)
                            next_explore_nudge_at = no_write_streak + explore_nudge_step
                        elapsed_now = time.monotonic() - t0
                        if not landing_gear_fired:
                            iter_hit = limit_iters >= 20 and iteration >= int(limit_iters * 0.75)
                            wall_hit = eff_wall_budget_s >= 60.0 and elapsed_now >= (eff_wall_budget_s * 0.75)
                            if iter_hit or wall_hit:
                                missing_delivs = missing_prompt_deliverables(tracker)
                                if missing_delivs:
                                    landing_gear_fired = True
                                    stats["landing_gear_triggered"] = True
                                    budget_desc = (
                                        f"{int(elapsed_now)}s/{int(eff_wall_budget_s)}s wall-clock budget"
                                        if wall_hit
                                        else f"{iteration}/{limit_iters} work iterations"
                                    )
                                    content_out = (
                                        content_out
                                        + f"\n[budget_checkpoint: {budget_desc} used and required deliverable(s) "
                                        f"are still missing on disk: {', '.join(missing_delivs)}. "
                                        "Wrap up exploratory refinements now — materialize your best working deliverable to disk and verify it end-to-end.]"
                                    )
                                elif wall_hit:
                                    landing_gear_fired = True
                                    stats["landing_gear_triggered"] = True
                                    content_out = (
                                        content_out
                                        + f"\n[budget_checkpoint: {int(elapsed_now)}s/{int(eff_wall_budget_s)}s wall-clock budget used. "
                                        "Wrap up open-ended analysis now — finalize and verify your required deliverable(s) on disk before timeout.]"
                                    )
                        wall_clock = format_wall_clock_footer(
                            elapsed_s=elapsed_now,
                            wall_budget_s=eff_wall_budget_s,
                            iteration=iteration,
                            max_iterations=limit_iters,
                        )
                        if wall_clock:
                            content_out = content_out + wall_clock
                        hud = format_live_hud_footer(
                            prompt_tokens=last_prompt_tokens,
                            context_length=int(self.settings.context_length or 131072),
                            cached_tokens=last_cached_tokens,
                            iteration=iteration,
                            max_iterations=limit_iters,
                            tracker=tracker,
                            model=self.settings.model,
                        )
                        if hud:
                            content_out = content_out + hud
                    if self.on_tool_result is not None and self._session_epoch == turn_epoch:
                        self.on_tool_result(tname, result_str)
                    turn_msgs.append({
                        "role": "tool",
                        "tool_call_id": str(tc.get("id") or f"call_{uuid.uuid4().hex[:8]}"),
                        "name": tname,
                        "content": content_out,
                    })
                    t_rec = decode_tool_receipt(result_str) if inner_name in ("terminal", "process_manage") else {}
                    if not t_rec.get("blocked_redundant_sleep"):
                        blocked_sleep_only = False
                    if inner_name in ("terminal", "process_manage") and t_rec.get("backgrounded_by_user"):
                        self._user_backgrounded_turn = True
                    if inner_name == "web_inspect" and self.settings.supports_vision:
                        insp = decode_tool_receipt(result_str)
                        for shot in (insp.get("screenshots") or [])[:3]:
                            if isinstance(shot, dict) and shot.get("path") and Path(str(shot["path"])).is_file():
                                pending_vision_shots.append((str(shot.get("label") or "viewport"), str(shot["path"])))
                                pending_vision_sources.add("web_inspect")
                    elif inner_name == "view_image" and self.settings.supports_vision:
                        vrec = decode_tool_receipt(result_str)
                        vpath = str(vrec.get("image_path") or "")
                        if vrec.get("ok") and vpath and Path(vpath).is_file():
                            pending_vision_shots.append((str(vrec.get("label") or Path(vpath).name), vpath))
                            pending_vision_sources.add("view_image")
                _bench_event("tool_batch_return", iteration=iteration)
                if cancelled_mid_batch:
                    _flush_trajectory_checkpoint()
                    break
                # Deterministic guard: if the model reflexively issued only a redundant sleep/Start-Sleep
                # while a notifying background job is already running, immediately enter non-blocking reactive wait
                # instead of letting it stack more zombie sleep commands.
                if (
                    blocked_sleep_only
                    and reactive_wakeup_enabled()
                    and self.terminal_mgr.has_pending_notifying_jobs(turn_session_id)
                ):
                    iteration = max(0, iteration - 1)
                    if on_bg_wait is not None:
                        on_bg_wait(self.terminal_mgr.list_running_jobs(turn_session_id))
                    events_bg: list[dict[str, Any]] = []
                    detached_bg = False
                    user_woke_bg = False

                    def _should_wake_sleep_bg() -> bool:
                        return self._bg_detach_requested.is_set() or (
                            effective_has_queued is not None and effective_has_queued()
                        )

                    self._in_bg_reactive_wait = True
                    try:
                        while (
                            not events_bg
                            and self.terminal_mgr.has_pending_notifying_jobs(turn_session_id)
                            and not self._cancel_event.is_set()
                            and self._session_epoch == turn_epoch
                        ):
                            if self._bg_detach_requested.is_set():
                                self._bg_detach_requested.clear()
                                detached_bg = True
                                break
                            if effective_has_queued is not None and effective_has_queued():
                                user_woke_bg = True
                                break
                            _bench_event("waiting_after_sleep", iteration=iteration)
                            events_bg = self.terminal_mgr.wait_for_next_notification(
                                timeout=60.0,
                                session_id=turn_session_id,
                                should_wake=_should_wake_sleep_bg,
                            )
                            if events_bg:
                                break
                    finally:
                        self._in_bg_reactive_wait = False
                    if self._cancel_event.is_set() or self._session_epoch != turn_epoch:
                        stats["cancelled"] = True
                        final_response = "[Cancelled by user]"
                        break
                    if user_woke_bg:
                        _drain_steered_messages()
                    elif events_bg:
                        turn_msgs.append({"role": "user", "content": _format_bg_notifications(events_bg)})
                    elif detached_bg:
                        self._user_backgrounded_turn = True
                        stats["background_detached_by_user"] = True
                        final_response = "Background job(s) are running — ask anything or check `/bg`."
                        break
                    continue
                # Wait-Without-Spinning: pure process_manage wait/status heartbeats do not burn work iterations (bounded by max_wait_credits).
                if (
                    limit_iters > 0
                    and wait_credits < max_wait_credits
                    and prepared
                    and all(
                        (
                            (tn == "process_manage" and str((pa or {}).get("action") or "").lower() in ("wait", "status", "list", "output"))
                            or (
                                tn == "tool_call"
                                and unwrap_deferred_tool_call(pa or {})[0] == "process_manage"
                                and str(unwrap_deferred_tool_call(pa or {})[1].get("action") or "").lower()
                                in ("wait", "status", "list", "output")
                            )
                        )
                        for _, tn, _, pa in prepared
                    )
                ):
                    iteration = max(0, iteration - 1)
                    wait_credits += 1
                    stats["wait_iterations_refunded"] = wait_credits
                _flush_trajectory_checkpoint()
                if tracker.stop_reason:
                    final_response = tracker.stop_reason
                    stats["progress_stop"] = final_response
                    turn_msgs.append({"role": "assistant", "content": final_response})
                    break
                if consecutive_loop_guards >= 4:
                    final_response = (
                        "Stopped automatically because the model repeated stuck tool calls 4 times in a row "
                        "without making progress. Try refining the prompt or pointing it to a specific script/skill."
                    )
                    turn_msgs.append({"role": "assistant", "content": final_response})
                    break
                if pending_vision_shots:
                    v_parts: list[dict[str, Any]] = []
                    v_labels: list[str] = []
                    for v_lbl, v_path in pending_vision_shots[:3]:
                        try:
                            v_parts.append({"type": "image_url", "image_url": {"url": encode_image_data_url(v_path)}})
                            v_labels.append(v_lbl)
                        except OSError:
                            continue
                    if v_parts:
                        if "web_inspect" in pending_vision_sources:
                            _prune_superseded_web_inspect_images(turn_msgs)
                            caption = (
                                f"[web_inspect screenshots attached: {', '.join(v_labels)}. "
                                "Compare the screenshot with the requested result and the DOM measurements. "
                                "Report unrelated findings separately. Do not expand the task into optional redesigns.]"
                            )
                        else:
                            caption = (
                                f"[view_image attached: {', '.join(v_labels)}. "
                                "Inspect the attached image(s) carefully for details, labels, values, layout, or visual defects.]"
                            )
                        v_parts.append({"type": "text", "text": caption})
                        turn_msgs.append({"role": "user", "content": v_parts})
                # Live mid-turn user steering: if the user typed & queued a message while tools ran,
                # inject it cleanly before the next LLM iteration so the model pivots immediately!
                if not stopped():
                    _drain_steered_messages()
                # A request for just the exit code is completely answered by the real receipt.
                if scope and scope.exit_code is not None and not stopped():
                    final_response = str(scope.exit_code)
                    stats["reply_check"] = "verified"
                    turn_msgs.append({"role": "assistant", "content": final_response})
                    if self.on_token is not None:
                        self.on_token(final_response)
                    break
            else:
                stats["max_iterations_reached"] = True
                note = f"[Stopped after reaching max_iterations={limit_iters}. Send another message to continue or adjust strategy.]"
                last_turn_text = "" if tracker.strict_evidence else tracker.checked_reply(last_turn_text, complete=False)
                final_response = f"{last_turn_text}\n\n{note}" if last_turn_text else note
        except Exception as exc:
            error_msg = str(exc)
            final_response = f"Error: {error_msg}"
            # Never persist an assistant tool_calls batch without matching role="tool" receipts!
            for idx_m in range(len(turn_msgs) - 1, -1, -1):
                msg_m = turn_msgs[idx_m]
                if not isinstance(msg_m, dict):
                    continue
                role_m = msg_m.get("role")
                if role_m == "tool":
                    continue
                if role_m == "assistant" and msg_m.get("tool_calls"):
                    answered = {
                        str(m.get("tool_call_id") or "")
                        for m in turn_msgs[idx_m + 1 :]
                        if isinstance(m, dict) and m.get("role") == "tool"
                    }
                    for tc_m in msg_m.get("tool_calls") or []:
                        if not isinstance(tc_m, dict):
                            continue
                        tid_m = str(tc_m.get("id") or "")
                        if tid_m and tid_m not in answered:
                            fn_m = tc_m.get("function") or {}
                            turn_msgs.append({
                                "role": "tool",
                                "tool_call_id": tid_m,
                                "name": str(fn_m.get("name") or "tool"),
                                "content": json.dumps(
                                    {"error": f"Turn aborted before tool result could be recorded: {error_msg}"},
                                    ensure_ascii=False,
                                ),
                            })
                break

        finally:
            self.terminal_mgr.set_interactive_mode(user_wake_fn=None, interactive_detach_s=None)
            self._in_bg_reactive_wait = False

        still_same_session = self._session_epoch == turn_epoch
        if stats["cancelled"] and still_same_session:
            if not turn_msgs or turn_msgs[-1].get("role") != "assistant" or not str(turn_msgs[-1].get("content")).endswith("[Cancelled by user]"):
                turn_msgs.append({"role": "assistant", "content": "[Cancelled by user]"})
        if gap := tracker.reply_gap():
            stats["verification_gap"] = gap
        if still_same_session:
            self._last_reply = final_response
            if final_response and not stats["cancelled"] and not error_msg:
                self._record_verbatim_turn("assistant", final_response)
            if (
                not error_msg
                and not stats["cancelled"]
                and not tracker.stop_reason
                and not stats.get("max_iterations_reached")
                and audit_strikes == 0
                and self._auto_verify_active()
                and tracker.edited_files
                and should_run_fresh_audit(
                    cwd=self.cwd,
                    tracker=tracker,
                    undo_mgr=self.undo_mgr,
                    target_files=tracker.edited_code_files,
                    home=self.home,
                )
            ):
                stats["verification"] = self.verify_last_turn()

        _bench_event("finalizing", api_calls=stats["api_calls"])
        open_pages = tracker.pages.open_keys()
        if still_same_session:
            self._open_pages = open_pages
        if self.session_store is not None:
            try:
                title = user_message.strip().splitlines()[0][:120] if user_message.strip() else "Session"
                if turn_expected_rev and (
                    title.casefold().rstrip(".!") in ("continue", "go on", "keep going", "resume")
                    or title.startswith((
                        "Distill the hard-won lessons",
                        "Review the completed background job output",
                    ))
                ):
                    title = None
                merged_msgs, saved_revision = self.session_store.save_messages_with_revision(
                    turn_session_id,
                    turn_msgs,
                    title=title,
                    model=self.settings.model,
                    cwd=turn_cwd,
                    expected_revision=turn_expected_rev,
                    base_message_count=turn_base_len,
                    pending_turn_id=pending_turn_id,
                    local_only=turn_local_only,
                    open_pages=open_pages,
                )
                if self._session_epoch == turn_epoch:
                    turn_msgs[:] = merged_msgs
                    self._session_revision = saved_revision
                    self._session_base_len = len(turn_msgs)
            except SessionConflictError as exc:
                stats["session_conflict"] = str(exc)
            except Exception as exc:
                stats["session_save_error"] = str(exc) or type(exc).__name__

        if self.registry.repair_tracker is tracker:
            self.registry.repair_tracker = None
        stats["elapsed_s"] = round(time.monotonic() - t0, 2)
        stats["background_jobs_running"] = self.terminal_mgr.active_background_count(turn_session_id)
        stats["final_response"] = final_response
        stats["messages"] = list(turn_msgs)
        stats["session_id"] = turn_session_id
        if error_msg:
            stats["error"] = error_msg
        _bench_event("finished", api_calls=stats["api_calls"], tools=len(stats["tools_used"]),
                     cancelled=int(bool(stats["cancelled"])), error=int(bool(error_msg)),
                     iteration_limit=int(bool(stats["max_iterations_reached"])))
        return stats

    def close(self) -> None:
        self.terminal_mgr.cleanup()
        if self.mmu is not None:
            self.mmu.close()
        for client in (self._client, *self._luna_clients.values()):
            close_fn = getattr(client, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass
        self._luna_clients.clear()


_TRANSIENT_RETRY_WAITS: tuple[float, ...] = (2.0, 5.0, 12.0, 25.0, 45.0)
_TRANSIENT_HTTP_CODES = frozenset({408, 409, 429, 500, 502, 503, 504})


def _build_http_timeout() -> tuple[float, float, float, float]:
    """Split (connect, read, write, pool) timeout accepted natively by both httpx and openai's httpx2."""
    raw = os.environ.get("DARKWING_HTTP_READ_TIMEOUT_S", "90")
    try:
        read_s = max(10.0, float(raw))
    except (TypeError, ValueError):
        read_s = 90.0
    return (15.0, read_s, 30.0, 15.0)


@dataclass(frozen=True)
class RecoveryDecision:
    """Pure, side-effect-free decision for handling an LLM call failure inside a turn."""

    action: str  # stop_cancelled | retry_reasoning_loop | clamp_max_tokens | compact_and_retry | strip_vision_and_retry | retry_tool_json | retry_transient | surface_error
    wait_s: float = 0.0
    clamped_max_tokens: Optional[int] = None
    reason: str = ""


def _messages_have_image_parts(messages: list[dict[str, Any]]) -> bool:
    for m in messages:
        c = m.get("content")
        if isinstance(c, list) and any(isinstance(p, dict) and p.get("type") == "image_url" for p in c):
            return True
    return False


def decide_turn_recovery(
    exc: Exception,
    *,
    cancelled: bool = False,
    session_switched: bool = False,
    parse_retry: int = 0,
    max_parse_retries: int = 2,
    reasoning_loop_retried: bool = False,
    reasoning_loop_retries: int = 0,
    max_reasoning_loop_retries: int = 1,
    transient_attempt: int = 0,
    transient_waits: tuple[float, ...] = _TRANSIENT_RETRY_WAITS,
    has_image_parts: bool = False,
    avail_reply_tokens: Optional[int] = None,
    current_max_tokens: int = 4096,
) -> RecoveryDecision:
    """Decide how a failed `_call_model` attempt should recover.

    Explicit precedence:
    1. Cancellation or session switch ALWAYS wins (`stop_cancelled`).
    2. `_ReasoningLoopAbort` retries once with stepped-down effort within `max_parse_retries`.
    3. Context overflow clamps `max_tokens` when enough reply headroom remains, else compacts.
    4. Vision-unsupported errors strip image parts when present.
    5. Tool-call JSON parse errors inject a recovery hint within `max_parse_retries`.
    6. Transient HTTP / mid-stream transport errors back off within `transient_waits`.
    7. Everything else surfaces cleanly to the caller (never replaying completed writes).
    """
    if cancelled or session_switched:
        return RecoveryDecision(action="stop_cancelled", reason="cancelled_or_session_switched")

    if isinstance(exc, _ReasoningLoopAbort):
        if (
            not reasoning_loop_retried
            and reasoning_loop_retries < max(1, int(max_reasoning_loop_retries))
            and parse_retry < max_parse_retries
        ):
            return RecoveryDecision(action="retry_reasoning_loop", reason="reasoning_loop_abort")
        return RecoveryDecision(action="surface_error", reason="reasoning_loop_retry_exhausted")

    exc_str = str(exc)
    if parse_retry < max_parse_retries and is_context_overflow_error(exc_str):
        if (
            avail_reply_tokens is not None
            and avail_reply_tokens >= 1024
            and avail_reply_tokens < current_max_tokens
        ):
            return RecoveryDecision(
                action="clamp_max_tokens",
                clamped_max_tokens=avail_reply_tokens,
                reason="context_overflow_clamp",
            )
        return RecoveryDecision(action="compact_and_retry", reason="context_overflow_compact")

    if parse_retry < max_parse_retries and has_image_parts and _is_vision_unsupported_error(exc):
        return RecoveryDecision(action="strip_vision_and_retry", reason="vision_unsupported")

    if parse_retry < max_parse_retries and _is_tool_json_parse_error(exc):
        return RecoveryDecision(action="retry_tool_json", reason="tool_json_parse_error")

    if transient_attempt < len(transient_waits) and _is_transient_api_error(exc):
        return RecoveryDecision(
            action="retry_transient",
            wait_s=float(transient_waits[transient_attempt]),
            reason="transient_api_or_stream_error",
        )

    return RecoveryDecision(action="surface_error", reason="unrecoverable_or_retries_exhausted")


def _is_transient_api_error(exc: Exception) -> bool:
    """True for transient rate-limit / server / timeout / mid-stream transport drops that benefit from backoff.

    Never retries ValueError or local connection-refused errors raised by `_call_model` so
    dead local servers still fail fast with actionable setup guidance.
    """
    if isinstance(exc, ValueError):
        return False
    msg = str(exc).lower()
    if "not listening (connection refused)" in msg:
        return False
    status = getattr(exc, "status_code", None)
    if isinstance(status, int):
        return status in _TRANSIENT_HTTP_CODES or status == 529
    name = type(exc).__name__.lower()
    if any(
        k in name
        for k in (
            "ratelimit",
            "timeout",
            "apiconnection",
            "internalserver",
            "serviceunavailable",
            "remoteprotocol",
            "readerror",
            "connecterror",
            "protocolerror",
            "streamerror",
            "networkerror",
            "closedresource",
        )
    ):
        return True
    return any(
        tok in msg
        for tok in (
            "http 408",
            "http 409",
            "http 429",
            "http 500",
            "http 502",
            "http 503",
            "http 504",
            "http 529",
            "429",
            "rate limit",
            "rate_limit",
            "resource_exhausted",
            "too many requests",
            "502 bad gateway",
            "503 service unavailable",
            "504 gateway",
            "overloaded",
            "temporarily unavailable",
            "peer closed",
            "incomplete chunked read",
            "connection reset",
            "unexpected eof",
            "eof occurred",
            "broken pipe",
            "stream closed",
            "remoteprotocolerror",
            "server disconnected",
            "read timed out",
        )
    )


def _is_vision_unsupported_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return (
        "without --vision" in msg
        or "does not support image" in msg
        or "does not read images" in msg
        or "vision is not enabled" in msg
        or "image input is not supported" in msg
        or ("image_url" in msg and ("400" in msg or "invalid" in msg or "unsupported" in msg))
    )


def _strip_image_parts(messages: list[dict[str, Any]]) -> bool:
    """Replace multimodal ``image_url`` blocks with text-only content for non-vision engines."""
    changed = False
    for m in messages:
        c = m.get("content")
        if not isinstance(c, list):
            continue
        has_img = any(isinstance(p, dict) and p.get("type") == "image_url" for p in c)
        if not has_img:
            continue
        texts = [str(p.get("text") or "").strip() for p in c if isinstance(p, dict) and p.get("type") == "text"]
        merged = "\n".join(t for t in texts if t)
        m["content"] = (
            f"{merged}\n[Note: image attachments omitted because this backend does not accept vision input; use the JSON DOM/a11y audit above.]"
            if merged
            else "[Note: image attachments omitted because this backend does not accept vision input.]"
        )
        changed = True
    return changed


def _is_tool_json_parse_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return (
        "failed to parse tool call arguments as json" in msg
        or "json.exception.parse_error" in msg
        or "invalid tool call arguments" in msg
        or "does not match the expected peg" in msg
        or "unparsed peg-native output" in msg
    )


def _sanitize_tool_calls_in_message(msg: dict[str, Any]) -> bool:
    """Guarantee every ``tool_calls[i].function.arguments`` is valid JSON object text.

    Prevents llama-server's Jinja chat template from rejecting subsequent requests with
    permanent HTTP 500 ``Failed to parse tool call arguments as JSON`` after a truncated
    streaming tool call! Returns True if any tool call was repaired.
    """
    tcs = msg.get("tool_calls")
    if not isinstance(tcs, list):
        return False
    repaired = False
    for tc in tcs:
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function")
        if not isinstance(fn, dict):
            continue
        raw = fn.get("arguments")
        if isinstance(raw, dict):
            fn["arguments"] = json.dumps(raw, ensure_ascii=False)
            continue
        s = str(raw or "").strip()
        if not s:
            fn["arguments"] = "{}"
            continue
        try:
            parsed = json.loads(s)
            if not isinstance(parsed, dict):
                fn["arguments"] = json.dumps({"_corrupted_arguments": True, "_raw_type": type(parsed).__name__})
                repaired = True
        except Exception:
            fn["arguments"] = json.dumps({
                "_corrupted_arguments": True,
                "_note": "Tool call arguments were truncated or invalid JSON and sanitized.",
            })
            repaired = True
    return repaired


def _sanitize_history_tool_calls(messages: list[dict[str, Any]]) -> int:
    fixed = 0
    for m in messages:
        if isinstance(m, dict) and m.get("role") == "assistant" and m.get("tool_calls"):
            if _sanitize_tool_calls_in_message(m):
                fixed += 1
    return fixed


def _extract_usage(usage: Any) -> dict[str, int]:
    if usage is None:
        return {"prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0}
    pt = int(getattr(usage, "prompt_tokens", 0) or 0)
    ct = int(getattr(usage, "completion_tokens", 0) or 0)
    cached = 0
    details = getattr(usage, "prompt_tokens_details", None)
    if details is not None:
        cached = int(getattr(details, "cached_tokens", 0) or 0)
    elif isinstance(usage, dict):
        pt = int(usage.get("prompt_tokens") or 0)
        ct = int(usage.get("completion_tokens") or 0)
        det = usage.get("prompt_tokens_details") or {}
        if isinstance(det, dict):
            cached = int(det.get("cached_tokens") or 0)
    return {"prompt_tokens": pt, "completion_tokens": ct, "cached_tokens": cached}
