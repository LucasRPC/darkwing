"""Tests for P2: Programmatic RLM `dw.llm_query()` in `code_mode` + `/refine` Trace-to-Eval engine."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from darkwing.config import AgentSettings
from darkwing.core.agent import DarkwingAgent
from darkwing.core.sessions import SessionStore
from darkwing.core.trace_refiner import (
    analyze_message_trace,
    export_gym_v2_cases,
    format_refine_report,
    refine_from_session_store,
    refine_from_trajectory_dir,
)
from darkwing.tools.code_mode import CodeModeKernel
from darkwing.tools.terminal_tool import TerminalManager


def test_code_mode_rlm_llm_query_batch_ast_check_and_cap(tmp_path: Path) -> None:
    seen_calls: list[tuple[str, str, int]] = []

    def _fake_llm(*, prompt: str, text: str = "", max_tokens: int = 1024) -> str:
        seen_calls.append((prompt, text, max_tokens))
        return f"EXTRACTED:{text.strip().upper()}"

    mgr = TerminalManager(tmp_path, session_id="s_rlm")
    try:
        kernel = CodeModeKernel(cwd=str(tmp_path), terminal_mgr=mgr, llm_query_fn=_fake_llm)

        # 1. Single & batch RLM sub-queries succeed and track llm_subcalls count
        res = json.loads(
            kernel.execute(
                "r1 = dw.llm_query('extract', 'alpha')\n"
                "r2 = dw.llm_query_batch([('extract', 'beta'), {'prompt': 'extract', 'text': 'gamma'}], max_tokens=256)\n"
                "dw.emit(r1, '|'.join(r2))\n"
            )
        )
        assert res["ok"] is True
        assert res["llm_subcalls"] == 3
        assert "EXTRACTED:ALPHA EXTRACTED:BETA|EXTRACTED:GAMMA" in res["output"]
        assert seen_calls[1][2] == 256

        # 2. AST pre-check rejects unknown kwargs BEFORE executing any LLM call
        prev_n = len(seen_calls)
        bad = json.loads(kernel.execute("dw.llm_query('x', nonexistent_kw=123)"))
        assert bad["ok"] is False
        assert "Pre-execution type/signature check failed" in bad["error"]
        assert len(seen_calls) == prev_n

        # 3. Sub-call cap prevents accidental runaway LLM loops inside code_mode
        cap_res = json.loads(
            kernel.execute(
                "for i in range(15):\n"
                "    dw.llm_query('q', str(i))\n"
            )
        )
        assert cap_res["ok"] is False
        assert "sub-call cap reached" in cap_res["error"]
        assert cap_res["llm_subcalls"] == 12

        # 4. Graceful error when kernel has no LLM client wired
        no_llm = CodeModeKernel(cwd=str(tmp_path), terminal_mgr=mgr)
        err_res = json.loads(no_llm.execute("dw.llm_query('hi', 'data')"))
        assert err_res["ok"] is False
        assert "unavailable" in err_res["error"]
    finally:
        mgr.cleanup(kill_persistent=True)


def test_agent_wires_non_thinking_rlm_subquery_without_polluting_messages(tmp_path: Path) -> None:
    captured_reqs: list[dict] = []

    class _FakeCompletions:
        def create(self, **kw):
            captured_reqs.append(kw)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="ANOMALY: OOM at line 999"))],
            )

    agent = DarkwingAgent(
        settings=AgentSettings(
            provider="custom-openai",
            model="qwen4-35b-a3b-abliterated-ud-q4_k_xl",
            base_url="http://127.0.0.1:9999/v1",
            api_key="k",
        ),
        cwd=str(tmp_path),
        home=tmp_path / ".dw",
        enable_memory=False,
        enable_sessions=False,
        client=SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions())),
    )
    try:
        out = json.loads(
            agent.registry.dispatch(
                "code_mode",
                {"code": "ans = dw.llm_query('Find anomaly', 'line 999: OOM error'); dw.emit(ans)"},
            )
        )
        assert out["ok"] is True
        assert out["llm_subcalls"] == 1
        assert "ANOMALY: OOM at line 999" in out["output"]
        assert len(captured_reqs) == 1
        # Verify auxiliary non-thinking kwargs were applied and main conversation stayed completely untouched!
        eb = captured_reqs[0].get("extra_body") or {}
        assert (eb.get("chat_template_kwargs") or {}).get("reasoning_effort") == "off"
        assert agent.messages == []
    finally:
        agent.close()


def test_trace_refiner_detects_friction_and_exports_redacted_gym_v2_cases(tmp_path: Path) -> None:
    # 1. SessionStore trace analysis (detects loop_guard, double-wrap, user correction, repeated error + redacts secrets)
    store = SessionStore(tmp_path / "sessions.sqlite3")
    store.save_messages(
        "s_friction",
        [
            {"role": "user", "content": "Fix parser bug using key sk-proj-abcdefghijklmnopqrstuvwxyz123456"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "t1",
                        "type": "function",
                        "function": {
                            "name": "tool_call",
                            "arguments": json.dumps({"name": "code_mode", "arguments": {"name": "code_mode", "arguments": {"code": "x=1"}}}),
                        },
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "t1", "name": "tool_call", "content": '{"error": "bad"}\n[loop_guard: identical call repeated 2x]'},
            {"role": "tool", "tool_call_id": "t2", "name": "tool_call", "content": '{"error": "bad again"}'},
            {"role": "user", "content": "No, that's not right — it's still failing on empty input!"},
            {"role": "assistant", "content": "Fixed empty input case."},
        ],
        title="Parser bug",
        cwd=str(tmp_path),
    )
    store.save_messages(
        "s_clean",
        [
            {"role": "user", "content": "Print 2+2"},
            {"role": "assistant", "content": "4"},
        ],
        title="Clean math",
        cwd=str(tmp_path),
    )

    rep = refine_from_session_store(store, limit=20)
    assert rep["analyzed_count"] == 2
    assert rep["high_friction_count"] == 1
    assert rep["pattern_counts"]["loop_guard_hit"] == 1
    assert rep["pattern_counts"]["double_wrapped_tool_call"] == 1
    assert rep["pattern_counts"]["user_correction"] == 1
    assert rep["pattern_counts"]["repeated_tool_error"] == 1
    md = format_refine_report(rep)
    assert "loop_guard_hit" in md and "user_correction" in md

    # Export to Gym v2 JSON: secret MUST be redacted and re-export MUST deduplicate cleanly
    out_json = tmp_path / "evals" / "gym_v2_cases.json"
    exp1 = export_gym_v2_cases(rep, out_path=out_json)
    assert exp1["added"] == 1 and exp1["total_cases"] == 1
    raw_txt = out_json.read_text(encoding="utf-8")
    assert "sk-proj-abcdefghijklmnopqrstuvwxyz123456" not in raw_txt
    assert "[REDACTED:OPENAI_KEY]" in raw_txt
    exp2 = export_gym_v2_cases(rep, out_path=out_json)
    assert exp2["added"] == 0 and exp2["total_cases"] == 1

    # 2. Harbor trajectory directory analysis
    tdir = tmp_path / "jobs" / "demo_task"
    (tdir / "agent").mkdir(parents=True)
    (tdir / "result.json").write_text(
        json.dumps({"task_name": "demo_task", "verifier_result": {"rewards": {"reward": 0.0}}, "exception_info": {"exception_type": "AgentTimeoutError"}}),
        encoding="utf-8",
    )
    (tdir / "agent" / "darkwing-trajectory.json").write_text(
        json.dumps({"finish_reason": "in_progress", "messages": [{"role": "user", "content": "Solve demo task"}]}),
        encoding="utf-8",
    )
    dir_rep = refine_from_trajectory_dir(tmp_path / "jobs")
    assert dir_rep["analyzed_count"] == 1
    assert dir_rep["high_friction_count"] == 1
    assert "wall_timeout" in dir_rep["high_friction"][0]["tags"]
    assert "failed_eval" in dir_rep["high_friction"][0]["tags"]
    # Direct unit check on analyze_message_trace for clean trace
    clean = analyze_message_trace([{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}], source_id="c1")
    assert clean["friction_score"] == 0
