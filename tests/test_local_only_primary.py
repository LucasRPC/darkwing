"""Local-only content must stay off a directly selected remote primary as well as a routed one."""
from types import SimpleNamespace

import pytest

from darkwing.core.agent import DarkwingAgent
from darkwing.core.compactor import compact_conversation


def history():
    messages = []
    for n in range(26):
        content = "a" * 940 + "[local-only]" + "b" * 940 if n == 12 else f"Investigate item {n}"
        messages.extend([{"role": "user", "content": content}, {"role": "assistant", "content": "ack"}])
    return messages


@pytest.mark.parametrize("operation", ["run", "verify", "compress", "distill"])
def test_private_history_never_reaches_direct_luna(tmp_path, monkeypatch, operation):
    # Every completion attempt lands in this local recording stub, including summary and verification calls.
    calls = []

    def record(**kwargs):
        calls.append(kwargs["model"])
        raise RuntimeError("recorded fake provider call")

    monkeypatch.setenv("DARKWING_EXACT_LOCAL_ADMISSION", "0")
    monkeypatch.setattr("darkwing.core.agent.is_loopback_listening", lambda *a, **k: True)
    monkeypatch.setattr("darkwing.core.agent.wait_for_slot_idle", lambda *a, **k: True)
    monkeypatch.setattr("darkwing.core.agent.detect_local_context_length", lambda *a, **k: 131072)
    agent = DarkwingAgent(home=tmp_path / "home", cwd=str(tmp_path), model="gpt-6-luna",
                          base_url="http://127.0.0.1:19912/v1", enable_sessions=False, enable_memory=False,
                          client=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=record))))
    try:
        agent.messages = history()
        (tmp_path / "artifact.py").write_text("value = 1\n")
        if operation == "run":
            result = agent.run("Continue the earlier work", max_iterations=1)
            assert result.get("error")
        elif operation == "verify":
            result = agent.verify_last_turn(["artifact.py"])
            assert not result["passed"]
        elif operation == "compress":
            result = agent.compress_now()
            assert not result["compacted"] and result.get("error")
        else:
            result = agent.distill_skill(save=False)
            assert not result["ok"] and result.get("error")
        assert calls == []
    finally:
        agent.close()


def test_private_history_survives_repeated_compaction():
    first = compact_conversation(history(), protect_tail=2)
    assert first.compacted and "[local-only]" in first.messages[0]["content"]
    second = compact_conversation(first.messages + history()[-20:], protect_tail=2)
    assert second.compacted and "[local-only]" in second.messages[0]["content"]


def test_configured_bridge_and_remote_are_excluded_from_local_primary(monkeypatch):
    from darkwing.runtime.hybrid_router import local_primary_available

    monkeypatch.setenv("DARKWING_LUNA_BRIDGE_URL", "http://127.0.0.1:19182/v1")
    assert not local_primary_available("alias", "http://localhost:19182/v1")
    assert not local_primary_available("alias", "https://example.invalid/v1")
    assert not local_primary_available("alias", "http://127.0.0.1:invalid/v1")
    assert local_primary_available("huihui", "http://127.0.0.1:8082/v1")

