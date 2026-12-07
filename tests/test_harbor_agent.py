"""Unit tests for DarkwingHarborAgent and OpenEnv seam registration."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
import sys
import types
from typing import Any

import pytest

from darkwing.integrations.harbor_agent import (
    DARKWING_KEY_ENV,
    DarkwingHarborAgent,
    register_openenv_seam,
)


def test_build_run_command_openenv_intercept_config():
    agent = DarkwingHarborAgent(
        intercept_config={
            "base_url": "http://127.0.0.1:8123",
            "api_key": "sess-xyz-999",
            "model": "Qwen/Qwen4-35B-A3B",
            "effort": "off",
            "context_window": 32768,
            "max_tokens": 8192,
            "temperature": 0.8,
            "max_iterations": 50,
            "web_fetch": False,
        }
    )
    cmd, env = agent.build_run_command("- Fix bug in @README.md", logs_dir="/logs/agent")

    assert env[DARKWING_KEY_ENV] == "sess-xyz-999"
    assert env["DARKWING_WEB_FETCH"] == "0"
    assert env["DARKWING_NO_AT_EXPAND"] == "1"
    # API key must stay in env, never literal in argv
    assert "sess-xyz-999" not in cmd
    assert f'"${DARKWING_KEY_ENV}"' in cmd
    assert "--provider custom-openai" in cmd
    assert "--base-url http://127.0.0.1:8123/v1" in cmd
    assert "--model Qwen/Qwen4-35B-A3B" in cmd
    assert "--reasoning-effort off" in cmd
    assert "--context-window 32768" in cmd
    assert "--max-output-tokens 8192" in cmd
    assert "--temperature 0.8" in cmd
    assert "--max-iterations 50" in cmd
    assert "--no-at-expand" in cmd
    assert "--no-stream" not in cmd
    assert "-- '- Fix bug in @README.md'" in cmd


def test_build_run_command_standalone_harbor_falsy_zero_limits(monkeypatch):
    monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:9999/v1/")
    monkeypatch.setenv("HLB_DARKWING_API_KEY", "hlb-token")
    monkeypatch.setenv("HLB_REASONING_EFFORT", "max")
    monkeypatch.setenv("HLB_CONTEXT_WINDOW", "262144")
    monkeypatch.setenv("HLB_MAX_OUTPUT_TOKENS", "0")
    monkeypatch.setenv("DARKWING_TEMPERATURE", "0.0")
    monkeypatch.setenv("SUPPORTS_VISION", "false")

    agent = DarkwingHarborAgent(model_name="openai/deepseek-ai/DeepSeek-V4.1-Flash")
    cmd, env = agent.build_run_command("Solve task", logs_dir="/tmp/logs")

    assert env[DARKWING_KEY_ENV] == "hlb-token"
    assert "--base-url http://127.0.0.1:9999/v1" in cmd
    assert "--model deepseek-ai/DeepSeek-V4.1-Flash" in cmd
    assert "--reasoning-effort max" in cmd
    assert "--context-window 262144" in cmd
    assert "--max-output-tokens 0" in cmd
    assert "--temperature 0.0" in cmd
    assert "--supports-vision false" in cmd


def test_missing_route_settings_raises(monkeypatch):
    for key in (
        "DARKWING_BASE_URL",
        "OPENAI_BASE_URL",
        "DARKWING_API_KEY",
        "HLB_DARKWING_API_KEY",
        "OPENAI_API_KEY",
        "DARKWING_MODEL",
    ):
        monkeypatch.delenv(key, raising=False)
    agent = DarkwingHarborAgent()
    with pytest.raises(ValueError, match="missing required route settings"):
        agent.build_run_command("hello")


def test_install_command_and_async_lifecycle():
    calls: list[dict[str, Any]] = []

    class _FakeEnv:
        async def exec(self, *, command: str, env: dict[str, str] | None = None, timeout_sec: int | None = None):
            calls.append({"command": command, "env": env, "timeout_sec": timeout_sec})
            return types.SimpleNamespace(stdout="ok", returncode=0)

    agent = DarkwingHarborAgent(
        version="49aa26b",
        intercept_config={
            "base_url": "http://127.0.0.1:8123",
            "api_key": "k",
            "model": "m",
        },
        logs_dir="/logs/agent",
    )
    install_cmd = agent.build_install_command()
    assert "@49aa26b" in install_cmd
    assert "$HOME/.darkwing-venv" in install_cmd

    fake_env = _FakeEnv()
    asyncio.run(agent.install(fake_env))
    asyncio.run(agent.run("Test prompt", fake_env, None))

    assert len(calls) == 2
    assert "$HOME/.darkwing-venv" in calls[0]["command"]
    assert "--trajectory-out /logs/agent/darkwing-trajectory.json" in calls[1]["command"]
    assert calls[1]["env"][DARKWING_KEY_ENV] == "k"


def test_run_appends_stderr_tail_on_failure():
    class _FailEnv:
        def __init__(self) -> None:
            self.n = 0

        async def exec(self, *, command: str, env: dict[str, str] | None = None, timeout_sec: int | None = None):
            self.n += 1
            if self.n == 1:
                raise RuntimeError("exit code 1")
            return types.SimpleNamespace(stdout="boom: bad token\n")

    agent = DarkwingHarborAgent(
        intercept_config={"base_url": "http://127.0.0.1:8123", "api_key": "k", "model": "m"},
        logs_dir="/logs/agent",
    )
    with pytest.raises(RuntimeError, match="darkwing stderr: boom: bad token"):
        asyncio.run(agent.run("hello", _FailEnv(), None))


def test_register_openenv_seam_populates_table(monkeypatch):
    @dataclass
    class _FakeSeam:
        name: str
        status: str
        dialect: str
        import_path: str
        kwargs: Any = None
        training_kwargs: dict[str, Any] = field(default_factory=dict)
        notes: str = ""

    fake_seams_mod = types.ModuleType("openenv.harbor.seams")
    fake_seams_mod.Seam = _FakeSeam  # type: ignore[attr-defined]
    fake_seams_mod.SEAMS = {}  # type: ignore[attr-defined]

    fake_harbor_pkg = types.ModuleType("openenv.harbor")
    fake_harbor_pkg.seams = fake_seams_mod  # type: ignore[attr-defined]
    fake_openenv_pkg = types.ModuleType("openenv")
    fake_openenv_pkg.harbor = fake_harbor_pkg  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "openenv", fake_openenv_pkg)
    monkeypatch.setitem(sys.modules, "openenv.harbor", fake_harbor_pkg)
    monkeypatch.setitem(sys.modules, "openenv.harbor.seams", fake_seams_mod)
    monkeypatch.setenv("OPENENV_DARKWING_EFFORT", "off")
    monkeypatch.setenv("OPENENV_DARKWING_TEMPERATURE", "0.8")

    assert register_openenv_seam() is True
    seam = fake_seams_mod.SEAMS["darkwing"]
    assert seam.import_path == "darkwing.integrations.harbor_agent:DarkwingHarborAgent"
    assert seam.dialect == "openai_chat"
    kw = seam.kwargs("http://127.0.0.1:8000", "sess-1", "Qwen/Qwen4-35B-A3B")
    ic = kw["intercept_config"]
    assert ic["base_url"] == "http://127.0.0.1:8000"
    assert ic["api_key"] == "sess-1"
    assert ic["effort"] == "off"
    assert ic["temperature"] == 0.8
    assert ic["web_fetch"] is False
