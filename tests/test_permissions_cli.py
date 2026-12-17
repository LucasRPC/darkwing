"""Tests for /permissions command, command_guard modes (ask | auto | deny), and persistence."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import threading

import pytest

from darkwing.cli.main import _make_confirm_callback
from darkwing.cli.ui import DarkwingUI
from darkwing.config import load_config, update_config_feature
from darkwing.tools.command_guard import (
    authorize_command,
    get_permission_mode,
    normalize_permission_mode,
    set_permission_mode,
)


@pytest.fixture(autouse=True)
def _clean_perm_env(monkeypatch):
    for key in ("DARKWING_PERMISSIONS", "DARKWING_AUTO_APPROVE", "DARKWING_COMMAND_GUARD"):
        monkeypatch.delenv(key, raising=False)


def test_permission_mode_transitions_and_aliases():
    assert get_permission_mode() == "ask"
    assert normalize_permission_mode("yolo") == "auto"
    assert normalize_permission_mode("strict") == "deny"
    assert normalize_permission_mode("prompt") == "ask"
    assert normalize_permission_mode("bogus") is None

    # ask mode calls confirm_fn
    called: list[str] = []
    ok, _ = authorize_command("rm -rf build", confirm_fn=lambda cmd, _r: (called.append(cmd), True)[1])
    assert ok is True and called == ["rm -rf build"]

    # auto mode skips confirm_fn for regular destructive commands,
    # EXCEPT host-critical commands (shutdown/reboot, diskpart/format, bcdedit /set) ALWAYS require confirmation!
    called.clear()
    assert set_permission_mode("yolo") == "auto"
    assert get_permission_mode() == "auto"
    ok, _ = authorize_command("git reset --hard", confirm_fn=lambda cmd, _r: (called.append(cmd), False)[1])
    assert ok is True and called == []
    ok_rb, reason_rb = authorize_command('cmd.exe /c "shutdown /r /fw /t 8 /f"', confirm_fn=lambda cmd, _r: (called.append(cmd), False)[1])
    assert ok_rb is False and "shutdown" in reason_rb.lower() and len(called) == 1
    ok_bcd_set, _ = authorize_command('bcdedit /set "{current}" nx OptIn', confirm_fn=lambda cmd, _r: (called.append(cmd), False)[1])
    assert ok_bcd_set is False and len(called) == 2
    # Read-only bcdedit /enum is NOT host-critical under auto
    ok_bcd_enum, _ = authorize_command('bcdedit /enum "{current}"', confirm_fn=lambda cmd, _r: (called.append(cmd), False)[1])
    assert ok_bcd_enum is True and len(called) == 2

    # deny mode blocks even if confirm_fn would approve
    called.clear()
    assert set_permission_mode("deny") == "deny"
    assert get_permission_mode() == "deny"
    ok, reason = authorize_command("rm -rf build", confirm_fn=lambda cmd, _r: (called.append(cmd), True)[1])
    assert ok is False and "deny" in reason.lower() and called == []

    # safe non-destructive commands remain allowed in deny mode
    ok, reason = authorize_command("pytest -q tests")
    assert ok is True and reason == ""

    # back to ask
    assert set_permission_mode("ask") == "ask"
    assert get_permission_mode() == "ask"


def test_confirm_callback_always_switches_to_auto(tmp_path: Path, monkeypatch):
    ui = DarkwingUI(history_path=tmp_path / "hist.txt")
    pause = threading.Event()
    cb = _make_confirm_callback(ui, pause)
    monkeypatch.setattr("builtins.input", lambda _prompt="": "a")
    assert get_permission_mode() == "ask"
    assert cb("rm -rf dist", "Recursive force delete") is True
    assert get_permission_mode() == "auto"
    assert not pause.is_set()


def test_update_config_feature_persists_permissions_mode(tmp_path: Path):
    cfg_p = update_config_feature("permissions_mode", "auto", home=tmp_path)
    assert cfg_p.is_file()
    loaded = load_config(home=tmp_path, hydrate_profile=False)
    assert loaded["features"]["permissions_mode"] == "auto"


def test_toolbar_shows_auto_and_deny_flags(tmp_path: Path):
    ui = DarkwingUI(history_path=tmp_path / "hist.txt")
    t_ask = str(ui.build_toolbar(model="qwen4", last_ctx_tokens=0, ctx_limit=131072, permissions_mode="ask", width=120))
    t_auto = str(ui.build_toolbar(model="qwen4", last_ctx_tokens=0, ctx_limit=131072, permissions_mode="auto", width=120))
    t_deny = str(ui.build_toolbar(model="qwen4", last_ctx_tokens=0, ctx_limit=131072, permissions_mode="deny", width=120))
    assert "AUTO" not in t_ask and "DENY" not in t_ask
    assert "AUTO" in t_auto
    assert "DENY" in t_deny


def test_cli_permissions_slash_command_and_persistence(tmp_path: Path):
    env = dict(os.environ)
    env["DARKWING_HOME"] = str(tmp_path / "dw_home")
    for k in ("DARKWING_PERMISSIONS", "DARKWING_AUTO_APPROVE", "DARKWING_COMMAND_GUARD"):
        env.pop(k, None)
    repo_root = str(Path(__file__).resolve().parents[1])
    env["PYTHONPATH"] = repo_root

    proc = subprocess.run(
        [sys.executable, "-m", "darkwing.cli.main", "--cwd", str(tmp_path)],
        input="/permissions\n/permissions auto --save\n/permissions\n/permissions deny\n/permissions ask\n/exit\n",
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        timeout=25,
    )
    assert proc.returncode == 0, proc.stderr
    assert "Permissions: ASK" in proc.stdout
    assert "Permissions set to AUTO" in proc.stdout
    assert "saved to config.yaml" in proc.stdout
    assert "Permissions: AUTO" in proc.stdout
    assert "Permissions set to DENY" in proc.stdout
    assert "Permissions set to ASK" in proc.stdout

    # Verify config.yaml actually persisted "auto"
    saved = load_config(home=tmp_path / "dw_home", hydrate_profile=False)
    assert saved["features"]["permissions_mode"] == "auto"

    # Next fresh CLI launch inherits saved "auto" from config.yaml
    proc2 = subprocess.run(
        [sys.executable, "-m", "darkwing.cli.main", "--cwd", str(tmp_path)],
        input="/permissions\n/exit\n",
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        timeout=25,
    )
    assert proc2.returncode == 0, proc2.stderr
    assert "Permissions: AUTO" in proc2.stdout
