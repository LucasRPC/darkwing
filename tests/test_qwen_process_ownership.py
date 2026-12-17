"""Use a tiny HTTP server on a fresh port to exercise the Windows Qwen lifecycle without a GPU."""
from concurrent.futures import ThreadPoolExecutor
import importlib
import json
import os
import socket
import sys
import threading

import pytest

from darkwing.runtime import local_qwen

pytestmark = pytest.mark.skipif(os.name != "nt", reason="the local runtime uses the Windows service lock")


@pytest.fixture
def controllers(tmp_path, monkeypatch):
    script = tmp_path / "standin.py"
    script.write_text(
        "import json, sys\nfrom http.server import BaseHTTPRequestHandler, HTTPServer\n"
        "class Handler(BaseHTTPRequestHandler):\n"
        "    def do_GET(self):\n"
        "        body = {'data':[{'id':'huihui'}]} if self.path == '/v1/models' else {'status':'ok'}\n"
        "        self.send_response(200)\n        self.end_headers()\n"
        "        self.wfile.write(json.dumps(body).encode())\n"
        "HTTPServer(('127.0.0.1',int(sys.argv[1])),Handler).serve_forever()\n"
    )
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    monkeypatch.setattr(local_qwen, "build_server_command", lambda port: [sys.executable, "-u", str(script), str(port)])
    a, b = [local_qwen.QwenControl(port=port, state_root=tmp_path / "control") for _ in range(2)]
    try:
        yield a, b
    finally:
        a.stop(timeout=2)


def test_simultaneous_acquisition_has_one_owner(controllers, monkeypatch):
    a, b = controllers
    both_saw_off = threading.Barrier(2)
    for controller in controllers:
        def first_check(status=controller.status, controller=controller):
            result = status()
            monkeypatch.setattr(controller, "status", status)
            both_saw_off.wait(timeout=5)
            return result
        monkeypatch.setattr(controller, "status", first_check)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(c.ensure_running, timeout=10) for c in controllers]
        receipts = [f.result(timeout=17) for f in futures]
    assert all(r["state"] == "ready" for r in receipts)
    assert receipts[0]["pid"] == receipts[1]["pid"]
    assert sum(r["started_by_call"] for r in receipts) == 1
    owner = next(r for r in receipts if r["started_by_call"])
    borrower = next(r for r in receipts if not r["started_by_call"])
    assert b.stop_if_started(borrower)["state"] == "ready"
    assert a.stop_if_started(owner)["state"] == "off"


def test_old_cleanup_preserves_replacement(controllers):
    a, b = controllers
    original = a.ensure_running(timeout=8)
    assert original["started_by_call"]
    a.stop()
    replacement = b.ensure_running(timeout=8)
    assert replacement["started_by_call"]
    saved = (a.state_root / "active.json").read_bytes()
    assert a.stop_if_started(original)["pid"] == replacement["pid"]
    assert (a.state_root / "active.json").read_bytes() == saved
    # A receipt without launch identity must also leave the managed service running.
    assert a.stop_if_started({"state": "ready", "owned": True, "started_by_call": True})["state"] == "ready"
    assert json.loads(saved)["pid"] == replacement["pid"]
    assert b.stop_if_started(replacement)["state"] == "off"


def test_timeout_releases_only_own_start(controllers, monkeypatch):
    a, b = controllers
    monkeypatch.setattr(local_qwen, "_healthy", lambda _port: False)
    with pytest.raises(RuntimeError, match="Timed out"):
        a.ensure_running(timeout=.4)
    assert a.status()["state"] == "off"
    launched = b.start(wait=False)
    with pytest.raises(RuntimeError, match="Timed out"):
        a.ensure_running(timeout=.4)
    assert b.status()["pid"] == launched["pid"]


@pytest.mark.parametrize("entry", ["benchmarks.gym.runner", "benchmarks.v2_pro_bench", "benchmarks.endurance_1h",
                                   "darkwing.cli.main", "darkwing.web.server"])
def test_normal_entry_point_preserves_interactive_server(controllers, monkeypatch, tmp_path, entry):
    a, b = controllers
    original = a.ensure_running(timeout=8)
    mod = importlib.import_module(entry)
    monkeypatch.setattr(mod, "QwenControl", lambda: b)
    monkeypatch.setattr(sys, "argv", ["test"])

    class EndTrial(KeyboardInterrupt):
        pass

    def interrupt(*args, **kwargs):
        raise EndTrial

    if entry.startswith("benchmarks."):
        monkeypatch.setattr(mod, "ROOT_DIR", tmp_path)
        if entry.endswith("gym.runner"):
            monkeypatch.setattr(mod, "get_tasks", interrupt)
        elif entry.endswith("v2_pro_bench"):
            monkeypatch.setattr(mod, "_v01_impact_multifile_refactor", interrupt)
        else:
            monkeypatch.setattr(mod, "TORTURE_FUNCS", [interrupt])
        run = mod.main
    elif entry.endswith("cli.main"):
        monkeypatch.setattr(mod, "save_default_config_if_missing", lambda: None)
        monkeypatch.setattr(mod, "load_config", lambda: {})
        monkeypatch.setattr(mod, "DarkwingAgent", interrupt)

        def run():
            mod.main(["--auto-qwen", "-q", "test"])
    else:
        monkeypatch.setattr(mod, "create_app", interrupt)

        def run():
            mod.run_web_server(auto_qwen=True)

    with pytest.raises(EndTrial):
        run()
    import time

    deadline = time.monotonic() + 3.0
    st = a.status()
    while st["state"] == "loading" and time.monotonic() < deadline:
        time.sleep(0.1)
        st = a.status()
    assert st["pid"] == original["pid"]
    assert st["state"] == "ready"


def test_strata_launch_ownership_and_timeout_cleanup(tmp_path, monkeypatch):
    script = tmp_path / "strata_standin.py"
    script.write_text(
        "import json, sys\nfrom http.server import BaseHTTPRequestHandler, HTTPServer\n"
        f"MODEL = {local_qwen.STRATA_MODEL!r}\n"
        "class Handler(BaseHTTPRequestHandler):\n"
        "    def do_GET(self):\n"
        "        body = {'data':[{'id': MODEL}]} if self.path == '/v1/models' else {'status':'ok'}\n"
        "        self.send_response(200)\n        self.end_headers()\n"
        "        self.wfile.write(json.dumps(body).encode())\n"
        "HTTPServer(('127.0.0.1',int(sys.argv[1])),Handler).serve_forever()\n"
    )
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    monkeypatch.setattr(local_qwen, "build_strata_command", lambda p: [sys.executable, str(script), str(p)])
    a, b = [local_qwen.StrataControl(port=port, state_root=tmp_path / "strata_ctrl") for _ in range(2)]
    try:
        first = a.ensure_running(timeout=8)
        assert first["state"] == "ready" and first["started_by_call"] is True and first.get("instance_id")
        second = b.ensure_running(timeout=8)
        assert second["state"] == "ready" and second["started_by_call"] is False and second["pid"] == first["pid"]
        assert b.stop_if_started(second)["state"] == "ready"
        assert a.stop_if_started(first)["state"] == "off"

        # Timeout must roll back only the process launched by that failing call
        monkeypatch.setattr(local_qwen, "_strata_healthy", lambda *_a, **_kw: False)
        with pytest.raises(RuntimeError, match="timed out|failed"):
            a.ensure_running(timeout=0.4)
        assert a.status()["state"] == "off"
    finally:
        a.stop(timeout=2)

