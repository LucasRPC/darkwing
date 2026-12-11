"""Run the installed protocol stack against a deterministic loopback endpoint."""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
import sys
import threading

import pytest


ROOT = Path(__file__).resolve().parents[1]


def run_cli(root, *args, stdin=""):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("DARKWING_", "OPENAI_"))}
    env.update(DARKWING_HOME=str(root / "state"), DARKWING_LOCAL_ONLY="1",
               DARKWING_TRANSIENT_RETRIES="0", PYTHONUTF8="1", NO_PROXY="127.0.0.1")
    return subprocess.run(
        [sys.executable, "-m", "darkwing.cli.main", *args],
        input=stdin, capture_output=True, encoding="utf-8", cwd=ROOT, env=env, timeout=45,
    )


@pytest.mark.parametrize("stream", [True, False])
def test_cli_round_trip(tmp_path, stream):
    repo = tmp_path / "workspace"
    repo.mkdir()
    (repo / "sample.txt").write_text("test-result-475", encoding="utf-8")
    trajectory = tmp_path / "artifacts" / "run.json"
    calls = []

    class Endpoint(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_error(404)

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path != "/v1/chat/completions":
                self.send_error(404)
                return
            calls.append(body)
            first = len(calls) == 1
            reason = "tool_calls" if first else "stop"
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream" if stream else "application/json")
            self.end_headers()
            base = dict(id="test", model="fixture", created=1)
            if stream:
                def emit(delta, finish=None):
                    packet = dict(base, object="chat.completion.chunk",
                                  choices=[dict(index=0, delta=delta, finish_reason=finish)])
                    self.wfile.write(f"data: {json.dumps(packet)}\n\n".encode())

                if first:
                    for i, (name, part) in enumerate([("read_", '{"path":'), ("file", '"sample.txt"}')]):
                        call = dict(index=0, function=dict(name=name, arguments=part))
                        if not i:
                            call.update(id="read1", type="function")
                        emit(dict(tool_calls=[call]))
                else:
                    for text in ("<thi", "nk>internal</th", "ink>done", "-475"):
                        emit(dict(content=text))
                emit({}, reason)
                self.wfile.write(b"data: [DONE]\n\n")
            else:
                message = dict(role="assistant", content="done-475")
                if first:
                    call = dict(id="read1", type="function",
                                function=dict(name="read_file", arguments='{"path":"sample.txt"}'))
                    message.update(content=None, tool_calls=[call])
                packet = dict(base, object="chat.completion",
                              choices=[dict(index=0, message=message, finish_reason=reason)])
                self.wfile.write(json.dumps(packet).encode())

    with ThreadingHTTPServer(("127.0.0.1", 0), Endpoint) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            proc = run_cli(
                tmp_path, "--cwd", str(repo), "--model", "fixture", "--provider", "custom-openai",
                "--api-key", "dummy", "--base-url", f"http://127.0.0.1:{server.server_port}/v1",
                "--trajectory-out", str(trajectory), "--max-iterations", "3",
                *([] if stream else ["--no-stream"]), "-q", "-", stdin="Read sample.txt",
            )
        finally:
            server.shutdown()
            thread.join()
    assert proc.returncode == 0, (proc.stdout, proc.stderr)
    assert proc.stdout.strip() == "done-475"
    assert len(calls) == 2
    assert all(bool(call.get("stream")) == stream for call in calls)
    assert any(m["role"] == "tool" and "test-result-475" in m["content"] for m in calls[1]["messages"])
    saved = json.loads(trajectory.read_text(encoding="utf-8"))
    assert saved["finish_reason"] == "completed"
    assert saved["api_calls"] == 2
    assert saved["tools_used"] == ["read_file"]
    assert saved["final_response"] == "done-475"
    assert list(trajectory.parent.iterdir()) == [trajectory]


@pytest.mark.parametrize("args", [("-q", "-"), ("--max-iterations", "-1", "-q", "hi")])
def test_invalid_input_exits_before_setup(tmp_path, args):
    proc = run_cli(tmp_path, *args)
    assert proc.returncode == 2
    assert not (tmp_path / "state").exists()


def test_help_never_loads_ui_or_sdk(tmp_path):
    script = ("import sys; from darkwing.cli.main import main\n"
              "try: main(['--help'])\n"
              "finally: assert not {'openai', 'prompt_toolkit', 'darkwing.core.agent'} & sys.modules.keys()")
    result = subprocess.run([sys.executable, "-c", script], cwd=ROOT, capture_output=True, timeout=15)
    assert result.returncode == 0, result.stderr
    assert b"Workspace and prompt" in result.stdout


def test_interactive_commands_and_long_path(tmp_path):
    workspace = tmp_path / ("workspace-" + "a" * 48)
    workspace.mkdir()
    proc = run_cli(tmp_path, "--model", "test-model", "--cwd", str(workspace),
                   stdin="/status\n/help\n/new\n/exit\n")
    assert proc.returncode == 0, proc.stderr
    assert "DARKWING" in proc.stdout
    assert "test-model" in proc.stdout
    assert "Context Gauge" in proc.stdout
    assert "Changes and routing" in proc.stdout
    assert "Started fresh session" in proc.stdout
    assert "Traceback" not in proc.stderr


def test_http_failure_has_error_exit_and_trajectory(tmp_path):
    class Endpoint(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_error(404)

        def do_POST(self):
            self.send_error(400, "fixture rejected")

    path = tmp_path / "failure.json"
    with ThreadingHTTPServer(("127.0.0.1", 0), Endpoint) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            proc = run_cli(tmp_path, "--cwd", str(tmp_path), "--model", "fixture",
                           "--provider", "custom-openai", "--api-key", "dummy",
                           "--base-url", f"http://127.0.0.1:{server.server_port}/v1",
                           "--trajectory-out", str(path), "-q", "hello")
        finally:
            server.shutdown()
            thread.join()
    assert proc.returncode == 1
    assert "Error:" in proc.stderr
    assert "Traceback" not in proc.stderr
    assert json.loads(path.read_text(encoding="utf-8"))["finish_reason"] == "error"
