"""A foreground tool's grandchildren must stop when the Windows agent exits."""

import http.client
import json
import os
from pathlib import Path
import subprocess
import sys

import psutil
import pytest

from darkwing.tools.terminal_tool import TerminalManager, _is_persistent_service_command


def test_service_name_arguments_do_not_detach_normal_commands():
    assert not _is_persistent_service_command("rg uvicorn src")
    assert not _is_persistent_service_command("echo nginx")
    assert _is_persistent_service_command("python -m uvicorn app:main")
    assert _is_persistent_service_command("cd site && /bin/nginx")


def test_persistent_job_keeps_final_output_and_releases_log(tmp_path):
    mgr = TerminalManager(tmp_path)
    try:
        (tmp_path / "log.py").write_text("print('ready')\nraise SystemExit(7)\n")
        job = json.loads(mgr.run_command("python log.py", background=True, notify=False))
        result = json.loads(mgr.manage_process("wait", job["job_id"], timeout=10))
        assert result["exit_code"] == 7 and "ready" in result["output"]
        assert mgr._jobs[job["job_id"]].service_log is None
        assert not mgr.drain_notifications()
    finally:
        mgr.cleanup(kill_persistent=True)


@pytest.mark.parametrize("background", [True, False])
def test_http_server_responds_after_launcher_exits(tmp_path, background):
    (tmp_path / "page.html").write_bytes(b"preview")
    host = """
import json, psutil, re, sys, time
from darkwing.tools.terminal_tool import TerminalManager
mgr = TerminalManager('.')
cmd = f'"{sys.executable}" -u -m http.server 0 --bind 127.0.0.1'
job = json.loads(mgr.run_command(cmd, background=sys.argv[1]=='True', elastic_detach_s=0.2))
try:
    assert job["persist_on_exit"]
    for _ in range(100):
        output = json.loads(mgr.manage_process("output", job["job_id"]))["output"]
        port = re.search(r"port ([0-9]+)", output)
        if port:
            proc = psutil.Process(job["pid"])
            print(json.dumps([int(port[1]), [proc.pid] + [p.pid for p in proc.children(recursive=True)]]))
            break
        time.sleep(0.05)
    else:
        raise AssertionError(output)
except BaseException:
    mgr.cleanup(kill_persistent=True)
    raise
mgr.cleanup()
"""
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1]))
    result = subprocess.run([sys.executable, "-c", host, str(background)], env=env,
                            cwd=tmp_path, capture_output=True, timeout=15, check=True)
    port, pids = json.loads(result.stdout)
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
    try:
        conn.request("GET", "/page.html")
        assert conn.getresponse().read() == b"preview"
    finally:
        conn.close()
        for pid in reversed(pids):
            try:
                proc = psutil.Process(pid)
                if "http.server" in " ".join(proc.cmdline()):
                    proc.terminate()
                    proc.wait(timeout=3)
            except psutil.NoSuchProcess:
                pass


@pytest.mark.skipif(os.name != "nt", reason="Windows process ownership")
@pytest.mark.parametrize("route", ["terminal", "code_mode"])
def test_foreground_tree_dies_with_client(tmp_path: Path, route: str) -> None:
    (tmp_path / "grandchild.py").write_text(
        "import os, time\nfrom pathlib import Path\n"
        "Path('pid.tmp').write_text(str(os.getpid()))\n"
        "Path('pid.tmp').rename('started')\n"
        "time.sleep(1.0)\nPath('late-write').touch()\n"
    )
    (tmp_path / "work.py").write_text(
        "import subprocess, sys\nsubprocess.run([sys.executable, 'grandchild.py'], check=True)\n"
    )
    host = """
import os, sys, threading, time
from pathlib import Path
from darkwing.tools.code_mode import CodeModeKernel
from darkwing.tools.terminal_tool import TerminalManager
def fault():
    while not Path('started').exists():
        time.sleep(0.01)
    os._exit(73)
manager = TerminalManager(Path.cwd())
threading.Thread(target=fault, daemon=True).start()
if sys.argv[1] == 'terminal':
    manager.run_command('python work.py')
else:
    CodeModeKernel(cwd=os.getcwd(), terminal_mgr=manager).execute("dw.sh('python work.py')")
"""
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1]))
    result = subprocess.run(
        [sys.executable, "-c", host, route], env=env, cwd=tmp_path,
        timeout=15, creationflags=subprocess.CREATE_NO_WINDOW,
    )
    assert result.returncode == 73, "fixture did not crash during the command"
    pid = int((tmp_path / "started").read_text())
    try:
        psutil.Process(pid).wait(timeout=4)
    except psutil.NoSuchProcess:
        pass
    assert not (tmp_path / "late-write").exists()


@pytest.mark.skipif(os.name != "nt", reason="Windows process ownership")
def test_failed_foreground_setup_does_not_run_command(tmp_path: Path, monkeypatch) -> None:
    def deny_resume(proc):
        raise psutil.AccessDenied(proc.pid)

    monkeypatch.setattr(psutil.Process, "resume", deny_resume)
    (tmp_path / "work.py").write_text("from pathlib import Path\nPath('ran').touch()\n")
    result = json.loads(TerminalManager(tmp_path).run_command("python work.py"))
    assert result["exit_code"] == 127
    assert "resume" in result["error"]
    assert not (tmp_path / "ran").exists()
