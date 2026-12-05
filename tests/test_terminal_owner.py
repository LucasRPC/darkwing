"""A foreground tool's grandchildren must stop when the Windows agent exits."""

import json
import os
from pathlib import Path
import subprocess
import sys

import psutil
import pytest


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
    from darkwing.tools.terminal_tool import TerminalManager

    def deny_resume(proc):
        raise psutil.AccessDenied(proc.pid)

    monkeypatch.setattr(psutil.Process, "resume", deny_resume)
    (tmp_path / "work.py").write_text("from pathlib import Path\nPath('ran').touch()\n")
    result = json.loads(TerminalManager(tmp_path).run_command("python work.py"))
    assert result["exit_code"] == 127
    assert "resume" in result["error"]
    assert not (tmp_path / "ran").exists()
