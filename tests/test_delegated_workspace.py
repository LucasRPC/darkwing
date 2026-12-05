"""Worker isolation through the public delegation and apply entry points."""
import json
from pathlib import Path
import subprocess

import pytest

from darkwing.tools.delegate_tool import DelegationManager
from darkwing.tools.turn_undo import TurnUndoManager


def git(cwd, *args):
    return subprocess.check_output(["git", "-C", str(cwd), *args], stderr=subprocess.PIPE)


@pytest.fixture
def package(tmp_path, monkeypatch):
    monkeypatch.setenv("DARKWING_WORKTREE_SUBAGENTS", "always")
    monkeypatch.setenv("DARKWING_HYBRID_ROUTER", "0")
    monkeypatch.setenv("DARKWING_WORKTREE_TRACKED_SNAPSHOT", "1")
    pkg = tmp_path / "lib" / "release"
    pkg.mkdir(parents=True)
    git(tmp_path, "init", "-q")
    for key, value in [("user.name", "Fixture"), ("user.email", "fixture@local"), ("core.autocrlf", "false")]:
        git(tmp_path, "config", key, value)
    (tmp_path / ".gitignore").write_bytes(b"private.txt\n")
    (tmp_path / "channel.txt").write_bytes(b"root\n")
    (pkg / "channel.txt").write_bytes(b"committed\n")
    (pkg / "asset.bin").write_bytes(b"\0\x80\r\n")
    git(pkg, "add", "-A", ":/")
    git(pkg, "commit", "-qm", "base")
    (pkg / "channel.txt").write_bytes(b"staged\n")
    (pkg / "added.txt").write_bytes(b"new staged file\n")
    git(pkg, "add", "-u")
    git(pkg, "add", "added.txt")
    (pkg / "channel.txt").write_bytes(b"working\n")
    (pkg / "scratch.txt").write_bytes(b"notes")
    (pkg / "private.txt").write_bytes(b"private")
    return pkg


def manager(pkg, factory, undo=None):
    return DelegationManager(cwd=str(pkg), primary_model="fixture", primary_base_url="",
                             agent_factory=factory, undo_mgr=undo)


@pytest.mark.parametrize("collision", [True, False])
def test_apply_worker_delta_after_restart(package, collision):
    pkg = package
    root = pkg.parents[1]
    index = root / ".git/index"
    original_index = index.read_bytes()
    head = git(pkg, "rev-parse", "HEAD")
    closed = []

    class Worker:
        def __init__(self, cwd, **kwargs):
            self.cwd = Path(cwd)

        def run(self, prompt):
            assert (self.cwd / "added.txt").read_bytes() == b"new staged file\n"
            assert not (self.cwd / "scratch.txt").exists()
            assert not (self.cwd / "private.txt").exists()
            (self.cwd / "handoff.txt").write_bytes((self.cwd / "channel.txt").read_bytes())
            (self.cwd / "asset.bin").write_bytes(b"\0\xff\n\x81")
            return {"final_response": "worker finished"}

        def close(self):
            closed.append(True)

    receipt = json.loads(manager(pkg, Worker).delegate(goal="Build handoff"))["results"][0]
    assert receipt["status"] == "completed", receipt
    assert closed == [True]
    meta = receipt["worktree"]
    assert meta["base_source"] == "tracked working files" and meta["pruned"]
    branch = meta["branch"]
    assert git(pkg, "show", f"{branch}:lib/release/handoff.txt") == b"working\n"
    assert index.read_bytes() == original_index
    assert not (pkg / "handoff.txt").exists()
    assert (root / ".gitignore").read_bytes() == b"private.txt\n"
    (pkg / "channel.txt").write_bytes(b"parent changed again\n")
    if collision:
        (pkg / "handoff.txt").write_bytes(b"parent artifact\n")
    undo = TurnUndoManager(enabled=True)
    new_manager = manager(pkg, None, undo)
    applied = json.loads(new_manager.delegate(action="apply_worktree", branch=branch))
    if collision:
        assert not applied["success"]
        assert (pkg / "handoff.txt").read_bytes() == b"parent artifact\n"
        assert (pkg / "asset.bin").read_bytes() == b"\0\x80\r\n"
        assert not undo._turns
    else:
        assert applied["success"] and applied["applied"], applied
        assert (pkg / "handoff.txt").read_bytes() == b"working\n"
        assert (pkg / "asset.bin").read_bytes() == b"\0\xff\n\x81"
        assert undo.undo_turns()["success"]
        assert not (pkg / "handoff.txt").exists()
        assert (pkg / "asset.bin").read_bytes() == b"\0\x80\r\n"
    assert (pkg / "channel.txt").read_bytes() == b"parent changed again\n"
    assert git(pkg, "rev-parse", "HEAD") == head
    assert git(pkg, "show", ":lib/release/channel.txt") == b"staged\n"
    assert index.read_bytes() == original_index


def test_committed_view_and_iteration_limit(package, monkeypatch):
    monkeypatch.delenv("DARKWING_WORKTREE_TRACKED_SNAPSHOT")
    closed = []

    class Worker:
        def __init__(self, cwd, **kwargs):
            self.cwd = Path(cwd)

        def run(self, prompt):
            assert (self.cwd / "channel.txt").read_bytes() == b"committed\n"
            return {"max_iterations_reached": True}

        def close(self):
            closed.append(True)

    mgr = manager(package, Worker)
    mgr.primary_model = "gpt-6-luna"
    receipt = json.loads(mgr.delegate(goal="Inspect package"))["results"][0]
    assert receipt["status"] == "incomplete", receipt
    assert receipt["routed_to"] == "luna"
    assert receipt["worktree"]["base_source"] == "committed HEAD"
    assert closed == [True]


def test_detached_worker_retains_unsaved_artifact(package):
    class Worker:
        def __init__(self, cwd, **kwargs):
            self.cwd = Path(cwd)

        def run(self, prompt):
            git(self.cwd, "checkout", "--detach", "-q")
            (self.cwd / "partial.bin").write_bytes(b"kept\0")
            raise RuntimeError("worker stopped")

    receipt = json.loads(manager(package, Worker).delegate(goal="Draft package"))["results"][0]
    assert receipt["status"] == "failed"
    meta = receipt["worktree"]
    assert not meta["pruned"] and "apply_hint" not in receipt
    assert (Path(meta["path"]) / "lib/release/partial.bin").read_bytes() == b"kept\0"


def test_committed_worker_after_parent_switches_branch(package, monkeypatch):
    monkeypatch.delenv("DARKWING_WORKTREE_TRACKED_SNAPSHOT")
    root = package.parents[1]
    previous = git(root, "rev-parse", "HEAD").decode().strip()
    unrelated = root / "only-on-initial-branch.txt"
    unrelated.write_bytes(b"old branch only\n")
    git(root, "add", unrelated.name)
    git(root, "commit", "--only", "-qm", "starting branch feature", "--", unrelated.name)

    class Worker:
        def __init__(self, cwd, **kwargs):
            self.cwd = Path(cwd)

        def run(self, prompt):
            (self.cwd / "handoff.txt").write_bytes(b"worker only\n")
            return {"final_response": "done"}

    receipt = json.loads(manager(package, Worker).delegate(goal="Create handoff"))["results"][0]
    branch = receipt["worktree"]["branch"]
    git(root, "switch", "-qc", "destination", previous)
    assert not unrelated.exists()
    applied = json.loads(manager(package, None).delegate(action="apply_worktree", branch=branch))
    assert applied["success"] and applied["applied"], applied
    assert (package / "handoff.txt").read_bytes() == b"worker only\n"
    assert not unrelated.exists()

