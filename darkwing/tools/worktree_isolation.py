"""Parallel subagent git-worktree isolation and atomic branch application."""

from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from typing import Any, Callable, Optional
import uuid


_GIT_TIMEOUT = 30
_BRANCH_PREFIX = "darkwing-subagent/"


def worktree_isolation_enabled(task_count: int = 1, *, concurrent: bool = False) -> bool:
    raw = os.environ.get("DARKWING_WORKTREE_SUBAGENTS", "1").strip().lower()
    if raw in ("0", "false", "no", "off"):
        return False
    if raw in ("always", "all"):
        return True
    return int(task_count or 1) > 1 or bool(concurrent)


def _run_git(args: list[str], cwd: str, *, index: Optional[str] = None, binary: bool = False,
             stdin=None, stdout=None) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    env["GIT_TERMINAL_PROMPT"] = "0"
    if index is not None:
        env["GIT_INDEX_FILE"] = index
    return subprocess.run(
        ["git", *args],
        cwd=cwd,
        stdout=subprocess.PIPE if stdout is None else stdout,
        stderr=subprocess.PIPE,
        text=not binary,
        encoding=None if binary else "utf-8",
        errors=None if binary else "replace",
        timeout=_GIT_TIMEOUT,
        stdin=subprocess.DEVNULL if stdin is None else stdin,
        env=env,
        check=False,
    )


def resolve_repo_root(path: Optional[str]) -> Optional[str]:
    if not path or not os.path.isdir(path):
        return None
    res = _run_git(["rev-parse", "--show-toplevel"], cwd=path)
    return res.stdout.strip() if res.returncode == 0 and res.stdout.strip() else None


def _tracked_base(repo: str, head: str) -> str:
    """Build the worker's base using a private index and the caller's visible tracked files."""
    dirty = _run_git(["diff", "--quiet", "--no-ext-diff", head, "--"], repo)
    if dirty.returncode == 0:
        return head
    if dirty.returncode != 1:
        raise OSError(dirty.stderr.strip() or "Unable to inspect tracked workspace")
    location = _run_git(["rev-parse", "--path-format=absolute", "--git-path", "index"], repo)
    location.check_returncode()
    with tempfile.TemporaryDirectory(prefix="darkwing-worker-index-") as temp:
        index = str(Path(temp) / "index")
        real_index = Path(location.stdout.rstrip("\r\n"))
        if real_index.exists():
            shutil.copyfile(real_index, index)
        _run_git(["-c", "core.splitIndex=false", "add", "-u", "--", "."], repo, index=index).check_returncode()
        tree = _run_git(["write-tree"], repo, index=index)
        tree.check_returncode()
    commit = _run_git(["-c", "user.name=Darkwing Subagent", "-c", "user.email=darkwing-subagent@local",
                       "commit-tree", tree.stdout.strip(), "-p", head, "-m", "Darkwing tracked workspace snapshot"], repo)
    commit.check_returncode()
    snapshot = commit.stdout.strip()
    _run_git(["diff", "--quiet", "--no-ext-diff", snapshot, "--"], repo).check_returncode()
    return snapshot


def create_subagent_worktree(parent_cwd: str, subagent_id: Optional[str] = None) -> Optional[dict[str, str]]:
    repo_root = resolve_repo_root(parent_cwd)
    if not repo_root:
        return None
    wt_name = f"subagent-{(subagent_id or uuid.uuid4().hex[:8]).replace('/', '-')}"
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", wt_name):
        return None
    base = _run_git(["rev-parse", "HEAD"], cwd=repo_root)
    admin = _run_git(["rev-parse", "--absolute-git-dir"], repo_root)
    if base.returncode or admin.returncode:
        return None
    head = base.stdout.strip()
    try:
        base_commit = _tracked_base(repo_root, head) if os.environ.get("DARKWING_WORKTREE_TRACKED_SNAPSHOT") == "1" else head
    except (OSError, subprocess.SubprocessError):
        return None
    snapshot = base_commit != head
    # The branch carries its own base across process restarts and parent branch switches.
    branch = f"{_BRANCH_PREFIX}v1/{base_commit}/{wt_name}"
    wt_path = Path(admin.stdout.rstrip("\r\n")) / "darkwing-checkouts" / wt_name
    wt_path.parent.mkdir(parents=True, exist_ok=True)
    added = _run_git(["worktree", "add", str(wt_path), "-b", branch, base_commit], cwd=repo_root)
    if added.returncode != 0:
        return None
    run_cwd = wt_path / Path(parent_cwd).resolve().relative_to(Path(repo_root).resolve())
    info = {"path": str(wt_path), "cwd": str(run_cwd), "branch": branch, "repo_root": repo_root,
            "base_commit": base_commit, "base_source": "tracked working files" if snapshot else "committed HEAD"}
    if not run_cwd.is_dir():
        finalize_subagent_worktree(info)
        return None
    return info


def finalize_subagent_worktree(info: dict[str, str], *, prune: bool = True) -> dict[str, Any]:
    path, branch, repo_root, base_commit = info["path"], info["branch"], info["repo_root"], info["base_commit"]
    payload: dict[str, Any] = {"path": path, "branch": branch, "commits": 0, "dirty": False, "pruned": False,
                               "base_commit": base_commit, "base_source": info.get("base_source", "committed HEAD")}
    if not os.path.isdir(path):
        return {**payload, "dirty": None, "error": "Worker checkout is missing; cannot verify its final state."}

    rev = _run_git(["rev-list", "--count", f"{base_commit}..HEAD"], cwd=path)
    owner = _run_git(["symbolic-ref", "-q", "HEAD"], cwd=path)
    st = _run_git(["status", "--porcelain", "--untracked-files=normal"], cwd=path)
    if rev.returncode or st.returncode or owner.stdout.strip() != f"refs/heads/{branch}":
        return {**payload, "dirty": None, "error": "Cannot confirm the worker's branch and state. Checkout retained."}
    payload["commits"] = int(rev.stdout.strip() or 0)
    payload["dirty"] = bool(st.stdout.strip())

    # Never silently discard uncommitted worker edits: snapshot tracked + untracked changes onto the worker branch!
    if payload["dirty"]:
        add_res = _run_git(["add", "-A"], cwd=path)
        if add_res.returncode == 0:
            cm_res = _run_git(
                [
                    "-c", "user.name=Darkwing Subagent",
                    "-c", "user.email=darkwing-subagent@local",
                    "commit", "--no-verify", "-m", "darkwing-subagent: snapshot uncommitted edits",
                ],
                cwd=path,
            )
            if cm_res.returncode == 0:
                payload["auto_committed"] = True
                rev2 = _run_git(["rev-list", "--count", f"{base_commit}..HEAD"], cwd=path)
                st2 = _run_git(["status", "--porcelain", "--untracked-files=normal"], cwd=path)
                if rev2.returncode or st2.returncode:
                    return {**payload, "dirty": None, "error": "Cannot verify the worker snapshot. Checkout retained."}
                payload["commits"] = int(rev2.stdout.strip() or 0)
                payload["dirty"] = bool(st2.stdout.strip())

    if payload["commits"] > 0 or payload["dirty"]:
        diff = _run_git(["diff", "--stat", base_commit], cwd=path)
        if diff.returncode == 0 and diff.stdout.strip():
            payload["diff_stat"] = diff.stdout.strip()

    # Safety net: refuse to prune if uncommitted edits could not be safely committed to the branch!
    if prune and not payload["dirty"]:
        rem = _run_git(["worktree", "remove", path], cwd=repo_root)
        if rem.returncode == 0:
            payload["pruned"] = True
            if payload["commits"] == 0:
                _run_git(["update-ref", "-d", f"refs/heads/{branch}", base_commit], repo_root)
    return payload


def apply_worktree_branch_to_parent(
    repo_root: str,
    branch: str,
    *,
    base_commit: str = "",
    before_write: Optional[Callable[[Path], object]] = None,
    after_write: Optional[Callable[[Path], object]] = None,
) -> dict[str, Any]:
    if not repo_root or not branch or branch.startswith("-") or not branch.startswith(_BRANCH_PREFIX):
        return {"success": False, "error": f"Branch must start with '{_BRANCH_PREFIX}'"}
    if _run_git(["check-ref-format", f"refs/heads/{branch}"], repo_root).returncode:
        return {"success": False, "error": "Invalid worker branch name"}
    tip = _run_git(["rev-parse", "--verify", f"refs/heads/{branch}^{{commit}}"], repo_root)
    if tip.returncode:
        return {"success": False, "error": "Worker branch is unavailable"}
    if branch.startswith(_BRANCH_PREFIX + "v1/"):
        recorded = branch.split("/", 3)[2]
        if not re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", recorded) or (base_commit and base_commit != recorded):
            return {"success": False, "error": "Invalid worker base in branch name"}
        base_commit = recorded
    elif branch.startswith(_BRANCH_PREFIX + "wip-"):
        stored = _run_git(["config", "--local", "--get", f"branch.{branch}.darkwingBase"], repo_root)
        if base_commit and stored.stdout.strip() != base_commit:
            return {"success": False, "error": "Recorded workspace base changed since delegation"}
        base_commit = stored.stdout.strip()
        if not re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", base_commit):
            return {"success": False, "error": "The worker's tracked workspace base is unavailable; cannot isolate its edits."}
    head = tip.stdout.strip()
    if base_commit and _run_git(["merge-base", "--is-ancestor", base_commit, head], repo_root).returncode:
        return {"success": False, "error": "Worker history diverged from its recorded base"}
    diff_range = f"{base_commit}..{head}" if base_commit else f"HEAD...{head}"
    with tempfile.TemporaryFile() as patch:
        diff = _run_git(["diff", "--binary", "--full-index", "--no-color", "--no-ext-diff", "--no-textconv",
                         "--src-prefix=a/", "--dst-prefix=b/", diff_range, "--"], repo_root, stdout=patch)
        if diff.returncode:
            return {"success": False, "error": diff.stderr.strip() or "git diff failed"}
        if patch.tell() == 0:
            return {"success": True, "applied": False, "note": "No diff to apply"}
        patch.seek(0)
        chk = _run_git(["apply", "--check", "--whitespace=nowarn", "-"], repo_root, stdin=patch)
        if chk.returncode:
            return {"success": False, "error": chk.stderr.strip() or "git apply --check failed"}
        touched_paths: list[Path] = []
        if before_write is not None or after_write is not None:
            paths = _run_git(["diff", "--no-renames", "--name-only", "-z", diff_range, "--"], repo_root, binary=True)
            if paths.returncode:
                return {"success": False, "error": "Could not identify files to snapshot before apply"}
            for rel in paths.stdout.split(b"\0"):
                if rel:
                    p_abs = Path(repo_root) / os.fsdecode(rel)
                    touched_paths.append(p_abs)
                    if before_write is not None:
                        before_write(p_abs)
        patch.seek(0)
        ap = _run_git(["apply", "--whitespace=nowarn", "-"], repo_root, stdin=patch)
        if ap.returncode:
            return {"success": False, "error": ap.stderr.strip() or "git apply failed"}
        if after_write is not None:
            for p_abs in touched_paths:
                after_write(p_abs)
    stat = _run_git(["diff", "--stat", diff_range], cwd=repo_root)
    return {"success": True, "applied": True, "branch": branch, "diff_stat": stat.stdout.strip()}
