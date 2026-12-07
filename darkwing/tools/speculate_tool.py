"""Speculative try-before-commit sandbox + differential testing tool for Darkwing.

Lets the model test risky patches in an isolated ephemeral copy/worktree, run verification
(and optional old-vs-new differential tests), and ONLY promote changes to the real workspace
when verification passes — keeping failed blind alleys off disk and out of dirty diffs.
"""

from __future__ import annotations

import difflib
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any, Optional

from darkwing.tools.command_guard import authorize_command
from darkwing.tools.file_ops import patch_tool
from darkwing.tools.file_safety import resolve_safe_path
from darkwing.tools.turn_undo import TurnUndoManager, extract_v4a_paths
from darkwing.tools.windows_fast_exec import build_exec_argv

_IGNORE_COPY = shutil.ignore_patterns(
    ".git", ".venv", "venv", "node_modules", "__pycache__", ".pytest_cache",
    ".ruff_cache", ".mypy_cache", ".worktrees", "results", "dist", "build",
)


def _run_cmd_in_dir(command: str, cwd: str, timeout: int = 60) -> dict[str, Any]:
    allowed, reason = authorize_command(command)
    if not allowed:
        return {"exit_code": 126, "output": reason, "blocked": True}
    argv, _ = build_exec_argv(command)
    env = os.environ.copy()
    import sys
    venv_bin = str(Path(sys.executable).parent)
    if not env.get("PATH", "").startswith(venv_bin):
        env["PATH"] = venv_bin + os.pathsep + env.get("PATH", "")
    try:
        res = subprocess.run(
            argv,
            cwd=cwd,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=max(1, min(int(timeout), 180)),
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            check=False,
        )
        return {"exit_code": int(res.returncode), "output": (res.stdout or "")}
    except subprocess.TimeoutExpired:
        return {"exit_code": 124, "output": f"Timed out after {timeout}s"}
    except OSError as exc:
        return {"exit_code": 127, "output": str(exc)}


def _collect_target_rel_paths(
    cwd: str,
    *,
    mode: str,
    path: Optional[str],
    patch: Optional[str],
) -> list[str]:
    root = Path(cwd).resolve()
    raws: list[str] = []
    if mode == "patch" and isinstance(patch, str):
        raws.extend(extract_v4a_paths(patch))
    elif path:
        raws.append(path)
    rels: list[str] = []
    for raw in raws:
        resolved = resolve_safe_path(raw, cwd)
        rel = resolved.relative_to(root).as_posix()
        if rel not in rels:
            rels.append(rel)
    return rels


def _snapshot_target_files(root: Path, rel_targets: list[str]) -> dict[str, tuple[bool, bytes]]:
    """Capture exact (existed, sha256) fingerprints for target files before speculative work."""
    snap: dict[str, tuple[bool, bytes]] = {}
    for rel in rel_targets:
        fp = root / rel
        if fp.is_file():
            snap[rel] = (True, hashlib.sha256(fp.read_bytes()).digest())
        else:
            snap[rel] = (False, b"")
    return snap


def speculate_patch_tool(
    *,
    cwd: str,
    verify_command: str,
    mode: str = "replace",
    path: Optional[str] = None,
    old_string: Optional[str] = None,
    new_string: Optional[str] = None,
    edits: Optional[Any] = None,
    replace_all: bool = False,
    patch: Optional[str] = None,
    differential_command: Optional[str] = None,
    auto_promote: bool = True,
    timeout: int = 60,
    undo_mgr: Optional[TurnUndoManager] = None,
) -> str:
    """Apply candidate patch in an isolated sandbox, verify, and promote ONLY on pass."""
    vcmd = (verify_command or "").strip()
    if not vcmd:
        return json.dumps({"error": "verify_command is required for speculate"})

    root = Path(cwd).resolve()
    if not root.is_dir():
        return json.dumps({"error": f"Workspace not found: {cwd}"})

    m = (mode or "replace").strip().lower()
    try:
        rel_targets = _collect_target_rel_paths(str(root), mode=m, path=path, patch=patch)
    except ValueError as exc:
        return json.dumps({"error": f"Invalid target path: {exc}"})
    if not rel_targets:
        return json.dumps({"error": "Provide path (+ old_string/new_string or edits) or mode='patch' with V4A patch"})

    # Capture exact pre-speculation fingerprints of all target files so promotion NEVER clobbers newer edits
    pre_snapshot = _snapshot_target_files(root, rel_targets)

    with tempfile.TemporaryDirectory(prefix="dw_speculate_") as td:
        # Optional baseline differential command runs inside an ISOLATED copy — NEVER in the real workspace!
        baseline_diff_run: Optional[dict[str, Any]] = None
        if differential_command and differential_command.strip():
            baseline_sandbox = Path(td) / "baseline"
            shutil.copytree(root, baseline_sandbox, ignore=_IGNORE_COPY, dirs_exist_ok=False)
            baseline_diff_run = _run_cmd_in_dir(differential_command.strip(), str(baseline_sandbox), timeout=timeout)

        sandbox = Path(td) / "ws"
        shutil.copytree(root, sandbox, ignore=_IGNORE_COPY, dirs_exist_ok=False)

        # Apply candidate patch ONLY inside sandbox
        patch_res = json.loads(
            patch_tool(
                cwd=str(sandbox),
                mode=m,
                path=rel_targets[0] if m != "patch" else None,
                old_string=old_string,
                new_string=new_string,
                edits=edits,
                replace_all=replace_all,
                patch=patch,
                undo_mgr=None,
            )
        )
        if "error" in patch_res:
            return json.dumps({
                "status": "patch_failed",
                "promoted": False,
                "workspace_touched": False,
                "error": patch_res["error"],
            }, ensure_ascii=False)

        verify_run = _run_cmd_in_dir(vcmd, str(sandbox), timeout=timeout)
        passed = verify_run["exit_code"] == 0 and not verify_run.get("blocked")

        # Optional candidate differential output
        diff_summary: Optional[dict[str, Any]] = None
        if baseline_diff_run is not None and differential_command:
            cand_run = _run_cmd_in_dir(differential_command.strip(), str(sandbox), timeout=timeout)
            unified = list(
                difflib.unified_diff(
                    baseline_diff_run["output"].splitlines(),
                    cand_run["output"].splitlines(),
                    fromfile="baseline",
                    tofile="candidate",
                    lineterm="",
                )
            )
            diff_summary = {
                "baseline_exit": baseline_diff_run["exit_code"],
                "candidate_exit": cand_run["exit_code"],
                "output_identical": baseline_diff_run["output"] == cand_run["output"],
                "diff_preview": "\n".join(unified[:40]),
            }

        if not passed:
            tail = "\n".join((verify_run["output"] or "").splitlines()[-15:])
            return json.dumps({
                "status": "rejected",
                "promoted": False,
                "workspace_touched": False,
                "exit_code": verify_run["exit_code"],
                "diagnostics": patch_res.get("diagnostics"),
                "failure_tail": tail[-1600:],
                "differential": diff_summary,
                "note": "Speculative patch failed verification and was discarded; real workspace is 100% untouched.",
            }, ensure_ascii=False)

        promoted_files: list[str] = []
        if auto_promote:
            # Verify NO target file changed on disk while speculative verification ran (prevents lost edits!)
            current_snapshot = _snapshot_target_files(root, rel_targets)
            conflicts = [rel for rel in rel_targets if current_snapshot.get(rel) != pre_snapshot.get(rel)]
            if conflicts:
                return json.dumps({
                    "status": "conflict",
                    "promoted": False,
                    "workspace_touched": False,
                    "conflict_files": conflicts,
                    "exit_code": 0,
                    "error": (
                        f"Refused to promote speculative patch: destination file(s) changed on disk during verification: "
                        f"{', '.join(conflicts)}. Re-read the latest file contents and re-apply cleanly."
                    ),
                }, ensure_ascii=False)
            for rel in rel_targets:
                src_f = sandbox / rel
                dst_f = root / rel
                if undo_mgr is not None:
                    undo_mgr.record_before_write(dst_f)
                if src_f.is_file():
                    dst_f.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src_f, dst_f)
                    if undo_mgr is not None:
                        undo_mgr.record_after_write(dst_f)
                    promoted_files.append(rel)
                elif dst_f.is_file():
                    dst_f.unlink()
                    if undo_mgr is not None:
                        undo_mgr.record_after_write(dst_f)
                    promoted_files.append(f"deleted:{rel}")

        out_tail = "\n".join((verify_run["output"] or "").splitlines()[-10:])
        return json.dumps({
            "status": "passed",
            "promoted": bool(auto_promote),
            "workspace_touched": bool(auto_promote),
            "promoted_files": promoted_files,
            "exit_code": 0,
            "verify_tail": out_tail[-1200:],
            "differential": diff_summary,
        }, ensure_ascii=False)
