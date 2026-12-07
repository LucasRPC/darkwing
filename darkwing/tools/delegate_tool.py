"""Parallel subagent delegation with automatic git-worktree isolation & optional Luna offload."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import threading
from typing import Any, Callable, Optional
import uuid

from darkwing.runtime.hybrid_router import local_only_enforced, resolve_subagent_hybrid_config
from darkwing.tools.turn_undo import TurnUndoManager
from darkwing.tools.worktree_isolation import (
    apply_worktree_branch_to_parent,
    create_subagent_worktree,
    finalize_subagent_worktree,
    resolve_repo_root,
    worktree_isolation_enabled,
)

MAX_CONCURRENT_SUBAGENTS = 3


class DelegationManager:
    """Runs isolated child DarkwingAgent instances and manages their git worktree branches."""

    def __init__(
        self,
        *,
        cwd: str,
        primary_model: str,
        primary_base_url: str,
        agent_factory: Callable[..., Any],
        undo_mgr: Optional[TurnUndoManager] = None,
    ) -> None:
        self.cwd = str(Path(cwd).resolve())
        self.primary_model = primary_model
        self.primary_base_url = primary_base_url
        self.agent_factory = agent_factory
        self.undo_mgr = undo_mgr
        self._lock = threading.Lock()
        self._branches: dict[str, dict[str, str]] = {}
        self.spawned_worktrees: int = 0
        self.applied_branches: list[str] = []

    def _run_one(
        self,
        task: dict[str, Any],
        *,
        use_worktree: bool,
        hybrid_override: Optional[dict[str, Any]],
        force_local_only: bool = False,
    ) -> dict[str, Any]:
        goal = str(task.get("goal") or "").strip()
        context = str(task.get("context") or "").strip()
        if not goal:
            return {"status": "error", "error": "Empty task goal"}
        sub_id = uuid.uuid4().hex[:8]
        routed_to = "luna" if hybrid_override or self.primary_model.strip().lower() == "gpt-6-luna" else "local"
        wt_info = create_subagent_worktree(self.cwd, subagent_id=sub_id) if use_worktree else None
        if use_worktree and wt_info is None:
            return {
                "subagent_id": sub_id,
                "goal": goal[:160],
                "status": "failed",
                "isolated": False,
                "error": (
                    "Worktree isolation was requested for delegated task, but failed to create a git worktree "
                    "with the requested starting directory and base. Refused to run unisolated worker in parent workspace."
                ),
                "routed_to": routed_to,
            }
        if wt_info is not None:
            with self._lock:
                self.spawned_worktrees += 1
        run_cwd = wt_info["cwd"] if wt_info else self.cwd

        prompt = goal if not context else f"{goal}\n\nContext:\n{context}"
        child_kwargs: dict[str, Any] = {
            "cwd": run_cwd,
            "max_iterations": int(task.get("max_iterations") or 50),
            "allow_delegate": False,
        }
        if force_local_only:
            child_kwargs["force_local_only"] = True
        elif hybrid_override:
            child_kwargs["model"] = hybrid_override["model"]
            child_kwargs["base_url"] = hybrid_override["base_url"]
            child_kwargs["api_key"] = hybrid_override["api_key"]

        child_error = ""
        child = None
        try:
            child = self.agent_factory(**child_kwargs)
            res = child.run(prompt)
            summary = str(res.get("final_response") or "")
            if res.get("error"):
                status = "failed"
                child_error = str(res["error"])
            elif res.get("cancelled"):
                status = "cancelled"
            elif res.get("max_iterations_reached"):
                status = "incomplete"
            else:
                status = "completed"
        except Exception as exc:
            summary = f"Subagent failed: {exc}"
            child_error = str(exc)
            status = "failed"
        finally:
            close = getattr(child, "close", None)
            if callable(close):
                try:
                    close()
                except Exception as exc:
                    status = "failed"
                    child_error = f"{child_error} Child cleanup failed: {exc}".strip()

        out: dict[str, Any] = {
            "subagent_id": sub_id,
            "goal": goal[:160],
            "status": status,
            "summary": summary[:4000],
            "routed_to": routed_to,
        }
        if child_error:
            out["error"] = child_error
        if wt_info:
            meta = finalize_subagent_worktree(wt_info, prune=True)
            out["worktree"] = meta
            if meta.get("error") or meta.get("dirty"):
                out["status"] = "failed"
                recovery = meta.get("error") or "Worker edits could not be committed. Inspect the retained checkout."
                out["error"] = f"{child_error} {recovery}".strip()
            elif meta.get("commits", 0) > 0:
                with self._lock:
                    self._branches[wt_info["branch"]] = wt_info
                out["apply_hint"] = (
                    f"To apply this subagent's changes cleanly into the main workspace, call "
                    f"delegate_task(action='apply_worktree', branch='{wt_info['branch']}')"
                )
        return out

    def delegate(
        self,
        *,
        action: str = "spawn",
        goal: Optional[str] = None,
        context: Optional[str] = None,
        tasks: Optional[list[dict[str, Any]]] = None,
        branch: Optional[str] = None,
        parent_prompt: str = "",
        force_local_only: bool = False,
    ) -> str:
        act = (action or "spawn").strip().lower()
        if act == "list":
            return json.dumps({"branches": list(self._branches.keys())}, ensure_ascii=False)

        if act == "apply_worktree":
            if not branch:
                return json.dumps({"error": "branch is required for action='apply_worktree'"})
            info = self._branches.get(branch)
            repo_root = info["repo_root"] if info else (resolve_repo_root(self.cwd) or self.cwd)
            base_commit = info["base_commit"] if info else ""

            res = apply_worktree_branch_to_parent(
                repo_root, branch, base_commit=base_commit,
                before_write=self.undo_mgr.record_before_write if self.undo_mgr else None,
                after_write=self.undo_mgr.record_after_write if self.undo_mgr else None,
            )
            if res.get("success") and res.get("applied"):
                with self._lock:
                    if branch not in self.applied_branches:
                        self.applied_branches.append(branch)
            return json.dumps(res, ensure_ascii=False)

        # spawn one or multiple subagents
        task_list: list[dict[str, Any]] = []
        if isinstance(tasks, list) and tasks:
            task_list = [t for t in tasks[:MAX_CONCURRENT_SUBAGENTS] if isinstance(t, dict)]
        elif goal:
            task_list = [{"goal": goal, "context": context or ""}]
        else:
            return json.dumps({"error": "Provide either goal or tasks=[{goal, context}, ...]"})

        use_wt = worktree_isolation_enabled(len(task_list), concurrent=len(task_list) > 1)
        enforce_local = bool(force_local_only) or local_only_enforced(
            parent_prompt,
            *(f"{t.get('goal', '')}\n{t.get('context', '')}" for t in task_list),
        )
        hybrid_override = (
            None
            if enforce_local
            else resolve_subagent_hybrid_config(
                task_list,
                primary_model=self.primary_model,
                primary_base_url=self.primary_base_url,
                extra_texts=(parent_prompt,) if parent_prompt else (),
            )
        )

        results: list[dict[str, Any]] = []
        if len(task_list) == 1:
            results.append(
                self._run_one(
                    task_list[0],
                    use_worktree=use_wt,
                    hybrid_override=hybrid_override,
                    force_local_only=enforce_local,
                )
            )
        else:
            with ThreadPoolExecutor(max_workers=min(len(task_list), MAX_CONCURRENT_SUBAGENTS)) as pool:
                futs = [
                    pool.submit(
                        self._run_one,
                        t,
                        use_worktree=use_wt,
                        hybrid_override=hybrid_override,
                        force_local_only=enforce_local,
                    )
                    for t in task_list
                ]
                for fut in as_completed(futs):
                    results.append(fut.result())

        return json.dumps({"results": results}, ensure_ascii=False)
