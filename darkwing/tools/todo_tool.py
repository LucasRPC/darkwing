"""Structured per-session task checklist tool for long multi-step Darkwing turns."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
import json
import sqlite3
from typing import Any

_VALID_STATUSES = frozenset({"pending", "in_progress", "done", "blocked"})


def last_checklist_receipt(messages: list[dict[str, Any]]) -> list[dict[str, str]] | None:
    """Recover a pre-storage checklist from a matching tool receipt, including deferred calls."""
    receipts = {}
    for message in reversed(messages):
        if message.get("role") == "tool" and isinstance(message.get("tool_call_id"), str):
            receipts[message["tool_call_id"]] = message.get("content")
        elif message.get("role") == "assistant":
            for call in reversed(message.get("tool_calls") or []):
                if not isinstance(call, dict) or not isinstance(call.get("id"), str) or call["id"] not in receipts:
                    continue
                raw = receipts.pop(call["id"])
                fn = call.get("function") or {}
                if not isinstance(fn, dict):
                    continue
                name = fn.get("name")
                if name == "tool_call":
                    try:
                        args = fn.get("arguments") or {}
                        args = json.loads(args) if isinstance(args, str) else args
                    except ValueError:
                        continue
                    name = args.get("name") if isinstance(args, dict) else None
                if name != "todo":
                    continue
                if not isinstance(raw, str):
                    return None
                try:
                    receipt, _ = json.JSONDecoder().raw_decode(raw.lstrip())
                except ValueError:
                    return None
                items = receipt.get("items") if isinstance(receipt, dict) else None
                if isinstance(items, list) and receipt.get("total") == len(items) and all(
                    isinstance(i, dict) and all(isinstance(i.get(k), str) for k in ("id", "task", "status"))
                    and i["status"] in _VALID_STATUSES for i in items
                ):
                    return items
                return None
    return None


class TodoTracker:
    """Session checklist, also usable in memory for ephemeral workers."""

    def __init__(self, storage: Callable[[bool], AbstractContextManager[list]] | None = None) -> None:
        self._storage = storage
        self.items: list[dict[str, str]] = []

    def handle(self, action: str = "read", items: list[dict[str, Any]] | None = None) -> str:
        act = (action or "read").strip().lower()
        storage = self._storage(act in {"write", "update", "clear"}) if self._storage else nullcontext(self.items)
        try:
            with storage as current:
                receipt = self._apply(current, act, items)
            self.items = current
            return receipt
        except sqlite3.Error as exc:
            return json.dumps({"error": f"Cannot access the session checklist: {exc}"})

    def _apply(self, current: list[dict[str, str]], act: str, items: list[dict[str, Any]] | None) -> str:
        if act == "write":
            cleaned: list[dict[str, str]] = []
            for idx, it in enumerate(items or [], start=1):
                if isinstance(it, str):
                    cleaned.append({"id": str(idx), "task": it.strip(), "status": "pending"})
                elif isinstance(it, dict):
                    task = str(it.get("task") or it.get("title") or "").strip()
                    if not task:
                        continue
                    st = str(it.get("status") or "pending").strip().lower()
                    if st not in _VALID_STATUSES:
                        st = "pending"
                    cleaned.append({"id": str(it.get("id") or idx), "task": task, "status": st})
            current[:] = cleaned
        elif act == "update":
            by_id = {x["id"]: x for x in current}
            for it in items or []:
                if not isinstance(it, dict):
                    continue
                key = str(it.get("id") or "")
                st = str(it.get("status") or "").strip().lower()
                if key in by_id:
                    if st in _VALID_STATUSES:
                        by_id[key]["status"] = st
                    if it.get("task"):
                        by_id[key]["task"] = str(it["task"]).strip()
                elif it.get("task"):
                    new_id = key or str(len(current) + 1)
                    current.append({
                        "id": new_id,
                        "task": str(it["task"]).strip(),
                        "status": st if st in _VALID_STATUSES else "pending",
                    })
        elif act == "clear":
            current.clear()

        done = sum(1 for x in current if x["status"] == "done")
        return json.dumps({
            "total": len(current),
            "done": done,
            "items": current,
        }, ensure_ascii=False)
