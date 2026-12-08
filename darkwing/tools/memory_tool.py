"""Persistent memory tool wrapper over MemoryStore."""

from __future__ import annotations

import json
from typing import Optional

from darkwing.core.memory_store import MemoryStore


def memory_tool(
    store: Optional[MemoryStore],
    *,
    action: str = "read",
    target: str = "memory",
    content: str = "",
    old_text: str = "",
    cwd: Optional[str] = None,
    include_local_only: bool = False,
) -> str:
    if store is None:
        return json.dumps({"error": "Memory store is disabled"})
    act = (action or "read").strip().lower()
    if act == "add":
        return json.dumps(store.add(target, content), ensure_ascii=False)
    if act == "replace":
        return json.dumps(store.replace(target, old_text, content), ensure_ascii=False)
    if act == "remove":
        return json.dumps(store.remove(target, old_text), ensure_ascii=False)
    if act == "read":
        return json.dumps(store.read(target), ensure_ascii=False)
    if act == "search":
        return json.dumps(
            store.search(content, target=target, cwd=cwd, include_local_only=include_local_only),
            ensure_ascii=False,
        )
    return json.dumps({"error": f"Unknown memory action: {action}"})
