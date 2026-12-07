"""Lossless archive retrieval tool backed by per-session EpochArchiveStore."""

from __future__ import annotations

import json
from typing import Optional

from darkwing.core.epoch_archive import EpochArchiveStore


def read_archive_tool(
    store: Optional[EpochArchiveStore],
    *,
    mode: str = "read",
    digest: str = "",
    query: str = "",
    offset: int = 0,
    limit: int = 4000,
    start_line: Optional[int] = None,
    max_lines: Optional[int] = None,
    before: Optional[int] = None,
) -> str:
    if store is None:
        return json.dumps({"error": "Session archive is not initialized"})
    m = (mode or "read").strip().lower()
    if m == "locate":
        if digest:
            return json.dumps({"error": "Use mode='search' to restrict the lookup to the supplied digest."})
        return json.dumps(store.locate(query, before=before, limit=limit), ensure_ascii=False)
    if m == "list":
        return json.dumps({"entries": store.list_entries(limit=int(limit or 20))}, ensure_ascii=False)
    if not digest:
        return json.dumps({"error": "A digest is required for read or search. Use mode='locate' with a literal query to find matching outputs in this session."})
    if m == "search":
        res = store.search(digest, query, max_matches=min(30, max(1, int(limit or 12))))
        return json.dumps(res, ensure_ascii=False)
    if start_line is not None or max_lines is not None:
        res = store.read_lines(
            digest,
            start_line=int(start_line or 1),
            max_lines=int(max_lines or 200),
        )
        return json.dumps(res, ensure_ascii=False)
    res = store.read_page(digest, offset=int(offset or 0), limit=int(limit or 4000))
    return json.dumps(res, ensure_ascii=False)
