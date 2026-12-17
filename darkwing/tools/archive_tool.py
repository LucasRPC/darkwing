"""Lossless archive retrieval tool backed by per-session EpochArchiveStore."""

from __future__ import annotations

import json
from typing import Any, Callable, Optional

from darkwing.core.epoch_archive import EpochArchiveStore


def _search_transcript(
    transcript_entries: list[dict[str, Any]],
    *,
    query: str = "",
    limit: int = 20,
    compactions: int = 0,
) -> dict[str, Any]:
    """Search or list verbatim user/assistant turns from the current session."""
    q = (query or "").strip()
    lim = max(1, min(int(limit or 20), 40))
    total = len(transcript_entries)
    first = int(transcript_entries[0].get("turn", 1)) if total else 0
    coverage = {
        "first_retained_turn": first,
        "clipped_turns": sum(bool(e.get("clipped")) for e in transcript_entries),
    }
    if first > 1 or compactions or coverage["clipped_turns"]:
        coverage["warning"] = "History may be incomplete. Absence here cannot establish that a phrase was never said."
    if not q:
        recent = transcript_entries[-lim:]
        turns = [
            {
                "turn": int(e.get("turn", idx + 1)),
                "role": str(e.get("role") or ""),
                "preview": str(e.get("text") or "")[:300],
            }
            for idx, e in enumerate(recent, start=max(0, total - len(recent)))
        ]
        return {
            "mode": "transcript",
            "total_turns": total,
            "compactions": int(compactions),
            "turns": turns,
            "coverage": coverage,
            "has_more": total > lim,
        }

    q_low = q.lower()
    matches: list[dict[str, Any]] = []
    for idx, entry in enumerate(transcript_entries):
        text = str(entry.get("text") or "")
        pos = text.lower().find(q_low)
        if pos < 0:
            continue
        start = max(0, pos - 140)
        end = min(len(text), pos + len(q) + 220)
        snippet = text[start:end]
        if start > 0:
            snippet = "…" + snippet
        if end < len(text):
            snippet = snippet + "…"
        matches.append({
            "turn": int(entry.get("turn", idx + 1)),
            "role": str(entry.get("role") or ""),
            "snippet": snippet,
        })
        if len(matches) > lim:
            break
    return {
        "mode": "transcript",
        "query": q,
        "total_turns": total,
        "compactions": int(compactions),
        "match_count": min(lim, len(matches)),
        "matches": matches[:lim],
        "coverage": coverage,
        "has_more": len(matches) > lim,
    }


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
    transcript_getter: Optional[Callable[[], tuple[list[dict[str, Any]], int]]] = None,
) -> str:
    m = (mode or "read").strip().lower()
    if m == "transcript":
        if transcript_getter is None:
            return json.dumps({"error": "Session transcript lookup is not available in this context."})
        entries, compactions = transcript_getter()
        # Default read_archive limit is 4000 (chars); cap transcript hits sensibly.
        t_limit = 20 if int(limit or 0) >= 200 else max(1, int(limit or 20))
        return json.dumps(
            _search_transcript(entries, query=query, limit=t_limit, compactions=compactions),
            ensure_ascii=False,
        )
    if store is None:
        return json.dumps({"error": "Session archive is not initialized"})
    if m == "locate":
        if digest:
            return json.dumps({"error": "Use mode='search' to restrict the lookup to the supplied digest."})
        return json.dumps(store.locate(query, before=before, limit=limit), ensure_ascii=False)
    if m == "list":
        return json.dumps({"entries": store.list_entries(limit=int(limit or 20))}, ensure_ascii=False)
    if not digest:
        return json.dumps({"error": "A digest is required for read or search. Use mode='locate' with a literal query to find matching outputs in this session."})
    if digest.strip().lower().startswith("bg_"):
        jid = digest.strip()
        return json.dumps({
            "error": (
                f"{jid!r} is a background terminal job_id, not an archive digest. "
                f"Use process_manage(action='output', job_id={jid!r}) or process_manage(action='status', job_id={jid!r}) instead."
            )
        })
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
