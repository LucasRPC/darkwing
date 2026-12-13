"""Per-session lossless SQLite epoch archive for oversized tool outputs."""

from __future__ import annotations

from bisect import bisect_right
from contextlib import closing
from dataclasses import dataclass
import hashlib
from pathlib import Path
import sqlite3
import time
from typing import Any, Optional

from darkwing.config import env_flag
from darkwing.core.receipts import archive_summary, decode_tool_receipt

DEFAULT_MIN_ITEM_CHARS = 24_000
DEFAULT_EPOCH_TRIGGER_CHARS = 48_000
DEFAULT_PROTECT_TAIL = 10


@dataclass(frozen=True)
class EpochPackResult:
    messages: list[dict[str, Any]]
    archived_count: int
    chars_reclaimed: int
    digests: tuple[str, ...]


def epoch_archive_enabled() -> bool:
    return env_flag("DARKWING_EPOCH_ARCHIVE", default=True)


def default_archive_path(home: Path, session_id: str) -> Path:
    safe_sid = hashlib.sha256(str(session_id or "default").encode("utf-8")).hexdigest()[:24]
    return Path(home) / "archives" / f"{safe_sid}.sqlite3"


class EpochArchiveStore:
    """Session-isolated SQLite store mapping SHA-256 digests to exact verbatim tool output."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=5.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA synchronous=NORMAL")
        return conn

    def _init_schema(self) -> None:
        with closing(self._connect()) as conn, conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS entries (
                    digest TEXT PRIMARY KEY,
                    tool_name TEXT NOT NULL,
                    content TEXT NOT NULL,
                    total_chars INTEGER NOT NULL,
                    created_at REAL NOT NULL
                )
                """
            )

    def put(self, tool_name: str, content: str) -> str:
        text = str(content).encode("utf-8", errors="replace").decode("utf-8")
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        with closing(self._connect()) as conn, conn:
            conn.execute(
                "INSERT OR IGNORE INTO entries (digest, tool_name, content, total_chars, created_at) VALUES (?, ?, ?, ?, ?)",
                (digest, str(tool_name or "tool"), text, len(text), time.time()),
            )
        return digest

    def put_many(self, items: list[tuple[str, str]]) -> list[str]:
        """Batch-archive multiple tool outputs in a single WAL transaction."""
        if not items:
            return []
        now = time.time()
        rows: list[tuple[str, str, str, int, float]] = []
        digests: list[str] = []
        for tool_name, content in items:
            text = str(content).encode("utf-8", errors="replace").decode("utf-8")
            digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
            digests.append(digest)
            rows.append((digest, str(tool_name or "tool"), text, len(text), now))
        with closing(self._connect()) as conn, conn:
            conn.executemany(
                "INSERT OR IGNORE INTO entries (digest, tool_name, content, total_chars, created_at) VALUES (?, ?, ?, ?, ?)",
                rows,
            )
        return digests

    @staticmethod
    def _resolve_digest(conn: sqlite3.Connection, digest: str) -> Optional[str]:
        key = (digest or "").strip().lower()
        if len(key) < 8 or not all(c in "0123456789abcdef" for c in key):
            return None
        # Digest keys are lowercase hexadecimal. This range uses the primary-key index.
        rows = conn.execute(
            "SELECT digest FROM entries WHERE digest >= ? AND digest < ? ORDER BY digest LIMIT 2",
            (key, key + "g"),
        ).fetchall()
        if rows and (rows[0]["digest"] == key or len(rows) == 1):
            return rows[0]["digest"]
        return None

    def _resolve_row(self, digest: str) -> Optional[sqlite3.Row]:
        """Load a complete record for full-text search or source verification."""
        with closing(self._connect()) as conn:
            key = self._resolve_digest(conn, digest)
            return conn.execute("SELECT * FROM entries WHERE digest=?", (key,)).fetchone()

    def has_digest(self, digest: str) -> bool:
        with closing(self._connect()) as conn:
            return self._resolve_digest(conn, digest) is not None

    def read_page(self, digest: str, *, offset: int = 0, limit: int = 4000) -> dict[str, Any]:
        off = max(0, int(offset))
        lim = max(1, min(int(limit), 32_000))
        with closing(self._connect()) as conn:
            key = self._resolve_digest(conn, digest)
            row = conn.execute(
                "SELECT rowid,tool_name,total_chars FROM entries WHERE digest=?", (key,),
            ).fetchone()
            if row is None:
                return {"error": f"Archive digest not found or ambiguous: {digest}"}
            size = min(lim, max(0, row["total_chars"] - off))
            chunk = ""
            if size:
                with conn.blobopen("entries", "content", row["rowid"], readonly=True) as blob:
                    if len(blob) == row["total_chars"]:
                        # One byte per character: seek straight to the page, including embedded NULs.
                        blob.seek(off)
                        chunk = blob.read(size).decode("ascii")
                if not chunk:
                    chunk = conn.execute("SELECT substr(content,?,?) FROM entries WHERE digest=?",
                                         (off + 1, size, key)).fetchone()[0]
                    if len(chunk) != size:
                        # SQLite text substr stops at embedded NUL. Preserve the Python character offsets.
                        body = conn.execute("SELECT content FROM entries WHERE digest=?", (key,)).fetchone()[0]
                        chunk = body[off:off + size]
        return {
            "digest": key[:12],
            "tool_name": row["tool_name"],
            "offset": off,
            "limit": lim,
            "total_chars": row["total_chars"],
            "has_more": (off + len(chunk)) < row["total_chars"],
            "content": chunk,
        }

    def read_lines(
        self,
        digest: str,
        *,
        start_line: int = 1,
        max_lines: int = 200,
        max_chars: int = 24_000,
    ) -> dict[str, Any]:
        """Serve a 1-indexed line slice from an archived entry so models never confuse lines with byte offsets."""
        row = self._resolve_row(digest)
        if row is None:
            return {"error": f"Archive digest not found or ambiguous: {digest}"}
        body = str(row["content"])
        lines = body.splitlines()
        total = len(lines)
        sline = max(1, int(start_line or 1))
        mlines = max(1, min(int(max_lines or 200), 1000))
        cap = max(4_000, min(int(max_chars or 24_000), 32_000))
        if sline > total:
            return {
                "digest": row["digest"][:12],
                "tool_name": row["tool_name"],
                "start_line": sline,
                "end_line": total,
                "total_lines": total,
                "has_more": False,
                "content": "",
            }
        out_lines: list[str] = []
        used = 0
        idx = sline - 1
        while idx < total and len(out_lines) < mlines:
            entry = f"L{idx + 1}: {lines[idx]}"
            if out_lines and used + len(entry) + 1 > cap:
                break
            out_lines.append(entry)
            used += len(entry) + 1
            idx += 1
        end_line = sline + len(out_lines) - 1
        has_more = end_line < total
        res: dict[str, Any] = {
            "digest": row["digest"][:12],
            "tool_name": row["tool_name"],
            "start_line": sline,
            "end_line": end_line,
            "total_lines": total,
            "has_more": has_more,
            "content": "\n".join(out_lines),
        }
        if has_more:
            res["next_start_line"] = end_line + 1
        return res

    def search(self, digest: str, query: str, *, max_matches: int = 12, context_chars: int = 120) -> dict[str, Any]:
        row = self._resolve_row(digest)
        if row is None:
            return {"error": f"Archive digest not found or ambiguous: {digest}"}
        q = (query or "").strip()
        if not q:
            return {"error": "query is required for mode='search'"}
        body = str(row["content"])
        low_body = body.lower()
        low_q = q.lower()
        matches: list[dict[str, Any]] = []
        idx = low_body.find(low_q)
        extra_positions: list[int] = []
        if idx >= 0 and len(low_body) != len(body):
            # A source character can lowercase to several code points (e.g. dotted capital I).
            # Subtract the extra positions to report offsets in the original text.
            pos = 0
            for char in body:
                width = len(char.lower())
                if width > 1:
                    extra_positions.extend(range(pos + 1, pos + width))
                pos += width
        while idx >= 0 and len(matches) < max(1, min(int(max_matches), 30)):
            last = idx + len(low_q) - 1
            start = idx - bisect_right(extra_positions, idx)
            end = last - bisect_right(extra_positions, last) + 1
            matches.append({"offset": start, "snippet": body[max(0, start-context_chars):end+context_chars]})
            idx = low_body.find(low_q, last + 1)
        return {
            "digest": row["digest"][:12],
            "tool_name": row["tool_name"],
            "query": q,
            "total_chars": row["total_chars"],
            "matches": matches,
        }

    def locate(self, query: str, *, before: int | None = None, limit: int = 8) -> dict[str, Any]:
        """Find the first literal occurrence in each matching output of this session."""
        if not isinstance(query, str) or not query:
            return {"error": "A nonempty literal query is required for locate."}
        if before is not None and (type(before) is not int or not 1 <= before <= 2**63 - 1):
            return {"error": "before must be a positive archive cursor returned by locate."}
        highest = 2**63 - 1 if before is None else before - 1
        cap = max(1, min(limit, 8))
        matches = []
        scanned = 0
        last = None
        complete = True
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT rowid,digest,tool_name,instr(content,?) AS position FROM entries "
                "WHERE rowid<=? ORDER BY rowid DESC LIMIT 65", (query, highest),
            )
            for row in rows:
                if scanned == 64 or len(matches) == cap:
                    complete = False
                    break
                scanned += 1
                last = row["rowid"]
                if row["position"]:
                    offset = row["position"] - 1
                    page = self.read_page(row["digest"], offset=max(0, offset - 48), limit=256)
                    matches.append({"digest": row["digest"], "tool_name": row["tool_name"],
                                    "offset": offset, "snippet": page["content"]})
        result = {"query": query, "match_scope": "first occurrence per matching output",
                  "matches": matches, "records_scanned": scanned, "complete": complete}
        if not complete:
            result["next_before"] = last
        return result

    def list_entries(self, limit: int = 20, *, tool_name: Optional[str] = None) -> list[dict[str, Any]]:
        where = " WHERE tool_name=?" if tool_name is not None else ""
        params = [tool_name] if tool_name is not None else []
        with closing(self._connect()) as conn:
            rows = conn.execute(
                f"SELECT digest, tool_name, total_chars, created_at FROM entries{where} ORDER BY created_at DESC, rowid DESC LIMIT ?",
                (*params, max(1, min(int(limit), 50))),
            ).fetchall()
        return [
            {"digest": r["digest"][:12], "tool_name": r["tool_name"], "total_chars": r["total_chars"]}
            for r in rows
        ]


def archive_batch(store: Any, items: list[tuple[str, str]]) -> list[str]:
    """Replace messages only after the store confirms the entire batch."""
    try:
        if hasattr(store, "put_many"):
            digests = store.put_many(items)
        else:
            digests = [store.put(name, text) for name, text in items]
        if len(digests) == len(items) and all(isinstance(d, str) and len(d) >= 12 for d in digests):
            return digests
    except Exception:
        pass
    return []


def pack_aged_tool_results(
    messages: list[dict[str, Any]],
    store: EpochArchiveStore,
    *,
    min_item_chars: int = DEFAULT_MIN_ITEM_CHARS,
    epoch_trigger_chars: int = DEFAULT_EPOCH_TRIGGER_CHARS,
    protect_tail: int = DEFAULT_PROTECT_TAIL,
) -> EpochPackResult:
    """Epoch-batched archiving of aged oversized tool outputs (preserves KV prefix between epochs)."""
    cutoff = max(0, len(messages) - max(0, int(protect_tail)))
    if cutoff <= 0:
        return EpochPackResult(messages, 0, 0, ())

    candidates: list[tuple[int, str, str]] = []
    reclaimable = 0
    for idx in range(cutoff):
        msg = messages[idx]
        if not isinstance(msg, dict) or msg.get("role") != "tool":
            continue
        content = msg.get("content")
        if not isinstance(content, str) or len(content) < min_item_chars:
            continue
        if content.startswith(("[Archived tool output", "[Superseded read_file", "[Masked observation")):
            continue
        # Never prematurely evict SKILL.md / DARKWING.md instructions while context is small
        if msg.get("name") == "read_file" and any(k in content[:300] for k in ("SKILL.md", "DARKWING.md", "REVIEW.md")):
            continue
        candidates.append((idx, str(msg.get("name") or "tool"), content))
        reclaimable += len(content)

    if not candidates or reclaimable < epoch_trigger_chars:
        return EpochPackResult(messages, 0, 0, ())

    digests = archive_batch(store, [(name, content) for _, name, content in candidates])
    if not digests:
        return EpochPackResult(messages, 0, 0, ())
    updated = list(messages)
    reclaimed = 0
    packed: list[str] = []
    for (idx, tname, content), digest in zip(candidates, digests):
        short = digest[:12]
        summary = archive_summary(decode_tool_receipt(content, history=True))
        head_preview = content[:180].replace("\n", " ")
        preview = "" if summary else f"preview: {head_preview!r} | "
        stub = (
            f"[Archived tool output sha256:{short} ({tname}, {len(content):,} chars) | "
            f"{preview}exact bytes preserved: "
            f"read_archive(digest='{short}', mode='read'|'search', ...)]{summary}"
        )
        if len(stub) >= len(content):
            continue
        cp = dict(messages[idx])
        cp["content"] = stub
        updated[idx] = cp
        reclaimed += max(0, len(content) - len(stub))
        packed.append(digest)

    return EpochPackResult(updated, len(packed), reclaimed, tuple(packed))
