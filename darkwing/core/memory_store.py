"""Persistent bounded Markdown memory store (MEMORY.md & USER.md).

Key KV-cache optimization:
- System prompt reads a frozen snapshot captured once at session start so mid-session
  memory writes are persisted to disk immediately without invalidating local KV cache.
"""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import os
from pathlib import Path
import re
import sqlite3
import time
from typing import Any, Iterator
import uuid

from darkwing.config import get_darkwing_home

if os.name == "nt":
    import msvcrt
else:
    import fcntl

_DELIMITER = "\n§\n"


class MemoryStore:
    """Bounded persistent memory entries stored in ``~/.darkwing/memories/``."""

    def __init__(
        self,
        *,
        home: Path | None = None,
        memory_char_limit: int = 2400,
        user_char_limit: int = 1400,
        lock_timeout_s: float = 5.0,
    ) -> None:
        self.home = Path(home) if home is not None else get_darkwing_home()
        self.dir = self.home / "memories"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.memory_path = self.dir / "MEMORY.md"
        self.user_path = self.dir / "USER.md"
        self.index_path = self.dir / "memory_index.sqlite3"
        self.sessions_db_path = self.home / "sessions.sqlite3"
        self.memory_char_limit = max(200, int(memory_char_limit))
        self.user_char_limit = max(200, int(user_char_limit))
        self.lock_timeout_s = max(0.05, float(lock_timeout_s))
        self._memory_entries: list[str] = []
        self._user_entries: list[str] = []
        self._frozen_prompt_block: str = ""
        self._fts_conn: sqlite3.Connection | None = None
        self._last_synced_fp: str = ""
        self.load_from_disk()
        self.capture_system_prompt_snapshot()

    @contextmanager
    def _file_lock(self, timeout_s: float | None = None) -> Iterator[None]:
        """Cross-process exclusive file lock; raises TimeoutError rather than writing unlocked."""
        wait_s = self.lock_timeout_s if timeout_s is None else max(0.05, float(timeout_s))
        lock_path = self.dir / ".memory.lock"
        self.dir.mkdir(parents=True, exist_ok=True)
        fh = lock_path.open("a+b")
        locked = False
        deadline = time.monotonic() + wait_s
        try:
            while True:
                try:
                    if os.name == "nt":
                        fh.seek(0)
                        if fh.tell() == 0 and os.fstat(fh.fileno()).st_size == 0:
                            fh.write(b"0")
                            fh.flush()
                        fh.seek(0)
                        msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                    else:
                        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    locked = True
                    break
                except OSError as exc:
                    if time.monotonic() >= deadline:
                        raise TimeoutError(
                            f"Timed out after {wait_s:.2f}s waiting for exclusive memory store lock ({lock_path.name})"
                        ) from exc
                    time.sleep(0.02)
            yield
        finally:
            if locked:
                try:
                    if os.name == "nt":
                        fh.seek(0)
                        msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
                    else:
                        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
                except OSError:
                    pass
            try:
                fh.close()
            except OSError:
                pass

    def _read_entries(self, path: Path) -> list[str]:
        if not path.is_file():
            return []
        raw = path.read_text(encoding="utf-8", errors="replace").strip()
        if not raw:
            return []
        return [part.strip() for part in raw.split("§") if part.strip()]

    def _write_entries(self, path: Path, entries: list[str]) -> None:
        body = _DELIMITER.join(entries) + ("\n" if entries else "")
        tmp = path.with_suffix(f".{os.getpid()}.{uuid.uuid4().hex[:6]}.tmp")
        tmp.write_text(body, encoding="utf-8")
        os.replace(tmp, path)

    def load_from_disk(self) -> None:
        self._memory_entries = self._read_entries(self.memory_path)
        self._user_entries = self._read_entries(self.user_path)

    def _target_list(self, target: str) -> tuple[list[str], Path, int]:
        t = (target or "memory").strip().lower()
        if t == "user":
            return self._user_entries, self.user_path, self.user_char_limit
        return self._memory_entries, self.memory_path, self.memory_char_limit

    def _char_count(self, entries: list[str]) -> int:
        return len(_DELIMITER.join(entries)) if entries else 0

    def _archive_entries(self, target: str, evicted: list[str]) -> Path:
        t = (target or "memory").strip().lower()
        arch_path = self.dir / ("USER_ARCHIVE.md" if t == "user" else "MEMORY_ARCHIVE.md")
        existing = arch_path.read_text(encoding="utf-8", errors="replace").strip() if arch_path.is_file() else ""
        chunks = [existing] if existing else []
        chunks.extend(evicted)
        arch_path.write_text(_DELIMITER.join(chunks) + "\n", encoding="utf-8")
        return arch_path

    def add(self, target: str, content: str) -> dict[str, Any]:
        t_norm = (target or "memory").strip().lower()
        if t_norm in ("session", "sessions"):
            return {"success": False, "error": "Session history is read-only; use target='archive', 'memory', or 'user' to write notes."}
        text = (content or "").strip()
        if not text:
            return {"success": False, "error": "content must be non-empty"}
        if t_norm == "archive":
            try:
                with self._file_lock():
                    arch_path = self.dir / "MEMORY_ARCHIVE.md"
                    existing = self._read_entries(arch_path)
                    norm_new = " ".join(text.lower().split())
                    if text in existing or any(" ".join(e.lower().split()) == norm_new for e in existing):
                        return {"success": True, "target": "archive", "note": "Already stored", "count": len(existing)}
                    self._archive_entries("memory", [text])
                    return {
                        "success": True,
                        "target": "archive",
                        "count": len(existing) + 1,
                        "archive_path": str(arch_path),
                    }
            except TimeoutError as exc:
                return {"success": False, "error": str(exc)}
        try:
            with self._file_lock():
                self.load_from_disk()
                entries, path, limit = self._target_list(target)
                if text in entries or any(" ".join(e.lower().split()) == " ".join(text.lower().split()) for e in entries):
                    return {"success": True, "target": target, "note": "Already stored", "count": len(entries)}
                if len(text) > limit:
                    return {
                        "success": False,
                        "error": f"Single entry ({len(text)} chars) exceeds {target} limit ({limit} chars). Condense to <= {limit} chars.",
                    }
                # Auto-rotate oldest entries to durable archive instead of dead-ending on full memory
                evicted: list[str] = []
                while entries and self._char_count([*entries, text]) > limit:
                    evicted.append(entries.pop(0))
                if evicted:
                    arch_path = self._archive_entries(target, evicted)
                else:
                    arch_path = None
                entries.append(text)
                self._write_entries(path, entries)
                res: dict[str, Any] = {
                    "success": True,
                    "target": target,
                    "count": len(entries),
                    "chars": self._char_count(entries),
                }
                if evicted and arch_path is not None:
                    res["archived_oldest"] = len(evicted)
                    res["archive_path"] = str(arch_path)
                return res
        except TimeoutError as exc:
            return {"success": False, "error": str(exc)}

    def replace(self, target: str, old_text: str, new_content: str) -> dict[str, Any]:
        if (target or "").strip().lower() in ("session", "sessions"):
            return {"success": False, "error": "Session history is read-only; use target='memory' or 'user' to edit notes."}
        needle = (old_text or "").strip()
        repl = (new_content or "").strip()
        if not needle or not repl:
            return {"success": False, "error": "old_text and content are required"}
        try:
            with self._file_lock():
                self.load_from_disk()
                entries, path, limit = self._target_list(target)
                matches = [i for i, e in enumerate(entries) if needle.lower() in e.lower()]
                if not matches:
                    return {"success": False, "error": f"No entry matching {needle!r} in {target}"}
                if len(matches) > 1:
                    return {"success": False, "error": f"Multiple entries ({len(matches)}) match {needle!r}; be more specific"}
                idx = matches[0]
                candidate = list(entries)
                candidate[idx] = repl
                if self._char_count(candidate) > limit:
                    return {"success": False, "error": f"Replacement exceeds {limit} chars"}
                entries[idx] = repl
                self._write_entries(path, entries)
                return {"success": True, "target": target, "count": len(entries)}
        except TimeoutError as exc:
            return {"success": False, "error": str(exc)}

    def remove(self, target: str, old_text: str) -> dict[str, Any]:
        if (target or "").strip().lower() in ("session", "sessions"):
            return {"success": False, "error": "Session history is read-only; use target='memory' or 'user' to remove notes."}
        needle = (old_text or "").strip()
        if not needle:
            return {"success": False, "error": "old_text is required"}
        try:
            with self._file_lock():
                self.load_from_disk()
                entries, path, _ = self._target_list(target)
                matches = [i for i, e in enumerate(entries) if needle.lower() in e.lower()]
                if not matches:
                    return {"success": False, "error": f"No entry matching {needle!r} in {target}"}
                if len(matches) > 1:
                    return {"success": False, "error": f"Multiple entries ({len(matches)}) match {needle!r}; be more specific"}
                removed = entries.pop(matches[0])
                self._write_entries(path, entries)
                return {"success": True, "target": target, "removed": removed[:120], "count": len(entries)}
        except TimeoutError as exc:
            return {"success": False, "error": str(exc)}

    def read(self, target: str = "all") -> dict[str, Any]:
        try:
            with self._file_lock():
                self.load_from_disk()
        except TimeoutError:
            self.load_from_disk()
        t = (target or "all").strip().lower()
        if t == "memory":
            return {"memory": list(self._memory_entries)}
        if t == "user":
            return {"user": list(self._user_entries)}
        if t == "archive":
            return {"archive": self._read_entries(self.dir / "MEMORY_ARCHIVE.md")}
        return {"memory": list(self._memory_entries), "user": list(self._user_entries)}

    def archived_count(self) -> int:
        """Count archived entries persisted on disk in MEMORY_ARCHIVE.md / USER_ARCHIVE.md."""
        total = 0
        for name in ("MEMORY_ARCHIVE.md", "USER_ARCHIVE.md"):
            total += len(self._read_entries(self.dir / name))
        return total

    def _source_fingerprint(self) -> str:
        parts: list[str] = []
        for name in ("MEMORY.md", "USER.md", "MEMORY_ARCHIVE.md", "USER_ARCHIVE.md"):
            p = self.dir / name
            try:
                st = p.stat()
                parts.append(f"{name}:{st.st_mtime_ns}:{st.st_size}")
            except OSError:
                parts.append(f"{name}:0:0")
        for sp in (self.sessions_db_path, self.sessions_db_path.with_name(self.sessions_db_path.name + "-wal")):
            try:
                st = sp.stat()
                parts.append(f"{sp.name}:{st.st_mtime_ns}:{st.st_size}")
            except OSError:
                parts.append(f"{sp.name}:0:0")
        return "|".join(parts)

    def _load_session_digests(self, *, limit: int = 2000) -> list[dict[str, Any]]:
        """Read deterministic cross-session digests from sessions.sqlite3 (with lazy legacy backfill)."""
        if not self.sessions_db_path.is_file():
            return []
        try:
            from darkwing.core.sessions import SessionStore

            return SessionStore(self.sessions_db_path).list_session_digests(limit=limit, backfill_legacy=True)
        except Exception:
            return []

    def _ensure_fts_conn(self) -> sqlite3.Connection:
        """Lazily sync an in-memory SQLite FTS5 (porter + BM25) index across active + archived memories + past sessions.

        Uses `:memory:` so searches execute in <0.5ms with zero disk lock files or Windows handle contention,
        automatically invalidating via mtime/size fingerprint whenever Markdown files or sessions.sqlite3 change.
        """
        fp = self._source_fingerprint()
        if self._fts_conn is not None and fp == self._last_synced_fp:
            return self._fts_conn
        if self._fts_conn is None:
            conn = sqlite3.connect(":memory:", check_same_thread=False)
            conn.execute(
                "CREATE VIRTUAL TABLE memory_fts USING fts5("
                "content, target UNINDEXED, tier UNINDEXED, entry_hash UNINDEXED, "
                "session_id UNINDEXED, cwd UNINDEXED, local_only UNINDEXED, updated_at UNINDEXED, "
                "tokenize='porter unicode61')"
            )
            self._fts_conn = conn
        conn = self._fts_conn
        rows_to_insert: list[tuple[str, str, str, str, str, str, int, float]] = []
        seen_hashes: set[tuple[str, str, str]] = set()
        sources = (
            ("memory", "active", self.memory_path),
            ("user", "active", self.user_path),
            ("memory", "archive", self.dir / "MEMORY_ARCHIVE.md"),
            ("user", "archive", self.dir / "USER_ARCHIVE.md"),
        )
        for tgt, tier, path in sources:
            for entry in self._read_entries(path):
                h = hashlib.sha256(entry.encode("utf-8", errors="replace")).hexdigest()[:16]
                key = (tgt, tier, h)
                if key in seen_hashes:
                    continue
                seen_hashes.add(key)
                rows_to_insert.append((entry, tgt, tier, h, "", "", 0, 0.0))
        for dig in self._load_session_digests():
            summary = str(dig.get("summary") or "").strip()
            if not summary:
                continue
            sid = str(dig.get("session_id") or "")
            scwd = str(dig.get("cwd") or "")
            slocal = 1 if dig.get("local_only") else 0
            upd = float(dig.get("updated_at") or 0.0)
            h = hashlib.sha256(f"{sid}|{summary}".encode("utf-8", errors="replace")).hexdigest()[:16]
            key = ("sessions", "session", h)
            if key in seen_hashes:
                continue
            seen_hashes.add(key)
            rows_to_insert.append((summary, "sessions", "session", h, sid, scwd, slocal, upd))
        with conn:
            conn.execute("DELETE FROM memory_fts")
            if rows_to_insert:
                conn.executemany(
                    "INSERT INTO memory_fts (content, target, tier, entry_hash, session_id, cwd, local_only, updated_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    rows_to_insert,
                )
        self._last_synced_fp = fp
        return conn

    def search(
        self,
        query: str,
        *,
        target: str = "all",
        include_archived: bool = True,
        include_sessions: bool = True,
        include_local_only: bool = False,
        cwd: str | None = None,
        limit: int = 5,
    ) -> dict[str, Any]:
        """Sub-millisecond in-memory SQLite FTS5 BM25 search across active + archived memories and past sessions."""
        q = (query or "").strip()
        if not q:
            return {"error": "query content is required for search", "results": []}
        t = (target or "all").strip().lower()
        if t == "session":
            t = "sessions"
        lim = max(1, min(int(limit or 5), 25))
        t0 = time.perf_counter()

        # Tokenize on alphanumeric word segments so punctuation/flags (CPU_ONLY:BOOL=ON, -DCPU_ONLY=ON) match reliably
        seen_toks: set[str] = set()
        raw_tokens: list[str] = []
        for tok in re.findall(r"[A-Za-z0-9]{2,}", q):
            low = tok.lower()
            if low not in seen_toks:
                seen_toks.add(low)
                raw_tokens.append(tok)
        if not raw_tokens:
            raw_tokens = [q]
        fts_tokens = ['"' + tok.replace('"', '""') + '"' for tok in raw_tokens[:12]]
        and_expr = " AND ".join(fts_tokens)
        or_expr = " OR ".join(fts_tokens)

        where_parts: list[str] = ["memory_fts MATCH ?"]
        base_params: list[Any] = []
        if t == "archive":
            where_parts.append("tier = 'archive'")
        elif t in ("memory", "user", "sessions"):
            where_parts.append("target = ?")
            base_params.append(t)
        if not include_archived and t not in ("sessions", "archive"):
            where_parts.append("tier = 'active'")
        elif not include_sessions and t not in ("sessions", "archive"):
            where_parts.append("tier != 'session'")
        if not include_local_only:
            where_parts.append("local_only = 0")
        where_sql = " AND ".join(where_parts)
        sql = (
            f"SELECT content, target, tier, session_id, cwd, local_only, updated_at, bm25(memory_fts) AS bm25_score "
            f"FROM memory_fts WHERE {where_sql} ORDER BY bm25_score ASC LIMIT ?"
        )

        conn = self._ensure_fts_conn()
        rows: list[tuple[Any, ...]] = []
        try:
            rows = conn.execute(sql, (and_expr, *base_params, lim * 4)).fetchall()
            if not rows and len(fts_tokens) > 1:
                rows = conn.execute(sql, (or_expr, *base_params, lim * 4)).fetchall()
        except sqlite3.OperationalError:
            rows = []

        # Re-rank: BM25 precision + exact query/identifier boosts + active-tier & same-workspace boosts
        low_q = q.lower()
        ident_chunks = [c.lower() for c in re.findall(r"[A-Za-z0-9_./:-]{4,}", q) if any(ch in c for ch in "_./:-")]
        norm_cwd = ""
        if cwd:
            try:
                norm_cwd = str(Path(cwd).resolve()).replace("\\", "/").rstrip("/").lower()
            except OSError:
                norm_cwd = str(cwd).replace("\\", "/").rstrip("/").lower()
        ranked: list[tuple[float, dict[str, Any]]] = []
        for content, rtgt, rtier, rsid, rcwd, rlocal, rupd, bm25_val in rows:
            # SQLite bm25() returns more negative = stronger match; flip sign to positive relevance
            score = max(0.01, -float(bm25_val or 0.0))
            low_c = str(content).lower()
            if low_q in low_c:
                score += 5.0
            for ic in ident_chunks:
                if ic in low_c:
                    score += 3.0
            if rtier == "active":
                score += 0.25
            elif rtier == "archive":
                score += 0.05
            elif rtier == "session" and norm_cwd and rcwd:
                rcwd_norm = str(rcwd).replace("\\", "/").rstrip("/").lower()
                if rcwd_norm == norm_cwd or rcwd_norm.endswith("/" + Path(norm_cwd).name):
                    score += 0.6
            item: dict[str, Any] = {
                "target": rtgt,
                "tier": rtier,
                "score": round(score, 3),
                "content": content,
            }
            if rsid:
                item["session_id"] = rsid
            if rcwd:
                item["cwd"] = rcwd
            if rlocal:
                item["local_only"] = True
            if rupd:
                item["updated_at"] = round(float(rupd), 1)
            ranked.append((score, item))
        ranked.sort(key=lambda pair: (pair[0], float(pair[1].get("updated_at") or 0.0)), reverse=True)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return {
            "query": q,
            "count": len(ranked[:lim]),
            "elapsed_ms": elapsed_ms,
            "results": [item for _, item in ranked[:lim]],
        }

    def format_current_block(self) -> str:
        sections: list[str] = []
        if self._user_entries:
            sections.append(
                "## User Profile (USER.md)\n" + "\n".join(f"- {e}" for e in self._user_entries)
            )
        if self._memory_entries:
            sections.append(
                "## Persistent Memory (MEMORY.md)\n" + "\n".join(f"- {e}" for e in self._memory_entries)
            )
        return "\n\n".join(sections)

    def capture_system_prompt_snapshot(self) -> str:
        self._frozen_prompt_block = self.format_current_block()
        return self._frozen_prompt_block

    def get_frozen_prompt_block(self) -> str:
        return self._frozen_prompt_block
