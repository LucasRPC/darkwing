"""SQLite session and message persistence for standalone Darkwing."""

from __future__ import annotations

from contextlib import closing, contextmanager
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import time
from typing import Any, Optional
import uuid

import psutil

from darkwing.config import get_darkwing_home
from darkwing.core.epoch_archive import EpochArchiveStore
from darkwing.runtime.stream_resilience import sanitize_utf8_text
from darkwing.core.evidence import SessionEvidence
from darkwing.core.micro_compact import _tool_call_index
from darkwing.core.receipts import decode_tool_receipt
from darkwing.tools.file_safety import redact_secrets


class SessionConflictError(RuntimeError):
    """Raised when a stale session save cannot be cleanly merged with a newer stored revision."""

    def __init__(self, session_id: str, expected_revision: int, actual_revision: int) -> None:
        self.session_id = session_id
        self.expected_revision = expected_revision
        self.actual_revision = actual_revision
        super().__init__(
            f"Session {session_id} changed concurrently (expected revision {expected_revision}, stored revision {actual_revision}); "
            "refused to overwrite newer transcript."
        )


def _extract_text_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [str(p.get("text") or "") for p in content if isinstance(p, dict) and p.get("type") == "text"]
        return "\n".join(p for p in parts if p)
    return ""


COMPACTION_HEADERS = (
    "[Compacted session context]", "[Compacted earlier session context", "[Compacted conversation summary",
)
_GATE_HEADERS = ("[Evidence Verification Gate]", "[Pre-Finish Verification Gate]")
_INTERNAL_PREFIXES = _GATE_HEADERS + (
    "[system_nudge:", "[System recovery:", "[Background job", "[Background Job",
    "[Background process finished]", "[Harness System Event", "[Pre-Finish", "[Fresh-Context", "[Host Provenance",
)


def history_text(msg: dict[str, Any]) -> str:
    """Filter known synthetic user messages and appended prompt material on restore."""
    text = _extract_text_content(msg.get("content")).strip()
    if msg.get("role") == "user":
        if text.startswith(_INTERNAL_PREFIXES):
            return ""
        text = text.split("\n\n<workspace_files ", 1)[0].split("\n\n<workspace_overview ", 1)[0].split(
            "\n\n[Execution Protocol — Lean Spec-First Build]", 1
        )[0].strip()
    return text


def is_rejected_draft(messages: list[dict[str, Any]], index: int) -> bool:
    """Old sessions store a rejected draft directly before its verifier nudge."""
    if index + 1 >= len(messages) or messages[index].get("role") != "assistant":
        return False
    following = messages[index + 1]
    return (isinstance(following, dict) and following.get("role") == "user"
            and _extract_text_content(following.get("content")).startswith(_GATE_HEADERS))


def latest_exchange(messages: list[dict[str, Any]]) -> tuple[str, str]:
    """Find the last human request and its reply without replaying tool traffic."""
    reply = ""
    for idx in range(len(messages) - 1, -1, -1):
        msg = messages[idx]
        if msg.get("role") == "assistant" and not msg.get("tool_calls") and not reply:
            if not is_rejected_draft(messages, idx):
                reply = history_text(msg)
        elif msg.get("role") == "user":
            text = history_text(msg)
            if not text or text.startswith(COMPACTION_HEADERS):
                continue
            return text.split("<workspace_files", 1)[0].split("[Execution Protocol", 1)[0].strip(), reply
    return "", reply


def extract_session_digest(
    messages: list[dict[str, Any]],
    *,
    title: str = "",
    cwd: str = "",
    max_chars: int = 1200,
    evidence: SessionEvidence | None = None,
) -> tuple[str, str]:
    """Deterministically distill a session transcript into a compact, secret-redacted retrieval digest (<1ms, 0 LLM calls)."""
    goals: list[str] = []
    outcomes: list[str] = []
    evidence = evidence or SessionEvidence(cwd=cwd)
    calls: dict = {}

    for idx, m in enumerate(messages):
        if not isinstance(m, dict) or is_rejected_draft(messages, idx):
            continue
        role = m.get("role")
        txt = history_text(m)
        if role == "user" and txt:
            clean = txt.split("<workspace_files", 1)[0].split("[Execution Protocol", 1)[0].strip()
            if clean.startswith("[Compacted session context]"):
                clean = clean[len("[Compacted session context]"):].strip()
            first_chunk = " ".join(clean.splitlines()[:4]).strip()[:260]
            if first_chunk and first_chunk not in goals:
                goals.append(first_chunk)
        elif role == "tool":
            name, args = calls.pop(str(m.get("tool_call_id") or ""), (m.get("name"), {}))
            if name in ("patch", "write_file", "terminal", "code_mode", "web_inspect"):
                evidence.observe(name, args, decode_tool_receipt(txt, history=True))
        elif role == "assistant":
            if m.get("tool_calls"):
                calls.update(_tool_call_index([m]))
            if txt and not m.get("tool_calls"):
                concise = " ".join(txt.splitlines()[:6]).strip()[:360]
                if concise and concise not in outcomes:
                    outcomes.append(concise)

    parts: list[str] = []
    if title.strip():
        parts.append(f"Title: {title.strip()[:140]}")
    if unresolved := evidence.unresolved(digest=True):
        parts.extend(unresolved)
    elif status := evidence.summary():
        parts.append("Last recorded check: " + status)
    if evidence.recovery:
        parts.append(evidence.recovery)
    edited_files = list(evidence.files)
    if goals:
        parts.append("Goals: " + " | ".join(goals[:3]))
    if edited_files:
        parts.append("Files: " + ", ".join(edited_files[:12]))
    if outcomes:
        # Prioritize most recent conclusions/decisions
        parts.append("Assistant report (unverified): " + " | ".join(outcomes[-2:]))
    if not parts:
        return "", ""

    summary = "\n".join(parts)
    summary, _ = redact_secrets(summary)
    if len(summary) > max_chars:
        summary = summary[: max_chars - 3].rstrip() + "..."
    files_str = ", ".join(edited_files[:20])
    return summary, files_str


def _transcript_is_local_only(messages: list[dict[str, Any]]) -> bool:
    """True if any user/system message in the transcript carries the [local-only] privacy marker."""
    for m in messages:
        if not isinstance(m, dict):
            continue
        if "[local-only]" in _extract_text_content(m.get("content")).lower():
            return True
    return False


def _is_compacted_transcript(msgs: list[dict[str, Any]]) -> bool:
    for m in msgs:
        if not isinstance(m, dict):
            return False
        if m.get("role") == "system":
            continue
        return str(m.get("content") or "").startswith("[Compacted session context]")
    return False


def _render_recovery_records(archive_path: Path | None, kind: str, source: str, turn_id: str,
                             label: str, records: list[dict]) -> str:
    detail = ""
    if archive_path is not None:
        try:
            journal = {"source": source, "turn": turn_id, label: records}
            digest = EpochArchiveStore(archive_path).put(kind, json.dumps(journal, ensure_ascii=False))
            detail = (f" The same journal is available via read_archive digest {digest}. "
                      f"Showing the most recent {min(3, len(records))} of {len(records)} {label}.")
            records = records[-3:]
        except (OSError, sqlite3.Error):
            pass  # Keep every record inline if the archive is unavailable.
    return detail + "\n" + json.dumps(records, ensure_ascii=False)


class SessionStore:
    """Lightweight SQLite store in ``~/.darkwing/sessions.sqlite3``."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        self.db_path = Path(db_path) if db_path is not None else (get_darkwing_home() / "sessions.sqlite3")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=5.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        return conn

    def _init_schema(self) -> None:
        with closing(self._connect()) as conn, conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL DEFAULT '',
                    model TEXT NOT NULL DEFAULT '',
                    cwd TEXT NOT NULL DEFAULT '',
                    revision INTEGER NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    seq INTEGER NOT NULL,
                    payload TEXT NOT NULL,
                    FOREIGN KEY(session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
                );
                CREATE INDEX IF NOT EXISTS idx_messages_sid_seq ON messages(session_id, seq);
                CREATE TABLE IF NOT EXISTS session_checklists (
                    session_id TEXT PRIMARY KEY, items TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS pending_turns (
                    turn_id TEXT PRIMARY KEY, session_id TEXT NOT NULL,
                    owner_pid INTEGER NOT NULL, owner_started REAL NOT NULL,
                    prompt TEXT NOT NULL, first_tool TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_pending_session ON pending_turns(session_id);
                CREATE TABLE IF NOT EXISTS pending_patch_receipts (
                    id INTEGER PRIMARY KEY, turn_id TEXT NOT NULL, path TEXT NOT NULL, sha256 TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_patch_turn ON pending_patch_receipts(turn_id,id);
                CREATE TRIGGER IF NOT EXISTS clear_pending_patch_receipts AFTER DELETE ON pending_turns
                BEGIN DELETE FROM pending_patch_receipts WHERE turn_id=OLD.turn_id; END;
                CREATE TABLE IF NOT EXISTS pending_in_place_writes (
                    id INTEGER PRIMARY KEY, turn_id TEXT NOT NULL, evidence TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_prepared_turn ON pending_in_place_writes(turn_id,id);
                CREATE TRIGGER IF NOT EXISTS clear_prepared_writes AFTER DELETE ON pending_turns
                BEGIN DELETE FROM pending_in_place_writes WHERE turn_id=OLD.turn_id; END;
                CREATE TABLE IF NOT EXISTS message_blobs (
                    sha256 TEXT PRIMARY KEY,
                    payload TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS call_trace_snapshots (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    call_seq INTEGER NOT NULL,
                    hashes_json TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    FOREIGN KEY(session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
                );
                CREATE INDEX IF NOT EXISTS idx_call_traces_sid_seq ON call_trace_snapshots(session_id, call_seq);
                CREATE TABLE IF NOT EXISTS session_digests (
                    session_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL DEFAULT '',
                    cwd TEXT NOT NULL DEFAULT '',
                    summary TEXT NOT NULL DEFAULT '',
                    edited_files TEXT NOT NULL DEFAULT '',
                    local_only INTEGER NOT NULL DEFAULT 0,
                    updated_at REAL NOT NULL,
                    FOREIGN KEY(session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
                );
                CREATE INDEX IF NOT EXISTS idx_session_digests_updated ON session_digests(updated_at DESC);
                """
            )
            cols = {r[1] for r in conn.execute("PRAGMA table_info(sessions)").fetchall()}
            if "revision" not in cols:
                conn.execute("ALTER TABLE sessions ADD COLUMN revision INTEGER NOT NULL DEFAULT 0")
            if "open_pages" not in cols:
                conn.execute("ALTER TABLE sessions ADD COLUMN open_pages TEXT")
            dcols = {r[1] for r in conn.execute("PRAGMA table_info(session_digests)").fetchall()}
            if "local_only" not in dcols:
                conn.execute("ALTER TABLE session_digests ADD COLUMN local_only INTEGER NOT NULL DEFAULT 0")

    def create_session(self, *, session_id: Optional[str] = None, title: str = "", model: str = "", cwd: str = "") -> str:
        sid = session_id or f"dw_{uuid.uuid4().hex[:12]}"
        now = time.time()
        with closing(self._connect()) as conn, conn:
            conn.execute(
                """
                INSERT INTO sessions (session_id, title, model, cwd, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    title = COALESCE(NULLIF(excluded.title, ''), sessions.title),
                    model = COALESCE(NULLIF(excluded.model, ''), sessions.model),
                    cwd = COALESCE(NULLIF(excluded.cwd, ''), sessions.cwd),
                    updated_at = excluded.updated_at
                """,
                (sid, title[:160], model, cwd, now, now),
            )
        return sid

    def get_session(self, session_id: str) -> Optional[dict[str, Any]]:
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT session_id, title, model, cwd, revision, created_at, updated_at FROM sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
        return dict(row) if row is not None else None

    @contextmanager
    def checklist_items(self, session_id: str, write: bool):
        """Apply an entire checklist tool call atomically, independently of transcript compaction."""
        with closing(self._connect()) as conn, conn:
            if write:
                conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT items FROM session_checklists WHERE session_id=?", (session_id,)).fetchone()
            items = json.loads(row[0]) if row else []
            yield items
            if write:
                conn.execute("INSERT OR REPLACE INTO session_checklists VALUES(?,?)", (session_id, json.dumps(items)))

    def seed_checklist(self, session_id: str, items: list[dict]) -> None:
        with closing(self._connect()) as conn, conn:
            conn.execute("INSERT OR IGNORE INTO session_checklists VALUES(?,?)", (session_id, json.dumps(items)))

    def checkpoint_intent(self, session_id: str, prompt: str, first_tool: str, *, model: str, cwd: str) -> str:
        """Record the request before dispatch; a tool's side effects cannot join this transaction."""
        turn_id = uuid.uuid4().hex
        owner = psutil.Process(os.getpid())
        now = time.time()
        with closing(self._connect()) as conn, conn:
            conn.execute(
                "INSERT OR IGNORE INTO sessions(session_id,title,model,cwd,created_at,updated_at) VALUES(?,?,?,?,?,?)",
                (session_id, prompt[:120], model, cwd, now, now),
            )
            conn.execute("INSERT INTO pending_turns VALUES(?,?,?,?,?,?)",
                         (turn_id, session_id, owner.pid, owner.create_time(), prompt, first_tool))
        return turn_id

    def record_patch_receipt(self, turn_id: str, path: str, sha256: str) -> bool:
        """A successful file write and its journal record can be separated by a crash."""
        try:
            with closing(self._connect()) as conn, conn:
                result = conn.execute(
                    "INSERT INTO pending_patch_receipts(turn_id,path,sha256) "
                    "SELECT turn_id,?,? FROM pending_turns WHERE turn_id=?", (path, sha256, turn_id),
                )
                return result.rowcount == 1
        except (sqlite3.Error, UnicodeError):
            # The bytes have already been written. The caller reports the journal failure separately.
            return False

    @contextmanager
    def journal_prepared_write(self, turn_id: str, evidence: dict):
        """Commit the recovery location before the first in-place write."""
        try:
            with closing(self._connect()) as conn, conn:
                row = conn.execute(
                    "INSERT INTO pending_in_place_writes(turn_id,evidence) "
                    "SELECT turn_id,? FROM pending_turns WHERE turn_id=?", (json.dumps(evidence), turn_id),
                )
                if row.rowcount != 1:
                    raise OSError("The turn ended before the in-place write could be journaled")
                record_id = row.lastrowid
        except sqlite3.Error as exc:
            raise OSError("Could not journal the in-place write before publication") from exc
        yield
        try:
            with closing(self._connect()) as conn, conn:
                conn.execute("DELETE FROM pending_in_place_writes WHERE id=? AND turn_id=?", (record_id, turn_id))
        except sqlite3.Error:
            pass  # The fsynced edit succeeded. A leftover preparation makes no completion claim.

    def recover_interrupted(self, session_id: str, *, archive_path: Optional[Path] = None) -> None:
        """Materialize dead clients' pending requests once, even with concurrent reopeners."""
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            rows = conn.execute("SELECT * FROM pending_turns WHERE session_id=? ORDER BY rowid", (session_id,)).fetchall()
            for row in rows:
                try:
                    if psutil.Process(row["owner_pid"]).create_time() == row["owner_started"]:
                        continue
                except psutil.NoSuchProcess:
                    pass
                except psutil.AccessDenied:
                    continue  # A client whose identity is unknown might still finish normally.
                seq = conn.execute("SELECT COALESCE(MAX(seq)+1,0) FROM messages WHERE session_id=?", (session_id,)).fetchone()[0]
                note = (f"[Interrupted turn] Darkwing checkpointed this request before dispatching {row['first_tool']}. "
                        "The turn ended without a saved outcome. Reconcile each requested effect against current state. "
                        "If the effect is present, leave it in place and finish the remaining steps. Never replay a "
                        "non-idempotent action just to obtain its missing return value. If its effect is uncertain, "
                        "report the uncertainty before attempting it again.")
                checklist = conn.execute(
                    "SELECT 1 FROM session_checklists WHERE session_id=? AND items!='[]'", (session_id,)
                ).fetchone()
                if checklist:
                    note += " This session has a saved checklist. Read it with todo(action='read') and verify which effects are already present."
                receipts = conn.execute(
                    "SELECT path,sha256 FROM pending_patch_receipts WHERE turn_id=? ORDER BY id",
                    (row["turn_id"],),
                ).fetchall()
                if receipts:
                    evidence = [dict(item) for item in receipts]
                    note += ("\nSource: Darkwing patch writer. Each SHA-256 identifies the exact bytes that "
                             "writer wrote. Later edits can change the current file. Missing receipts leave "
                             "other operations unresolved.")
                    note += _render_recovery_records(archive_path, "patch_write_receipts", "Darkwing patch writer",
                                                     row["turn_id"], "writes", evidence)
                prepared = conn.execute(
                    "SELECT evidence FROM pending_in_place_writes WHERE turn_id=? ORDER BY id", (row["turn_id"],),
                ).fetchall()
                if prepared:
                    note += ("\nDarkwing prepared these in-place edits. Each directory held original and new "
                             "before writing began. The hashes identify those snapshots. Completion and the "
                             "current target contents are unknown. Check the snapshots and current target "
                             "before using them. Preserve independent edits.")
                    note += _render_recovery_records(archive_path, "prepared_in_place_writes", "Darkwing pre-write journal",
                                                     row["turn_id"], "preparations",
                                                     [json.loads(item["evidence"]) for item in prepared])
                conn.executemany("INSERT INTO messages(session_id,seq,payload) VALUES(?,?,?)", [
                    (session_id, seq, json.dumps({"role": "user", "content": row["prompt"]})),
                    (session_id, seq + 1, json.dumps({"role": "assistant", "content": note})),
                ])
                conn.execute("UPDATE sessions SET revision=revision+1, updated_at=? WHERE session_id=?", (time.time(), session_id))
                conn.execute("DELETE FROM pending_turns WHERE turn_id=?", (row["turn_id"],))

    def save_messages(
        self,
        session_id: str,
        messages: list[dict[str, Any]],
        *,
        title: Optional[str] = None,
        model: str = "",
        cwd: str = "",
        expected_revision: Optional[int] = None,
        base_message_count: Optional[int] = None,
        pending_turn_id: Optional[str] = None,
        local_only: bool = False,
    ) -> list[dict[str, Any]]:
        saved, _ = self.save_messages_with_revision(
            session_id, messages, title=title, model=model, cwd=cwd, expected_revision=expected_revision,
            base_message_count=base_message_count, pending_turn_id=pending_turn_id, local_only=local_only,
        )
        return saved

    def save_messages_with_revision(
        self,
        session_id: str,
        messages: list[dict[str, Any]],
        *,
        title: Optional[str] = None,
        model: str = "",
        cwd: str = "",
        expected_revision: Optional[int] = None,
        base_message_count: Optional[int] = None,
        pending_turn_id: Optional[str] = None,
        local_only: bool = False,
        open_pages: set[str] | None = None,
    ) -> tuple[list[dict[str, Any]], int]:
        """Return the transcript and revision from the same committed transaction."""
        now = time.time()
        conn = self._connect()
        try:
            conn.isolation_level = None
            conn.execute("BEGIN IMMEDIATE")
            if pending_turn_id is not None:
                conn.execute("DELETE FROM pending_turns WHERE session_id=? AND turn_id=?", (session_id, pending_turn_id))
            row = conn.execute(
                "SELECT session_id, title, revision, open_pages FROM sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            resolved_title = title if title is not None else (row["title"] if row else "")
            db_rev = int(row["revision"]) if row is not None else 0
            new_rev = db_rev + 1

            # Merge concurrent turns atomically so two clients sharing one session (including post-compaction!)
            # never erase each other's completed follow-up turns.
            existing_rows = conn.execute(
                "SELECT seq,payload FROM messages WHERE session_id = ? ORDER BY seq ASC",
                (session_id,),
            ).fetchall()
            to_save = list(messages)
            append_from = None
            if existing_rows and len(existing_rows) <= len(to_save) and all(
                row["seq"] == i and row["payload"] == json.dumps(to_save[i], ensure_ascii=False)
                for i, row in enumerate(existing_rows)
            ):
                append_from = len(existing_rows)

            db_msgs: list[dict[str, Any]] = []
            if append_from is None:
                for r in existing_rows:
                    try:
                        val = json.loads(r["payload"])
                        if isinstance(val, dict):
                            db_msgs.append(val)
                    except Exception:
                        continue
            stale = expected_revision is not None and expected_revision < db_rev
            if stale and row and row["open_pages"] and open_pages is not None:
                # A stale client cannot certify a page edited after the shared prefix.
                open_pages.update(json.loads(row["open_pages"]))
            if db_msgs and (stale or (expected_revision is None and to_save)):
                if stale and _is_compacted_transcript(db_msgs) and _is_compacted_transcript(to_save):
                    # Two incompatible compactions (even if sharing a leading system message) must conflict
                    db_body = [m for m in db_msgs if m.get("role") != "system"]
                    in_body = [m for m in to_save if m.get("role") != "system"]
                    if db_body and in_body and db_body[0] != in_body[0]:
                        raise SessionConflictError(
                            session_id,
                            expected_revision=int(expected_revision),
                            actual_revision=db_rev,
                        )
                lcp = 0
                limit = min(len(db_msgs), len(to_save))
                while lcp < limit and db_msgs[lcp] == to_save[lcp]:
                    lcp += 1
                if 0 < lcp < len(db_msgs) and lcp < len(to_save):
                    # Only merge verified append-only deltas; historical edits/masking before base_message_count
                    # or a suffix that splits an assistant tool_calls -> tool exchange must conflict.
                    prev_msg = db_msgs[lcp - 1]
                    splits_tool_batch = to_save[lcp].get("role") == "tool" and (
                        (prev_msg.get("role") == "assistant" and bool(prev_msg.get("tool_calls")))
                        or prev_msg.get("role") == "tool"
                    )
                    if (
                        (stale and base_message_count is not None and lcp < base_message_count)
                        or splits_tool_batch
                    ):
                        raise SessionConflictError(
                            session_id,
                            expected_revision=int(expected_revision if expected_revision is not None else -1),
                            actual_revision=db_rev,
                        )
                    # Both clients started from the same prefix (works identically before AND after compaction!)
                    to_save = [*db_msgs, *to_save[lcp:]]
                elif lcp == len(to_save) and lcp < len(db_msgs):
                    # Stale incoming transcript is an exact prefix of the longer stored transcript -> keep stored history intact!
                    conn.execute("COMMIT")
                    return db_msgs, db_rev
                elif lcp == 0 and stale:
                    if (
                        _is_compacted_transcript(db_msgs)
                        and not _is_compacted_transcript(to_save)
                        and base_message_count is not None
                        and 0 < base_message_count < len(to_save)
                    ):
                        # Another client compacted while this client only appended a follow-up -> keep compacted DB + append new turn!
                        to_save = [*db_msgs, *to_save[base_message_count:]]
                    elif (
                        _is_compacted_transcript(to_save)
                        and not _is_compacted_transcript(db_msgs)
                        and base_message_count is not None
                        and 0 < base_message_count < len(db_msgs)
                    ):
                        # This client compacted while another client appended newer turns -> preserve those unseen turns!
                        to_save = [*to_save, *db_msgs[base_message_count:]]
                    else:
                        # Unmergeable stale revision -> fail safely without overwriting newer stored history!
                        raise SessionConflictError(session_id, expected_revision, db_rev)

            snapshot = json.dumps(sorted(open_pages)) if open_pages is not None else None
            if row is None:
                conn.execute(
                    "INSERT INTO sessions (session_id, title, model, cwd, revision, created_at, updated_at, open_pages) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (session_id, resolved_title[:160], model, cwd, new_rev, now, now, snapshot),
                )
            else:
                conn.execute(
                    "UPDATE sessions SET title = ?, model = COALESCE(NULLIF(?, ''), model), "
                    "revision = ?, updated_at = ?, open_pages = ? WHERE session_id = ?",
                    (resolved_title[:160], model, new_rev, now, snapshot, session_id),
                )

            if append_from is None:
                conn.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
                append_from = 0
            conn.executemany(
                "INSERT INTO messages (session_id, seq, payload) VALUES (?, ?, ?)",
                [(session_id, i, sanitize_utf8_text(json.dumps(m, ensure_ascii=False)))
                 for i, m in enumerate(to_save[append_from:], start=append_from)],
            )
            digest_summary, digest_files = extract_session_digest(
                to_save,
                title=resolved_title[:160],
                cwd=cwd,
            )
            digest_summary = sanitize_utf8_text(digest_summary)
            digest_local_only = 1 if (local_only or _transcript_is_local_only(to_save)) else 0
            if digest_summary:
                conn.execute(
                    """
                    INSERT INTO session_digests (session_id, title, cwd, summary, edited_files, local_only, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(session_id) DO UPDATE SET
                        title = excluded.title,
                        cwd = COALESCE(NULLIF(excluded.cwd, ''), session_digests.cwd),
                        summary = excluded.summary,
                        edited_files = excluded.edited_files,
                        local_only = MAX(session_digests.local_only, excluded.local_only),
                        updated_at = excluded.updated_at
                    """,
                    (session_id, resolved_title[:160], cwd, digest_summary, digest_files, digest_local_only, now),
                )
            conn.execute("COMMIT")
            return to_save, new_rev
        except Exception:
            try:
                conn.execute("ROLLBACK")
            except Exception:
                pass
            raise
        finally:
            conn.close()

    def load_snapshot(
        self, session_id: str, *, open_pages: set[str] | None = None,
    ) -> tuple[list[dict[str, Any]], int, str]:
        """Keep workspace, page evidence and messages on the same SQLite snapshot."""
        with closing(self._connect()) as conn:
            conn.execute("BEGIN")
            srow = conn.execute("SELECT revision, open_pages, cwd FROM sessions WHERE session_id = ?", (session_id,)).fetchone()
            rev = int(srow["revision"]) if srow is not None else 0
            out: list[dict[str, Any]] = []
            for r in conn.execute(
                "SELECT payload FROM messages WHERE session_id = ? ORDER BY seq ASC",
                (session_id,),
            ):
                try:
                    val = json.loads(r["payload"])
                    if isinstance(val, dict):
                        out.append(val)
                except Exception:
                    continue
        if open_pages is not None and srow:
            if srow["open_pages"] is None:
                # Legacy sessions have receipts but no independent snapshot.
                evidence = SessionEvidence(cwd=srow["cwd"] or "")
                extract_session_digest(out, evidence=evidence)
                open_pages.update(evidence.pages.open_keys())
            else:
                open_pages.update(json.loads(srow["open_pages"]))
        return out, rev, str(srow["cwd"] or "") if srow else ""

    def load_messages_with_revision(
        self, session_id: str, *, open_pages: set[str] | None = None,
    ) -> tuple[list[dict[str, Any]], int]:
        messages, revision, _ = self.load_snapshot(session_id, open_pages=open_pages)
        return messages, revision

    def load_messages(self, session_id: str) -> list[dict[str, Any]]:
        msgs, _ = self.load_messages_with_revision(session_id)
        return msgs

    def resume_summary(self, session_id: str) -> str:
        with closing(self._connect()) as conn:
            row = conn.execute("SELECT summary FROM session_digests WHERE session_id=?", (session_id,)).fetchone()
        return row[0] if row else ""

    def resume_index(self, cwd: str, current: str) -> list[dict[str, Any]]:
        """One metadata query for the picker. Never deserialize transcripts while browsing."""
        with closing(self._connect()) as conn:
            rows = conn.execute(
                """SELECT s.session_id, s.cwd, s.title, s.model, s.updated_at,
                          substr(d.summary, 1, 480) AS preview
                   FROM sessions AS s LEFT JOIN session_digests AS d USING(session_id)
                   WHERE s.session_id != ? AND
                     (EXISTS (SELECT 1 FROM messages m WHERE m.session_id=s.session_id)
                      OR EXISTS (SELECT 1 FROM pending_turns p WHERE p.session_id=s.session_id))
                   ORDER BY s.updated_at DESC, s.rowid DESC""", (current,),
            ).fetchall()
        result = [dict(row, here=os.path.normcase(row["cwd"]) == os.path.normcase(cwd)) for row in rows]
        result.sort(key=lambda r: not r["here"])
        return result

    def list_sessions(self, limit: int = 20) -> list[dict[str, Any]]:
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT session_id, title, model, cwd, revision, created_at, updated_at FROM sessions ORDER BY updated_at DESC LIMIT ?",
                (max(1, min(int(limit), 100)),),
            ).fetchall()
        return [dict(r) for r in rows]

    def list_session_digests(self, *, limit: int = 2000, backfill_legacy: bool = True) -> list[dict[str, Any]]:
        """Return deterministic session digests for cross-session FTS5 retrieval (lazily backfilling legacy rows)."""
        cap = max(1, min(int(limit), 5000))
        with closing(self._connect()) as conn:
            if backfill_legacy:
                missing = conn.execute(
                    """
                    SELECT s.session_id, s.title, s.cwd, s.updated_at
                    FROM sessions s
                    LEFT JOIN session_digests d ON d.session_id = s.session_id
                    WHERE d.session_id IS NULL
                    ORDER BY s.updated_at DESC
                    LIMIT 100
                    """
                ).fetchall()
                if missing:
                    inserts: list[tuple[str, str, str, str, str, int, float]] = []
                    for srow in missing:
                        sid = str(srow["session_id"])
                        mrows = conn.execute(
                            "SELECT payload FROM messages WHERE session_id = ? ORDER BY seq ASC",
                            (sid,),
                        ).fetchall()
                        msgs: list[dict[str, Any]] = []
                        for mr in mrows:
                            try:
                                val = json.loads(mr["payload"])
                                if isinstance(val, dict):
                                    msgs.append(val)
                            except Exception:
                                continue
                        if not msgs:
                            continue
                        summ, files = extract_session_digest(msgs, title=str(srow["title"] or ""), cwd=str(srow["cwd"] or ""))
                        if summ:
                            inserts.append((
                                sid,
                                str(srow["title"] or "")[:160],
                                str(srow["cwd"] or ""),
                                summ,
                                files,
                                1 if _transcript_is_local_only(msgs) else 0,
                                float(srow["updated_at"] or time.time()),
                            ))
                    if inserts:
                        with conn:
                            conn.executemany(
                                """
                                INSERT OR IGNORE INTO session_digests
                                    (session_id, title, cwd, summary, edited_files, local_only, updated_at)
                                VALUES (?, ?, ?, ?, ?, ?, ?)
                                """,
                                inserts,
                            )
            rows = conn.execute(
                "SELECT session_id, title, cwd, summary, edited_files, local_only, updated_at "
                "FROM session_digests ORDER BY updated_at DESC LIMIT ?",
                (cap,),
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["local_only"] = bool(d.get("local_only"))
            out.append(d)
        return out

    def record_call_trace(
        self,
        session_id: str,
        call_seq: int,
        messages: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """TrajectoryStore-style content-addressed per-call snapshot (stores each unique message once by SHA-256)."""
        now = time.time()
        hashes: list[str] = []
        blobs: list[tuple[str, str]] = []
        raw_bytes = 0
        for m in messages:
            ser = json.dumps(m, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            raw_bytes += len(ser.encode("utf-8"))
            h = hashlib.sha256(ser.encode("utf-8")).hexdigest()[:32]
            hashes.append(h)
            blobs.append((h, ser))
        with closing(self._connect()) as conn, conn:
            conn.execute(
                "INSERT OR IGNORE INTO sessions (session_id, title, model, cwd, created_at, updated_at) VALUES (?, '', '', '', ?, ?)",
                (session_id, now, now),
            )
            conn.executemany(
                "INSERT OR IGNORE INTO message_blobs (sha256, payload) VALUES (?, ?)",
                blobs,
            )
            conn.execute(
                "INSERT INTO call_trace_snapshots (session_id, call_seq, hashes_json, created_at) VALUES (?, ?, ?, ?)",
                (session_id, int(call_seq), json.dumps(hashes, separators=(",", ":")), now),
            )
        return {"call_seq": int(call_seq), "message_count": len(hashes), "raw_bytes": raw_bytes}

    def load_call_trace(self, session_id: str, call_seq: int) -> list[dict[str, Any]]:
        """Reconstruct the exact message list observed by the model on a given call (even across compactions)."""
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT hashes_json FROM call_trace_snapshots WHERE session_id = ? AND call_seq = ? ORDER BY id DESC LIMIT 1",
                (session_id, int(call_seq)),
            ).fetchone()
            if row is None:
                return []
            hashes = json.loads(row["hashes_json"])
            if not hashes:
                return []
            uniq = list(dict.fromkeys(hashes))
            placeholders = ",".join("?" for _ in uniq)
            blob_rows = conn.execute(
                f"SELECT sha256, payload FROM message_blobs WHERE sha256 IN ({placeholders})",
                uniq,
            ).fetchall()
            by_hash = {r["sha256"]: json.loads(r["payload"]) for r in blob_rows}
        return [by_hash[h] for h in hashes if h in by_hash]

    def trace_storage_stats(self, session_id: str) -> dict[str, Any]:
        """Compare deduplicated content-addressed storage vs naive per-call full history storage."""
        with closing(self._connect()) as conn:
            snaps = conn.execute(
                "SELECT hashes_json FROM call_trace_snapshots WHERE session_id = ?",
                (session_id,),
            ).fetchall()
            if not snaps:
                return {"calls": 0, "unique_blobs": 0, "stored_bytes": 0, "naive_bytes": 0, "compression_ratio": 1.0}
            all_hashes: list[str] = []
            snap_overhead = 0
            for s in snaps:
                hj = s["hashes_json"]
                snap_overhead += len(hj.encode("utf-8"))
                all_hashes.extend(json.loads(hj))
            uniq = list(dict.fromkeys(all_hashes))
            placeholders = ",".join("?" for _ in uniq)
            sizes = {
                r["sha256"]: int(r["sz"])
                for r in conn.execute(
                    f"SELECT sha256, LENGTH(CAST(payload AS BLOB)) AS sz FROM message_blobs WHERE sha256 IN ({placeholders})",
                    uniq,
                ).fetchall()
            }
        unique_bytes = sum(sizes.get(h, 0) for h in uniq)
        naive_bytes = sum(sizes.get(h, 0) for h in all_hashes)
        stored_bytes = unique_bytes + snap_overhead
        return {
            "calls": len(snaps),
            "unique_blobs": len(uniq),
            "stored_bytes": stored_bytes,
            "naive_bytes": naive_bytes,
            "compression_ratio": round(naive_bytes / max(1, stored_bytes), 2),
        }
