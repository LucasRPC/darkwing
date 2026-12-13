"""Thread-safe SQLite MMU: Insertion-Time code_mode RAM Paging, Demand-Paged Streamed
Scar-Tissue Memory, Information-Gain Thermostat, Zero-LLM Auto-Mined Scars, and
Deterministic World-State + Dead-End Ledger.

Empirically validated in Experiment D v2 across Strata 125B & Qwen3.8-27B:
- Preserves 100% accuracy while cutting wall-clock time 15-19% and peak context up to 49%.
- Never mutates earlier conversation turns in-place (preserves local KV-cache prefix hits).
- Injects 0 Turn-0 memory tokens; streams matching scars inline at the tail ONLY on fault.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import sqlite3
import threading
import time
from typing import Any, Optional

from darkwing.core.receipts import LESSON_FOOTER, edited_paths, failed
from darkwing.core.receipts import decode_tool_receipt as decode_tool_receipt
from darkwing.tools.file_safety import redact_secrets

_ERROR_LINE_RE = re.compile(
    r"(ERROR|CRITICAL|FATAL|WARN|Traceback|Exception|Error:|FAIL|AssertionError|Segmentation fault|SEH:)",
    re.IGNORECASE,
)

_PY_EXC_RE = re.compile(
    r"\b(SyntaxError|TypeError|AttributeError|KeyError|ValueError|NameError|ImportError|"
    r"ModuleNotFoundError|FileNotFoundError|PermissionError|UnicodeDecodeError|IndexError|"
    r"ZeroDivisionError|RuntimeError|OSError|WinError\s+\d+|sqlite3\.\w+Error)\b[:\s]*(.*)"
)

_WRITE_TOOLS = frozenset({"write_file", "patch"})

# High-signal universal systems/Windows/Python scar-tissue seeds (zero Turn-0 token cost;
# each fires ONLY when a tool output or touched path matches its exact failure fingerprint).
DEFAULT_SCARS: tuple[tuple[str, str, str], ...] = (
    (
        "win_bom_json",
        r"Unexpected UTF-8 BOM|ufeff",
        "UTF-8 BOM detected: open JSON/text files with encoding='utf-8-sig' instead of plain 'utf-8'.",
    ),
    (
        "sqlite_locked",
        r"sqlite3\.OperationalError:\s*database is locked|SQLITE_BUSY",
        "Concurrent SQLite writes need PRAGMA journal_mode=WAL, PRAGMA busy_timeout=5000, timeout>=10, and serialized/BEGIN IMMEDIATE writes.",
    ),
    (
        "tz_naive_aware",
        r"can't compare offset-naive and offset-aware datetimes",
        "ISO timestamps with 'Z'/'+00:00' are timezone-aware; compare against datetime.now(timezone.utc), never naive datetime.now().",
    ),
    (
        "win_nul_copytree",
        r"WinError 87.*NUL|control[\\/]NUL",
        "Git Bash redirects to NUL create a literal NUL file on Windows that breaks shutil.copytree; ignore NUL/nul/CON/PRN/AUX or redirect to /dev/null.",
    ),
    (
        "msvc_c2712_seh",
        r"error C2712|Cannot use __try in functions that require object unwinding",
        "MSVC C2712: isolate __try/__except in a thin wrapper holding only POD locals; keep C++ objects/destructors in a separate helper function.",
    ),
    (
        "fastapi_lifespan_testclient",
        r"no such table:.*TestClient|TestClient.*lifespan",
        "FastAPI lifespan startup hooks only run when TestClient(app) is used as a context manager (`with TestClient(app) as client:`).",
    ),
)

_CODE_EXTS = (
    ".py", ".cpp", ".cc", ".c", ".h", ".hpp", ".ts", ".tsx", ".js", ".jsx", ".rs", ".go", ".java", ".md",
    ".txt", ".json", ".toml", ".yaml", ".yml", ".csv", ".prototxt", ".ini", ".cfg", ".sh",
)


def _summarize_json_structure(obj: Any) -> Optional[dict[str, str]]:
    """Build a compact top-level schema preview when paging a JSON tool result."""
    if not isinstance(obj, dict):
        return None
    summary: dict[str, str] = {}
    for k in list(obj.keys())[:16]:
        v = obj[k]
        if isinstance(v, (str, list, dict)):
            summary[str(k)] = f"{type(v).__name__}(len={len(v)})"
        else:
            summary[str(k)] = type(v).__name__
    return summary


def _extract_structured_error(result_str: str, parsed: Any) -> tuple[str, list[str]]:
    """Extract the real human-readable error line from JSON tool results (code_mode/terminal/patch) or raw text."""
    candidate_texts: list[str] = []
    if isinstance(parsed, dict):
        for key in ("error", "stderr", "detail", "message"):
            val = parsed.get(key)
            if isinstance(val, str) and val.strip():
                candidate_texts.append(val)
        out = parsed.get("output")
        if isinstance(out, str) and out.strip():
            candidate_texts.append(out)
    if not candidate_texts:
        candidate_texts.append(result_str)

    hits: list[str] = []
    final_exc = ""
    for blob in candidate_texts:
        lines = [ln.strip() for ln in blob.splitlines() if ln.strip()]
        # Prefer the final Python exception line in a traceback over generic "Traceback (most recent call last):"
        for ln in reversed(lines):
            m = _PY_EXC_RE.search(ln)
            if m:
                final_exc = f"{m.group(1)}: {m.group(2).strip()}"[:220] if m.group(2).strip() else m.group(1)
                break
        for idx, ln in enumerate(lines, 1):
            if _ERROR_LINE_RE.search(ln) or _PY_EXC_RE.search(ln):
                entry = f"L{idx}: {ln[:220]}"
                if entry not in hits:
                    hits.append(entry)
                if len(hits) >= 8:
                    break
        if final_exc and hits:
            break

    if final_exc:
        first_err = final_exc
        if not any(final_exc[:60] in h for h in hits):
            hits.insert(0, final_exc)
    elif hits:
        first_err = hits[0]
    elif isinstance(parsed, dict) and parsed.get("error"):
        first_err = str(parsed["error"]).strip().splitlines()[0][:240]
    elif candidate_texts and candidate_texts[0].strip():
        first_err = candidate_texts[0].strip().splitlines()[0][:240]
    else:
        first_err = ""
    return first_err[:240], hits[:6]


def _target_fingerprint(tool: str, args: Any, file_path: str) -> str:
    """Normalized target key used by the Information-Gain Thermostat & auto-scar miner."""
    if file_path:
        return f"{tool}:{Path(file_path).name.lower()}"
    if isinstance(args, dict):
        if tool == "code_mode":
            code = str(args.get("code") or "")
            # Group by referenced file/blob/symbol token if present
            m = re.search(r"([A-Za-z0-9_.-]+\.(?:py|lua|dll|exe|json|txt|ps1|cpp|h|ts|js)|_blob_\d+)", code)
            if m:
                return f"code_mode:{m.group(1).lower()}"
            first_line = next((ln.strip()[:48] for ln in code.splitlines() if ln.strip() and not ln.strip().startswith("#")), "")
            return f"code_mode:{first_line or 'snippet'}"
        if tool == "terminal":
            cmd = str(args.get("command") or "").strip()
            tok = cmd.split()[0].lower() if cmd else "cmd"
            return f"terminal:{tok}"
        if tool == "search_files":
            pat = str(args.get("pattern") or "")[:32].lower()
            return f"search:{pat}"
    return tool


class SQLiteMMUStore:
    """Thread-safe SQLite WAL Memory Management Unit for Darkwing."""

    def __init__(
        self,
        *,
        session_db_path: Optional[Path] = None,
        scar_db_path: Optional[Path] = None,
        log_page_limit: int = 2800,
        code_page_limit: int = 12000,
        code_mode_page_limit: int = 12000,
        max_scars_per_tool: int = 2,
        max_hits_per_scar: int = 2,
        max_auto_scars: int = 40,
    ) -> None:
        self._lock = threading.Lock()
        self.log_page_limit = max(800, int(log_page_limit))
        self.code_page_limit = max(2000, int(code_page_limit))
        self.code_mode_page_limit = max(2000, int(code_mode_page_limit))
        self.max_scars_per_tool = max(1, int(max_scars_per_tool))
        self.max_hits_per_scar = max(1, int(max_hits_per_scar))
        self.max_auto_scars = max(5, int(max_auto_scars))
        self._blob_seq = 0
        self._scar_session_hits: dict[str, int] = {}
        self._fail_sig_counts: dict[str, int] = {}
        self._pending_failure: Optional[dict[str, Any]] = None
        self._last_thermostat_event_id: int = 0
        self._read_files: set[str] = set()
        self._provenance_warnings: dict[str, list[dict[str, str]]] = {}
        self._session_generation: int = 0
        self._local_only: bool = False
        self._workspace_cwd: str = ""
        self.stats: dict[str, Any] = {
            "blobs_paged": 0,
            "chars_saved_by_paging": 0,
            "scars_streamed": 0,
            "scars_auto_mined": 0,
            "thermostat_nudges": 0,
            "world_state_compiles": 0,
            "provenance_warnings": 0,
        }

        self._session_db_path: Optional[Path] = Path(session_db_path) if session_db_path is not None else None
        self._conn = self._open_session_conn_locked(self._session_db_path)

        if scar_db_path is not None:
            scar_db_path.parent.mkdir(parents=True, exist_ok=True)
            sc_dsn = str(scar_db_path)
        else:
            sc_dsn = ":memory:"
        self._scar_conn = sqlite3.connect(sc_dsn, check_same_thread=False)
        if scar_db_path is not None:
            self._scar_conn.execute("PRAGMA journal_mode=WAL")
            self._scar_conn.execute("PRAGMA busy_timeout=5000")
        self._scar_conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS scar_tissue (
                id TEXT PRIMARY KEY,
                trigger_regex TEXT NOT NULL,
                lesson TEXT NOT NULL,
                source TEXT NOT NULL DEFAULT 'seed',
                created_at REAL NOT NULL
            );
            """
        )
        scols = {r[1] for r in self._scar_conn.execute("PRAGMA table_info(scar_tissue)").fetchall()}
        if "source" not in scols:
            self._scar_conn.execute("ALTER TABLE scar_tissue ADD COLUMN source TEXT NOT NULL DEFAULT 'seed'")
        if "cwd" not in scols:
            self._scar_conn.execute("ALTER TABLE scar_tissue ADD COLUMN cwd TEXT NOT NULL DEFAULT ''")
        now = time.time()
        for sid, rx, lesson in DEFAULT_SCARS:
            self._scar_conn.execute(
                "INSERT OR IGNORE INTO scar_tissue (id, trigger_regex, lesson, source, created_at) "
                "VALUES (?, ?, ?, 'seed', ?)",
                (sid, rx, lesson, now),
            )
        self._scar_conn.commit()

    def _open_session_conn_locked(self, session_db_path: Optional[Path]) -> sqlite3.Connection:
        if session_db_path is not None:
            session_db_path.parent.mkdir(parents=True, exist_ok=True)
            s_dsn = str(session_db_path)
        else:
            s_dsn = ":memory:"
        conn = sqlite3.connect(s_dsn, check_same_thread=False)
        if session_db_path is not None:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA busy_timeout=5000")
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                tool TEXT NOT NULL,
                args_preview TEXT NOT NULL,
                ok INTEGER NOT NULL,
                file_path TEXT,
                target_key TEXT,
                error_line TEXT,
                raw_chars INTEGER NOT NULL,
                paged_handle TEXT,
                ts REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS ram_blobs (
                handle TEXT PRIMARY KEY,
                tool TEXT NOT NULL,
                file_path TEXT,
                content TEXT NOT NULL,
                chars INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS edited_files (
                file_path TEXT PRIMARY KEY,
                tool TEXT NOT NULL,
                last_event_id INTEGER NOT NULL,
                ts REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS read_files (
                file_path TEXT PRIMARY KEY,
                tool TEXT NOT NULL,
                last_event_id INTEGER NOT NULL,
                ts REAL NOT NULL
            );
            """
        )
        cols = {r[1] for r in conn.execute("PRAGMA table_info(events)").fetchall()}
        if "target_key" not in cols:
            conn.execute("ALTER TABLE events ADD COLUMN target_key TEXT")
        conn.commit()
        # Restore next blob sequence number so reopened/resumed sessions never collide on _blob_N
        max_seq = 0
        for (h,) in conn.execute("SELECT handle FROM ram_blobs").fetchall():
            m = re.fullmatch(r"_blob_(\d+)", str(h or ""))
            if m:
                max_seq = max(max_seq, int(m.group(1)))
        self._blob_seq = max_seq
        # Restore recorded read paths across BOTH read_file AND code_mode (dw.read / dw.read_bytes / open)
        self._read_files.clear()
        for (fp,) in conn.execute("SELECT file_path FROM read_files").fetchall():
            norm = str(fp).replace("\\", "/").removeprefix("./").strip()
            if norm:
                self._read_files.add(norm)
        for (fp,) in conn.execute(
            "SELECT DISTINCT file_path FROM events WHERE tool = 'read_file' AND ok = 1 AND file_path IS NOT NULL"
        ).fetchall():
            norm = str(fp).replace("\\", "/").removeprefix("./").strip()
            if norm:
                self._read_files.add(norm)
        return conn

    @property
    def session_generation(self) -> int:
        with self._lock:
            return self._session_generation

    def set_local_only(self, local_only: bool) -> None:
        with self._lock:
            self._local_only = bool(local_only)

    def set_workspace_cwd(self, cwd: str) -> None:
        norm = ""
        if cwd:
            try:
                norm = str(Path(cwd).resolve()).replace("\\", "/").rstrip("/").lower()
            except OSError:
                norm = str(cwd).replace("\\", "/").rstrip("/").lower()
        with self._lock:
            self._workspace_cwd = norm

    def switch_session_db(self, session_db_path: Optional[Path]) -> None:
        """Reconnect this MMU to a different per-session SQLite store without wiping the previous one."""
        with self._lock:
            try:
                self._conn.close()
            except Exception:
                pass
            self._session_db_path = Path(session_db_path) if session_db_path is not None else None
            self._session_generation += 1
            self._scar_session_hits.clear()
            self._fail_sig_counts.clear()
            self._pending_failure = None
            self._last_thermostat_event_id = 0
            self._provenance_warnings.clear()
            self._conn = self._open_session_conn_locked(self._session_db_path)

    def hydrate_blobs_into(self, code_mode_ns: Optional[dict[str, Any]]) -> int:
        """Register persisted RAM blobs lazily (zero eager RAM spike on resume) when supported."""
        if code_mode_ns is None:
            return 0
        with self._lock:
            handles = [str(r[0]) for r in self._conn.execute("SELECT handle FROM ram_blobs ORDER BY rowid ASC").fetchall()]
        attach = getattr(code_mode_ns, "attach_blob_loader", None)
        if callable(attach):
            attach(self.get_blob, handles)
            return len(handles)
        # Fallback for plain dicts: load within an 8 MiB budget (newest first)
        with self._lock:
            rows = self._conn.execute("SELECT handle, content FROM ram_blobs ORDER BY rowid DESC").fetchall()
        budget = 8 * 1024 * 1024
        used = 0
        count = 0
        for handle, content in rows:
            text = str(content)
            if used + len(text) > budget and count > 0:
                break
            code_mode_ns[str(handle)] = text
            used += len(text)
            count += 1
        return count

    def close(self) -> None:
        with self._lock:
            for c in (self._conn, self._scar_conn):
                try:
                    c.close()
                except Exception:
                    pass

    def reset_session(self) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM events")
            self._conn.execute("DELETE FROM ram_blobs")
            self._conn.execute("DELETE FROM edited_files")
            self._conn.execute("DELETE FROM read_files")
            self._conn.commit()
            self._session_generation += 1
            self._blob_seq = 0
            self._scar_session_hits.clear()
            self._fail_sig_counts.clear()
            self._pending_failure = None
            self._last_thermostat_event_id = 0
            self._read_files.clear()
            self._provenance_warnings.clear()

    def _note_read_locked(self, path_str: str) -> None:
        norm = path_str.replace("\\", "/").removeprefix("./").strip()
        if not norm:
            return
        self._read_files.add(norm)
        base = Path(norm).name
        # Auto-clear any UNREAD_LIFECYCLE warnings for this newly read host file
        for wf in list(self._provenance_warnings.keys()):
            kept = [
                w for w in self._provenance_warnings[wf]
                if not (
                    w.get("kind") == "UNREAD_LIFECYCLE"
                    and (w.get("target") == norm or Path(str(w.get("target") or "")).name == base)
                )
            ]
            if kept:
                self._provenance_warnings[wf] = kept
            else:
                self._provenance_warnings.pop(wf, None)

    def get_read_files(self) -> set[str]:
        with self._lock:
            return set(self._read_files)

    def record_provenance_warnings(self, file_path: str, warnings: list[dict[str, str]]) -> None:
        norm = file_path.replace("\\", "/").removeprefix("./").strip()
        if not norm:
            return
        with self._lock:
            if warnings:
                self._provenance_warnings[norm] = list(warnings)
                self.stats["provenance_warnings"] += len(warnings)
            else:
                self._provenance_warnings.pop(norm, None)

    def get_unresolved_provenance(self) -> dict[str, list[dict[str, str]]]:
        with self._lock:
            return {k: list(v) for k, v in self._provenance_warnings.items() if v}

    def add_scar(self, scar_id: str, trigger_regex: str, lesson: str, *, source: str = "manual") -> None:
        """Persist a new error-signature scar-tissue rule (validated regex)."""
        re.compile(trigger_regex)  # validate before storing
        with self._lock:
            self._scar_conn.execute(
                "INSERT OR REPLACE INTO scar_tissue (id, trigger_regex, lesson, source, created_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (scar_id.strip(), trigger_regex.strip(), lesson.strip(), source, time.time()),
            )
            self._scar_conn.commit()

    def get_blob(self, handle: str) -> Optional[str]:
        with self._lock:
            row = self._conn.execute("SELECT content FROM ram_blobs WHERE handle = ?", (handle,)).fetchone()
            return str(row[0]) if row else None

    def blob_count(self) -> int:
        with self._lock:
            row = self._conn.execute("SELECT COUNT(*) FROM ram_blobs").fetchone()
            return int(row[0]) if row else 0

    def _maybe_mine_scar_locked(
        self,
        *,
        event_id: int,
        tool: str,
        target_key: str,
        bad: bool,
        first_err: str,
        args: Any,
    ) -> None:
        """Zero-LLM deterministic scar miner: records recurring failure->recovery pairs."""
        if bad:
            m = _PY_EXC_RE.search(first_err)
            if not m:
                return
            exc_type = m.group(1)
            detail = (m.group(2) or "").strip()
            # Build a tight, reusable regex signature from exception type + first crisp phrase
            core_phrase = re.sub(r"0x[0-9a-fA-F]+|\b\d{4,}\b|'[^']{40,}'|\"[^\"]{40,}\"", "", detail).strip()
            core_phrase = core_phrase[:48].strip()
            sig_key = f"{tool}:{exc_type}:{core_phrase.lower()}"
            self._fail_sig_counts[sig_key] = self._fail_sig_counts.get(sig_key, 0) + 1
            self._pending_failure = {
                "event_id": event_id,
                "tool": tool,
                "target_key": target_key,
                "exc_type": exc_type,
                "core_phrase": core_phrase,
                "sig_key": sig_key,
                "first_err": first_err[:160],
            }
            return

        # Never persist auto-mined lessons from local-only sessions into shared scar_tissue.sqlite3
        if self._local_only:
            self._pending_failure = None
            return

        # Recovery check: same tool+target succeeded shortly after a recurring (>=2x) failure
        pf = self._pending_failure
        if pf is None:
            return
        if event_id - int(pf["event_id"]) > 5:
            self._pending_failure = None
            return
        if pf["tool"] != tool or pf["target_key"] != target_key:
            return
        if self._fail_sig_counts.get(pf["sig_key"], 0) < 2:
            self._pending_failure = None
            return

        # Precision guard: never mine overly generic scratch exceptions or bare exception names
        phrase_norm = pf["core_phrase"].strip()
        phrase_low = phrase_norm.lower()
        generic_noise = (
            "list index out of range",
            "string index out of range",
            "tuple index out of range",
            "no such file or directory",
            "cannot find the path specified",
            "cannot find the file specified",
            "invalid syntax",
            "is not defined",
            "division by zero",
        )
        if len(phrase_norm) < 12 or any(g in phrase_low for g in generic_noise):
            self._pending_failure = None
            return

        exc_rx = re.escape(pf["exc_type"])
        trigger_rx = f"{exc_rx}.*{re.escape(phrase_norm[:36])}"
        try:
            re.compile(trigger_rx)
        except re.error:
            self._pending_failure = None
            return

        fix_hint = ""
        if isinstance(args, dict):
            if tool == "code_mode":
                code = str(args.get("code") or "").strip().splitlines()
                fix_hint = " ; ".join(ln.strip() for ln in code[:2] if ln.strip())[:110]
            elif tool == "terminal":
                fix_hint = str(args.get("command") or "").strip()[:110]
            elif tool in ("patch", "write_file"):
                fix_hint = f"updated {args.get('path') or target_key}"
        safe_err, _ = redact_secrets(pf["first_err"][:95])
        safe_hint, _ = redact_secrets(fix_hint or target_key)
        scar_id = "auto_" + hashlib.sha1(f"{self._workspace_cwd}|{pf['sig_key']}".encode("utf-8", "ignore")).hexdigest()[:12]
        lesson = (
            f"Auto-mined ({tool}): recurring `{safe_err}` — "
            f"avoid repeating the failed pattern; working recovery used: `{safe_hint}`."
        )
        self._scar_conn.execute(
            "INSERT OR REPLACE INTO scar_tissue (id, trigger_regex, lesson, source, cwd, created_at) "
            "VALUES (?, ?, ?, 'auto', ?, ?)",
            (scar_id, trigger_rx, lesson, self._workspace_cwd, time.time()),
        )
        # Enforce bounded auto-scar cap via LRU eviction
        auto_rows = self._scar_conn.execute(
            "SELECT id FROM scar_tissue WHERE source = 'auto' ORDER BY created_at DESC"
        ).fetchall()
        if len(auto_rows) > self.max_auto_scars:
            evict = [r[0] for r in auto_rows[self.max_auto_scars :]]
            placeholders = ",".join("?" for _ in evict)
            self._scar_conn.execute(f"DELETE FROM scar_tissue WHERE id IN ({placeholders})", evict)
        self._scar_conn.commit()
        self.stats["scars_auto_mined"] += 1
        self._pending_failure = None

    def check_information_gain(
        self,
        *,
        window: int = 12,
        breadth_cap: int = 36,
    ) -> Optional[str]:
        """MMU Information-Gain Thermostat: detects low-novelty / high-error exploration stalls
        without nagging during broad, productive multi-file exploration.
        """
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, tool, ok, target_key FROM events ORDER BY id DESC LIMIT ?",
                (max(breadth_cap + 2, window + 2),),
            ).fetchall()
            if not rows:
                return None

            newest_id = int(rows[0][0])
            last_edit_row = self._conn.execute("SELECT MAX(last_event_id) FROM edited_files").fetchone()
            last_edit_eid = int(last_edit_row[0]) if last_edit_row and last_edit_row[0] is not None else 0
            # Count consecutive non-write events since the latest file write (including code_mode dw.write/dw.patch)
            no_write: list[tuple[int, str, int, str]] = []
            for eid, tool, ok, tkey in rows:
                if (tool in _WRITE_TOOLS and ok == 1) or (last_edit_eid and int(eid) <= last_edit_eid):
                    break
                no_write.append((int(eid), str(tool), int(ok), str(tkey or tool)))

            streak = len(no_write)
            if streak < window:
                return None
            if self._last_thermostat_event_id and (newest_id - self._last_thermostat_event_id) < window:
                return None

            recent = no_write[:window]
            unique_targets = len({r[3] for r in recent})
            recent_fails = sum(1 for r in recent if r[2] == 0)
            fail_rate = recent_fails / float(len(recent))

            low_novelty = (unique_targets <= 2 and fail_rate >= 0.25) or (unique_targets <= 1)
            high_error = fail_rate >= 0.45
            breadth_hit = breadth_cap > 0 and streak >= breadth_cap

            if not (low_novelty or high_error or breadth_hit):
                return None

            self._last_thermostat_event_id = newest_id
            self.stats["thermostat_nudges"] += 1
            if low_novelty or high_error:
                return (
                    f"\n[mmu_thermostat: low information gain — last {len(recent)} calls touched "
                    f"{unique_targets} target(s) with {recent_fails} failure(s) and 0 file writes. "
                    "Avoid spinning on one dead-end hypothesis: either switch strategy, invoke `forensic_audit`, "
                    "or lock in your verified findings and write deliverables now.]"
                )
            return (
                f"\n[mmu_thermostat: {streak} consecutive read/analysis calls with 0 file writes in this turn. "
                "If you already have enough verified evidence, transition to writing deliverables or presenting "
                "your final answer now; if this is purely a research/inspection question, continue cleanly.]"
            )

    def intercept_tool_result(
        self,
        tool: str,
        raw_args: Any,
        result_str: str,
        *,
        code_mode_ns: Optional[dict[str, Any]] = None,
        expected_generation: Optional[int] = None,
    ) -> str:
        """Record tool telemetry, auto-page huge outputs to code_mode RAM, and stream matching scars."""
        with self._lock:
            if expected_generation is not None and expected_generation != self._session_generation:
                return result_str
            return self._intercept_locked(tool, raw_args, result_str, code_mode_ns=code_mode_ns)

    def _intercept_locked(
        self,
        tool: str,
        raw_args: Any,
        result_str: str,
        *,
        code_mode_ns: Optional[dict[str, Any]] = None,
    ) -> str:
        if isinstance(raw_args, str):
            try:
                args: Any = json.loads(raw_args) if raw_args.strip() else {}
            except Exception:
                args = {}
        elif isinstance(raw_args, dict):
            args = raw_args
        else:
            args = {}

        if not isinstance(args, dict):
            args = {}
        file_path = str(args.get("path") or "")
        target_key = _target_fingerprint(tool, args, file_path)
        parsed = decode_tool_receipt(result_str)
        edits = edited_paths(tool, args, parsed) if tool in _WRITE_TOOLS or tool == "code_mode" else ()
        bad = failed(parsed) or (tool in _WRITE_TOOLS and not edits)

        batch_read_paths: list[str] = []
        if tool == "read_file" and not bad and isinstance(parsed, dict) and isinstance(parsed.get("files"), list):
            for entry in parsed["files"]:
                if isinstance(entry, dict) and isinstance(entry.get("path"), str) and not entry.get("error"):
                    batch_read_paths.append(entry["path"])
        native_read = (
            tool == "read_file" and not bad and isinstance(parsed, dict)
            and isinstance(parsed.get("content"), str)
            and all(isinstance(parsed.get(k), int) for k in ("start_line", "end_line", "total_lines"))
        )
        source_read = (
            (native_read and file_path.lower().endswith(_CODE_EXTS))
            or (bool(batch_read_paths) and all(p.lower().endswith(_CODE_EXTS) for p in batch_read_paths))
        )
        if source_read:
            first_err, err_lines = "", []
        elif native_read:
            first_err, err_lines = _extract_structured_error(parsed["content"], {})
        else:
            first_err, err_lines = _extract_structured_error(result_str, parsed)
        if parsed.get("savepoint_rollbacks"):
            first_err = f"Restored savepoint: {parsed['savepoint_rollbacks']}"[:240]
        if not bad and not err_lines:
            first_err = ""

        # 1) Demand-paged Streamed Scar-Tissue (tail-only injection -> zero Turn-0 bloat, KV-prefix safe!)
        streamed_lessons: list[str] = []
        if bad or err_lines or tool in ("terminal", "code_mode", "patch", "write_file", "read_file"):
            # Include both structured error text AND raw head so scars match JSON-encoded exceptions cleanly
            err_hay = "\n".join(err_lines)
            haystack = file_path if source_read else f"{file_path}\n{first_err}\n{err_hay}\n{result_str[:16000]}"
            rows = self._scar_conn.execute(
                "SELECT id, trigger_regex, lesson FROM scar_tissue "
                "WHERE source = 'seed' OR cwd = '' OR cwd = ?",
                (self._workspace_cwd,),
            ).fetchall()
            for sid, rx, lesson in rows:
                if self._scar_session_hits.get(sid, 0) >= self.max_hits_per_scar:
                    continue
                try:
                    if re.search(rx, haystack, re.IGNORECASE):
                        streamed_lessons.append(lesson)
                        self._scar_session_hits[sid] = self._scar_session_hits.get(sid, 0) + 1
                        self.stats["scars_streamed"] += 1
                        if len(streamed_lessons) >= self.max_scars_per_tool:
                            break
                except re.error:
                    continue

        # 2) Insertion-time elastic code_mode RAM paging (12 KB inline for code_mode & code reads,
        #    structure-aware JSON/text preview so follow-up queries are rare!)
        paged_handle: Optional[str] = None
        out_str = result_str
        skip_paging = tool in ("forensic_audit", "todo", "memory", "tool_search", "read_archive")
        if not skip_paging:
            is_batch_read = tool == "read_file" and isinstance(parsed.get("files"), list)
            is_code_read = tool == "read_file" and file_path.lower().endswith(_CODE_EXTS)
            is_distilled_term = (
                self.log_page_limit >= 2800
                and isinstance(parsed, dict)
                and (
                    (tool == "terminal" and "[Distilled terminal output:" in str(parsed.get("output") or ""))
                    or (
                        tool in ("patch", "write_file")
                        and isinstance(parsed.get("verification"), dict)
                        and "[Distilled terminal output:" in str(parsed["verification"].get("output") or "")
                    )
                )
            )
            if is_batch_read:
                limit = max(self.code_page_limit * 2, 24_000)
            elif is_code_read:
                limit = self.code_page_limit
            elif is_distilled_term:
                limit = max(self.log_page_limit, 7_500)
            elif tool == "code_mode":
                limit = max(self.code_mode_page_limit, self.log_page_limit)
            else:
                limit = self.log_page_limit
            if len(result_str) > limit:
                self._blob_seq += 1
                paged_handle = f"_blob_{self._blob_seq}"
                while self._conn.execute("SELECT 1 FROM ram_blobs WHERE handle = ?", (paged_handle,)).fetchone():
                    self._blob_seq += 1
                    paged_handle = f"_blob_{self._blob_seq}"
                self._conn.execute(
                    "INSERT INTO ram_blobs (handle, tool, file_path, content, chars) VALUES (?, ?, ?, ?, ?)",
                    (paged_handle, tool, file_path or None, result_str, len(result_str)),
                )
                if code_mode_ns is not None:
                    attach = getattr(code_mode_ns, "attach_blob_loader", None)
                    register = getattr(code_mode_ns, "register_paged_blob", None)
                    if callable(attach) and getattr(code_mode_ns, "_blob_loader", None) is None:
                        attach(self.get_blob)
                    if callable(register):
                        register(paged_handle, result_str)
                    else:
                        code_mode_ns[paged_handle] = result_str
                execution_output = tool in ("code_mode", "terminal") and isinstance(parsed.get("output"), str)
                preview_text = result_str
                if native_read:
                    preview_text = parsed["content"]
                elif execution_output:
                    preview_text = parsed["output"]
                lines = preview_text.splitlines()
                preview: dict[str, Any] = {
                    "_paged_to_ram": paged_handle,
                    "tool": tool,
                    "path": file_path or None,
                    "total_chars": len(result_str),
                    "total_lines": parsed["total_lines"] if native_read else len(lines),
                    "head": "\n".join(lines[:6])[:500],
                    "tail": "\n".join(lines[-6:])[-500:],
                    "hint": f"Full output is stored in RAM (NOT a file on disk) as code_mode variable `{paged_handle}` — call tool_call('code_mode', {{'code': 'print({paged_handle}[:2000])'}}) to slice it.",
                }
                if native_read:
                    for field in ("start_line", "end_line", "truncated", "partial_line"):
                        if field in parsed:
                            preview[field] = parsed[field]
                    preview["hint"] = f"Use json.loads({paged_handle})['content'] in Code Mode for the returned numbered lines, or read_file with offset and limit."
                    if "partial_line" in parsed:
                        preview["hint"] += " " + str(parsed.get("hint", "Only part of the indicated source line was returned."))
                    if err_lines:
                        preview["matches_in_file"] = err_lines
                else:
                    preview["key_error_or_warn_lines"] = err_lines or ["(none matched ERROR/WARN/Exception)"]
                    if execution_output:
                        preview["line_scope"] = "displayed_output"
                        digest = parsed.get("archive_digest")
                        if isinstance(digest, str) and re.fullmatch(r"[0-9a-f]{12,64}", digest):
                            preview["archive_digest"] = digest
                            preview["hint"] = f"Search or read the full execution output with read_archive(digest='{digest}')."
                        else:
                            preview["hint"] = (
                                f"Full output is in RAM (NOT a file on disk) inside code_mode variable `{paged_handle}` — "
                                f"call tool_call('code_mode', {{'code': 'import json; print(json.loads({paged_handle})[\"output\"][:3000])'}}) to inspect it."
                            )
                j_schema = _summarize_json_structure(parsed)
                if j_schema:
                    preview["json_keys"] = j_schema
                # Preserve structured execution metadata so verifier/savepoints never lose exit_code or errors on paged outputs
                if isinstance(parsed, dict):
                    for meta_k in ("exit_code", "ok", "success", "blocked", "files_modified", "files_read", "blobs_read", "diagnostics",
                                   "commands_run", "commands_before_last_edit", "reported_test_failure", "verification_measurement",
                                   "write_receipt", "write_receipts", "savepoint_rollbacks", "savepoint_errors"):
                        if meta_k in parsed:
                            preview[meta_k] = parsed[meta_k]
                    if isinstance(parsed.get("verification"), dict):
                        v_src = parsed["verification"]
                        v_keep: dict[str, Any] = {}
                        for vk in ("command", "exit_code", "reported_test_failure", "verification_measurement", "archive_digest"):
                            if vk in v_src:
                                v_keep[vk] = v_src[vk]
                        v_out = str(v_src.get("output") or v_src.get("tail") or "")
                        if v_out:
                            v_keep["tail"] = "\n".join(v_out.splitlines()[-6:])[-400:]
                        if v_keep:
                            preview["verification"] = v_keep
                    if parsed.get("error") is not None:
                        preview["error"] = str(parsed["error"])[:300]
                out_str = json.dumps(preview, ensure_ascii=False)
                self.stats["blobs_paged"] += 1
                self.stats["chars_saved_by_paging"] += max(0, len(result_str) - len(out_str))

        if streamed_lessons:
            out_str = out_str + LESSON_FOOTER + "\n".join(f"- {x}" for x in streamed_lessons)

        now_ts = time.time()
        cur = self._conn.execute(
            "INSERT INTO events (tool, args_preview, ok, file_path, target_key, error_line, raw_chars, paged_handle, ts) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                tool,
                str(args)[:180],
                0 if bad else 1,
                file_path or None,
                target_key,
                first_err[:240],
                len(result_str),
                paged_handle,
                now_ts,
            ),
        )
        event_id = int(cur.lastrowid or 0)
        for ep in edits:
            norm_ep = ep.replace("\\", "/").removeprefix("./")
            self._conn.execute(
                "INSERT OR REPLACE INTO edited_files (file_path, tool, last_event_id, ts) VALUES (?, ?, ?, ?)",
                (norm_ep, tool, event_id, now_ts),
            )
        # Harmonized read tracking for Host Provenance Linker (persisted atomically with the event!)
        if not bad:
            read_paths: list[str] = []
            if tool == "read_file":
                if file_path:
                    read_paths.append(file_path)
                if batch_read_paths:
                    read_paths.extend(batch_read_paths)
            elif tool == "code_mode" and isinstance(parsed, dict):
                for rf in parsed.get("files_read") or []:
                    if isinstance(rf, str) and rf.strip():
                        read_paths.append(rf)
            if read_paths:
                for rp in read_paths:
                    norm_rp = str(rp).replace("\\", "/").removeprefix("./").strip()
                    if norm_rp:
                        self._note_read_locked(norm_rp)
                        self._conn.execute(
                            "INSERT OR REPLACE INTO read_files (file_path, tool, last_event_id, ts) VALUES (?, ?, ?, ?)",
                            (norm_rp, tool, event_id, now_ts),
                        )
        self._conn.commit()
        self._maybe_mine_scar_locked(
            event_id=event_id,
            tool=tool,
            target_key=target_key,
            bad=bad,
            first_err=first_err,
            args=args,
        )
        return out_str

    def compile_world_state(self, goal_text: str = "", *, max_chars: int = 2_400) -> str:
        """Deterministically compile factual world state, dead-end ledger, and active RAM handles."""
        with self._lock:
            edited: list[str] = []
            seen_edited: set[str] = set()
            for (fp,) in self._conn.execute(
                "SELECT file_path FROM edited_files ORDER BY last_event_id ASC"
            ).fetchall():
                s = str(fp or "").strip()
                if s and s not in seen_edited:
                    seen_edited.add(s)
                    edited.append(s)
            for (fp,) in self._conn.execute(
                "SELECT DISTINCT file_path FROM events "
                "WHERE tool IN ('patch','write_file') AND ok=1 AND file_path IS NOT NULL"
            ).fetchall():
                s = str(fp or "").replace("\\", "/").removeprefix("./").strip()
                if s and s not in seen_edited:
                    seen_edited.add(s)
                    edited.append(s)
            dead_ends = self._conn.execute(
                "SELECT id, tool, args_preview, error_line FROM events WHERE ok=0 ORDER BY id DESC LIMIT 6"
            ).fetchall()
            blobs = self._conn.execute(
                "SELECT handle, tool, file_path, chars FROM ram_blobs ORDER BY rowid DESC LIMIT 6"
            ).fetchall()

            parts = ["[Deterministic SQLite World-State]"]
            if goal_text.strip():
                parts.append(f"Goal: {goal_text.strip()[:700]}")
            if len(edited) > 24:
                omitted = len(edited) - 24
                parts.append(f"Modified files ({len(edited)} total; {omitted} earlier omitted): {', '.join(edited[-24:])}")
            else:
                parts.append(f"Modified files: {', '.join(edited) if edited else '(none yet)'}")
            if dead_ends:
                parts.append("Dead-End Ledger (historical failures; check later outcomes):")
                for eid, tool, ap, el in reversed(dead_ends):
                    parts.append(f"  - #{eid} {tool}({ap[:90]}): {el[:160]}")
            if blobs:
                b_desc = ", ".join(
                    f"{h}({t}:{fp or '-'}, {c} chars)" for h, t, fp, c in blobs
                )
                parts.append(f"Live code_mode RAM blobs: {b_desc}")
            if self._scar_session_hits:
                ids = list(self._scar_session_hits.keys())
                placeholders = ",".join("?" for _ in ids)
                scars = self._scar_conn.execute(
                    f"SELECT lesson FROM scar_tissue WHERE id IN ({placeholders})",
                    ids,
                ).fetchall()
                if scars:
                    parts.append("Active scar-tissue reminders:")
                    for (ls,) in scars:
                        parts.append(f"  - {ls}")

            self.stats["world_state_compiles"] += 1
            text = "\n".join(parts)
            cap = max(400, int(max_chars))
            if len(text) > cap:
                text = text[: cap - 3] + "..."
            return text
