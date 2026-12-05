"""Lightweight per-turn filesystem undo manager (O(files touched), <1 ms per edit)."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import os
from pathlib import Path
import re
import threading
from typing import Any, Optional

from darkwing.config import env_flag
from darkwing.tools.patch_publication import publish_patch

_V4A_HEADER_RE = re.compile(r"^\*\*\*\s+(?:Update|Add|Delete)\s+File:\s*(.+?)\s*$", re.MULTILINE)
_V4A_MOVE_RE = re.compile(r"^\*\*\*\s+Move\s+to:\s*(.+?)\s*$", re.MULTILINE)


def turn_undo_enabled() -> bool:
    return env_flag("DARKWING_TURN_UNDO", default=True)


@dataclass
class FileSnapshot:
    path: str
    existed: bool
    content: Optional[bytes] = None
    truncated: bool = False


@dataclass
class TurnRecord:
    turn_id: str
    label: str = ""
    files: dict[str, FileSnapshot] = field(default_factory=dict)


def extract_v4a_paths(patch_text: str) -> list[str]:
    if not isinstance(patch_text, str) or not patch_text:
        return []
    out: list[str] = []
    seen: set[str] = set()
    for rx in (_V4A_HEADER_RE, _V4A_MOVE_RE):
        for m in rx.finditer(patch_text):
            raw = m.group(1).strip()
            if raw and raw not in seen:
                seen.add(raw)
                out.append(raw)
    return out


class TurnUndoManager:
    """In-memory per-turn pre-write snapshot stack with instant 1-command undo."""

    def __init__(self, *, enabled: Optional[bool] = None, max_turns: int = 25, max_file_bytes: int = 2 * 1024 * 1024,
                 savepoint_rollback: bool = True) -> None:
        self._explicit_enabled = enabled
        self.savepoint_rollback = savepoint_rollback
        self.max_turns = max(1, int(max_turns))
        self.max_file_bytes = max(1024, int(max_file_bytes))
        self._lock = threading.Lock()
        self._turns: list[TurnRecord] = []
        self._active_turn_id: Optional[str] = None
        self._savepoints: dict[str, bytes] = {}
        self._broken_strikes: dict[str, int] = {}
        self._broken_digest: dict[str, bytes] = {}

    @property
    def enabled(self) -> bool:
        return bool(self._explicit_enabled) if self._explicit_enabled is not None else turn_undo_enabled()

    @property
    def turn_count(self) -> int:
        with self._lock:
            return len(self._turns)

    def _prune_stale_file_state_locked(self, candidate_keys: set[str]) -> None:
        """Drop savepoint/strike buffers for keys no longer referenced by any live undo turn."""
        if not candidate_keys:
            return
        active_keys: set[str] = set()
        for rec in self._turns:
            active_keys.update(rec.files.keys())
        for key in candidate_keys - active_keys:
            self._savepoints.pop(key, None)
            self._broken_strikes.pop(key, None)
            self._broken_digest.pop(key, None)

    def begin_turn(self, turn_id: str, label: str = "") -> None:
        if not self.enabled:
            return
        tid = str(turn_id or "").strip() or f"turn-{len(self._turns) + 1}"
        with self._lock:
            if self._active_turn_id == tid and self._turns and self._turns[-1].turn_id == tid:
                return
            self._active_turn_id = tid
            self._turns.append(TurnRecord(turn_id=tid, label=label[:120]))
            if len(self._turns) > self.max_turns:
                evicted = self._turns[: len(self._turns) - self.max_turns]
                del self._turns[: len(self._turns) - self.max_turns]
                evicted_keys: set[str] = set()
                for rec in evicted:
                    evicted_keys.update(rec.files.keys())
                self._prune_stale_file_state_locked(evicted_keys)

    def record_before_write(self, path: str | Path) -> bool:
        if not self.enabled:
            return False
        try:
            abs_path = str(Path(path).resolve())
        except OSError:
            abs_path = os.path.abspath(str(path))
        key = os.path.normcase(abs_path)
        with self._lock:
            if not self._turns:
                rec = TurnRecord(turn_id="turn-1")
                self._turns.append(rec)
                self._active_turn_id = rec.turn_id
            else:
                rec = self._turns[-1]
            if key in rec.files:
                return False
            p = Path(abs_path)
            if p.is_file():
                try:
                    sz = p.stat().st_size
                    raw_b = p.read_bytes() if sz <= self.max_file_bytes else None
                    snap = FileSnapshot(abs_path, True, raw_b, sz > self.max_file_bytes)
                    if raw_b is not None and key not in self._savepoints and key not in self._broken_digest:
                        self._savepoints[key] = raw_b
                except OSError:
                    return False
            else:
                snap = FileSnapshot(abs_path, False, None)
            rec.files[key] = snap
            return True

    def reset(self) -> None:
        """Clear all recorded turns and savepoints (called on /new and session switches)."""
        with self._lock:
            self._turns.clear()
            self._active_turn_id = None
            self._savepoints.clear()
            self._broken_strikes.clear()
            self._broken_digest.clear()

    def stamp_savepoint(self, path: str | Path) -> bool:
        """Record the current file contents as a clean transactional savepoint (Exp L)."""
        try:
            abs_path = str(Path(path).resolve())
        except OSError:
            abs_path = os.path.abspath(str(path))
        p = Path(abs_path)
        if not p.is_file():
            return False
        try:
            if p.stat().st_size > self.max_file_bytes:
                return False
            data = p.read_bytes()
        except OSError:
            return False
        with self._lock:
            key = os.path.normcase(abs_path)
            self._savepoints[key] = data
            self._broken_strikes[key] = 0
        return True

    def record_edit_health(self, path: str | Path, *, broken: bool, max_strikes: int = 2,
                           previous: bytes | None = None, expected: bytes | None = None,
                           previous_clean: bool = True) -> dict[str, Any]:
        """Track per-file edit health; auto-rollback to last clean savepoint after `max_strikes` broken edits."""
        try:
            abs_path = str(Path(path).resolve())
        except OSError:
            abs_path = os.path.abspath(str(path))
        key = os.path.normcase(abs_path)
        p = Path(abs_path)
        if not broken:
            if expected is None:
                self.stamp_savepoint(p)
            else:
                with self._lock:
                    self._broken_digest.pop(key, None)
                    self._broken_strikes.pop(key, None)
            return {"rolled_back": False, "strikes": 0, "path": abs_path}

        with self._lock:
            if expected is not None:
                prior_digest = hashlib.sha256(previous).digest() if previous is not None else None
                if prior_digest is None or self._broken_digest.get(key) != prior_digest:
                    self._broken_strikes[key] = 0
                    self._savepoints.pop(key, None)
                    if previous is not None and previous_clean:
                        self._savepoints[key] = previous
                self._broken_digest[key] = hashlib.sha256(expected).digest()
            strikes = self._broken_strikes.get(key, 0) + 1
            self._broken_strikes[key] = strikes
            sp = self._savepoints.get(key)
            if strikes < max(2, int(max_strikes)) or sp is None:
                return {"rolled_back": False, "strikes": strikes, "path": abs_path}
            try:
                current = p.stat()
                if expected is not None and (current.st_size != len(expected) or p.read_bytes() != expected):
                    raise OSError("Target changed after the diagnosed edit")
                publish_patch(p, sp, current)
            except OSError as exc:
                return {"rolled_back": False, "strikes": strikes, "path": abs_path, "error": str(exc)}
            self._broken_strikes.pop(key, None)
            self._broken_digest.pop(key, None)
            return {"rolled_back": True, "strikes": strikes, "path": abs_path}

    def undo_turns(self, n: int = 1) -> dict[str, Any]:
        count = max(1, int(n))
        with self._lock:
            if not self._turns:
                return {"success": True, "turns_reverted": 0, "restored_files": [], "removed_files": [], "errors": []}
            popped = [self._turns.pop() for _ in range(min(count, len(self._turns)))]
            self._active_turn_id = self._turns[-1].turn_id if self._turns else None
            popped_keys: set[str] = set()
            for rec in popped:
                popped_keys.update(rec.files.keys())
            self._prune_stale_file_state_locked(popped_keys)

        restored, removed, skipped, errors = [], [], [], []
        for rec in popped:
            for snap in rec.files.values():
                p = Path(snap.path)
                try:
                    if snap.existed:
                        if snap.truncated or snap.content is None:
                            skipped.append(snap.path)
                            errors.append(
                                f"{snap.path}: snapshot exceeded max_file_bytes ({self.max_file_bytes}) and could not be restored"
                            )
                            continue
                        p.parent.mkdir(parents=True, exist_ok=True)
                        p.write_bytes(snap.content)
                        if snap.path not in restored:
                            restored.append(snap.path)
                    else:
                        if p.exists() and p.is_file():
                            p.unlink()
                            if snap.path not in removed:
                                removed.append(snap.path)
                except OSError as exc:
                    errors.append(f"{snap.path}: {exc}")
        out: dict[str, Any] = {
            "success": not errors,
            "turns_reverted": len(popped) if (restored or removed or not errors) else 0,
            "restored_files": restored,
            "removed_files": removed,
            "errors": errors,
        }
        if skipped:
            out["skipped_files"] = skipped
        return out
