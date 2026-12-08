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
    after_tracked: bool = False
    expected_after_existed: Optional[bool] = None
    expected_after_sha256: Optional[str] = None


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

    def record_after_write(self, path: str | Path, *, written: bytes | None = None) -> bool:
        """Record the exact bytes Darkwing left on disk so `/undo` never clobbers later user edits."""
        if not self.enabled:
            return False
        try:
            abs_path = str(Path(path).resolve())
        except OSError:
            abs_path = os.path.abspath(str(path))
        key = os.path.normcase(abs_path)
        if written is not None:
            after_existed = True
            after_sha = hashlib.sha256(written).hexdigest()
        else:
            p = Path(abs_path)
            if p.is_file():
                try:
                    after_existed = True
                    after_sha = hashlib.sha256(p.read_bytes()).hexdigest()
                except OSError:
                    return False
            else:
                after_existed = False
                after_sha = None
        with self._lock:
            if not self._turns:
                return False
            snap = self._turns[-1].files.get(key)
            if snap is None:
                return False
            snap.after_tracked = True
            snap.expected_after_existed = after_existed
            snap.expected_after_sha256 = after_sha
            return True

    def discard_uncommitted_write(self, path: str | Path) -> bool:
        """Remove a pending before-write snapshot if the write failed before committing."""
        if not self.enabled:
            return False
        try:
            abs_path = str(Path(path).resolve())
        except OSError:
            abs_path = os.path.abspath(str(path))
        key = os.path.normcase(abs_path)
        with self._lock:
            if not self._turns:
                return False
            rec = self._turns[-1]
            snap = rec.files.get(key)
            if snap is None or snap.after_tracked:
                return False
            rec.files.pop(key, None)
            self._prune_stale_file_state_locked({key})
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
            if self._turns and key in self._turns[-1].files:
                snap = self._turns[-1].files[key]
                snap.after_tracked = True
                snap.expected_after_existed = True
                snap.expected_after_sha256 = hashlib.sha256(sp).hexdigest()
            return {"rolled_back": True, "strikes": strikes, "path": abs_path}

    @staticmethod
    def _check_undo_conflict(p: Path, snap: FileSnapshot) -> Optional[str]:
        """Return a conflict message if the file on disk no longer matches what Darkwing wrote."""
        if not snap.after_tracked:
            if not snap.existed and p.exists():
                return f"{snap.path}: write never completed — refused to delete file Darkwing did not create"
            return None
        try:
            exists_now = p.is_file()
            if snap.expected_after_existed:
                if not exists_now:
                    return f"{snap.path}: file was removed or replaced after Darkwing's edit"
                cur_sha = hashlib.sha256(p.read_bytes()).hexdigest()
                if snap.expected_after_sha256 and cur_sha != snap.expected_after_sha256:
                    return (
                        f"{snap.path}: modified on disk after Darkwing's edit — refused to overwrite your changes"
                    )
            else:
                if exists_now:
                    return f"{snap.path}: recreated on disk after Darkwing's delete — refused to overwrite your changes"
        except OSError as exc:
            return f"{snap.path}: could not verify current contents before undo ({exc})"
        return None

    def undo_turns(self, n: int = 1, *, force: bool = False) -> dict[str, Any]:
        """Conflict-safe turn undo: reverts Darkwing's edits or reports conflicts without losing history."""
        count = max(1, int(n))
        restored: list[str] = []
        removed: list[str] = []
        skipped: list[str] = []
        conflicts: list[str] = []
        errors: list[str] = []
        turns_reverted = 0

        with self._lock:
            if not self._turns:
                return {
                    "success": True,
                    "partial": False,
                    "turns_reverted": 0,
                    "restored_files": [],
                    "removed_files": [],
                    "conflicts": [],
                    "errors": [],
                }
            # Inspect the newest `count` turns WITHOUT popping them first so failed/conflicted turns stay retryable.
            target_indices = list(range(len(self._turns) - 1, max(-1, len(self._turns) - 1 - count), -1))
            pruned_keys: set[str] = set()
            completed_indices: list[int] = []

            for idx in target_indices:
                rec = self._turns[idx]
                reverted_keys: list[str] = []
                turn_had_failure = False

                for key, snap in list(rec.files.items()):
                    p = Path(snap.path)
                    if not force:
                        conflict_msg = self._check_undo_conflict(p, snap)
                        if conflict_msg is not None:
                            conflicts.append(conflict_msg)
                            errors.append(conflict_msg)
                            turn_had_failure = True
                            continue
                    try:
                        if snap.existed:
                            if snap.truncated or snap.content is None:
                                skipped.append(snap.path)
                                errors.append(
                                    f"{snap.path}: snapshot exceeded max_file_bytes ({self.max_file_bytes}) and could not be restored"
                                )
                                turn_had_failure = True
                                continue
                            p.parent.mkdir(parents=True, exist_ok=True)
                            if p.is_file():
                                publish_patch(p, snap.content, p.stat())
                            else:
                                p.write_bytes(snap.content)
                            if snap.path not in restored:
                                restored.append(snap.path)
                            reverted_keys.append(key)
                        else:
                            if p.exists() and p.is_file():
                                p.unlink()
                                if snap.path not in removed:
                                    removed.append(snap.path)
                            reverted_keys.append(key)
                    except OSError as exc:
                        errors.append(f"{snap.path}: {exc}")
                        turn_had_failure = True

                for key in reverted_keys:
                    rec.files.pop(key, None)
                    pruned_keys.add(key)
                if not turn_had_failure and not rec.files:
                    completed_indices.append(idx)
                    turns_reverted += 1
                elif turn_had_failure:
                    # Stop unwinding older turns if a newer turn has unresolved conflicts/errors.
                    break

            for idx in sorted(completed_indices, reverse=True):
                del self._turns[idx]
            self._active_turn_id = self._turns[-1].turn_id if self._turns else None
            self._prune_stale_file_state_locked(pruned_keys)

        partial = bool((restored or removed) and (errors or conflicts))
        out: dict[str, Any] = {
            "success": not errors and not conflicts,
            "partial": partial,
            "turns_reverted": turns_reverted,
            "restored_files": restored,
            "removed_files": removed,
            "conflicts": conflicts,
            "errors": errors,
        }
        if skipped:
            out["skipped_files"] = skipped
        return out
