"""Persistent bounded Markdown memory store (MEMORY.md & USER.md).

Key KV-cache optimization:
- System prompt reads a frozen snapshot captured once at session start so mid-session
  memory writes are persisted to disk immediately without invalidating local KV cache.
"""

from __future__ import annotations

from contextlib import contextmanager
import os
from pathlib import Path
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
        self.memory_char_limit = max(200, int(memory_char_limit))
        self.user_char_limit = max(200, int(user_char_limit))
        self.lock_timeout_s = max(0.05, float(lock_timeout_s))
        self._memory_entries: list[str] = []
        self._user_entries: list[str] = []
        self._frozen_prompt_block: str = ""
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
        text = (content or "").strip()
        if not text:
            return {"success": False, "error": "content must be non-empty"}
        try:
            with self._file_lock():
                self.load_from_disk()
                entries, path, limit = self._target_list(target)
                if text in entries:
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
        return {"memory": list(self._memory_entries), "user": list(self._user_entries)}

    def archived_count(self) -> int:
        """Count archived entries persisted on disk in MEMORY_ARCHIVE.md / USER_ARCHIVE.md."""
        total = 0
        for name in ("MEMORY_ARCHIVE.md", "USER_ARCHIVE.md"):
            total += len(self._read_entries(self.dir / name))
        return total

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
