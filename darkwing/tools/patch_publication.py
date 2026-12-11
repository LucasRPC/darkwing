"""Publish one fully written replacement on the target filesystem."""

from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from contextvars import ContextVar
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import tempfile


prepared_write_journal: ContextVar[Callable[[dict], AbstractContextManager] | None] = ContextVar(
    "prepared_write_journal", default=None,
)


def _version(info: os.stat_result) -> tuple[int, ...]:
    identity = (info.st_dev, info.st_ino, info.st_nlink, info.st_size, info.st_mtime_ns)
    # On Windows stat(path) and fstat(fd) can report different ctimes for
    # the very same unchanged file. Its creation time isn't a revision.
    return identity if os.name == "nt" else (*identity, info.st_ctime_ns)


def _publish_windows(path: Path, staged: Path, backup: Path) -> None:
    import ctypes
    from ctypes import wintypes

    replace = ctypes.WinDLL("kernel32", use_last_error=True).ReplaceFileW
    replace.argtypes = (wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD,
                        wintypes.LPVOID, wintypes.LPVOID)
    replace.restype = wintypes.BOOL
    if not replace(str(path), str(staged), str(backup), 0, None, None):
        raise ctypes.WinError(ctypes.get_last_error())


def _set_posix_metadata(path: Path, staged: Path, info: os.stat_result) -> None:
    created = staged.stat()
    if (created.st_uid, created.st_gid) != (info.st_uid, info.st_gid):
        os.chown(staged, info.st_uid, info.st_gid)
    # An ordinary content write can clear set-id bits and file capabilities.
    os.chmod(staged, stat.S_IMODE(info.st_mode) & ~(stat.S_ISUID | stat.S_ISGID))
    if hasattr(os, "listxattr"):
        names = set(os.listxattr(path)) - {"security.capability"}
        staged_names = set(os.listxattr(staged))
        for name in staged_names - names:
            os.removexattr(staged, name)
        for name in names:
            value = os.getxattr(path, name)
            if name not in staged_names or os.getxattr(staged, name) != value:
                os.setxattr(staged, name, value)


def publish_patch(path: Path, data: bytes, initial: os.stat_result) -> str:
    """Protect a regular single-link target from interruption while staging its bytes."""
    if not stat.S_ISREG(initial.st_mode):
        raise OSError("Expected a regular file for replacement")
    with path.open("r+b") as target:
        if _version(os.fstat(target.fileno())) != _version(initial):
            raise OSError("Patch target changed while preparing the edit")

    in_place = "in_place_hardlink" if initial.st_nlink > 1 else None
    try:
        folder = Path(tempfile.mkdtemp(prefix=".darkwing-patch-", dir=path.parent))
    except PermissionError:
        # The file handle above established write access; creating a sibling
        # needs a different permission. Keep the recovery copies user-private.
        folder = Path(tempfile.mkdtemp(prefix=".darkwing-patch-"))
        in_place = in_place or "in_place_directory"
    staged = folder / "new"
    backup = folder / "original"
    manifest = folder / "target.json"
    preserve_recovery = False
    try:
        with staged.open("xb") as stream:
            if stream.write(data) != len(data):
                raise OSError("Incomplete staged patch write")
            stream.flush()
            os.fsync(stream.fileno())
        if not in_place and os.name != "nt":
            try:
                _set_posix_metadata(path, staged, initial)
            except PermissionError:
                # Group-writable files may be editable even though a new
                # inode cannot inherit their owner, group or security label.
                in_place = "in_place_metadata"
        if _version(path.stat()) != _version(initial):
            raise OSError("Patch target changed before publication")
        if in_place:
            with path.open("r+b", buffering=0) as target:
                with backup.open("xb") as original:
                    shutil.copyfileobj(target, original)
                    original.flush()
                    os.fsync(original.fileno())
                with manifest.open("x", encoding="utf-8") as marker:
                    json.dump({"name": path.name, "path": str(path), "device": initial.st_dev, "inode": initial.st_ino}, marker)
                    marker.flush()
                    os.fsync(marker.fileno())
                if (backup.stat().st_size != initial.st_size
                        or _version(os.fstat(target.fileno())) != _version(initial)
                        or _version(path.stat()) != _version(initial)):
                    raise OSError("Patch target changed while preparing recovery files")
                journal = prepared_write_journal.get()
                pending = nullcontext()
                if journal is not None:
                    with backup.open("rb") as source:
                        original_hash = hashlib.file_digest(source, "sha256").hexdigest()
                    pending = journal({
                        "target": str(path.absolute()), "directory": str(folder.absolute()),
                        "original_sha256": original_hash, "new_sha256": hashlib.sha256(data).hexdigest(),
                        "device": initial.st_dev, "inode": initial.st_ino,
                    })
                with pending:
                    if journal is not None and (_version(os.fstat(target.fileno())) != _version(initial)
                                                or _version(path.stat()) != _version(initial)):
                        raise OSError("Patch target changed before in-place write")
                    target.seek(0)
                    preserve_recovery = True
                    try:
                        if target.write(data) != len(data):
                            raise OSError("Incomplete in-place write")
                        target.truncate()
                        os.fsync(target.fileno())
                    except OSError as exc:
                        raise OSError(f"In-place write interrupted. Original and intended bytes are in {folder}: {exc}") from exc
            preserve_recovery = False
            return in_place
        if os.name == "nt":
            # ReplaceFileW takes inherited permissions from the replacement's
            # parent. A private mkdtemp directory would strip normal user access
            # when Darkwing runs elevated. Rename only the flushed file beside
            # the target. Windows rename fails if the sibling already exists.
            staged = staged.rename(folder.with_name(folder.name + ".tmp"))
            try:
                _publish_windows(path, staged, backup)
            except OSError as exc:
                if backup.exists() or getattr(exc, "winerror", None) in (1176, 1177):
                    preserve_recovery = True
                    raise OSError(f"Publication failed. Inspect {folder} and {staged}: {exc}") from exc
                raise
        else:
            os.replace(staged, path)
    finally:
        if not preserve_recovery:
            # Publication may already have succeeded. A cleanup failure must
            # never turn a committed edit into an apparent failed write.
            for item in (manifest, backup, staged):
                try:
                    item.unlink(missing_ok=True)
                except OSError:
                    pass
            try:
                folder.rmdir()
            except OSError:
                pass
    return "staged"
