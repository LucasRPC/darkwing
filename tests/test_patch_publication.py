import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from darkwing.tools import patch_publication
from darkwing.tools.code_mode import DarkwingSDK
from darkwing.tools.file_ops import patch_receipt_sink, patch_tool, write_file_tool


def edit(target):
    return json.loads(patch_tool(cwd=str(target.parent), path=target.name, old_string="END", new_string="final"))


def test_failed_stage_preserves_original_and_issues_no_receipt(tmp_path, monkeypatch):
    path = tmp_path / "ledger.txt"
    before = b"history\r\nEND\r\n"
    path.write_bytes(before)
    seen = []
    token = patch_receipt_sink.set(lambda *args: seen.append(args))
    def failed_flush(fd):
        raise OSError("disk full during flush")
    monkeypatch.setattr(patch_publication.os, "fsync", failed_flush)
    try:
        result = edit(path)
    finally:
        patch_receipt_sink.reset(token)
    assert "disk full" in result["error"] and not seen
    assert path.read_bytes() == before and list(tmp_path.iterdir()) == [path]


def test_intervening_external_edit_survives_failed_publication(tmp_path, monkeypatch):
    path = tmp_path / "api.txt"
    path.write_bytes(b"END\n")
    external = b"independent longer change\n"
    flush = os.fsync
    def concurrently_edit(fd):
        flush(fd)
        path.write_bytes(external)
    monkeypatch.setattr(patch_publication.os, "fsync", concurrently_edit)
    assert "changed" in edit(path)["error"]
    assert path.read_bytes() == external and list(tmp_path.iterdir()) == [path]


def test_process_kill_after_staged_flush_preserves_ledger(tmp_path):
    path = tmp_path / "ledger.txt"
    original = os.urandom(4096).hex().encode() + b"\nEND\n"
    path.write_bytes(original)
    program = """
import os, sys
from darkwing.tools.file_ops import patch_tool
flush = os.fsync
def killed(fd):
    flush(fd)
    os._exit(73)
os.fsync = killed
patch_tool(cwd=sys.argv[1], path='ledger.txt', old_string='END', new_string='done')
"""
    result = subprocess.run([sys.executable, "-c", program, str(tmp_path)],
                            cwd=Path(__file__).resolve().parents[1], timeout=15)
    assert result.returncode == 73 and path.read_bytes() == original
    assert edit(path)["success"]
    assert path.read_bytes() == original.replace(b"END", b"final")


def test_hardlinked_files_keep_their_common_identity(tmp_path):
    path = tmp_path / "a"
    path.write_bytes(b"END")
    alias = tmp_path / "b"
    os.link(path, alias)
    result = edit(path)
    assert result["success"] and result["publication"] == "in_place_hardlink"
    assert os.path.samefile(path, alias) and alias.read_bytes() == b"final"


def test_killed_in_place_writer_leaves_verified_original_and_intended_files(tmp_path):
    path = tmp_path / "records"
    original = b"0123456789" * 120
    intended = b"x" * 1300
    path.write_bytes(original)
    alias = tmp_path / "alias"
    os.link(path, alias)
    program = """
import os, sys
from pathlib import Path
from darkwing.tools.patch_publication import publish_patch
target = Path(sys.argv[1])
normal_open = Path.open
class Interrupted:
    def __init__(self, f): self.f = f
    def __enter__(self): return self
    def __exit__(self, *args): self.f.close()
    def __getattr__(self, name): return getattr(self.f, name)
    def write(self, data):
        self.f.write(data[:37])
        os._exit(77)
def wrapped(self, *args, **kwargs):
    f = normal_open(self, *args, **kwargs)
    return Interrupted(f) if self == target and kwargs.get('buffering') == 0 else f
Path.open = wrapped
publish_patch(target, b'x' * 1300, target.stat())
"""
    result = subprocess.run([sys.executable, "-c", program, str(path)],
                            cwd=Path(__file__).resolve().parents[1], timeout=15)
    assert result.returncode == 77
    assert path.read_bytes() == intended[:37] + original[37:] and os.path.samefile(path, alias)
    folder, = tmp_path.glob(".darkwing-patch-*")
    assert (folder / "original").read_bytes() == original and (folder / "new").read_bytes() == intended
    assert json.loads((folder / "target.json").read_text())["name"] == path.name


def test_sdk_overwrite_failure_preserves_bytes_and_reports_no_edit(tmp_path, monkeypatch):
    sdk = DarkwingSDK(cwd=str(tmp_path), terminal_mgr=None, undo_mgr=None, emit_buf=[], ns_getter=dict)
    target = tmp_path / "original"
    target.write_bytes(b"original bytes")
    def fail(fd):
        raise OSError("storage failure")
    monkeypatch.setattr(patch_publication.os, "fsync", fail)
    result = sdk.write(target.name, "replaced")
    assert "storage failure" in result["error"] and not sdk._files_modified
    assert target.read_bytes() == b"original bytes" and list(tmp_path.iterdir()) == [target]


def test_write_receipt_counts_published_native_bytes_for_creation_and_overwrite(tmp_path):
    for content in ("first\n", "caf\u00e9\nsecond\n"):
        result = json.loads(write_file_tool("example.txt", content, cwd=str(tmp_path)))
        raw = (tmp_path / "example.txt").read_bytes()
        assert result["success"] and result["bytes_written"] == len(raw)
        assert raw == content.replace("\n", os.linesep).encode("utf8")


def test_write_file_does_not_double_cr_on_crlf_input(tmp_path):
    result = json.loads(write_file_tool("crlf.txt", "line1\r\nline2\r\n", cwd=str(tmp_path)))
    raw = (tmp_path / "crlf.txt").read_bytes()
    assert result["success"] and result["bytes_written"] == len(raw)
    assert b"\r\r\n" not in raw
    assert raw == f"line1{os.linesep}line2{os.linesep}".encode("utf8")


@pytest.mark.skipif(os.name != "nt", reason="NTFS alternate data streams")
def test_windows_stream_and_creation_time_survive_replacement(tmp_path):
    path = tmp_path / "with-stream.txt"
    path.write_bytes(b"END\r\n")
    stream = Path(str(path) + ":sidecar")
    stream.write_bytes(b"preserve metadata")
    created = path.stat().st_ctime_ns
    assert edit(path)["success"]
    assert path.read_bytes() == b"final\r\n" and stream.read_bytes() == b"preserve metadata"
    assert path.stat().st_ctime_ns == created and list(tmp_path.iterdir()) == [path]


@pytest.mark.skipif(os.name == "nt", reason="POSIX metadata")
def test_posix_executable_and_user_attributes_survive(tmp_path):
    path = tmp_path / "entry"
    path.write_bytes(b"END")
    path.chmod(0o751)
    if hasattr(os, "setxattr"):
        os.setxattr(path, "user.checksum", hashlib.sha256(b"tag").digest())
    owner = path.stat()
    assert edit(path)["success"]
    assert path.stat().st_mode == owner.st_mode
    assert (path.stat().st_uid, path.stat().st_gid) == (owner.st_uid, owner.st_gid)
    if hasattr(os, "getxattr"):
        assert os.getxattr(path, "user.checksum") == hashlib.sha256(b"tag").digest()


@pytest.mark.skipif(os.name != "nt", reason="Windows inherited file permissions")
def test_windows_overwrites_keep_inherited_and_explicit_access(tmp_path):
    # Even when elevated, keep a distinct inherited grant for the signed-in user.
    account = subprocess.check_output(["whoami"], text=True).strip()
    subprocess.run(["icacls", str(tmp_path), "/grant", account + ":(OI)(CI)(R)"], check=True)
    path = tmp_path / "page.html"
    path.write_bytes(b"END")
    subprocess.run(["icacls", str(path), "/grant", account + ":(W)"], check=True)
    before = subprocess.check_output(["icacls", str(path)])
    assert edit(path)["success"]
    assert subprocess.check_output(["icacls", str(path)]) == before
    assert json.loads(write_file_tool(path.name, "another version", cwd=str(tmp_path)))["success"]
    assert subprocess.check_output(["icacls", str(path)]) == before
    assert list(tmp_path.iterdir()) == [path]

