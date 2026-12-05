import json
from pathlib import Path

import pytest

from darkwing.tools import file_ops


BATCH = "*** Begin Patch\n*** Update File: a\n@@\n-old\n+new\n*** Update File: b\n@@\n-old\n+new\n*** End Patch"


@pytest.mark.parametrize("external_edit", [False, True])
def test_v4a_rollback_verifies_bytes_and_preserves_concurrent_edits(tmp_path, monkeypatch, external_edit):
    a = tmp_path / "a"
    b = tmp_path / "b"
    for target in (a, b):
        target.write_bytes(b"old\r\n")
    publish = file_ops.publish_patch
    def disk_failure(path, data, initial):
        if path == b:
            if external_edit:
                a.write_bytes(b"independent content\n")
            raise OSError("second volume failed")
        return publish(path, data, initial)
    monkeypatch.setattr(file_ops, "publish_patch", disk_failure)
    result = json.loads(file_ops.patch_tool(cwd=str(tmp_path), mode="patch", patch=BATCH))
    assert "second volume failed" in result["error"]
    assert result["rollback_complete"] is (not external_edit)
    assert set(result["recovery_required"]) == ({str(a)} if external_edit else set())
    assert a.read_bytes() == (b"independent content\n" if external_edit else b"old\r\n")
    assert b.read_bytes() == b"old\r\n"


def test_v4a_multiple_sections_for_one_file_compose_before_publication(tmp_path):
    a = tmp_path / "a"
    a.write_bytes(b"old\nextra\r\n")
    patch = BATCH.replace("*** Update File: b\n@@\n-old\n+new", "*** Update File: a\n@@\n-new\n+final")
    result = json.loads(file_ops.patch_tool(cwd=str(tmp_path), mode="patch", patch=patch))
    assert result.get("success") and result["files_modified"] == [str(a)]
    assert a.read_bytes() == b"final\nextra\r\n"


def test_v4a_planned_add_never_overwrites_competing_file(tmp_path, monkeypatch):
    path = tmp_path / "a"
    original = file_ops._publish_v4a_bytes
    def race(target, expected, desired):
        Path(target).write_bytes(b"another process")
        return original(target, expected, desired)
    monkeypatch.setattr(file_ops, "_publish_v4a_bytes", race)
    patch = "*** Begin Patch\n*** Add File: a\n+ours\n*** End Patch"
    result = json.loads(file_ops.patch_tool(cwd=str(tmp_path), mode="patch", patch=patch))
    assert not result["rollback_complete"] and str(path) in result["recovery_required"]
    assert path.read_bytes() == b"another process"

