import json

import pytest

from darkwing.tools.file_ops import patch_tool


@pytest.mark.parametrize("before,arguments,expected", [
    (b"a\r\nb\nc\rEND\n", {"old_string": "END", "new_string": "ready"}, b"a\r\nb\nc\rready\n"),
    (b"x\rEND\r", {"old_string": "END", "new_string": "more\nEND"}, b"x\rmore\rEND\r"),
    (b"a\r\nMARK\r\nb\nMARK\nc\rMARK\r", {"old_string": "MARK", "new_string": "new\nMARK", "replace_all": True},
     b"a\r\nnew\r\nMARK\r\nb\nnew\nMARK\nc\rnew\rMARK\r"),
    (b"x\r\n  foo\n  bar\ry", {"old_string": "foo\nbar", "new_string": "baz"}, b"x\r\nbaz\ry"),
    (b"1\r\n2\n3\rend", {"edits": [{"old_string": "2", "new_string": "two"}, {"old_string": "3", "new_string": ""}]}, b"1\r\ntwo\n\rend"),
    (b"\xef\xbb\xbffoo\r\nbar\nbaz\r", {"old_string": "foo\nbar\nbaz", "new_string": "foo\nbar\nbaz"}, b"\xef\xbb\xbffoo\r\nbar\nbaz\r"),
    (b"\xe9\r\nslots\nEND", {"old_string": "slots", "new_string": "done"}, b"\xe9\r\ndone\nEND"),
    (b"top\r\nhead\nremove\r\nkept\rlast", {"old_string": "head\nremove\nkept\nlast", "new_string": "head\nkept\nlast"},
     b"top\r\nhead\nkept\rlast"),
])
def test_native_change_preserves_physical_unmatched_bytes(tmp_path, before, arguments, expected):
    target = tmp_path / "report.txt"
    target.write_bytes(before)
    res = json.loads(patch_tool(cwd=str(tmp_path), path=target.name, **arguments))
    assert res.get("success"), res
    assert target.read_bytes() == expected


def test_v4a_local_change_preserves_mixed_endings(tmp_path):
    target = tmp_path / "header.txt"
    target.write_bytes(b"header\r\nleft\nstatus: draft\rright\n")
    patch = "*** Begin Patch\n*** Update File: header.txt\n@@\n-status: draft\n+status: ready\n*** End Patch"
    result = json.loads(patch_tool(cwd=str(tmp_path), mode="patch", patch=patch))
    assert result.get("success"), result
    assert target.read_bytes() == b"header\r\nleft\nstatus: ready\rright\n"


@pytest.mark.parametrize("mode", ["replace", "patch"])
def test_unencodable_edit_preserves_source_and_preceding_v4a_targets(tmp_path, mode):
    path = tmp_path / "legacy"
    before = b"caf\xe9\nEND\n"
    path.write_bytes(before)
    if mode == "patch":
        arguments = {"mode": "patch", "patch": "*** Begin Patch\n*** Add File: extra\n+hello\n*** Update File: legacy\n@@\n-END\n+\u03a9\n*** End Patch"}
    else:
        arguments = {"path": path.name, "old_string": "END", "new_string": "\u03a9"}
    result = json.loads(patch_tool(cwd=str(tmp_path), **arguments))
    assert "cp1252" in result["error"]
    assert path.read_bytes() == before and not (tmp_path / "extra").exists()

