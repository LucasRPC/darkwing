import json

from darkwing.core.epoch_archive import EpochArchiveStore
from darkwing.tools.archive_tool import read_archive_tool


def test_session_lookup_handles_literal_text_unicode_offsets_and_boundaries(tmp_path):
    store = EpochArchiveStore(tmp_path / "active.sqlite")
    other = EpochArchiveStore(tmp_path / "other.sqlite")
    other.put("terminal", "ABC|λ secret elsewhere")
    store.put("terminal", "only ABC and λ separately")
    body = "à\x00中ß ABC|λ archived value"
    digest = store.put("code_mode", body)
    found = json.loads(read_archive_tool(store, mode="locate", query="ABC|λ"))
    assert found["complete"] and found["records_scanned"] == 2
    assert found["matches"] == [{"tool_name": "code_mode", "digest": digest,
                                 "offset": body.index("ABC|λ"), "snippet": body}]
    assert store.read_page(digest, offset=found["matches"][0]["offset"], limit=5)["content"] == "ABC|λ"
    assert not store.locate("abc|λ")["matches"]
    assert not store.locate("elsewhere")["matches"]
    assert store.search(digest, "abc|λ")["matches"]
    for cursor in (True, 0, -1, "5", 2**63):
        assert "error" in store.locate("x", before=cursor)
    assert "error" in store.locate("")


def test_locate_reports_preview_scope_and_refuses_to_widen_an_explicit_digest(tmp_path):
    store = EpochArchiveStore(tmp_path / "state.sqlite")
    ref = store.put("code_mode", "BUILD first" + "x" * 600 + "BUILD second")
    found = store.locate("BUILD")
    assert found["complete"] and found["match_scope"] == "first occurrence per matching output"
    assert len(found["matches"]) == 1 and "second" not in found["matches"][0]["snippet"]
    assert len(store.search(ref, "BUILD")["matches"]) == 2
    result = json.loads(read_archive_tool(store, mode="locate", query="BUILD", digest=ref))
    assert "error" in result and "matches" not in result


def test_partial_pages_and_appends_never_skip_or_repeat_old_evidence(tmp_path):
    store = EpochArchiveStore(tmp_path / "state.sqlite")
    first = store.put("code_mode", "needle oldest")
    for i in range(70):
        store.put("terminal", f"log number {i}")
    result = store.locate("needle")
    assert result["matches"] == [] and result["records_scanned"] == 64 and not result["complete"]
    store.put("code_mode", "needle concurrent new")
    next_page = store.locate("needle", before=result["next_before"])
    assert next_page["complete"] and next_page["records_scanned"] == 7
    assert [m["digest"] for m in next_page["matches"]] == [first]
    capped = store.locate("log number", limit=2)
    assert len(capped["matches"]) == 2 and not capped["complete"]
    tail = store.locate("log number", before=capped["next_before"], limit=2)
    assert {m["digest"] for m in capped["matches"]}.isdisjoint(m["digest"] for m in tail["matches"])

