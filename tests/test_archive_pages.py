import sqlite3

import pytest

from darkwing.core.epoch_archive import EpochArchiveStore


@pytest.mark.parametrize("text", ["abc\x00def", "αβ\x00𐐀中xyz", "café\r\nİme", ""])
def test_archive_pages_match_python_character_offsets(tmp_path, text):
    store = EpochArchiveStore(tmp_path / "archive.sqlite3")
    handle = store.put("fixture", text)[:12].upper()
    for off in (-2, 0, 1, 3, 4, 6, 20, 10**60):
        page = store.read_page(handle, offset=off, limit=3)
        start = max(0, off)
        assert page["content"] == text[start:start + 3]
        assert page["has_more"] == (start + len(page["content"]) < len(text))


def test_ambiguous_archive_handles_never_return_an_arbitrary_row(tmp_path):
    store = EpochArchiveStore(tmp_path / "archive.sqlite3")
    keys = ["a" * 8 + x * 56 for x in "ef"]
    with sqlite3.connect(store.db_path) as db:
        db.executemany("INSERT INTO entries VALUES (?, 't', ?, 1, 0)", zip(keys, ("A", "B")))
    assert not store.has_digest("a" * 8)
    assert "error" in store.read_page("a" * 8)
    assert "error" in store.search("a" * 8, "A")
    assert store.read_page(keys[0][:9])["content"] == "A"
    assert store.read_page(keys[1])["content"] == "B"


@pytest.mark.parametrize("text,query,start,end", [
    ("İstanbul: DONE", "done", 10, 14),
    ("İstanbul: DONE", "i", 0, 1),
    ("aİb", "\u0307", 1, 2),
    ("i\u0307!", "İ", 0, 2),
])
def test_archive_search_offsets_reopen_the_exact_source_span(tmp_path, text, query, start, end):
    store = EpochArchiveStore(tmp_path / "archive.sqlite3")
    handle = store.put("log", text)
    result = store.search(handle, query, context_chars=0)
    assert result["matches"] == [{"offset": start, "snippet": text[start:end]}]
    assert store.read_page(handle, offset=start, limit=end-start)["content"] == text[start:end]
