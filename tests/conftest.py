"""Keep tests and their subprocesses out of the user's live Darkwing state."""

import pytest


@pytest.fixture(autouse=True)
def isolated_darkwing_home(tmp_path, monkeypatch):
    # Engine ownership receipts live under DARKWING_HOME. A test that unloads
    # a model must never find the receipt for a user's running server.
    monkeypatch.setenv("DARKWING_HOME", str(tmp_path / "test-darkwing-home"))
