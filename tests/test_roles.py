import pytest

from doppel import config
from doppel.data import role_of
from scripts.organize_photos import terminal_ids


def test_session_roles():
    assert [role_of(f"P{i}") for i in range(1, 6)] == ["gallery"] * 3 + ["query", "unknown"]


def test_sheet_order_and_count(tmp_path, monkeypatch):
    path = tmp_path / "example.csv"
    monkeypatch.setattr(config, "TERMINALS_CSV", path)
    with pytest.raises(ValueError):
        terminal_ids()
    assert terminal_ids(1) == ["T01"]
    path.write_text("terminal_id\nT02\nT01\n")
    assert terminal_ids(10) == ["T02", "T01"]
    path.write_text("terminal_id\nT01\nT01\n")
    with pytest.raises(ValueError):
        terminal_ids()
