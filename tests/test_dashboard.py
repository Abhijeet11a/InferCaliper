from pathlib import Path

import pytest

from infercaliper import dashboard, experiments
from infercaliper.measurements import Record
from infercaliper.workloads import Trial


def journal(path: Path) -> str:
    with experiments.journal(path) as db:
        key = experiments.start(db, {"compatibility": {}}, None)
        for i in range(24):
            trial = Trial("measurement", i, "decode", 8, 0)
            n = experiments.begin(db, key, i, trial)
            experiments.finish(db, key, n, "ok", {"tokens_per_second": i + 1.0}, None)
        return key


def test_navigation_and_refresh(tmp_path: Path) -> None:
    path = tmp_path / "local.db"
    view = dashboard.Board()
    view.refresh(path)
    assert "No experiments" in view.render(80, 20)
    key = journal(path)
    journal(path)
    view.refresh(path)
    view.press("j")
    assert view.selected == key
    journal(path)
    view.refresh(path)
    assert view.selected == key
    view.press("\r")
    view.refresh(path)
    frame = view.render(80, 12)
    assert "24 ok" in frame and "24.0" in frame and "decode" in frame
    view.press("j")
    assert view.render(80, 12) != frame
    view.press("?")
    assert "Help" in view.render(40, 10)
    view.press("\x1b")
    view.press("k")
    assert view.render(80, 12) == frame
    with experiments.journal(path) as db:
        experiments.finalize(db, key, {"status": "complete", "stability": "unstable"})
    view.press("p")
    view.refresh(path)
    assert "Paused" in view.render(80, 16)
    assert "unstable" not in view.render(80, 16)
    view.press("p")
    view.refresh(path)
    assert "unstable" in view.render(80, 16)
    view.press("\x1b")
    assert ">" in view.render(40, 10)
    assert view.press("q")


@pytest.mark.parametrize(
    "width,height", [(1, 1), (18, 4), (27, 9), (45, 12), (80, 24), (120, 30)]
)
def test_fit(width: int, height: int) -> None:
    row: Record = {
        "id": "a" * 32,
        "status": "running",
        "created": "2026-12-29",
        "kind": "benchmark\x1b[2J\r\n",
    }
    view = dashboard.Board()
    view.rows = [row]
    view.selected = row["id"]
    for key in ("", "?", "?", "\r"):
        view.press(key)
        frame = view.render(width, height)
        assert len(frame.splitlines()) <= height
        assert all(len(s) < max(2, width) for s in frame.splitlines())
        assert frame.isascii() and "\x1b" not in frame and "\r" not in frame
        if width > 15:
            assert "q" in frame
