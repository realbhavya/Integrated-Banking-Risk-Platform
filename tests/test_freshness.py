from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from brisk import freshness, lake
from brisk.ingest import fdic


@pytest.fixture
def data(tmp_path, monkeypatch):
    monkeypatch.setattr(freshness, "DATA", tmp_path)
    monkeypatch.setattr(lake, "DATA", tmp_path)
    for n, (_, t, col) in freshness.SOURCES.items():
        lake.write(pd.DataFrame({"a": [1, 2], **({col: pd.to_datetime(["2026-06-30", "2026-09-30"])} if col else {})}), "silver", t)
    monkeypatch.setattr(fdic, "pending_quarters", lambda *a, **k: [])
    return tmp_path


def _age(name, hours):
    st = freshness.read_state()
    st["sources"][name]["last_pulled"] = (datetime.now(timezone.utc) - timedelta(hours=hours)).isoformat(timespec="seconds")
    freshness._save(st)


def test_baseline_marks_existing_snapshot_so_nothing_is_due(data):
    assert freshness.probe()["due"] == []
    _age("institutions", 30)
    assert freshness.probe()["due"] == ["institutions"]


def test_refresh_does_nothing_when_nothing_changed(data, monkeypatch):
    calls = []
    monkeypatch.setattr(freshness, "_runners", lambda: {"institutions": lambda: calls.append("pull")})
    monkeypatch.setattr(freshness, "_recompute_and_swap", lambda b: calls.append("recompute"))
    freshness.probe()
    _age("institutions", 30)
    assert freshness.refresh() == "nothing new" and calls == ["pull"] and freshness.read_state()["version"] == 0


def test_new_rows_trigger_recompute_and_bump_version(data, monkeypatch):
    calls = []
    monkeypatch.setattr(freshness, "_runners", lambda: {"institutions": lambda: lake.write(pd.DataFrame({"a": [1, 2, 3]}), "silver", "institutions")})
    monkeypatch.setattr(freshness, "_recompute_and_swap", lambda b: calls.append(b))
    freshness.probe()
    _age("institutions", 30)
    assert "institutions" in freshness.refresh() and calls == [True]  # institutions changes need a feature rebuild
    s = freshness.read_state()
    assert s["version"] == 1 and s["pending"] is None and s["status"] == "idle"


def test_failed_source_does_not_stop_the_others_and_is_reported(data, monkeypatch):
    def boom():
        raise RuntimeError("source down")
    monkeypatch.setattr(freshness, "_runners", lambda: {"institutions": boom, "failures": lambda: lake.write(pd.DataFrame({"a": [9]}), "silver", "failures")})
    monkeypatch.setattr(freshness, "_recompute_and_swap", lambda b: None)
    freshness.probe()
    _age("institutions", 30)
    _age("failures", 30)
    out = freshness.refresh()
    assert "failures" in out and "source down" in out and "institutions" in freshness.read_state()["error"]


def test_failed_recompute_keeps_pending_and_old_version(data, monkeypatch):
    monkeypatch.setattr(freshness, "_runners", lambda: {"failures": lambda: lake.write(pd.DataFrame({"a": [9]}), "silver", "failures")})

    def bad(build):
        raise RuntimeError("train failed")
    monkeypatch.setattr(freshness, "_recompute_and_swap", bad)
    freshness.probe()
    _age("failures", 30)
    freshness.refresh()
    s = freshness.read_state()
    assert s["status"] == "failed" and s["pending"] == {"build": True} and s["version"] == 0


def test_only_one_refresh_at_a_time(data):
    assert freshness._acquire() and not freshness._acquire()
    assert freshness.refresh() == "another refresh is already running"


def test_partially_published_quarter_is_not_fetched(monkeypatch):
    monkeypatch.setattr(fdic, "_all_quarters", lambda s: ["20260630", "20260930", "20261231"])
    monkeypatch.setattr(fdic, "quarter_ends", lambda s, u=None: ["20260630"])
    monkeypatch.setattr(fdic.lake, "exists", lambda layer, t: t in ("fin_20260630", "fin_20260930"))
    monkeypatch.setattr(fdic, "_held", lambda q: 4300)
    monkeypatch.setattr(fdic, "_filed", lambda q: 1200)  # only a quarter of the banks have filed
    assert fdic.pending_quarters() == []
    monkeypatch.setattr(fdic, "_filed", lambda q: 4290)
    assert fdic.pending_quarters() == ["20261231"]
