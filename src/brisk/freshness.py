"""Keep the data current. Probe sources cheaply, pull only what is new, and recompute only when something changed.

Pulling is incremental (financials by quarter, prices and disasters by date). Recomputing is not: it runs the
build/train/stress steps on a staging copy of silver+gold and swaps the gold files in only when all of them
succeeded, so users keep seeing the previous data until then. State lives in data/state.json."""
import json
import logging
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from . import lake
from .config import DATA

log = logging.getLogger(__name__)
HOUR = 3600
AUTO = os.environ.get("BRISK_AUTO_REFRESH", "1") == "1"
PROBE_HOURS = float(os.environ.get("BRISK_PROBE_HOURS", 6))
LOCK_STALE = 6 * HOUR
FAILED_RETRY_HOURS = 1  # after a failed refresh, wait before the next automatic attempt

# source -> (hours before it is pulled again, silver table, date column or None), in pull order.
# financials is not time-based: it is due when FDIC has published a quarter we lack (fdic.pending_quarters).
SOURCES = {
    "institutions": (24, "institutions", None), "failures": (24, "failures", None),
    "scenarios": (24 * 30, "macro_scenarios", None), "enforcement": (24, "enforcement", None),
    "prices": (24, "prices", "date"), "sod": (24 * 30, "sod", None), "nri": (24 * 365, "nri", None),
    "disasters": (24, "disasters", "date"), "cyber": (24 * 7, "cyber_events", None),
    "complaints": (24, "complaints", None), "financials": (0, "financials", "REPDTE"),
}
REBUILD = {"financials", "institutions", "failures"}  # sources whose change needs features/peers rebuilt


def _paths():
    return DATA / "state.json", DATA / ".refresh.lock", DATA / "refresh.log"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _age_hours(iso: str | None) -> float:
    return float("inf") if not iso else (datetime.now(timezone.utc) - datetime.fromisoformat(iso)).total_seconds() / HOUR


def read_state() -> dict:
    p = _paths()[0]
    base = {"version": 0, "status": "idle", "step": "", "error": "", "last_checked": None, "last_refresh": None,
            "pending": None, "sources": {}}
    try:
        return base | json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return base


def _save(state: dict) -> None:
    p = _paths()[0]
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=1, default=str), encoding="utf-8")
    tmp.replace(p)


def _update(**kw) -> dict:
    s = read_state() | kw
    _save(s)
    return s


def measure(source: str) -> dict:
    """Fingerprint of what we hold: row count, newest date and a content hash (catches edited rows, e.g. a
    terminated enforcement action). financials is large, so only rows and newest quarter."""
    _, table, col = SOURCES[source]
    if not lake.exists("silver", table):
        return {"rows": 0, "mark": "", "hash": ""}
    if source == "financials":
        df = lake.read("silver", table, columns=["REPDTE"])
        return {"rows": len(df), "mark": str(df["REPDTE"].max().date()), "hash": ""}
    df = lake.read("silver", table)
    try:
        h = str(int(pd.util.hash_pandas_object(df, index=False).sum() % (1 << 63)))
    except TypeError:  # a column of lists cannot be hashed: fall back to rows and newest date
        h = ""
    return {"rows": len(df), "mark": str(df[col].max().date()) if col else "", "hash": h}


def _baseline() -> None:
    """First run: record what we already hold as pulled when its file was written, so the existing snapshot is
    not re-downloaded and not mistaken for new data."""
    st = read_state()
    for n, (_, table, _) in SOURCES.items():
        if n not in st["sources"] and lake.exists("silver", table):
            mtime = datetime.fromtimestamp(lake.path("silver", table).stat().st_mtime, timezone.utc).isoformat(timespec="seconds")
            st["sources"][n] = measure(n) | {"last_pulled": mtime}
    _save(st)


def probe(network: bool = True) -> dict:
    """Which sources are due. Cheap: financials needs one metadata request per unpublished quarter, the rest
    are decided by their time-to-live."""
    _baseline()
    state = read_state()
    due = [n for n, (ttl, _, _) in SOURCES.items() if n != "financials" and _age_hours(state["sources"].get(n, {}).get("last_pulled")) >= ttl]
    new_quarters = []
    if network:
        from .ingest import fdic
        try:
            new_quarters = fdic.pending_quarters()
        except Exception as e:  # network down: do not block the other sources
            log.warning("financials probe failed: %s", e)
    if new_quarters:
        due.append("financials")
    return {"due": due, "new_quarters": new_quarters}


def status() -> dict:
    """What the dashboard banner shows."""
    s = read_state()
    as_of = s["sources"].get("financials", {}).get("mark") or ""
    if not as_of and lake.exists("gold", "risk_summary"):
        as_of = str(lake.read("gold", "risk_summary", columns=["REPDTE"])["REPDTE"].max().date())
    running = s["status"] == "refreshing" and _lock_alive()
    return {"version": s["version"], "as_of": as_of, "status": "refreshing" if running else ("idle" if s["status"] == "refreshing" else s["status"]),
            "step": s["step"], "error": s["error"], "last_checked": s["last_checked"], "last_refresh": s["last_refresh"],
            "sources": s["sources"], "pending": bool(s["pending"])}


def _lock_alive() -> bool:
    lock = _paths()[1]
    try:
        return time.time() - lock.stat().st_mtime < LOCK_STALE
    except OSError:
        return False


def _acquire() -> bool:
    lock = _paths()[1]
    if _lock_alive():
        return False
    lock.unlink(missing_ok=True)
    try:
        os.close(os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        return True
    except FileExistsError:
        return False


def maybe_start_refresh() -> bool:
    """Called on every dashboard run; starts at most one background refresh per probe interval, across all users."""
    if not AUTO or _lock_alive():
        return False
    s = read_state()
    wait = FAILED_RETRY_HOURS if s["status"] == "failed" else PROBE_HOURS
    if _age_hours(s["last_checked"]) < wait and not (s["pending"] and s["status"] != "failed"):
        return False
    _update(last_checked=_now())  # claim the slot first so concurrent users do not all spawn one
    out = open(_paths()[2], "ab")
    subprocess.Popen([sys.executable, "-m", "brisk.cli", "refresh"], stdout=out, stderr=out, stdin=subprocess.DEVNULL, close_fds=True,
                     env=os.environ | {"MLFLOW_DISABLE_AGENT_HINT": "1"})
    return True


def _run_step(args: list[str], env: dict) -> None:
    r = subprocess.run([sys.executable, "-m", "brisk.cli", *args], env=env, stdin=subprocess.DEVNULL,
                       stdout=open(_paths()[2], "ab"), stderr=subprocess.STDOUT)
    if r.returncode:
        raise RuntimeError(f"`brisk {' '.join(args)}` failed (exit {r.returncode}); see data/refresh.log")


def _recompute_and_swap(build: bool) -> None:
    """Run the downstream steps on a staging copy; swap the finished gold files in only if all of them succeed."""
    stage = DATA.with_name(DATA.name + "_refresh")
    shutil.rmtree(stage, ignore_errors=True)
    try:
        for layer in ("silver", "gold"):
            shutil.copytree(DATA / layer, stage / layer)
        env = os.environ | {"BRISK_DATA": str(stage), "MLFLOW_DISABLE_AGENT_HINT": "1"}
        for step in (["build"] if build else []) + ["train", "stress"]:
            _update(step=step)
            _run_step([step], env)
        _update(step="swap")
        for f in (stage / "gold").glob("*.parquet"):
            dst = DATA / "gold" / f.name
            tmp = dst.with_suffix(".tmp")
            shutil.copyfile(f, tmp)
            tmp.replace(dst)  # per-file atomic, like lake.write
    finally:
        shutil.rmtree(stage, ignore_errors=True)


def refresh(force: bool = False) -> str:
    """Pull what is due, recompute if anything changed. Returns a one-line outcome."""
    if not _acquire():
        return "another refresh is already running"
    try:
        from . import ingest as _ing  # noqa: F401  (import errors should surface here, not mid-run)
        _baseline()
        p = probe()
        due = list(SOURCES) if force else p["due"]
        s = _update(status="refreshing", step="checking", error="", last_checked=_now())
        pending = s["pending"] or ({"build": True} if force else None)
        errors, changed = {}, []
        if due:
            runners = _runners()
            for name in due:
                _update(step=f"pull {name}")
                before = measure(name)
                try:
                    runners[name]()
                except Exception as e:  # one broken source must not stop the rest
                    log.exception("source %s failed", name)
                    errors[name] = f"{type(e).__name__}: {e}"[:300]
                    continue
                after = measure(name)
                st = read_state()
                st["sources"][name] = after | {"last_pulled": _now(), "changed": _now() if after != before else st["sources"].get(name, {}).get("changed")}
                _save(st)
                if after != before:
                    changed.append(name)
        if changed:
            pending = {"build": bool(pending and pending["build"]) or bool(set(changed) & REBUILD)}
        if pending:
            try:
                _recompute_and_swap(pending["build"])
            except Exception as e:
                log.exception("recompute failed")
                _update(status="failed", step="", error=str(e)[:400], pending=pending)
                return f"recompute failed: {e}"
            _update(version=read_state()["version"] + 1, last_refresh=_now(), pending=None)
        err = "; ".join(f"{k}: {v}" for k, v in errors.items())
        _update(status="idle", step="", error=("some sources could not be refreshed: " + err) if err else "")
        return (f"updated {', '.join(changed)}" if changed else "recomputed pending results" if pending else "nothing new") + (f" (errors: {err})" if err else "")
    except Exception as e:
        _update(status="failed", step="", error=str(e)[:400])
        raise
    finally:
        _paths()[1].unlink(missing_ok=True)


def _runners() -> dict:
    from .ingest import cfpb, climate, cyber, fdic, fed, market, occ
    return {"institutions": fdic.ingest_institutions, "failures": fdic.ingest_failures, "scenarios": fed.ingest_scenarios,
            "enforcement": occ.ingest_enforcement, "prices": market.ingest_prices, "sod": climate.ingest_sod,
            "nri": climate.ingest_nri, "disasters": climate.ingest_disasters, "cyber": cyber.ingest_cyber,
            "complaints": cfpb.ingest_complaints, "financials": fdic.ingest_financials}
