"""Cyber risk: real incident history, supervisory IT findings and how hard an incident would bite.

  cyber_events_3y  breach notices / SEC 8-K Item 1.05 filings matched to the bank, last 3 years
  it_actions_3y    OCC actions citing IT, General IT Controls, GLBA information security or third-party
                   risk management, last 3 years (NaN for banks the OCC does not supervise)
  uninsured_ratio  deposit-flight sensitivity if an incident shakes confidence

Event study (gold.cyber_event_study), measured on the matched incidents:
  * abnormal deposit growth = bank q/q deposit growth minus its peer-group median, summed over the
    incident quarter and the next one
  * abnormal NCO change = (bank NCO rate minus peer median) in those two quarters, less twice its value
    in the quarter before the incident, so lenders with persistently high charge-offs don't count
  * abnormal stock return over trading days [-1, +5] against the equal-weighted listed-bank index
The stress engine's cyber_outage scenario uses the adverse end (mean - 1.96 se) of the deposit effect,
floored at zero, so a small or insignificant effect yields a small shock rather than an invented one.
"""
import logging

import numpy as np
import pandas as pd

from .. import lake
from . import score

log = logging.getLogger(__name__)
SPEC = {"cyber_events_3y": True, "it_actions_3y": True, "uninsured_ratio": True}
IT_SUBJECTS = "Information Technology|General IT Controls|GLBA|Third Party Risk Management"


def window_count(panel: pd.DataFrame, ev: pd.DataFrame, years: int = 3) -> pd.Series:
    """Events per bank-quarter in (REPDTE - years, REPDTE]."""
    m = panel[["CERT", "REPDTE"]].merge(ev[["CERT", "date"]], on="CERT")
    m = m[(m["date"] <= m["REPDTE"]) & (m["date"] > m["REPDTE"] - pd.DateOffset(years=years))]
    cnt = m.groupby(["CERT", "REPDTE"]).size().rename("n").reset_index()
    return panel[["CERT", "REPDTE"]].merge(cnt, on=["CERT", "REPDTE"], how="left")["n"].fillna(0).to_numpy()


def _mean_se(x: pd.Series) -> dict:
    x = x.dropna()
    se = x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan
    return {"mean": x.mean(), "se": se, "t": x.mean() / se if se else np.nan, "n": len(x)}


def event_study(ev: pd.DataFrame, g: pd.DataFrame, prices: pd.DataFrame) -> pd.DataFrame:
    g = g.copy()
    for c in ("dep_growth", "nco_rate"):
        g[f"ab_{c}"] = g[c] - g.groupby(["REPDTE", "peer_group"])[c].transform("median")
    e = ev.assign(q0=ev["date"] + pd.offsets.QuarterEnd(0)).drop_duplicates(["CERT", "q0"])
    rows = []
    for c in ("dep_growth", "nco_rate"):
        q = g[["CERT", "REPDTE", f"ab_{c}"]]
        a0 = e.merge(q, left_on=["CERT", "q0"], right_on=["CERT", "REPDTE"])[["CERT", "q0", f"ab_{c}"]]
        q1 = q.assign(REPDTE=q["REPDTE"] - pd.offsets.QuarterEnd(1))
        a1 = e.merge(q1, left_on=["CERT", "q0"], right_on=["CERT", "REPDTE"])[["CERT", "q0", f"ab_{c}"]]
        car = a0.merge(a1, on=["CERT", "q0"], suffixes=("_0", "_1"))
        if c == "nco_rate":  # a level, not a flow: measure the change from the pre-incident quarter
            qm = q.assign(REPDTE=q["REPDTE"] + pd.offsets.QuarterEnd(1)).rename(columns={f"ab_{c}": "pre"})
            car = car.merge(e.merge(qm, left_on=["CERT", "q0"], right_on=["CERT", "REPDTE"])[["CERT", "q0", "pre"]], on=["CERT", "q0"])
            car[f"ab_{c}_0"] -= car["pre"]
            car[f"ab_{c}_1"] -= car["pre"]
        car = car[f"ab_{c}_0"].clip(-0.5, 0.5) + car[f"ab_{c}_1"].clip(-0.5, 0.5)
        rows.append({"metric": f"abnormal_{c}_2q", **_mean_se(car)})

    px = prices.pivot_table(index="date", columns="CERT", values="close").sort_index().pct_change(fill_method=None)
    mkt = px.mean(axis=1)
    cars = []
    for r in e[e["CERT"].isin(px.columns)].itertuples():
        pos = px.index.searchsorted(r.date)
        if pos < 1 or pos + 5 >= len(px):
            continue
        win = px.index[pos - 1:pos + 6]
        cars.append((px.loc[win, r.CERT] - mkt.loc[win]).sum())
    rows.append({"metric": "abnormal_return_m1_p5", **_mean_se(pd.Series(cars, dtype=float))})
    out = pd.DataFrame(rows)
    dep = out.set_index("metric").loc["abnormal_dep_growth_2q"]
    adverse = dep["mean"] - 1.96 * dep["se"] if pd.notna(dep["se"]) else np.nan
    out["stress_outflow"] = float(np.clip(-adverse, 0, 0.15)) if pd.notna(adverse) else 0.0
    return out


def run() -> pd.DataFrame:
    g = lake.read("gold", "features", columns=["CERT", "REPDTE", "peer_group", "uninsured_ratio", "nco_rate"])
    dep = lake.read("silver", "financials", columns=["CERT", "REPDTE", "DEP"]).sort_values(["CERT", "REPDTE"])
    dep["dep_growth"] = dep.groupby("CERT")["DEP"].pct_change(fill_method=None)
    g = g.merge(dep[["CERT", "REPDTE", "dep_growth"]], on=["CERT", "REPDTE"], how="left")
    ev = lake.read("silver", "cyber_events")

    inst = lake.read("silver", "institutions", columns=["CERT", "CHARTER", "CHRTAGNT"])
    occ = inst[inst["CHRTAGNT"] == "OCC"].dropna(subset=["CHARTER"])
    ea = lake.read("silver", "enforcement")
    it = ea[ea["SubjectMatters"].fillna("").str.contains(IT_SUBJECTS)].merge(occ, left_on="charter", right_on="CHARTER")
    g["cyber_events_3y"] = window_count(g, ev)
    g["it_actions_3y"] = window_count(g, it.rename(columns={"start": "date"}))
    g.loc[~g["CERT"].isin(occ["CERT"]), "it_actions_3y"] = np.nan  # not OCC-supervised: unknown, not clean

    es = event_study(ev, g, lake.read("silver", "prices"))
    lake.write(es, "gold", "cyber_event_study")
    log.info("cyber event study:\n%s", es.round(4).to_string())

    out = g[["CERT", "REPDTE", "peer_group", "cyber_events_3y", "it_actions_3y", "uninsured_ratio"]].copy()
    out["score"] = score(out, SPEC)
    lake.write(out.drop(columns="peer_group"), "gold", "risk_cyber")
    return out
