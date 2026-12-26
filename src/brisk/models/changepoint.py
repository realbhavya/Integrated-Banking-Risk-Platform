"""Change-point detection on each bank's quarterly series (PELT on the l2 cost, ruptures KernelCPD).

Series: deposit growth (q/q), and the quarterly change in the uninsured-deposit share, NPL ratio and
unrealised securities loss / Tier 1. Levels of slow-moving ratios drift, and a mean-shift model splits a
drift into many spurious breaks (on levels: 234k breaks, 80% of survivors flagged, lift 1.14); on
changes a break is a shift in trend, e.g. NPLs start climbing.
Penalty is modified BIC, 3 log(n) sigma^2 (3.7% false alarms on 60 quarters of pure noise in simulation,
vs 13% for plain BIC), with sigma estimated robustly from first differences (MAD), so
a single outlier quarter does not count as a regime. A break is "risky" when the new regime is worse
(deposit growth down; the other three rising faster).

Validation: share of failed banks with a risky break in the 8 quarters before their last report,
against surviving banks in the same quarters (lift). Historical breaks are found on full histories
(retrospective); the latest-quarter alerts are real-time, as no data after them exists yet.
"""
import logging

import mlflow
import numpy as np
import pandas as pd
import ruptures as rpt

from .. import lake
from ..config import MLFLOW_URI

log = logging.getLogger(__name__)
SERIES = {"dep_growth": -1, "uninsured_ratio": 1, "npl_ratio": 1, "ul_to_t1": 1}  # risky direction
DIFF = ("uninsured_ratio", "npl_ratio", "ul_to_t1")  # analysed as quarterly changes
CLIP = {"dep_growth": (-0.5, 0.5), "uninsured_ratio": (0, 1), "npl_ratio": (0, 0.5), "ul_to_t1": (-1, 3)}


def breaks(x: np.ndarray, min_size: int = 3) -> list[int]:
    """Indices where a new regime starts."""
    n = len(x)
    sigma = np.median(np.abs(np.diff(x) - np.median(np.diff(x)))) / 0.6745 / np.sqrt(2)
    if n < 4 * min_size or not sigma > 0:
        return []
    # KernelCPD with a linear kernel is PELT on the l2 cost, in C (~1000x faster than rpt.Pelt)
    bk = rpt.KernelCPD(kernel="linear", min_size=min_size).fit(x).predict(pen=3 * np.log(n) * sigma ** 2)
    return [int(i) for i in bk[:-1]]


def detect(g: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for cert, b in g.groupby("CERT", sort=False):
        for col, sign in SERIES.items():
            s = b[["REPDTE", col]].dropna()
            x = s[col].to_numpy(float)
            idx = breaks(x)
            edges = [0] + idx + [len(x)]
            for k, i in enumerate(idx):
                before, after = x[edges[k]:i].mean(), x[i:edges[k + 2]].mean()
                rows.append((cert, col, s["REPDTE"].iloc[i], before, after, after - before, sign * (after - before) > 0))
    return pd.DataFrame(rows, columns=["CERT", "series", "REPDTE", "before", "after", "shift", "risky"])


def validate(cp: pd.DataFrame, g: pd.DataFrame) -> dict:
    risky = cp[cp["risky"]][["CERT", "REPDTE"]].rename(columns={"REPDTE": "bdate"})
    failed = g[g["fail_next_4q"] == 1].sort_values("REPDTE").groupby("CERT").tail(1)[["CERT", "REPDTE"]]
    quarters = failed["REPDTE"].unique()
    surv = g[g["REPDTE"].isin(quarters) & (g["fail_next_4q"] == 0)][["CERT", "REPDTE"]]

    def flag(obs):
        m = obs.merge(risky, on="CERT")
        m = m[(m["bdate"] <= m["REPDTE"]) & (m["bdate"] > m["REPDTE"] - pd.DateOffset(years=2))]
        hit = m.groupby(["CERT", "REPDTE"])["bdate"].max().rename("last_break").reset_index()
        return obs.merge(hit, on=["CERT", "REPDTE"], how="left")

    f, s = flag(failed), flag(surv)
    f_rate = f["last_break"].notna().mean()
    # survivors weighted to the failure calendar, so the GFC wave does not dominate one side only
    w = failed["REPDTE"].value_counts()
    s_rate = (s.assign(hit=s["last_break"].notna()).groupby("REPDTE")["hit"].mean() * w).sum() / w.sum()
    lead = ((f["REPDTE"] - f["last_break"]).dt.days / 91.3).dropna()
    return {"failed_with_break_rate": float(f_rate), "survivor_break_rate": float(s_rate),
            "lift": float(f_rate / s_rate) if s_rate > 0 else np.nan,
            "median_lead_quarters": float(lead.median()), "failed_banks": len(f)}


def null_check(g: pd.DataFrame, n_banks: int = 400, seed: int = 0) -> pd.DataFrame:
    """False-alarm baseline: the same detector on each bank's series with the quarters shuffled in time.
    Shuffling keeps every value and destroys any regime, so a break found there is chance."""
    rng = np.random.default_rng(seed)
    certs = rng.choice(g["CERT"].unique(), min(n_banks, g["CERT"].nunique()), replace=False)
    rows = []
    for cert, b in g[g["CERT"].isin(certs)].groupby("CERT", sort=False):
        for col, sign in SERIES.items():
            x = b[col].dropna().to_numpy(float)
            if len(x) < 12:
                continue
            real = breaks(x)
            fake = breaks(rng.permutation(x))
            rows.append((col, len(real) > 0, len(fake) > 0))
    d = pd.DataFrame(rows, columns=["series", "real", "shuffled"])
    out = d.groupby("series")[["real", "shuffled"]].mean().reset_index()
    out["banks_tested"] = len(certs)
    out["real_to_shuffled"] = out["real"] / out["shuffled"].replace(0, np.nan)
    return out


def run() -> pd.DataFrame:
    g = lake.read("gold", "features", columns=["CERT", "REPDTE", "uninsured_ratio", "npl_ratio", "ul_to_t1", "fail_next_4q", "assets"])
    g = g[g["assets"] > 0].drop(columns="assets")
    dep = lake.read("silver", "financials", columns=["CERT", "REPDTE", "DEP"]).sort_values(["CERT", "REPDTE"])
    dep["dep_growth"] = dep.groupby("CERT")["DEP"].pct_change(fill_method=None)
    g = g.merge(dep[["CERT", "REPDTE", "dep_growth"]], on=["CERT", "REPDTE"], how="left")
    g = g.sort_values(["CERT", "REPDTE"])
    for c, (lo, hi) in CLIP.items():
        g[c] = g[c].clip(lo, hi)
    for c in DIFF:
        g[c] = g.groupby("CERT")[c].diff().astype("float32")
    cp = detect(g)
    lake.write(null_check(g), "gold", "changepoint_null")
    metrics = validate(cp, g)
    for col in SERIES:  # per-series lift, reported whatever it shows
        v = validate(cp[cp["series"] == col], g)
        metrics |= {f"{col}_lift": v["lift"], f"{col}_failed_rate": v["failed_with_break_rate"]}
    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment("changepoint")
    with mlflow.start_run(run_name="pelt_l2"):
        mlflow.log_params({"series": ",".join(SERIES), "min_size": 3, "penalty": "3 log(n) sigma_MAD^2"})
        mlflow.log_metrics(metrics)
    log.info("change-points: %d breaks; validation %s", len(cp), {k: round(v, 3) for k, v in metrics.items()})
    lake.write(cp, "gold", "changepoints")
    return cp
