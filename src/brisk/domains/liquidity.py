"""Liquidity risk: funding-structure metrics, an LCR-style proxy, and a deposit-run model
calibrated on the March 2023 regional-bank run.

Run model: OLS of the 2022Q4 -> 2023Q1 deposit outflow rate on the uninsured-deposit share and
unrealised securities losses / Tier 1 (and their interaction). Survivors come from call reports;
the three failed banks never filed for 2023Q1, so their documented outflows are added:
  * SVB: $42bn withdrawn 9 Mar + $100bn queued 10 Mar on $175bn (Fed SVB review, Apr 2023) -> 0.81
  * Signature: ~20% of deposits lost in the days before closure (NYDFS / FDIC) -> 0.20
  * First Republic: deposits fell $102bn of $176bn in Q1 ex-$30bn bank support (Q1 release) -> 0.58
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm

from .. import lake
from . import score

FAILED_2023 = {24735: 0.81, 57053: 0.20, 59017: 0.58}
RUN_X = ["uninsured_ratio", "ul_to_t1", "unins_x_ul"]
SPEC = {"lcr_proxy": False, "uninsured_ratio": True, "brokered_ratio": True, "wholesale_ratio": True,
        "ldr": True, "liquid_ratio": False, "run_rate_2023": True}


def lcr_proxy(fin: pd.DataFrame) -> pd.Series:
    """HQLA / 30-day stressed outflows with Basel-style run-off factors (inflows ignored)."""
    hqla = fin["CHBAL"].fillna(0) + 0.85 * (fin["SC"].fillna(0) - fin["SCPLEDGE"].fillna(0)).clip(lower=0)
    unins = fin["DEPUNINS"].fillna(0)
    insured = (fin["DEP"] - unins).clip(lower=0)
    out = (0.05 * insured + 0.25 * unins + 0.10 * fin["BRO"].fillna(0) + fin["FFPUR"].fillna(0)
           + fin["OTBFH1L"].fillna(0) / 12)
    return hqla / out.where(out > 0)


def fit_run_model(g: pd.DataFrame, fin: pd.DataFrame) -> pd.Series:
    q4 = g[g["REPDTE"] == "2022-12-31"].set_index("CERT")
    dep = fin[fin["REPDTE"].isin(pd.to_datetime(["2022-12-31", "2023-03-31"]))].pivot(index="CERT", columns="REPDTE", values="DEP")
    dep.columns = ["d0", "d1"]
    d = q4[["uninsured_ratio", "ul_to_t1"]].join(dep, how="inner")
    d["outflow"] = (1 - d["d1"] / d["d0"]).clip(-0.5, 0.9)
    for cert, rate in FAILED_2023.items():
        if cert in q4.index:
            d.loc[cert, ["uninsured_ratio", "ul_to_t1", "outflow"]] = [q4.loc[cert, "uninsured_ratio"], q4.loc[cert, "ul_to_t1"], rate]
    d = d.dropna(subset=["uninsured_ratio", "ul_to_t1", "outflow"])
    d["ul_to_t1"] = d["ul_to_t1"].clip(-0.5, 3)
    d["unins_x_ul"] = d["uninsured_ratio"] * d["ul_to_t1"]
    res = sm.WLS(d["outflow"], sm.add_constant(d[RUN_X]), weights=np.sqrt(d["d0"].fillna(1))).fit(cov_type="HC1")
    return res.params


def run_rate(params: pd.Series, uninsured_ratio, ul_to_t1) -> np.ndarray:
    """Stress outflow share of total deposits, excluding the intercept (normal deposit drift)."""
    ul = np.clip(ul_to_t1, -0.5, 3)
    r = params["uninsured_ratio"] * uninsured_ratio + params["ul_to_t1"] * ul + params["unins_x_ul"] * uninsured_ratio * ul
    return np.clip(r, 0, 0.9)


def run() -> pd.DataFrame:
    fin = lake.read("silver", "financials")
    g = lake.read("gold", "features")
    params = fit_run_model(g, fin)
    lake.write(pd.DataFrame({"model": "deposit_run", "term": params.index, "coef": params.values}),
               "gold", "run_model")
    out = g[["CERT", "REPDTE", "peer_group", "uninsured_ratio", "brokered_ratio", "wholesale_ratio",
             "ldr", "liquid_ratio", "core_dep_ratio", "ul_to_t1"]].copy()
    out = out.merge(fin[["CERT", "REPDTE"]].assign(lcr_proxy=lcr_proxy(fin)), on=["CERT", "REPDTE"], how="left")
    out["run_rate_2023"] = run_rate(params, out["uninsured_ratio"].fillna(0), out["ul_to_t1"].fillna(0))
    out["score"] = score(out, SPEC)
    lake.write(out.drop(columns=["peer_group", "ul_to_t1"]), "gold", "risk_liquidity")
    return out
