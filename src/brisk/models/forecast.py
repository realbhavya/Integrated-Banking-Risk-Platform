"""Bank-level time-series forecasting, 4 quarters ahead, with a global LightGBM per target.

Targets: nco_4q (mean annualised NCO rate over the next 4 quarters), deposit growth over the next
4 quarters, NPL ratio 4 quarters out. Features: the target's own history (now, 1 and 4 quarters ago),
CAMELS-style ratios and the macro state, all known at the forecast date.

Backtest is rolling-origin: for each origin year Y the model trains only on rows whose 4-quarter
outcome was known before Y, then forecasts every bank-quarter in Y. Benchmarks: naive persistence
and a pooled AR(1). Unweighted RMSE on winsorised targets (tiny books make raw ratios explode).
"""
import logging

import lightgbm as lgb
import mlflow
import numpy as np
import pandas as pd

from .. import lake
from ..config import MLFLOW_URI

log = logging.getLogger(__name__)
TARGETS = {"nco_4q": "nco_4q", "dep_growth_4q": "dep_growth_4q", "npl_ratio": "npl_ratio"}
BASE = ["log_assets", "tce_ratio", "lev_ratio", "npl_ratio", "nco_rate", "nco_4q", "alll_ratio", "texas_ratio",
        "pd30_ratio", "roa", "nim", "liquid_ratio", "uninsured_ratio", "brokered_ratio", "ldr", "sec_ratio",
        "ul_to_t1", "cre_to_cap", "asset_growth", "loan_growth", "dep_growth_4q"]
MACRO = ["unemp", "unemp_d4", "hpi_g4", "crei_g4", "bbb_spread", "term_spread"]
ORIGINS = (2012, 2016, 2020, 2023)
PARAMS = dict(n_estimators=250, learning_rate=0.05, num_leaves=63, min_child_samples=100,
              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1)


def shift(df: pd.DataFrame, cols: list[str], quarters: int, suffix: str) -> pd.DataFrame:
    """Value `quarters` ahead (negative = back), joined on date so gaps don't misalign."""
    s = df[["CERT", "REPDTE"] + cols].copy()
    s["REPDTE"] = s["REPDTE"] - pd.offsets.QuarterEnd(quarters) if quarters > 0 else s["REPDTE"] + pd.offsets.QuarterEnd(-quarters)
    return s.rename(columns={c: f"{c}{suffix}" for c in cols})


def panel() -> pd.DataFrame:
    g = lake.read("gold", "features", columns=["CERT", "REPDTE", "loans", "assets"] + [c for c in BASE if c != "dep_growth_4q"])
    dep = lake.read("silver", "financials", columns=["CERT", "REPDTE", "DEP"])
    g = g.merge(dep, on=["CERT", "REPDTE"], how="left")
    g = g[(g["loans"] > 1e4) & (g["assets"] > 0) & (g["REPDTE"] >= "2002-03-31")]
    back4 = shift(g, ["DEP"], -4, "_b4")
    g = g.merge(back4, on=["CERT", "REPDTE"], how="left")
    g["dep_growth_4q"] = g["DEP"] / g["DEP_b4"].where(g["DEP_b4"] > 0) - 1
    for col in TARGETS.values():
        g = g.merge(shift(g, [col], -1, "_l1"), on=["CERT", "REPDTE"], how="left")
        g = g.merge(shift(g, [col], 4, "_y"), on=["CERT", "REPDTE"], how="left")  # 4 quarters ahead = target
        g = g.merge(shift(g, [col], -4, "_l4"), on=["CERT", "REPDTE"], how="left")
    clip = {"nco_4q": (-0.02, 0.2), "dep_growth_4q": (-0.5, 1.0), "npl_ratio": (0, 0.3), "nco_rate": (-0.02, 0.3)}
    for c, (lo, hi) in clip.items():
        for suf in ("", "_y", "_l1", "_l4"):
            if f"{c}{suf}" in g:
                g[f"{c}{suf}"] = g[f"{c}{suf}"].clip(lo, hi)
    m = lake.read("silver", "macro_history")[["date"] + MACRO]
    return g.merge(m, left_on="REPDTE", right_on="date", how="left").drop(columns="date")


def features(t: str) -> list[str]:
    return BASE + MACRO + [f"{t}_l1", f"{t}_l4"]


def rmse(a, b) -> float:
    return float(np.sqrt(np.nanmean((np.asarray(a) - np.asarray(b)) ** 2)))


def backtest(g: pd.DataFrame, t: str) -> tuple[pd.DataFrame, dict]:
    y, X = f"{t}_y", features(t)
    rows, metrics = [], {}
    for yr in ORIGINS:
        train = g[(g["REPDTE"] <= f"{yr - 2}-12-31") & g[y].notna()]
        test = g[(g["REPDTE"].dt.year == yr) & g[y].notna()]
        if test.empty:
            continue
        m = lgb.LGBMRegressor(**PARAMS).fit(train[X], train[y])
        ar = np.polyfit(train[t].fillna(train[t].median()), train[y], 1)
        rows.append(pd.DataFrame({"CERT": test["CERT"], "REPDTE": test["REPDTE"], "target": t, "origin": yr,
                                  "actual": test[y], "lgbm": m.predict(test[X]), "naive": test[t],
                                  "ar1": np.polyval(ar, test[t].fillna(train[t].median()))}))
    bt = pd.concat(rows, ignore_index=True)
    for name in ("lgbm", "naive", "ar1"):
        ok = bt[name].notna()
        metrics[f"{t}_rmse_{name}"] = rmse(bt.loc[ok, "actual"], bt.loc[ok, name])
    metrics[f"{t}_skill_vs_naive"] = 1 - metrics[f"{t}_rmse_lgbm"] / metrics[f"{t}_rmse_naive"]
    metrics[f"{t}_skill_vs_ar1"] = 1 - metrics[f"{t}_rmse_lgbm"] / metrics[f"{t}_rmse_ar1"]
    return bt, metrics


def run() -> pd.DataFrame:
    g = panel()
    latest = g["REPDTE"].max()
    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment("forecasting")
    bts, live, metrics = [], [], {}
    with mlflow.start_run(run_name="global_lgbm_4q"):
        mlflow.log_params(PARAMS | {"origins": ",".join(map(str, ORIGINS)), "horizon_q": 4})
        for t in TARGETS:
            bt, mt = backtest(g, t)
            bts.append(bt)
            metrics |= mt
            y, X = f"{t}_y", features(t)
            m = lgb.LGBMRegressor(**PARAMS).fit(g.loc[g[y].notna(), X], g.loc[g[y].notna(), y])
            cur = g[g["REPDTE"] == latest]
            live.append(pd.DataFrame({"CERT": cur["CERT"], "REPDTE": latest, "target": t,
                                      "current": cur[t], "forecast": m.predict(cur[X])}))
        mlflow.log_metrics(metrics)
    log.info("forecast backtest: %s", {k: round(v, 4) for k, v in metrics.items()})
    lake.write(pd.concat(bts, ignore_index=True), "gold", "forecast_backtest")
    out = pd.concat(live, ignore_index=True)
    out["horizon_date"] = latest + pd.offsets.QuarterEnd(4)
    lake.write(out, "gold", "forecasts")
    return pd.Series(metrics)
