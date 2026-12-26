"""Market risk: equity VaR/ES for listed banks + AFS mark-to-market loss under +200bp for all banks.

  * Historical-simulation 1-day VaR 99% and ES 97.5% (FRTB measure) over a 250-day window.
  * Filtered VaR: RiskMetrics EWMA volatility (lambda 0.94) x normal 99% quantile.
"""
import numpy as np
import pandas as pd

from .. import lake
from . import score
from .irrbb import securities_duration

Z99 = 2.326
SPEC = {"var99_hs": True, "es975_hs": True, "afs_up200_to_t1": True, "trading_ratio": True}


def equity_risk(prices: pd.DataFrame, window: int = 250) -> pd.DataFrame:
    px = prices.pivot_table(index="date", columns="CERT", values="close").sort_index()
    r = np.log(px).diff()
    ewma_vol = np.sqrt((r ** 2).ewm(alpha=0.06).mean())
    mdd = px / px.rolling(window, min_periods=200).max() - 1
    rows = []
    for qe in pd.date_range(r.index[0], r.index[-1], freq="QE"):
        w = r.loc[:qe].tail(window)
        enough = w.notna().sum() >= 200
        q01, q025 = w.quantile(0.01), w.quantile(0.025)
        es = w.where(w.le(q025)).mean()
        last = lambda df: df.loc[:qe].iloc[-1]
        rows.append(pd.DataFrame({"REPDTE": qe, "CERT": w.columns, "var99_hs": -q01, "es975_hs": -es,
                                  "var99_ewma": last(ewma_vol) * Z99, "drawdown_1y": last(mdd)})[enough.values])
    return pd.concat(rows, ignore_index=True)


def run() -> pd.DataFrame:
    fin = lake.read("silver", "financials", columns=None)
    g = lake.read("gold", "features", columns=["CERT", "REPDTE", "peer_group"])
    out = fin[["CERT", "REPDTE"]].copy()
    dur = securities_duration(fin)
    # AFS fair-value change for +200bp (duration approximation)
    out["afs_up200_loss"] = fin["SCAF"].fillna(0) * dur.fillna(0) * 0.02
    out["afs_up200_to_t1"] = out["afs_up200_loss"] / fin["RBCT1J"].where(fin["RBCT1J"] > 0)
    out["trading_ratio"] = (fin["TRADE"].fillna(0) / fin["ASSET"]).where(fin["ASSET"] > 0)
    if lake.exists("silver", "prices"):
        out = out.merge(equity_risk(lake.read("silver", "prices")), on=["CERT", "REPDTE"], how="left")
    out = out.merge(g, on=["CERT", "REPDTE"], how="inner")
    out["score"] = score(out, SPEC)
    lake.write(out.drop(columns="peer_group"), "gold", "risk_market")
    return out
