"""Isolation Forest on peer-relative levels and quarter-on-quarter shifts of key ratios."""
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from .. import lake

COLS = ["tce_ratio", "npl_ratio", "nco_rate", "roa", "nim", "liquid_ratio", "uninsured_ratio",
        "brokered_ratio", "ldr", "ul_to_t1", "cre_to_cap", "asset_growth"]


def peer_z(g: pd.DataFrame, cols) -> pd.DataFrame:
    grp = g.groupby(["REPDTE", "peer_group"])[cols]
    # median/IQR instead of mean/std: ratios have extreme tails
    med, q1, q3 = grp.transform("median"), grp.transform("quantile", 0.25), grp.transform("quantile", 0.75)
    return ((g[cols] - med) / (q3 - q1).replace(0, np.nan)).clip(-10, 10)


def run(since: str = "2010-01-01") -> pd.DataFrame:
    g = lake.read("gold", "features")
    g = g[g["REPDTE"] >= since].sort_values(["CERT", "REPDTE"]).reset_index(drop=True)
    z = peer_z(g, COLS)
    dz = z.groupby(g["CERT"]).diff().add_suffix("_chg")
    x = pd.concat([z, dz], axis=1).fillna(0)
    out = g[["CERT", "REPDTE"]].copy()
    out["anomaly_score"] = 0.0
    for d, idx in out.groupby("REPDTE").groups.items():
        iso = IsolationForest(n_estimators=200, contamination="auto", random_state=0).fit(x.loc[idx])
        out.loc[idx, "anomaly_score"] = -iso.score_samples(x.loc[idx])  # higher = more unusual
    out["anomaly_pctile"] = out.groupby("REPDTE")["anomaly_score"].rank(pct=True) * 100
    # top drivers: the 3 largest absolute peer z-scores
    top = np.argsort(-z.abs().fillna(0).to_numpy(), axis=1)[:, :3]
    out["anomaly_drivers"] = [", ".join(z.columns[i]) for i in top]
    lake.write(out, "gold", "anomaly")
    return out
