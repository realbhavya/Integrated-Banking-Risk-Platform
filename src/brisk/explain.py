"""Why is a score high? Every domain score is the mean of peer percentiles of a few metrics (SPEC), so a
bank's score splits exactly into per-metric contributions. Model-based metrics (failure PD, enforcement
probability) are further explained with per-feature TreeSHAP contributions, written by run()."""
import importlib
import logging

import numpy as np
import pandas as pd

from . import lake
from .domains import DOMAINS

log = logging.getLogger(__name__)
NEUTRAL = 50  # a metric at the peer median contributes zero points above neutral


def spec(domain: str) -> dict[str, bool]:
    return importlib.import_module(f"brisk.domains.{domain}").SPEC


def domain_breakdown(cert: int, domain: str, years_back: int = 0) -> pd.DataFrame:
    """One row per metric: value, peer median, peer percentile (100 = riskiest) and the points it adds to
    the domain score (`points` sum to the score; `above_neutral` is relative to a peer-median bank)."""
    summ = lake.read("gold", "risk_summary", columns=["CERT", "REPDTE", "peer_group"])
    mine = summ[summ["CERT"] == cert]
    if mine.empty:
        return pd.DataFrame()
    date = mine["REPDTE"].max() - pd.DateOffset(years=years_back)
    row = mine[mine["REPDTE"] == date]
    if row.empty:
        return pd.DataFrame()
    peers = summ[(summ["REPDTE"] == date) & (summ["peer_group"] == row["peer_group"].iloc[0])][["CERT"]]
    sp = spec(domain)
    d = lake.read("gold", f"risk_{domain}")
    d = peers.merge(d[d["REPDTE"] == date], on="CERT", how="left")
    me = d[d["CERT"] == cert]
    if me.empty:
        return pd.DataFrame()
    me = me.iloc[0]
    rows = []
    for col, hi in sp.items():
        if col not in d or d[col].notna().sum() == 0:
            continue
        pct = d[col].rank(pct=True) * 100
        pct = pct if hi else 100 - pct
        rows.append({"metric": col, "value": me[col], "peer_median": d[col].median(),
                     "percentile": pct[d["CERT"] == cert].iloc[0], "higher_is_riskier": hi})
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    n = out["percentile"].notna().sum()
    out["points"] = out["percentile"] / n
    out["above_neutral"] = (out["percentile"] - NEUTRAL) / n
    out.attrs["score"] = float(out["points"].sum())
    out.attrs["date"] = date
    return out.sort_values("above_neutral", ascending=False, na_position="last").reset_index(drop=True)


def breakdown_all(cert: int) -> dict[str, pd.DataFrame]:
    return {d: domain_breakdown(cert, d) for d in DOMAINS}


BASELINE = "(baseline)"
MODELS = {"pd_4q": "failure", "reg_pd_4q": "regulatory action", "consumer_pd_4q": "consumer-law action"}


def _contribs(model, X: pd.DataFrame, ids: pd.DataFrame, name: str) -> pd.DataFrame:
    """Exact TreeSHAP in log-odds: contributions per feature plus a baseline column that sum to the raw score."""
    c = model.booster_.predict(X, pred_contrib=True)
    wide = pd.DataFrame(c, columns=list(X.columns) + [BASELINE], index=X.index)
    long = wide.melt(var_name="feature", value_name="contribution", ignore_index=False)
    long["value"] = np.concatenate([X[f].to_numpy() for f in X.columns] + [np.full(len(X), np.nan)])
    long = long.join(ids)
    long["model"] = name
    return long[["CERT", "REPDTE", "model", "feature", "value", "contribution"]].reset_index(drop=True)


def _check(name, pred, stored):
    if not np.allclose(pred, stored, atol=1e-4, equal_nan=True):
        raise RuntimeError(f"{name}: the refitted model does not reproduce the stored scores "
                           f"(max difference {np.nanmax(np.abs(pred - stored)):.2g}). Rerun `brisk train` first.")


def run() -> pd.DataFrame:
    """Refit the production models (same data, params and seed, no MLflow logging), verify they reproduce the
    stored predictions, and write per-bank feature contributions for the latest quarter."""
    from .domains import operational
    from .features import EWS_FEATURES
    from .models import early_warning
    parts = []
    g, labelled, latest = early_warning.prepare()
    m = early_warning._lgb().fit(labelled[EWS_FEATURES], labelled["fail_next_4q"])
    cur = g[g["REPDTE"] == latest]
    stored = cur[["CERT", "REPDTE"]].merge(lake.read("gold", "ews_scores", columns=["CERT", "REPDTE", "pd_4q"]), on=["CERT", "REPDTE"], how="left")
    _check("pd_4q", m.predict_proba(cur[EWS_FEATURES])[:, 1], stored["pd_4q"].to_numpy())
    parts.append(_contribs(m, cur[EWS_FEATURES], cur[["CERT", "REPDTE"]], "pd_4q"))

    out = operational.build_frame()
    latest = out["REPDTE"].max()
    occ = out[out["occ_supervised"] & (out["REPDTE"] <= latest - pd.DateOffset(years=1))]
    cur = out[out["REPDTE"] == latest]
    op = lake.read("gold", "risk_operational", columns=["CERT", "REPDTE", "reg_pd_4q", "consumer_pd_4q"])
    stored = cur[["CERT", "REPDTE"]].merge(op, on=["CERT", "REPDTE"], how="left")
    for y, name in (("reg_next_4q", "reg_pd_4q"), ("consumer_next_4q", "consumer_pd_4q")):
        m = operational.lgb.LGBMClassifier(**operational.REG_PARAMS).fit(occ[operational.REG_FEATURES], occ[y])
        _check(name, m.predict_proba(cur[operational.REG_FEATURES])[:, 1], stored[name].to_numpy())
        parts.append(_contribs(m, cur[operational.REG_FEATURES], cur[["CERT", "REPDTE"]], name))
    res = pd.concat(parts, ignore_index=True)
    lake.write(res, "gold", "drivers")
    log.info("drivers: %d rows", len(res))
    return res


def model_drivers(cert: int, model: str) -> pd.DataFrame:
    """Latest-quarter feature contributions (log-odds) for one bank and model, biggest absolute effect first."""
    if not lake.exists("gold", "drivers"):
        return pd.DataFrame()
    d = pd.read_parquet(lake.path("gold", "drivers"), filters=[("CERT", "==", int(cert)), ("model", "==", model)])
    return d.reindex(d["contribution"].abs().sort_values(ascending=False).index).reset_index(drop=True)
