"""Model risk (SR 11-7 style): how much to trust the platform's own numbers.

Platform level
  gold.model_inventory  latest MLflow run of every model with its validation metrics
  gold.model_psi        population stability index of each early-warning feature, training period vs
                        the latest quarter (< 0.10 stable, 0.10-0.25 monitor, > 0.25 shifted)
  gold.stress_sensitivity (written by stress.engine.sensitivity) tornado of stress results vs assumptions

Bank level (risk_model_risk), higher = the platform's view of this bank is less reliable
  pd_disagreement  |percentile of LightGBM PD - percentile of logistic PD| in the same quarter
  out_of_support   share of early-warning features outside the training range (0.5-99.5th pct),
                   i.e. the models are extrapolating (SVB's uninsured share was such a case)
  stress_range_pp  spread of the bank's minimum stressed CET1 ratio across assumption settings
"""
import logging

import mlflow
import numpy as np
import pandas as pd

from .. import lake
from ..config import MLFLOW_URI
from ..features import EWS_FEATURES
from . import score

log = logging.getLogger(__name__)
SPEC = {"pd_disagreement": True, "out_of_support": True, "stress_range_pp": True}


def psi(ref: pd.Series, cur: pd.Series, bins: int = 10, eps: float = 1e-4) -> float:
    ref, cur = ref.dropna(), cur.dropna()
    if ref.empty or cur.empty:
        return np.nan
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    p = np.histogram(ref, edges)[0] / len(ref) + eps
    q = np.histogram(cur, edges)[0] / len(cur) + eps
    return float(np.sum((q - p) * np.log(q / p)))


def inventory() -> pd.DataFrame:
    mlflow.set_tracking_uri(MLFLOW_URI)
    exps = {e.experiment_id: e.name for e in mlflow.search_experiments()}
    runs = mlflow.search_runs(search_all_experiments=True)
    if runs.empty:
        return pd.DataFrame()
    runs["experiment"] = runs["experiment_id"].map(exps)
    runs["run_name"] = runs["tags.mlflow.runName"]
    latest = runs.sort_values("start_time").groupby(["experiment", "run_name"]).tail(1)
    mcols = [c for c in latest.columns if c.startswith("metrics.")]
    inv = latest.melt(id_vars=["experiment", "run_name", "run_id", "start_time"], value_vars=mcols,
                      var_name="metric", value_name="value").dropna(subset=["value"])
    inv["metric"] = inv["metric"].str.removeprefix("metrics.")
    return inv.sort_values(["experiment", "run_name", "metric"]).reset_index(drop=True)


def run() -> pd.DataFrame:
    g = lake.read("gold", "features", columns=["CERT", "REPDTE", "peer_group"] + EWS_FEATURES)
    latest = g["REPDTE"].max()
    train = g[g["REPDTE"] <= latest - pd.DateOffset(years=1)]
    cur = g[g["REPDTE"] == latest]
    ps = pd.DataFrame({"feature": EWS_FEATURES, "psi": [psi(train[f], cur[f]) for f in EWS_FEATURES]})
    ps["status"] = pd.cut(ps["psi"], [-np.inf, 0.10, 0.25, np.inf], labels=["stable", "monitor", "shifted"]).astype(str)
    lake.write(ps.assign(reference=f"<= {(latest - pd.DateOffset(years=1)).date()}", current=latest), "gold", "model_psi")

    lo, hi = train[EWS_FEATURES].quantile(0.005), train[EWS_FEATURES].quantile(0.995)
    x = g[EWS_FEATURES]
    out = g[["CERT", "REPDTE", "peer_group"]].copy()
    out["out_of_support"] = ((x.lt(lo) | x.gt(hi)) & x.notna()).sum(axis=1) / x.notna().sum(axis=1).replace(0, np.nan)
    ews = lake.read("gold", "ews_scores")
    out = out.merge(ews[["CERT", "REPDTE", "pd_4q", "pd_logit"]], on=["CERT", "REPDTE"], how="left")
    rk = out.groupby("REPDTE")[["pd_4q", "pd_logit"]].rank(pct=True) * 100
    out["pd_disagreement"] = (rk["pd_4q"] - rk["pd_logit"]).abs()
    if lake.exists("gold", "stress_bank_range"):
        rng = lake.read("gold", "stress_bank_range").rename(columns={"jump_off": "REPDTE"})
        out = out.merge(rng[["CERT", "REPDTE", "stress_range_pp"]], on=["CERT", "REPDTE"], how="left")
    else:
        out["stress_range_pp"] = np.nan
    out["score"] = score(out, SPEC)
    lake.write(out.drop(columns=["peer_group", "pd_4q", "pd_logit"]), "gold", "risk_model_risk")

    inv = inventory()
    lake.write(inv, "gold", "model_inventory")
    log.info("model risk: %d models in inventory, PSI shifted: %s", inv[["experiment", "run_name"]].drop_duplicates().shape[0],
             ps.loc[ps["status"] == "shifted", "feature"].tolist())
    return out
