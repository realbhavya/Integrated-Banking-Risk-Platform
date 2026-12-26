"""Capital adequacy: regulatory ratios, buffers, unrealised-loss-adjusted CET1, and a PPNR
satellite model (fixed-effects OLS on Fed macro variables) used by the stress engine."""
import mlflow
import pandas as pd

from .. import lake
from ..config import CET1_BUFFER, CET1_MIN, LEVERAGE_WELL, MLFLOW_URI, TAX_RATE
from . import fe_ols, score
from .credit import save_satellite

PPNR_X = ["ppnr_lag", "t3m", "term_spread", "gdp_4q", "unemp_d4", "vix"]
SPEC = {"cet1_ratio": False, "lev_ratio": False, "cet1_ul_adj": False, "roa": False}


def fit_ppnr(g: pd.DataFrame, macro: pd.DataFrame):
    d = g[["CERT", "REPDTE", "ppnr_rate", "assets"]].dropna().sort_values(["CERT", "REPDTE"])
    d = d[d["assets"] > 1e5]
    d["ppnr_rate"] = d["ppnr_rate"].clip(-0.05, 0.08)
    lag = d[["CERT", "REPDTE", "ppnr_rate"]].copy()
    lag["REPDTE"] = lag["REPDTE"] + pd.offsets.QuarterEnd(1)
    d = d.merge(lag.rename(columns={"ppnr_rate": "ppnr_lag"}), on=["CERT", "REPDTE"])
    d = d.merge(macro[["date", "t3m", "term_spread", "gdp_4q", "unemp_d4", "vix"]],
                left_on="REPDTE", right_on="date").drop(columns="date")
    res, alpha = fe_ols(d, "ppnr_rate", PPNR_X, weight="assets")
    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment("satellite_models")
    with mlflow.start_run(run_name="ppnr_fe_ols"):
        mlflow.log_metrics({"fe_r2_within": float(res.rsquared), "n_obs": float(res.nobs)})
        mlflow.log_text(res.summary().as_text(), "ppnr_fe_summary.txt")
    return res.params, alpha


def run() -> pd.DataFrame:
    g = lake.read("gold", "features")
    fin = lake.read("silver", "financials", columns=["CERT", "REPDTE", "RBCT1C", "RWAJT"])
    params, alpha = fit_ppnr(g, lake.read("silver", "macro_history"))
    save_satellite("ppnr", params, alpha)
    out = g[["CERT", "REPDTE", "peer_group", "cet1_ratio", "lev_ratio", "t1_rbc_ratio", "tce_ratio",
             "roa", "unrealized_loss"]].merge(fin, on=["CERT", "REPDTE"], how="left")
    out["cet1_buffer"] = out["cet1_ratio"] - (CET1_MIN + CET1_BUFFER)
    out["lev_buffer"] = out["lev_ratio"] - LEVERAGE_WELL
    # CET1 if all securities losses (incl. HTM) were recognised, after tax
    out["cet1_ul_adj"] = (out["RBCT1C"] - out["unrealized_loss"].clip(lower=0) * (1 - TAX_RATE)) / out["RWAJT"].where(out["RWAJT"] > 0)
    out["score"] = score(out, SPEC)
    lake.write(out.drop(columns=["peer_group", "RBCT1C", "RWAJT", "unrealized_loss"]), "gold", "risk_capital")
    return out
