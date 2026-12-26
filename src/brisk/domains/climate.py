"""Climate (physical) risk from where each bank actually takes deposits.

  eal_rate        deposit-weighted FEMA NRI expected annual building loss / building value of its counties
  top_risk_share  share of deposits in the top decile of counties by NRI risk score
  dis_q / dis_4q  share of deposits in counties with a climate-related major-disaster declaration this
                  quarter / summed over the last 4 quarters (OpenFEMA)

Disaster sensitivity is estimated, not assumed: bank fixed-effects regressions of next-quarter NCO rate
and of deposit growth on dis_4q / dis_q with macro controls (gold.climate_model). The NCO coefficient
drives the stress engine's climate_physical scenario.
"""
import logging

import mlflow
import numpy as np
import pandas as pd

from .. import lake
from ..config import MLFLOW_URI
from . import fe_ols, score

log = logging.getLogger(__name__)
SPEC = {"eal_rate": True, "top_risk_share": True, "dis_4q": True}


def sod_year(repdte: pd.Series) -> pd.Series:
    # SOD is as of June 30: quarters before June use the previous year's footprint
    return repdte.dt.year - (repdte.dt.month < 6).astype(int)


def footprint(sod: pd.DataFrame, nri: pd.DataFrame) -> pd.DataFrame:
    """Per bank-year: deposit-weighted hazard and top-decile exposure."""
    top = nri["nri_score"].quantile(0.9)
    s = sod.merge(nri, on="fips", how="left")
    known = s["eal_rate"].notna()
    s = s.assign(w_eal=s["dep"] * s["eal_rate"].fillna(0), dep_known=s["dep"] * known,
                 top=s["dep"] * (s["nri_score"] >= top))
    g = s.groupby(["CERT", "year"]).agg(dep=("dep", "sum"), w_eal=("w_eal", "sum"), dep_known=("dep_known", "sum"),
                                        top=("top", "sum"), counties=("fips", "nunique"))
    g["eal_rate"] = g["w_eal"] / g["dep_known"].where(g["dep_known"] > 0)
    g["top_risk_share"] = g["top"] / g["dep"].where(g["dep"] > 0)
    return g[["eal_rate", "top_risk_share", "counties"]].reset_index()


def disaster_exposure(sod: pd.DataFrame, dis: pd.DataFrame) -> pd.DataFrame:
    """Per bank-quarter share of deposits in counties declared that quarter, and its 4-quarter sum."""
    d = dis.assign(REPDTE=dis["date"] + pd.offsets.QuarterEnd(0))[["fips", "REPDTE"]].drop_duplicates()
    d["year"] = sod_year(d["REPDTE"])
    tot = sod.groupby(["CERT", "year"])["dep"].sum().rename("dep_tot")
    hit = d.merge(sod, on=["fips", "year"]).groupby(["CERT", "REPDTE", "year"])["dep"].sum().rename("dep_hit").reset_index()
    hit = hit.join(tot, on=["CERT", "year"])
    hit["dis_q"] = hit["dep_hit"] / hit["dep_tot"].where(hit["dep_tot"] > 0)
    return hit[["CERT", "REPDTE", "dis_q"]]


def fit(panel: pd.DataFrame, macro: pd.DataFrame) -> pd.DataFrame:
    m = macro[["date", "unemp", "hpi_g4"]]
    d = panel.merge(m, left_on="REPDTE", right_on="date", how="left")
    d = d[d["loans"] > 1e4]
    nxt = d[["CERT", "REPDTE", "nco_rate"]].assign(REPDTE=d["REPDTE"] - pd.offsets.QuarterEnd(1))
    d = d.merge(nxt.rename(columns={"nco_rate": "nco_next"}), on=["CERT", "REPDTE"], how="left")
    d["nco_next"] = d["nco_next"].clip(-0.02, 0.20)
    d["nco_4q"] = d["nco_4q"].clip(-0.02, 0.20)
    d["dep_growth"] = d["dep_growth"].clip(-0.3, 0.3)
    rows = []
    for model, y, xs in (("nco", "nco_next", ["dis_4q", "nco_4q", "unemp", "hpi_g4"]),
                         ("deposits", "dep_growth", ["dis_q", "unemp", "hpi_g4"])):
        res, _ = fe_ols(d, y, xs)
        rows += [{"model": model, "term": k, "coef": res.params[k], "se": res.bse[k], "t": res.tvalues[k],
                  "n": int(res.nobs)} for k in xs]
    return pd.DataFrame(rows)


def run() -> pd.DataFrame:
    sod, nri, dis = lake.read("silver", "sod"), lake.read("silver", "nri"), lake.read("silver", "disasters")
    g = lake.read("gold", "features", columns=["CERT", "REPDTE", "peer_group", "loans", "nco_rate", "nco_4q"])
    g = g[g["REPDTE"] >= f"{sod['year'].min()}-06-30"]
    dep = lake.read("silver", "financials", columns=["CERT", "REPDTE", "DEP"]).sort_values(["CERT", "REPDTE"])
    dep["dep_growth"] = dep.groupby("CERT")["DEP"].pct_change(fill_method=None)
    g = g.merge(dep[["CERT", "REPDTE", "dep_growth"]], on=["CERT", "REPDTE"], how="left")
    g["year"] = sod_year(g["REPDTE"])
    g = g.merge(footprint(sod, nri), on=["CERT", "year"], how="left")
    g = g.merge(disaster_exposure(sod, dis), on=["CERT", "REPDTE"], how="left")
    has_fp = g["counties"].notna()
    g["dis_q"] = g["dis_q"].fillna(0).where(has_fp)
    g = g.sort_values(["CERT", "REPDTE"])
    g["dis_4q"] = g.groupby("CERT")["dis_q"].transform(lambda s: s.rolling(4, min_periods=1).sum())

    coefs = fit(g, lake.read("silver", "macro_history"))
    lake.write(coefs, "gold", "climate_model")
    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment("climate")
    with mlflow.start_run(run_name="disaster_sensitivity"):
        mlflow.log_metrics({f"{r.model}_{r.term}_{k}": float(getattr(r, k)) for r in coefs.itertuples()
                            if r.term.startswith("dis") for k in ("coef", "se", "t")})
    log.info("climate model:\n%s", coefs.round(5).to_string())

    out = g[["CERT", "REPDTE", "peer_group", "eal_rate", "top_risk_share", "counties", "dis_q", "dis_4q"]].copy()
    out["score"] = score(out, SPEC)
    lake.write(out.drop(columns="peer_group"), "gold", "risk_climate")
    return out
