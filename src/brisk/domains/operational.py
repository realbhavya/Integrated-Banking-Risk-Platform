"""Operational risk: Basel III Standardised Approach (BCBS d424, ILM = 1 as in the US proposal)
from call-report income lines, plus OCC enforcement-action history.

Business Indicator (annual, from Q4 year-to-date figures, 3-year average):
  ILDC = min(|interest income - interest expense|, 2.25% x interest-earning assets)
  SC   = max(other operating income, other operating expense) + fee income
         (fee expense is not reported in call reports; taken as 0)
  FC   = |trading P&L| + |realised AFS gains/losses|
BIC marginal coefficients: 12% up to $1bn, 15% for $1-30bn, 18% above $30bn.

Regulatory exposure and customer harm (real labels, OCC-supervised banks only):
  reg_pd_4q       P(any OCC bank-level enforcement action starts in the next 4 quarters)
  consumer_pd_4q  P(an action citing consumer law / UDAP / overdrafts / foreclosures / fair lending /
                  SCRA / TILA-RESPA / flood / sales practices, or a restitution order, starts in the next 4q)
Both are LightGBM on CAMELS ratios + enforcement history + CFPB complaint intensity, validated out of
time (train <= 2015, test 2016+). They are fitted on OCC banks, where the labels are observed, and
applied to every bank; `reg_labels_observed` marks the rows the labels can confirm.
  complaints_per_bn  CFPB complaints over the last 4 quarters per $bn of deposits (when the file is supplied)
"""
import lightgbm as lgb
import mlflow
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .. import lake
from ..config import MLFLOW_URI
from ..features import EWS_FEATURES
from . import score

BUCKETS = ((1e6, 0.12), (3e7, 0.15), (np.inf, 0.18))  # $ thousands
SPEC = {"op_charge_to_t1": True, "enf_severity_3y": True, "reg_pd_4q": True, "consumer_pd_4q": True,
        "complaints_per_bn": True}
CONSUMER = ("Consumer Law|Unfair or Deceptive|Overdrafts|Foreclosures|Fair Lending|SCRA|TILA|Flood Insurance|"
            "Sales Practices")
BI_COLS = ["INTINC", "EINTEXP", "ERNAST", "ISERCHG", "IFIDUC", "IOTNII", "EOTHNINT", "IGLTRAD", "IGLSCA"]
REG_FEATURES = EWS_FEATURES + ["enf_severity_3y", "enf_active", "consumer_actions_3y", "complaints_per_bn"]
REG_PARAMS = dict(n_estimators=300, learning_rate=0.03, num_leaves=31, min_child_samples=100,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1)


def business_indicator(fin: pd.DataFrame) -> pd.Series:
    ildc = np.minimum((fin["INTINC"] - fin["EINTEXP"]).abs(), 0.0225 * fin["ERNAST"].fillna(0))
    fee = fin["ISERCHG"].fillna(0) + fin["IFIDUC"].fillna(0)
    sc = np.maximum(fin["IOTNII"].fillna(0), fin["EOTHNINT"].fillna(0)) + fee
    fc = fin["IGLTRAD"].fillna(0).abs() + fin["IGLSCA"].fillna(0).abs()
    return ildc.fillna(0) + sc + fc


def bic(bi) -> np.ndarray:
    bi = np.asarray(bi, dtype=float)
    out, lo = np.zeros_like(bi), 0.0
    for hi, coef in BUCKETS:
        out += np.clip(bi - lo, 0, hi - lo) * coef
        lo = hi
    return out


def annual_bi(fin: pd.DataFrame) -> pd.DataFrame:
    q4 = fin[fin["REPDTE"].dt.month == 12][["CERT", "REPDTE"]].copy()
    q4["bi_year"] = business_indicator(fin[fin["REPDTE"].dt.month == 12]).values
    q4 = q4.sort_values(["CERT", "REPDTE"])
    q4["bi"] = q4.groupby("CERT")["bi_year"].transform(lambda s: s.rolling(3, min_periods=1).mean())
    q4["year"] = q4["REPDTE"].dt.year
    return q4[["CERT", "year", "bi"]]


def enforcement_features(panel: pd.DataFrame, inst: pd.DataFrame, ea: pd.DataFrame) -> pd.DataFrame:
    occ = inst[inst["CHRTAGNT"] == "OCC"][["CERT", "CHARTER"]].dropna()
    ea = ea.merge(occ, left_on="charter", right_on="CHARTER")[["CERT", "start", "end", "severity", "bsa_aml", "amount"]]
    m = panel[["CERT", "REPDTE"]].merge(ea, on="CERT", how="inner")
    active = (m["start"] <= m["REPDTE"]) & (m["end"].isna() | (m["end"] > m["REPDTE"]))
    recent = (m["start"] <= m["REPDTE"]) & (m["start"] > m["REPDTE"] - pd.DateOffset(years=3))
    m = m.assign(active=active, sev3=np.where(recent, m["severity"], 0), bsa=active & m["bsa_aml"],
                 cmp3=np.where(recent, m["amount"], 0.0))
    agg = m.groupby(["CERT", "REPDTE"]).agg(enf_active=("active", "sum"), enf_severity_3y=("sev3", "sum"),
                                             enf_bsa_active=("bsa", "any"), enf_penalties_3y=("cmp3", "sum"))
    out = panel[["CERT", "REPDTE"]].merge(agg.reset_index(), on=["CERT", "REPDTE"], how="left")
    out["occ_supervised"] = out["CERT"].isin(occ["CERT"])
    out = out.fillna({"enf_active": 0, "enf_severity_3y": 0, "enf_bsa_active": False, "enf_penalties_3y": 0.0})
    # OCC data says nothing about state/FDIC-supervised banks: leave them unscored, not "clean"
    out.loc[~out["occ_supervised"], "enf_severity_3y"] = np.nan
    return out


def label_next(panel: pd.DataFrame, ea: pd.DataFrame, horizon_years: int = 1) -> np.ndarray:
    """1 if an action in `ea` (CERT, start) starts in (REPDTE, REPDTE + horizon]."""
    m = panel[["CERT", "REPDTE"]].merge(ea[["CERT", "start"]], on="CERT")
    m = m[(m["start"] > m["REPDTE"]) & (m["start"] <= m["REPDTE"] + pd.DateOffset(years=horizon_years))]
    hit = m[["CERT", "REPDTE"]].drop_duplicates().assign(y=1)
    return panel[["CERT", "REPDTE"]].merge(hit, on=["CERT", "REPDTE"], how="left")["y"].fillna(0).to_numpy(int)


def complaints_intensity(panel: pd.DataFrame, dep: pd.DataFrame) -> pd.Series:
    if not lake.exists("silver", "complaints"):
        return pd.Series(np.nan, index=panel.index)
    c = lake.read("silver", "complaints").sort_values(["CERT", "REPDTE"])
    c["c4q"] = c.groupby("CERT")["complaints"].transform(lambda s: s.rolling(4, min_periods=1).sum())
    m = panel[["CERT", "REPDTE"]].merge(c[["CERT", "REPDTE", "c4q"]], on=["CERT", "REPDTE"], how="left")
    m = m.merge(dep, on=["CERT", "REPDTE"], how="left")
    return pd.Series((m["c4q"] / (m["DEP"] / 1e6).where(m["DEP"] > 0)).to_numpy(), index=panel.index)


def fit_regulatory(d: pd.DataFrame, latest) -> tuple[pd.DataFrame, dict]:
    """Out-of-time validation, then production models on all labelled OCC rows."""
    occ = d[d["occ_supervised"] & (d["REPDTE"] <= latest - pd.DateOffset(years=1))]
    metrics, preds = {}, {}
    for y in ("reg_next_4q", "consumer_next_4q"):
        tr, te = occ[occ["REPDTE"] <= "2015-12-31"], occ[occ["REPDTE"] > "2015-12-31"]
        m = lgb.LGBMClassifier(**REG_PARAMS).fit(tr[REG_FEATURES], tr[y])
        p = m.predict_proba(te[REG_FEATURES])[:, 1]
        metrics |= {f"{y}_oot_auc": roc_auc_score(te[y], p), f"{y}_base_rate": float(occ[y].mean()),
                    f"{y}_oot_n": len(te)}
        prod = lgb.LGBMClassifier(**REG_PARAMS).fit(occ[REG_FEATURES], occ[y])
        preds[y.replace("_next_4q", "_pd_4q")] = prod.predict_proba(d[REG_FEATURES])[:, 1]
    return pd.DataFrame(preds, index=d.index), metrics


def build_frame() -> pd.DataFrame:
    """Features and labels for every bank-quarter, before the regulatory models are fitted."""
    fin = lake.read("silver", "financials", columns=["CERT", "REPDTE", "RBCT1J", "DEP"] + BI_COLS)
    g = lake.read("gold", "features", columns=["CERT", "REPDTE", "peer_group"] + EWS_FEATURES)
    out = fin[["CERT", "REPDTE", "RBCT1J"]].copy()
    out["year"] = out["REPDTE"].dt.year - 1  # use last completed year's BI
    out = out.merge(annual_bi(fin), on=["CERT", "year"], how="left")
    out["op_capital"] = bic(out["bi"].fillna(0))
    out["op_rwa"] = 12.5 * out["op_capital"]
    out["op_charge_to_t1"] = out["op_capital"] / out["RBCT1J"].where(out["RBCT1J"] > 0)
    inst, ea = lake.read("silver", "institutions"), lake.read("silver", "enforcement")
    enf = enforcement_features(out, inst, ea)
    out = out.merge(enf, on=["CERT", "REPDTE"], how="left").merge(g, on=["CERT", "REPDTE"], how="inner")

    occ = inst[inst["CHRTAGNT"] == "OCC"][["CERT", "CHARTER"]].dropna()
    ea_c = ea.merge(occ, left_on="charter", right_on="CHARTER")
    cons = ea_c[ea_c["SubjectMatters"].fillna("").str.contains(CONSUMER) | (ea_c["TypeCode"] == "REST")]
    out["reg_next_4q"] = label_next(out, ea_c)
    out["consumer_next_4q"] = label_next(out, cons)
    recent = cons.rename(columns={"start": "date"})
    m = out[["CERT", "REPDTE"]].merge(recent[["CERT", "date", "TypeCode"]], on="CERT")
    m = m[(m["date"] <= m["REPDTE"]) & (m["date"] > m["REPDTE"] - pd.DateOffset(years=3))]
    agg = m.groupby(["CERT", "REPDTE"]).agg(consumer_actions_3y=("date", "size"),
                                             restitution_3y=("TypeCode", lambda s: (s == "REST").sum())).reset_index()
    out = out.merge(agg, on=["CERT", "REPDTE"], how="left")
    for c in ("consumer_actions_3y", "restitution_3y"):
        out[c] = out[c].fillna(0).where(out["occ_supervised"])
    out["complaints_per_bn"] = complaints_intensity(out, fin[["CERT", "REPDTE", "DEP"]])
    return out


def run() -> pd.DataFrame:
    out = build_frame()
    preds, metrics = fit_regulatory(out, out["REPDTE"].max())
    out = out.join(preds)
    out["reg_labels_observed"] = out["occ_supervised"]
    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment("regulatory_exposure")
    with mlflow.start_run(run_name="enforcement_4q"):
        mlflow.log_params(REG_PARAMS | {"features": len(REG_FEATURES), "train_end": "2015-12-31"})
        mlflow.log_metrics({k: float(v) for k, v in metrics.items()})

    out["score"] = score(out, SPEC)
    keep = ["CERT", "REPDTE", "bi", "op_capital", "op_rwa", "op_charge_to_t1", "enf_active", "enf_severity_3y",
            "enf_bsa_active", "enf_penalties_3y", "occ_supervised", "consumer_actions_3y", "restitution_3y",
            "complaints_per_bn", "reg_pd_4q", "consumer_pd_4q", "reg_labels_observed", "score"]
    lake.write(out[keep], "gold", "risk_operational")
    return out
