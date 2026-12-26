"""Credit risk: asset-quality metrics + a macro satellite model for net charge-offs.

Satellite (used by the stress engine): fixed-effects panel OLS of next-quarter annualised NCO rate
on the current NCO rate, Fed macro variables and loan-mix x macro interactions. A LightGBM
challenger is fitted on the same data; both are compared out-of-time in MLflow. The FE model is
the one used for stress projection because it extrapolates monotonically into severe scenarios.
"""
import lightgbm as lgb
import mlflow
import numpy as np
import pandas as pd

from .. import lake
from ..config import MLFLOW_URI
from . import fe_ols, score

MACRO = ["unemp", "hpi_g4", "crei_g4", "bbb_spread"]
NCO_X = ["nco_4q", "unemp", "hpi_g4", "crei_g4", "bbb_spread", "cre_x_crei", "cons_x_unemp"]
MIX = ["mix_res", "mix_cld", "mix_multi", "mix_nonres", "mix_ci", "mix_cons"]
SPEC = {"npl_ratio": True, "nco_rate": True, "texas_ratio": True, "pd30_ratio": True,
        "alll_coverage": False, "loan_growth": True}
CAP = 0.40  # max annualised NCO rate


def add_interactions(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    d["cre_x_crei"] = (d["mix_cld"] + d["mix_multi"] + d["mix_nonres"]) * d["crei_g4"]
    d["cons_x_unemp"] = d["mix_cons"] * d["unemp"]
    return d


def panel(g: pd.DataFrame, macro: pd.DataFrame) -> pd.DataFrame:
    """Bank-quarter rows with next-quarter NCO target and next-quarter macro (what a scenario supplies)."""
    d = g[["CERT", "REPDTE", "nco_rate", "nco_4q", "loans"] + MIX].copy()
    d = d[d["loans"] > 1e4]  # >$10M loans: tiny books make the ratio noisy
    d["nco_rate"] = d["nco_rate"].clip(-0.02, 0.20)
    d["nco_4q"] = d["nco_4q"].clip(-0.02, 0.20)
    nxt = d[["CERT", "REPDTE", "nco_rate"]].copy()
    nxt["REPDTE"] = nxt["REPDTE"] - pd.offsets.QuarterEnd(1)
    d = d.merge(nxt.rename(columns={"nco_rate": "nco_next"}), on=["CERT", "REPDTE"], how="left")
    m = macro[["date"] + MACRO].copy()
    m["date"] = m["date"] - pd.offsets.QuarterEnd(1)  # macro of the target quarter
    d = d.merge(m, left_on="REPDTE", right_on="date", how="left").drop(columns="date")
    return add_interactions(d)


def project(alpha: np.ndarray, b: pd.Series, last4: np.ndarray, mix: pd.DataFrame, macro: pd.DataFrame) -> np.ndarray:
    """Recursive NCO projection. last4: (4, n) most recent quarterly NCO rates. Returns (quarters, n)."""
    hist = list(np.clip(last4, -0.02, CAP))
    cre = (mix["mix_cld"] + mix["mix_multi"] + mix["mix_nonres"]).fillna(0).to_numpy()
    cons = mix["mix_cons"].fillna(0).to_numpy()
    out = []
    for _, m in macro.iterrows():
        x = {"nco_4q": np.mean(hist[-4:], axis=0), **{k: m[k] for k in MACRO},
             "cre_x_crei": cre * m["crei_g4"], "cons_x_unemp": cons * m["unemp"]}
        rate = np.clip(alpha + sum(b[k] * x[k] for k in NCO_X), 0, CAP)
        hist.append(rate)
        out.append(rate)
    return np.array(out)


def gfc_replay(g: pd.DataFrame, macro: pd.DataFrame, b: pd.Series, alpha: pd.Series) -> pd.DataFrame:
    """Project 2008Q1-2010Q4 from 2007Q4 balance sheets with *actual* macro; compare to actual NCOs."""
    q = sorted(g.loc[(g["REPDTE"] > "2006-12-31") & (g["REPDTE"] <= "2007-12-31"), "REPDTE"].unique())
    base = g[g["REPDTE"] == q[-1]].dropna(subset=["loans"]).set_index("CERT")
    base = base[base["loans"] > 1e4]
    last4 = (g[g["REPDTE"].isin(q)].pivot(index="CERT", columns="REPDTE", values="nco_rate")
             .reindex(base.index).fillna(0).to_numpy().T)
    path = macro[(macro["date"] > "2007-12-31") & (macro["date"] <= "2010-12-31")]
    a = base.index.map(alpha).to_numpy(dtype=float)
    a = np.where(np.isnan(a), np.nanmedian(a), a)
    proj = project(a, b, last4, base[MIX], path)
    loans = base["loans"].to_numpy()
    act = g[(g["REPDTE"] > "2007-12-31") & (g["REPDTE"] <= "2010-12-31")]
    act = act.assign(d=act["nco_rate"] * act["loans"]).groupby("REPDTE")[["d", "loans"]].sum()
    return pd.DataFrame({"date": path["date"].values, "projected": proj @ loans / loans.sum(),
                         "actual": (act["d"] / act["loans"]).values})


def fit_satellite(g: pd.DataFrame, macro: pd.DataFrame):
    d = panel(g, macro).dropna(subset=["nco_next"] + NCO_X)
    cut = pd.Timestamp("2018-12-31")
    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment("satellite_models")
    with mlflow.start_run(run_name="nco_fe_wls_vs_lgbm"):
        # out-of-time comparison (loan-weighted RMSE: dollar losses are what matter)
        res_tr, alpha_tr = fe_ols(d[d["REPDTE"] <= cut], "nco_next", NCO_X, weight="loans")
        te = d[d["REPDTE"] > cut]
        fe_pred = te["CERT"].map(alpha_tr).fillna(alpha_tr.median()) + te[NCO_X] @ res_tr.params
        feats = NCO_X + MIX
        gbm = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=31, verbose=-1)
        gbm.fit(d.loc[d["REPDTE"] <= cut, feats], d.loc[d["REPDTE"] <= cut, "nco_next"],
                sample_weight=d.loc[d["REPDTE"] <= cut, "loans"])
        w = te["loans"] / te["loans"].sum()
        rmse = lambda p: float(np.sqrt((w * (te["nco_next"] - p) ** 2).sum()))
        mlflow.log_metrics({"oot_wrmse_fe": rmse(fe_pred), "oot_wrmse_lgbm": rmse(gbm.predict(te[feats])),
                            "oot_wrmse_naive_persist": rmse(te["nco_4q"])})
        # final model on all data
        res, alpha = fe_ols(d, "nco_next", NCO_X, weight="loans")
        replay = gfc_replay(g, macro, res.params, alpha)
        mlflow.log_metrics({"fe_r2_within": float(res.rsquared), "n_obs": float(res.nobs),
                            "gfc_replay_peak_projected": float(replay["projected"].max()),
                            "gfc_replay_peak_actual": float(replay["actual"].max()),
                            "gfc_replay_cum_ratio": float(replay["projected"].sum() / replay["actual"].sum())})
        mlflow.log_dict({k: round(float(v), 6) for k, v in res.params.items()}, "nco_coefficients.json")
        mlflow.log_text(res.summary().as_text(), "nco_fe_summary.txt")
        mlflow.log_text(replay.to_csv(index=False), "gfc_replay.csv")
        lake.write(replay, "gold", "nco_gfc_replay")
    return res.params, alpha


def save_satellite(name: str, params: pd.Series, alpha: pd.Series) -> None:
    coefs = pd.DataFrame({"model": name, "term": params.index, "coef": params.values})
    alphas = pd.DataFrame({"model": name, "CERT": alpha.index.astype("int64"), "alpha": alpha.values})
    for table, df in (("sat_coefs", coefs), ("sat_alpha", alphas)):
        if lake.exists("gold", table):
            old = lake.read("gold", table)
            df = pd.concat([old[old["model"] != name], df], ignore_index=True)
        lake.write(df, "gold", table)


def run() -> pd.DataFrame:
    g = lake.read("gold", "features")
    params, alpha = fit_satellite(g, lake.read("silver", "macro_history"))
    save_satellite("nco", params, alpha)
    out = g[["CERT", "REPDTE", "peer_group", "npl_ratio", "nco_rate", "texas_ratio", "pd30_ratio",
             "alll_ratio", "alll_coverage", "loan_growth"]].copy()
    out["score"] = score(out, SPEC)
    lake.write(out.drop(columns="peer_group"), "gold", "risk_credit")
    return out
