"""Bank failure early-warning model: P(failure within 4 quarters), trained on real FDIC failures.

Validation is out-of-time:
  * GFC test: train on quarters <= 2008Q4, test on 2010Q1-2012Q4. The 12-month gap matters: a training
    label looks one year ahead, so rows after 2008Q4 would carry labels from the test period.
  * 2023 test: train on quarters <= 2021Q4, score 2022Q4, check SVB / Signature / First Republic.
The production model trains on every quarter whose 4-quarter label window has fully elapsed.
"""
import logging

import lightgbm as lgb
import mlflow
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from .. import lake
from ..config import MLFLOW_URI
from ..features import EWS_FEATURES

log = logging.getLogger(__name__)
GFC_TRAIN_END = "2008-12-31"   # 12 months before the test starts (label horizon), no leakage
WATCH_2023 = {24735: "Silicon Valley Bank", 57053: "Signature Bank", 59017: "First Republic Bank"}
LGB_PARAMS = dict(n_estimators=400, learning_rate=0.03, num_leaves=31, min_child_samples=50,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, verbose=-1)


def _lgb():
    return lgb.LGBMClassifier(**LGB_PARAMS)


def _logit():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(C=0.1, max_iter=2000))


def _clip(x: pd.DataFrame) -> pd.DataFrame:
    # winsorise per feature so tiny-denominator ratios don't dominate the logit
    lo, hi = x.quantile(0.005), x.quantile(0.995)
    return x.clip(lo, hi, axis=1)


def recall_at(y, p, top=0.05) -> float:
    k = max(1, int(len(p) * top))
    idx = np.argsort(-p)[:k]
    return float(np.asarray(y)[idx].sum() / max(1, np.sum(y)))


def evaluate(train: pd.DataFrame, test: pd.DataFrame, prefix: str) -> dict:
    out = {}
    for name, make in (("lgbm", _lgb), ("logit", _logit)):
        m = make().fit(_clip(train[EWS_FEATURES]), train["fail_next_4q"])
        p = m.predict_proba(_clip(test[EWS_FEATURES]))[:, 1]
        y = test["fail_next_4q"]
        out |= {f"{prefix}_{name}_auc": roc_auc_score(y, p),
                f"{prefix}_{name}_pr_auc": average_precision_score(y, p),
                f"{prefix}_{name}_recall_top5pct": recall_at(y, p)}
    return out


def backtest_2023(g: pd.DataFrame) -> pd.DataFrame:
    train = g[g["REPDTE"] <= "2021-12-31"]
    score = g[g["REPDTE"] == "2022-12-31"].copy()
    m = _lgb().fit(train[EWS_FEATURES], train["fail_next_4q"])
    score["pd_4q"] = m.predict_proba(score[EWS_FEATURES])[:, 1]
    score["pd_pctile"] = score["pd_4q"].rank(pct=True) * 100
    score["peer_pctile"] = score.groupby("peer_group")["pd_4q"].rank(pct=True) * 100
    cols = ["CERT", "REPDTE", "pd_4q", "pd_pctile", "peer_pctile", "fail_next_4q"]
    return score[cols]


def prepare() -> tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp]:
    """All bank-quarters, those whose 4-quarter label window has elapsed, and the latest quarter."""
    g = lake.read("gold", "features", columns=["CERT", "REPDTE", "assets", "peer_group", "fail_next_4q"] + EWS_FEATURES)
    g = g[g["assets"] > 0]
    latest = g["REPDTE"].max()
    return g, g[g["REPDTE"] <= latest - pd.DateOffset(years=1)], latest


def run() -> pd.DataFrame:
    g, labelled, latest = prepare()

    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment("early_warning")
    with mlflow.start_run(run_name="failure_4q"):
        mlflow.log_params(LGB_PARAMS | {"features": len(EWS_FEATURES), "label": "fail_next_4q"})
        gfc_train = labelled[labelled["REPDTE"] <= GFC_TRAIN_END]
        gfc_test = labelled[(labelled["REPDTE"] > "2009-12-31") & (labelled["REPDTE"] <= "2012-12-31")]
        metrics = evaluate(gfc_train, gfc_test, "gfc_oot")
        bt = backtest_2023(labelled)
        flagged = bt[bt["fail_next_4q"] == 1]
        metrics |= {"y2023_auc": roc_auc_score(bt["fail_next_4q"], bt["pd_4q"]) if bt["fail_next_4q"].any() else np.nan,
                    "y2023_failures": len(flagged)}
        for cert, name in WATCH_2023.items():
            row = bt[bt["CERT"] == cert]
            if len(row):
                metrics[f"y2023_{cert}_pctile"] = float(row["pd_pctile"].iloc[0])
        mlflow.log_metrics({k: float(v) for k, v in metrics.items() if pd.notna(v)})
        lake.write(bt, "gold", "ews_backtest_2023")

        prod = _lgb().fit(labelled[EWS_FEATURES], labelled["fail_next_4q"])
        imp = pd.Series(prod.booster_.feature_importance("gain"), index=EWS_FEATURES).sort_values(ascending=False)
        mlflow.log_dict(imp.round(2).to_dict(), "feature_importance_gain.json")
        mlflow.lightgbm.log_model(prod.booster_, name="model")
        log.info("EWS metrics: %s", {k: round(v, 3) for k, v in metrics.items() if isinstance(v, float)})

    scores = g[["CERT", "REPDTE"]].copy()
    scores["pd_4q"] = prod.predict_proba(g[EWS_FEATURES])[:, 1]
    # challenger PD, kept so model-risk can measure champion/challenger disagreement per bank
    scores["pd_logit"] = _logit().fit(_clip(labelled[EWS_FEATURES]), labelled["fail_next_4q"]).predict_proba(_clip(g[EWS_FEATURES]))[:, 1]
    scores["in_sample"] = scores["REPDTE"] <= latest - pd.DateOffset(years=1)
    lake.write(scores, "gold", "ews_scores")
    return pd.Series(metrics)
