"""Out-of-time benchmark of the failure early-warning model against challengers.

Train on quarters <= 2008Q4, test on 2010Q1-2012Q4 (the GFC tail). The 12-month gap is the label horizon:
without it, training labels would peek at failures inside the test window.
Writes gold.model_benchmark (one row per model), gold.model_curves (ROC, PR, calibration, decile
capture, AUC by quarter; long format) and gold.model_importance (production LightGBM, gain share).
Read-only with respect to the production scores: this module never changes pd_4q.
"""
import logging

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.metrics import (average_precision_score, brier_score_loss, log_loss, precision_recall_curve,
                             roc_auc_score, roc_curve)

from .. import lake
from ..features import EWS_FEATURES
from . import early_warning as ew

log = logging.getLogger(__name__)
TUNED = dict(ew.LGB_PARAMS) | dict(n_estimators=800, learning_rate=0.02, num_leaves=15, min_child_samples=100,
                                   reg_lambda=5.0)


def _models() -> dict:
    return {
        "LightGBM (production)": (ew._lgb, True),
        "LightGBM (tuned, shallower)": (lambda: ew.lgb.LGBMClassifier(**TUNED), True),
        "Histogram gradient boosting": (lambda: HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, l2_regularization=1.0, random_state=0), False),
        "Extra trees": (lambda: ExtraTreesClassifier(n_estimators=200, min_samples_leaf=30, max_features=0.5, n_jobs=-1, random_state=0), False),
        "Logistic regression": (ew._logit, False),
    }


def _decile_capture(y: np.ndarray, p: np.ndarray, n: int = 10) -> pd.DataFrame:
    order = np.argsort(-p)
    parts = np.array_split(y[order], n)
    cum = np.cumsum([x.sum() for x in parts]) / max(1, y.sum())
    return pd.DataFrame({"x": np.arange(1, n + 1) * 100 / n, "y": cum})


def _curves(name: str, test: pd.DataFrame, y: np.ndarray, p: np.ndarray) -> list[pd.DataFrame]:
    fpr, tpr, _ = roc_curve(y, p)
    pick = np.unique(np.linspace(0, len(fpr) - 1, 300).astype(int))
    pr, rc, _ = precision_recall_curve(y, p)
    pk = np.unique(np.linspace(0, len(pr) - 1, 300).astype(int))
    cal = pd.DataFrame({"p": p, "y": y})
    cal["bin"] = pd.qcut(cal["p"].rank(method="first"), 10, labels=False)
    cal = cal.groupby("bin").agg(x=("p", "mean"), y=("y", "mean"))
    qtr = test.assign(p=p).groupby("REPDTE").apply(
        lambda d: roc_auc_score(d["fail_next_4q"], d["p"]) if 0 < d["fail_next_4q"].sum() < len(d) else np.nan,
        include_groups=False).dropna()
    parts = {"roc": pd.DataFrame({"x": fpr[pick], "y": tpr[pick]}),
             "pr": pd.DataFrame({"x": rc[pk], "y": pr[pk]}),
             "calibration": cal.reset_index(drop=True),
             "capture": _decile_capture(y, p),
             "auc_by_quarter": pd.DataFrame({"x": np.arange(len(qtr), dtype=float), "y": qtr.to_numpy(), "label": qtr.index.strftime("%Y-%m-%d")})}
    return [d.assign(model=name, curve=k) for k, d in parts.items()]


def regimes(labelled: pd.DataFrame) -> pd.DataFrame:
    """Production model, out of time, in a crisis and in a calm period: does the probability level carry over?"""
    rows = []
    for name, tr_end, t0, t1 in (("Crisis 2010-2012", ew.GFC_TRAIN_END, "2010-03-31", "2012-12-31"),
                                 ("Calm 2019-2022", "2017-12-31", "2019-03-31", "2022-12-31")):
        tr, te = labelled[labelled["REPDTE"] <= tr_end], labelled[(labelled["REPDTE"] >= t0) & (labelled["REPDTE"] <= t1)]
        p = ew._lgb().fit(ew._clip(tr[EWS_FEATURES]), tr["fail_next_4q"]).predict_proba(ew._clip(te[EWS_FEATURES]))[:, 1]
        y = te["fail_next_4q"].to_numpy()
        rows.append({"regime": name, "train_through": tr_end, "test_rows": len(te), "failures": int(y.sum()),
                     "actual_rate": y.mean(), "mean_predicted": p.mean(), "auc": roc_auc_score(y, p),
                     "pr_auc": average_precision_score(y, p), "recall_top5pct": ew.recall_at(y, p)})
    return pd.DataFrame(rows)


def exits() -> pd.DataFrame:
    """Banks that stopped reporting, by year and by whether they formally failed. The failure label only
    sees formal failures, so distressed banks absorbed by a merger look like healthy negatives."""
    fin = lake.read("silver", "financials", columns=["CERT", "REPDTE"])
    last = fin.groupby("CERT")["REPDTE"].max()
    gone = last[last < last.max() - pd.DateOffset(months=4)]
    failed = set(lake.read("silver", "failures", columns=["CERT"])["CERT"])
    d = pd.DataFrame({"year": gone.dt.year, "type": ["Failed" if c in failed else "Left without failing" for c in gone.index]})
    return d.groupby(["year", "type"]).size().rename("banks").reset_index()


def run() -> pd.DataFrame:
    _, labelled, _ = ew.prepare()
    train = labelled[labelled["REPDTE"] <= ew.GFC_TRAIN_END]
    test = labelled[(labelled["REPDTE"] > "2009-12-31") & (labelled["REPDTE"] <= "2012-12-31")]
    y = test["fail_next_4q"].to_numpy()
    xtr, xte = ew._clip(train[EWS_FEATURES]), ew._clip(test[EWS_FEATURES])
    rows, curves, preds = [], [], {}
    for name, (make, _) in _models().items():
        p = make().fit(xtr, train["fail_next_4q"]).predict_proba(xte)[:, 1]
        preds[name] = p
    # rank-average of the strongest families: usually the most stable choice
    rank = lambda v: pd.Series(v).rank(pct=True).to_numpy()
    preds["Ensemble (rank average)"] = np.mean([rank(preds[k]) for k in
                                                ("LightGBM (production)", "Histogram gradient boosting", "Extra trees")], axis=0)
    for name, p in preds.items():
        ens = name.startswith("Ensemble")
        rows.append({"model": name, "auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p),
                     "recall_top5pct": ew.recall_at(y, p),
                     "brier": np.nan if ens else brier_score_loss(y, p), "log_loss": np.nan if ens else log_loss(y, p)})
        curves += _curves(name, test, y, p)
    bench = pd.DataFrame(rows).assign(test_rows=len(test), test_failures=int(y.sum()),
                                      train_rows=len(train), test_period="2010Q1-2012Q4")
    prod = ew._lgb().fit(labelled[EWS_FEATURES], labelled["fail_next_4q"])
    gain = pd.Series(prod.booster_.feature_importance("gain"), index=EWS_FEATURES)
    imp = (gain / gain.sum()).rename("share").rename_axis("feature").reset_index().sort_values("share", ascending=False)
    lake.write(regimes(labelled), "gold", "model_regimes")
    lake.write(exits(), "gold", "exit_summary")
    lake.write(bench, "gold", "model_benchmark")
    lake.write(pd.concat(curves, ignore_index=True), "gold", "model_curves")
    lake.write(imp, "gold", "model_importance")
    log.info("benchmark:\n%s", bench[["model", "auc", "pr_auc", "recall_top5pct", "brier"]].round(4))
    return bench
