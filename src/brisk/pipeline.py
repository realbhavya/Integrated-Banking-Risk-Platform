"""Pipeline steps in dependency order, plus the cross-domain risk summary."""
import importlib
import logging

import numpy as np
import pandas as pd

from .models import validation
from . import explain, features, ingest, lake
from .domains import DOMAINS, POST_STRESS
from .models import anomaly, changepoint, early_warning, forecast, peers
from .stress import engine

log = logging.getLogger(__name__)
WATCH_LIFT, ELEVATED_LIFT = 3.0, 8.0   # failure rate vs overall rate that defines the bands


def build() -> None:
    features.run()
    peers.run()


def train() -> None:
    early_warning.run()
    anomaly.run()
    forecast.run()
    changepoint.run()
    # operational before stress (BI); model risk waits for the stress sensitivity results
    for d in DOMAINS:
        if d not in POST_STRESS:
            log.info("domain %s", d)
            importlib.import_module(f"brisk.domains.{d}").run()
    summary()
    explain.run()
    validation.run()


def summary() -> pd.DataFrame:
    """One row per bank-quarter: domain scores, composite, failure PD, anomaly percentile."""
    base = lake.read("gold", "features", columns=["CERT", "REPDTE", "assets", "peer_group", "business_model", "size_band"])
    doms = [d for d in DOMAINS if lake.exists("gold", f"risk_{d}")]
    for d in doms:
        base = base.merge(lake.read("gold", f"risk_{d}", columns=["CERT", "REPDTE", "score"])
                          .rename(columns={"score": f"{d}_score"}), on=["CERT", "REPDTE"], how="left")
    base = base.merge(lake.read("gold", "ews_scores", columns=["CERT", "REPDTE", "pd_4q", "in_sample"]), on=["CERT", "REPDTE"], how="left")
    base = base.merge(lake.read("gold", "anomaly", columns=["CERT", "REPDTE", "anomaly_pctile", "anomaly_drivers"]),
                      on=["CERT", "REPDTE"], how="left")
    inst = lake.read("silver", "institutions", columns=["CERT", "NAME", "CITY", "STALP", "NAMEHCR"])
    base = base.merge(inst, on="CERT", how="left")
    # model risk measures trust in the platform's numbers, not the bank's riskiness: not in the composite
    scores = [f"{d}_score" for d in doms if d != "model_risk"]
    base["composite_score"] = base[scores].mean(axis=1).round(1)
    lake.write(base, "gold", "risk_summary")
    composite_bands(base)
    return base


def composite_bands(base: pd.DataFrame) -> pd.DataFrame:
    """Calibrate 'watch' and 'elevated' on history: the lowest composite score from which the next-4-quarter
    failure rate is at least WATCH_LIFT / ELEVATED_LIFT times the overall rate (mean of percentiles is
    compressed toward 50, so a fixed 75 is never reached)."""
    from sklearn.metrics import roc_auc_score
    f = lake.read("gold", "features", columns=["CERT", "REPDTE", "fail_next_4q"])
    m = base[["CERT", "REPDTE", "composite_score"]].merge(f, on=["CERT", "REPDTE"])
    m = m[m["REPDTE"] <= m["REPDTE"].max() - pd.DateOffset(years=1)].dropna(subset=["composite_score"])
    rate = m["fail_next_4q"].mean()

    def threshold(lift):
        for t in np.arange(40, 90, 0.5):
            x = m[m["composite_score"] >= t]
            if len(x) >= 500 and x["fail_next_4q"].mean() >= lift * rate:
                return float(t), float(x["fail_next_4q"].mean() / rate)
        return np.nan, np.nan

    (w, wl), (e, el) = threshold(WATCH_LIFT), threshold(ELEVATED_LIFT)
    latest = base[base["REPDTE"] == base["REPDTE"].max()]["composite_score"]
    out = pd.DataFrame([{"watch": w, "elevated": e, "watch_lift": wl, "elevated_lift": el, "base_rate": rate,
                         "composite_auc": roc_auc_score(m["fail_next_4q"], m["composite_score"]), "observations": len(m),
                         "share_watch_now": float((latest >= w).mean()), "share_elevated_now": float((latest >= e).mean())}])
    lake.write(out, "gold", "composite_bands")
    return out


def stress() -> pd.DataFrame:
    system = engine.run()
    engine.sensitivity()
    for d in POST_STRESS:
        importlib.import_module(f"brisk.domains.{d}").run()
    summary()
    from .graph import knowledge
    knowledge.run()
    return system


def run_all(since: int = 2001) -> None:
    ingest.run_all(since)
    build()
    train()
    stress()
