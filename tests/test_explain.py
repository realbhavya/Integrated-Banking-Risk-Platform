import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

from brisk import explain, insights, lake
from brisk.domains import DOMAINS
from brisk.glossary import METRICS

needs_gold = pytest.mark.skipif(not lake.exists("gold", "risk_summary"), reason="gold layer not built")


@needs_gold
@pytest.mark.parametrize("domain", DOMAINS)
def test_breakdown_points_equal_stored_score(domain):
    summ = lake.read("gold", "risk_summary", columns=["CERT", "REPDTE", "assets", f"{domain}_score"])
    row = summ[summ["REPDTE"] == summ["REPDTE"].max()].dropna().sort_values("assets").iloc[-1]
    bd = explain.domain_breakdown(int(row["CERT"]), domain)
    assert bd["points"].sum() == pytest.approx(row[f"{domain}_score"], abs=0.11)


def test_every_metric_has_a_definition():
    from brisk.features import EWS_FEATURES
    assert {m for d in DOMAINS for m in explain.spec(d)} | set(EWS_FEATURES) <= set(METRICS)


def test_treeshap_contributions_sum_to_raw_score():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(500, 4)), columns=list("abcd"))
    y = (X["a"] + 0.5 * rng.normal(size=500) > 0).astype(int)
    m = lgb.LGBMClassifier(n_estimators=30, verbose=-1).fit(X, y)
    ids = pd.DataFrame({"CERT": range(500), "REPDTE": pd.Timestamp("2026-09-30")})
    long = explain._contribs(m, X, ids, "t")
    raw = long.groupby("CERT")["contribution"].sum()
    assert np.allclose(1 / (1 + np.exp(-raw.to_numpy())), m.predict_proba(X)[:, 1], atol=1e-6)
    assert long.groupby("CERT").apply(lambda g: g.loc[g["contribution"].abs().idxmax(), "feature"]).eq("a").mean() > 0.5


def test_why_sentence_names_top_metrics_with_ordinals():
    bd = pd.DataFrame({"metric": ["npl_ratio", "roa"], "percentile": [92.0, 51.0], "above_neutral": [8.4, 0.2]})
    out = insights.why_sentence(bd)
    assert "NPL ratio (92nd percentile, +8.4 points)" in out and "Return" not in out
