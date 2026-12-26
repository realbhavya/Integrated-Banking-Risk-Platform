"""Eleven risk domains: the eight banking domains (credit, market, liquidity, capital, operational,
cyber, climate, model risk) plus interest-rate risk in the banking book, concentration and contagion. Each module's run() writes gold.risk_<domain> keyed by (CERT, REPDTE)
with raw metrics plus `score` (0-100, peer percentile, 100 = riskiest)."""
import pandas as pd

from ..features import peer_pct

DOMAINS = ["credit", "market", "liquidity", "irrbb", "capital", "concentration", "operational", "contagion",
           "cyber", "climate", "model_risk"]
MIN_COVERAGE = 0.5  # share of a domain's metrics a bank must report to get a score
POST_STRESS = ("model_risk",)  # reads stress sensitivity results, so it runs after the stress step


def score(df: pd.DataFrame, spec: dict[str, bool]) -> pd.Series:
    """Mean peer percentile over metrics. spec maps metric -> higher_is_riskier."""
    parts = [peer_pct(df, col, hi) for col, hi in spec.items() if col in df and df[col].notna().any()]
    p = pd.concat(parts, axis=1)
    # a bank missing most of a domain's metrics is "not scored", not scored on whatever is left
    return p.mean(axis=1).where(p.notna().mean(axis=1) >= MIN_COVERAGE).round(1)


def fe_ols(df: pd.DataFrame, y: str, xs: list[str], entity: str = "CERT", weight: str | None = None):
    """Within (fixed-effects) regression with entity-clustered SEs. With `weight` (e.g. loans) it is
    dollar-weighted, so big balance sheets drive the slopes as they drive system losses.
    Returns (statsmodels result, entity effects)."""
    import statsmodels.api as sm
    cols = [entity, y] + xs + ([weight] if weight else [])
    d = df[cols].dropna()
    d = d[d.groupby(entity)[y].transform("size") >= 8]
    w = d[weight].clip(lower=1e-9) if weight else pd.Series(1.0, index=d.index)
    wsum = w.groupby(d[entity]).transform("sum")
    means = d[[y] + xs].mul(w, axis=0).groupby(d[entity]).transform("sum").div(wsum, axis=0)
    res = sm.WLS(d[y] - means[y], d[xs] - means[xs], weights=w).fit(cov_type="cluster", cov_kwds={"groups": d[entity]})
    grp = means.groupby(d[entity]).first()
    alpha = grp[y] - grp[xs] @ res.params
    return res, alpha.rename("alpha")


def latest_only(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["REPDTE"] == df["REPDTE"].max()]
