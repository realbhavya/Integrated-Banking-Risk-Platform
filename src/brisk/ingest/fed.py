"""Federal Reserve supervisory stress-test scenarios plus the matching historical macro file.

The Fed publishes history and scenarios with identical variable definitions, so satellite
models trained on the history can be driven directly by the scenarios.
"""
import io

import pandas as pd
import requests

from .. import lake
from ..config import FED_FILES, FED_SCENARIO_YEAR

RENAME = {
    "Real GDP growth": "gdp", "Nominal GDP growth": "ngdp", "Real disposable income growth": "rdi",
    "Nominal disposable income growth": "ndi", "Unemployment rate": "unemp", "CPI inflation rate": "cpi",
    "3-month Treasury rate": "t3m", "5-year Treasury yield": "t5y", "10-year Treasury yield": "t10y",
    "BBB corporate yield": "bbb", "Mortgage rate": "mort", "Prime rate": "prime",
    "Dow Jones Total Stock Market Index (Level)": "dow", "House Price Index (Level)": "hpi",
    "Commercial Real Estate Price Index (Level)": "crei", "Market Volatility Index (Level)": "vix",
}
FILES = {
    "historic": "Historic_Domestic",
    "baseline": "Supervisory_Baseline_Domestic",
    "severely_adverse": "Supervisory_Severely_Adverse_Domestic",
}


def _fetch(year: int, name: str) -> pd.DataFrame:
    # Fed changed file naming in 2026 ("2026_Final_X.csv"); older years use "YYYY-Table_nA_X.csv"
    r = requests.get(f"{FED_FILES}/{year}_Final_{name}.csv", timeout=60)
    r.raise_for_status()
    if not r.text.lstrip("\ufeff").startswith("Scenario Name"):
        raise ValueError(f"unexpected Fed file format for {name}")
    df = pd.read_csv(io.StringIO(r.text.lstrip("\ufeff"))).rename(columns=RENAME)
    df["date"] = pd.PeriodIndex(df["Date"].str.replace(" ", ""), freq="Q").to_timestamp(how="end").normalize()
    return df.drop(columns=["Date"]).rename(columns={"Scenario Name": "scenario"})


def add_derived(m: pd.DataFrame) -> pd.DataFrame:
    """Transformations used by the satellite models. Input must be one scenario sorted by date."""
    m = m.copy()
    m["unemp_d4"] = m["unemp"].diff(4)
    m["hpi_g4"] = m["hpi"].pct_change(4) * 100
    m["crei_g4"] = m["crei"].pct_change(4) * 100
    m["dow_g4"] = m["dow"].pct_change(4) * 100
    m["bbb_spread"] = m["bbb"] - m["t10y"]
    m["term_spread"] = m["t10y"] - m["t3m"]
    m["gdp_4q"] = m["gdp"].rolling(4).mean()
    return m


def ingest_scenarios(year: int = FED_SCENARIO_YEAR) -> pd.DataFrame:
    hist = _fetch(year, FILES["historic"]).assign(scenario="historic")
    lake.write(add_derived(hist), "silver", "macro_history")
    out = []
    for key in ("baseline", "severely_adverse"):
        sc = _fetch(year, FILES[key]).assign(scenario=key)
        # prepend the last 4 actual quarters so 4-quarter changes are defined from quarter 1
        joined = add_derived(pd.concat([hist.tail(4), sc], ignore_index=True))
        out.append(joined.iloc[4:].assign(scenario=key, horizon=range(1, len(sc) + 1)))
    scen = pd.concat(out, ignore_index=True)
    lake.write(scen, "silver", "macro_scenarios")
    return scen
