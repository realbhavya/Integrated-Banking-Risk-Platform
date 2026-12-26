"""Physical climate data: bank branch footprints (FDIC Summary of Deposits), county hazard (FEMA National
Risk Index) and county disaster declarations (OpenFEMA, major disasters with a weather/climate cause)."""
import logging
from datetime import date

import pandas as pd
import requests

from .. import lake
from ..config import FEMA_DECLARATIONS, NRI_COUNTIES
from .fdic import _get_all

log = logging.getLogger(__name__)
# Major-disaster incident types with a weather or climate cause (COVID "Biological", terrorism etc. excluded)
CLIMATE_INCIDENTS = {"Hurricane", "Flood", "Severe Storm", "Severe Storm(s)", "Fire", "Tornado", "Typhoon",
                     "Coastal Storm", "Severe Ice Storm", "Winter Storm", "Snowstorm", "Drought",
                     "Mud/Landslide", "Tropical Storm", "Tropical Depression", "Freezing"}


def fips(x) -> pd.Series:
    return pd.to_numeric(x, errors="coerce").astype("Int64").astype(str).str.zfill(5)


def ingest_sod(since: int = 2010) -> pd.DataFrame:
    """Branch deposits by county, as of June 30 each year (one cached bronze file per year)."""
    for y in range(since, date.today().year + 1):
        if lake.exists("bronze", f"sod_{y}"):
            continue
        df = _get_all("sod", ["CERT", "YEAR", "STCNTYBR", "DEPSUMBR", "UNINUMBR"], f"YEAR:{y}", sort_by="UNINUMBR")
        if len(df):
            lake.write(df, "bronze", f"sod_{y}")
            log.info("SOD %d: %d branches", y, len(df))
    parts = [lake.read("bronze", f"sod_{y}") for y in range(since, date.today().year + 1) if lake.exists("bronze", f"sod_{y}")]
    sod = pd.concat(parts, ignore_index=True).drop_duplicates(["YEAR", "UNINUMBR"])
    out = pd.DataFrame({"CERT": pd.to_numeric(sod["CERT"]).astype("int64"), "year": pd.to_numeric(sod["YEAR"]).astype(int),
                        "fips": fips(sod["STCNTYBR"]), "dep": pd.to_numeric(sod["DEPSUMBR"], errors="coerce").fillna(0)})
    out = out.groupby(["CERT", "year", "fips"], as_index=False)["dep"].sum()
    lake.write(out, "silver", "sod")
    return out


def ingest_nri() -> pd.DataFrame:
    rows, offset = [], 0
    while True:
        r = requests.get(NRI_COUNTIES, params={"where": "1=1", "outFields": "STCOFIPS,EAL_VALB,BUILDVALUE,RISK_SCORE",
                                               "returnGeometry": "false", "f": "json", "resultOffset": offset,
                                               "resultRecordCount": 2000}, timeout=120)
        r.raise_for_status()
        feats = r.json()["features"]
        rows += [f["attributes"] for f in feats]
        offset += len(feats)
        if len(feats) < 2000:
            break
    nri = pd.DataFrame(rows).rename(columns={"STCOFIPS": "fips", "RISK_SCORE": "nri_score"})
    nri["eal_rate"] = nri["EAL_VALB"] / nri["BUILDVALUE"].where(nri["BUILDVALUE"] > 0)  # expected annual building loss / value
    nri = nri[["fips", "eal_rate", "nri_score"]]
    lake.write(nri, "silver", "nri")
    return nri


def ingest_disasters(since: str = "2000-01-01") -> pd.DataFrame:
    old = lake.read("silver", "disasters") if lake.exists("silver", "disasters") else None
    if old is not None:  # only declarations since the newest one we hold (30-day overlap for late additions)
        since = (old["date"].max() - pd.Timedelta(days=30)).strftime("%Y-%m-%d")
    rows, skip = [], 0
    with requests.Session() as s:
        while True:
            r = s.get(FEMA_DECLARATIONS, params={
                "$filter": f"declarationDate ge '{since}' and declarationType eq 'DR'",
                "$select": "disasterNumber,declarationDate,incidentType,fipsStateCode,fipsCountyCode",
                "$top": 10000, "$skip": skip, "$orderby": "id"}, timeout=180)
            r.raise_for_status()
            page = r.json()["DisasterDeclarationsSummaries"]
            rows += page
            skip += len(page)
            if len(page) < 10000:
                break
    if not rows and old is not None:
        return old
    d = pd.DataFrame(rows)
    d = d[d["incidentType"].isin(CLIMATE_INCIDENTS) & (d["fipsCountyCode"] != "000")]
    d = pd.DataFrame({"disaster": d["disasterNumber"], "date": pd.to_datetime(d["declarationDate"]).dt.tz_localize(None),
                      "type": d["incidentType"], "fips": d["fipsStateCode"].str.zfill(2) + d["fipsCountyCode"].str.zfill(3)})
    if old is not None:
        d = pd.concat([old, d], ignore_index=True)
    d = d.drop_duplicates(["disaster", "fips"], keep="last")
    lake.write(d, "silver", "disasters")
    log.info("disasters: %d county declarations, %d events", len(d), d["disaster"].nunique())
    return d


def run() -> None:
    ingest_sod()
    ingest_nri()
    ingest_disasters()
