"""FDIC BankFind API: quarterly call reports, institution attributes, failed-bank list."""
import io
import logging
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta

import pandas as pd
import pyarrow.parquet as pq
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from .. import lake
from ..config import FAILURE_FIELDS, FDIC_API, FDIC_FIELDS, INSTITUTION_FIELDS

log = logging.getLogger(__name__)
PAGE = 5_000


def _get_all(endpoint: str, fields: list[str], filters: str = "", sort_by: str = "CERT") -> pd.DataFrame:
    """Page through an endpoint as CSV (far lighter than JSON for 100+ wide rows)."""
    parts, offset = [], 0
    with requests.Session() as s:
        s.mount("https://", HTTPAdapter(max_retries=Retry(total=5, backoff_factor=2, status_forcelist=(429, 500, 502, 503, 504))))
        while True:
            r = s.get(
                f"{FDIC_API}/{endpoint}",
                params={"filters": filters, "fields": ",".join(fields), "limit": PAGE,
                        "offset": offset, "sort_by": sort_by, "sort_order": "ASC", "format": "csv"},
                timeout=300,
            )
            r.raise_for_status()
            page = pd.read_csv(io.StringIO(r.text), dtype=str) if r.text.strip() else pd.DataFrame()
            parts.append(page)
            offset += PAGE
            if len(page) < PAGE:
                break
    return pd.concat(parts, ignore_index=True).drop(columns=["ID"], errors="ignore")


def quarter_ends(since: int, until: date | None = None) -> list[str]:
    until = until or date.today()
    out = []
    for y in range(since, until.year + 1):
        for md in ("0331", "0630", "0930", "1231"):
            d = date(y, int(md[:2]), int(md[2:]))
            # call reports publish ~60 days after quarter end
            if (until - d).days > 60:
                out.append(f"{y}{md}")
    return out


def _fetch_quarter(repdte: str) -> pd.DataFrame:
    df = _get_all("financials", FDIC_FIELDS, f"REPDTE:{repdte}")
    log.info("financials %s: %d banks", repdte, len(df))
    return df


def _typed(df: pd.DataFrame) -> pd.DataFrame:
    # float32 keeps the 700k x 140 panel under ~0.5 GB; ratios don't need float64 precision
    out = df.drop(columns=["CERT", "REPDTE"]).apply(pd.to_numeric, errors="coerce").astype("float32")
    out.insert(0, "REPDTE", pd.to_datetime(df["REPDTE"].astype(str), format="%Y%m%d"))
    out.insert(0, "CERT", pd.to_numeric(df["CERT"]).astype("int64"))
    return out


def _filed(repdte: str) -> int:
    """How many banks FDIC has call reports for in this quarter so far (metadata only, one tiny request)."""
    r = requests.get(f"{FDIC_API}/financials", params={"filters": f"REPDTE:{repdte}", "limit": 1, "fields": "CERT"}, timeout=60)
    r.raise_for_status()
    return int(r.json()["meta"]["total"])


def _held(repdte: str) -> int:
    return pq.ParquetFile(lake.path("bronze", f"fin_{repdte}")).metadata.num_rows


def _all_quarters(since: int) -> list[str]:
    return quarter_ends(since, date.today() + timedelta(days=61))  # every quarter end up to today


def pending_quarters(since: int = 2001, complete: float = 0.97) -> list[str]:
    """Quarters we do not hold yet and that FDIC can serve. Quarters older than 60 days are assumed complete. Banks
    file over several weeks, so a younger quarter is fetched only once nearly as many banks have filed as in the
    previous quarter (otherwise a half-published quarter would be cached for good)."""
    held = [q for q in _all_quarters(since) if lake.exists("bronze", f"fin_{q}")]
    out = [q for q in quarter_ends(since) if q not in held]
    if not held:
        return out
    prev_count = _held(max(held))
    for q in _all_quarters(since):
        if q in held or q in out or q < max(held):
            continue
        try:
            n = _filed(q)
        except (requests.RequestException, KeyError, ValueError):
            break
        if n < complete * prev_count:
            break
        out.append(q)
        prev_count = n
    return sorted(out)


def ingest_financials(since: int = 2001, workers: int = 4) -> pd.DataFrame:
    """One bronze file per quarter (cached), merged into silver.financials. Only quarters we lack are fetched."""
    todo = pending_quarters(since)
    if not todo and lake.exists("silver", "financials"):
        return lake.read("silver", "financials", columns=["CERT", "REPDTE"])  # nothing new: keep the silver table as is
    with ThreadPoolExecutor(workers) as ex:
        for q, df in zip(todo, ex.map(_fetch_quarter, todo)):
            if len(df):
                lake.write(df, "bronze", f"fin_{q}")
    parts = [_typed(lake.read("bronze", f"fin_{q}")) for q in _all_quarters(since) if lake.exists("bronze", f"fin_{q}")]
    fin = pd.concat(parts, ignore_index=True)
    fin = fin.drop_duplicates(["CERT", "REPDTE"]).sort_values(["CERT", "REPDTE"], ignore_index=True)
    lake.write(fin, "silver", "financials")
    return fin


def ingest_institutions() -> pd.DataFrame:
    df = _get_all("institutions", INSTITUTION_FIELDS)
    df["CERT"] = df["CERT"].astype("int64")
    for c in ("RSSDHCR", "FED_RSSD", "CHARTER", "ACTIVE", "SPECGRP"):
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("Int64")
    df["ASSET"] = pd.to_numeric(df["ASSET"], errors="coerce")
    df.loc[df["RSSDHCR"] == 0, "RSSDHCR"] = pd.NA
    lake.write(df, "silver", "institutions")
    return df


def ingest_failures() -> pd.DataFrame:
    df = _get_all("failures", FAILURE_FIELDS, sort_by="FAILDATE")
    df["FAILDATE"] = pd.to_datetime(df["FAILDATE"], format="mixed")
    for c in ("COST", "QBFASSET"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["CERT"] = pd.to_numeric(df["CERT"], errors="coerce").astype("Int64")
    df = df.dropna(subset=["CERT"]).astype({"CERT": "int64"})
    lake.write(df, "silver", "failures")
    return df
