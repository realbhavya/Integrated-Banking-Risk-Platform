"""CFPB consumer complaints (customer-harm signal), from a manually downloaded file.

The CFPB API/bulk endpoint can be geo-blocked, so this reads data/manual/complaints.csv.zip (or .csv)
from https://www.consumerfinance.gov/data-research/consumer-complaints/ when present, and skips
otherwise. The ~6 GB CSV is streamed in chunks and reduced to counts per company-quarter, which are
cached in bronze so later runs skip the parse.
"""
import logging
import zipfile

import pandas as pd

from .. import lake
from ..config import DATA
from . import names

log = logging.getLogger(__name__)
COLS = ["Date received", "Company", "Timely response?"]


def source():
    return next((p for p in (DATA / "manual" / "complaints.csv.zip", DATA / "manual" / "complaints.csv") if p.exists()), None)


def company_quarters(src, chunksize: int = 500_000) -> pd.DataFrame:
    # open the zip member as a stream: pandas' own zip handling decompresses all 6 GB into memory
    zf = zipfile.ZipFile(src) if str(src).endswith(".zip") else None
    with (zf.open(zf.namelist()[0]) if zf else open(src, "rb")) as fh:
        parts = []
        for ch in pd.read_csv(fh, usecols=COLS, dtype=str, chunksize=chunksize):
            ch["REPDTE"] = pd.to_datetime(ch["Date received"], format="%Y-%m-%d", errors="coerce") + pd.offsets.QuarterEnd(0)
            ch["untimely"] = ch["Timely response?"].eq("No")
            parts.append(ch.groupby(["Company", "REPDTE"]).agg(complaints=("Company", "size"), untimely=("untimely", "sum")))
    return pd.concat(parts).groupby(level=[0, 1]).sum().reset_index()


def ingest_complaints() -> pd.DataFrame | None:
    src = source()
    if src is None:
        log.info("no CFPB complaints file at %s; customer harm uses OCC actions only", DATA / "manual")
        return None
    cache = lake.path("bronze", "cfpb_company_q")
    if cache.exists() and cache.stat().st_mtime > src.stat().st_mtime:
        cq = lake.read("bronze", "cfpb_company_q")
    else:
        cq = company_quarters(src)
        lake.write(cq, "bronze", "cfpb_company_q")
    co = pd.Series(cq["Company"].unique())
    cert = pd.Series(names.match(co, lake.read("silver", "institutions")).values, index=co)
    cq["CERT"] = cq["Company"].map(cert)
    hit = cq.dropna(subset=["CERT"])
    log.info("CFPB: %d companies, %d matched to banks (%.0f%% of complaints)", len(co), cert.notna().sum(),
             100 * hit["complaints"].sum() / max(1, cq["complaints"].sum()))
    out = hit.groupby(["CERT", "REPDTE"], as_index=False)[["complaints", "untimely"]].sum().astype({"CERT": "int64"})
    lake.write(out, "silver", "complaints")
    return out
