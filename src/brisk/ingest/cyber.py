"""Real cyber incidents at banks:
  * California AG data-breach notices (any organisation notifying California residents; banks included)
  * SEC 8-K Item 1.05 "material cybersecurity incident" filings (listed companies, since Dec 2023)
Organisations are matched to FDIC banks by normalised name (unambiguous names only) or, for SEC
filers, by ticker. Coverage is partial by nature: most of the ~4,500 banks never appear.
"""
import io
import logging
import re

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from .. import lake
from ..config import CA_AG_BREACHES, SEC_FTS, SEC_UA
from . import names

log = logging.getLogger(__name__)


def ca_ag() -> pd.DataFrame:
    r = requests.get(CA_AG_BREACHES, headers={"User-Agent": "Mozilla/5.0"}, timeout=120)
    r.raise_for_status()
    raw = pd.read_csv(io.StringIO(r.content.decode("utf-8-sig")), dtype=str)
    raw.columns = [re.sub(r"\s+", " ", c).strip() for c in raw.columns]
    return pd.DataFrame({
        "org": raw["Organization Name"],
        "date": pd.to_datetime(raw["Reported Date"], format="%m/%d/%Y", errors="coerce"),
        "breach_date": pd.to_datetime(raw["Date(s) of Breach (if known)"].str.split(",").str[0].str.strip(),
                                      format="%m/%d/%Y", errors="coerce"),
        "source": "ca_ag", "ticker": None})


def sec_8k_105() -> pd.DataFrame:
    rows, start = [], 0
    with requests.Session() as s:
        s.headers.update(SEC_UA)
        s.mount("https://", HTTPAdapter(max_retries=Retry(total=5, backoff_factor=2, status_forcelist=(429, 500, 502, 503, 504))))
        while True:
            r = s.get(SEC_FTS, params={"q": '"Item 1.05"', "forms": "8-K,8-K/A", "from": start}, timeout=120)
            r.raise_for_status()
            hits = r.json()["hits"]["hits"]
            for h in hits:
                src = h["_source"]
                if "1.05" not in (src.get("items") or []):
                    continue
                disp = src["display_names"][0]
                tk = re.search(r"\(([A-Z.\-]{1,6})(?:,[^)]*)?\)\s+\(CIK", disp)
                rows.append({"org": re.sub(r"\s*\(.*$", "", disp).replace("\\", " "), "date": pd.Timestamp(src["file_date"]),
                             "breach_date": pd.NaT, "source": "sec_8k_1.05", "ticker": tk.group(1) if tk else None})
            start += len(hits)
            if len(hits) < 100:
                break
    return pd.DataFrame(rows)


def _cached(name: str, fetch) -> pd.DataFrame:
    """Fetch a source and cache it in bronze; if the source is down, fall back to the last pull."""
    try:
        df = fetch()
        lake.write(df.astype({"ticker": "object"}), "bronze", f"cyber_{name}")
        return df
    except (requests.RequestException, KeyError, ValueError) as e:
        if not lake.exists("bronze", f"cyber_{name}"):
            raise
        log.warning("cyber source %s unavailable (%s); using the last cached pull", name, e)
        return lake.read("bronze", f"cyber_{name}")


def ingest_cyber() -> pd.DataFrame:
    inst = lake.read("silver", "institutions")
    ev = pd.concat([_cached("ca_ag", ca_ag), _cached("sec_8k", sec_8k_105)], ignore_index=True).dropna(subset=["date"])
    ev["CERT"] = names.match(ev["org"], inst)
    # a breach at a non-bank parent (retailer, insurer, service firm owning a small bank) is not a bank incident
    bankish = ev["org"].str.upper().str.contains(r"BANK|BANC|TRUST|SAVINGS|FINANCIAL|CAPITAL|CREDIT")
    ev.loc[~bankish, "CERT"] = pd.NA
    if lake.exists("silver", "ticker_map"):  # SEC filers: ticker is the more reliable key
        tmap = lake.read("silver", "ticker_map").set_index("ticker")["CERT"]
        ev["CERT"] = ev["CERT"].fillna(ev["ticker"].map(tmap).astype("Int64"))
    log.info("cyber events: %d notices, %d matched to %d banks", len(ev), ev["CERT"].notna().sum(), ev["CERT"].nunique())
    out = ev.dropna(subset=["CERT"]).drop_duplicates(["CERT", "date", "source"]).astype({"CERT": "int64"})
    lake.write(out[["CERT", "org", "date", "breach_date", "source"]], "silver", "cyber_events")
    return out
