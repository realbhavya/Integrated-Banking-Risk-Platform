"""Daily equity prices for listed bank holding companies, mapped to their lead bank (FDIC CERT)."""
import logging

import pandas as pd
import yfinance as yf

from .. import lake
from ..config import TICKERS

log = logging.getLogger(__name__)


def map_tickers(inst: pd.DataFrame) -> pd.DataFrame:
    """Lead bank = largest active bank whose holding-company or own name matches the ticker."""
    active = inst[inst["ACTIVE"] == 1].assign(hc=inst["NAMEHCR"].fillna("").str.upper(), nm=inst["NAME"].str.upper())
    rows = []
    for tk, hc in TICKERS.items():
        # top-tier banks without a holding company (e.g. Zions) only match on their own name
        m = active[active["hc"].str.contains(hc, regex=False) | active["nm"].str.contains(hc, regex=False)]
        if m.empty:
            log.warning("no FDIC bank for %s (%s)", tk, hc)
            continue
        lead = m.sort_values("ASSET", ascending=False).iloc[0]
        rows.append({"ticker": tk, "CERT": int(lead["CERT"]), "RSSDHCR": lead["RSSDHCR"], "bank": lead["NAME"]})
    return pd.DataFrame(rows)


def ingest_prices(start: str = "2005-01-01") -> pd.DataFrame:
    tmap = map_tickers(lake.read("silver", "institutions"))
    lake.write(tmap, "silver", "ticker_map")
    old = lake.read("silver", "prices") if lake.exists("silver", "prices") else None
    if old is not None:  # only the days we lack (a 5-day overlap picks up late corrections)
        start = (old["date"].max() - pd.Timedelta(days=5)).strftime("%Y-%m-%d")
    px = yf.download(list(tmap["ticker"]), start=start, auto_adjust=True, progress=False, threads=False)["Close"]  # threaded mode races on yfinance's sqlite cache
    if len(px) == 0 and old is not None:
        return old
    long = px.stack().dropna().rename("close").reset_index()  # a dead ticker comes back as an all-NaN column
    long.columns = ["date", "ticker", "close"]
    long = long.merge(tmap[["ticker", "CERT"]], on="ticker")
    if old is not None:
        long = pd.concat([old[old["date"] < long["date"].min()] if len(long) else old, long], ignore_index=True) \
            .drop_duplicates(["date", "ticker"], keep="last").sort_values(["ticker", "date"], ignore_index=True)
    lake.write(long, "silver", "prices")
    log.info("prices: %d tickers, %d rows", long["ticker"].nunique(), len(long))
    return long
