"""OCC enforcement actions (national banks and federal savings associations).

Keyed by OCC charter number, which maps to FDIC institutions.CHARTER where CHRTAGNT == 'OCC'.
If the live export is unavailable, drop the CSV from apps.occ.gov/EASearch at data/manual/occ_ea.csv.
"""
import io
import logging

import pandas as pd
import requests

from .. import lake
from ..config import DATA, OCC_EA_CSV

log = logging.getLogger(__name__)

# Severity weight per action type code (higher = more serious supervisory concern)
SEVERITY = {"PCA": 5, "C&D": 4, "CMP": 3, "FA": 2, "MOU": 1, "12C": 1}


def ingest_enforcement() -> pd.DataFrame:
    manual = DATA / "manual" / "occ_ea.csv"
    try:
        r = requests.get(OCC_EA_CSV, timeout=120)
        r.raise_for_status()
        raw = pd.read_csv(io.StringIO(r.content.decode("utf-8-sig")), dtype=str)
    except (requests.RequestException, pd.errors.ParserError) as e:
        if not manual.exists():
            raise RuntimeError(f"OCC export failed ({e}) and no {manual} fallback") from e
        log.warning("OCC export failed (%s); using %s", e, manual)
        raw = pd.read_csv(manual, dtype=str, encoding="utf-8-sig")
    lake.write(raw, "bronze", "occ_enforcement")

    # Bank-level actions only (individual/company actions have no charter number)
    df = raw[raw["CharterNumber"].notna() & raw["Individual"].isna()].copy()
    df["charter"] = pd.to_numeric(df["CharterNumber"], errors="coerce").astype("Int64")
    df["start"] = pd.to_datetime(df["StartDate"], format="%m/%d/%Y", errors="coerce")
    df["end"] = pd.to_datetime(df["TerminationDate"], format="%m/%d/%Y", errors="coerce")
    df["amount"] = pd.to_numeric(df["Amount"], errors="coerce").fillna(0.0)
    df["severity"] = df["TypeCode"].map(SEVERITY).fillna(1).astype(int)
    df["bsa_aml"] = df["SubjectMatters"].fillna("").str.contains("BSA|AML|OFAC", regex=True)
    out = df[["charter", "Institution", "TypeCode", "Type", "start", "end", "amount",
              "severity", "bsa_aml", "SubjectMatters"]].dropna(subset=["charter", "start"])
    lake.write(out, "silver", "enforcement")
    return out
