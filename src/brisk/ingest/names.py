"""Match organisation names from outside sources (breach notices, CFPB complaints, SEC filers) to FDIC banks.

Names are normalised (case, punctuation, legal suffixes) and matched exactly. A holding-company name
maps to its largest bank. Names shared by more than one bank ("FIRST NATIONAL BANK") are dropped
rather than guessed, so matches are few but reliable.
"""
import re

import pandas as pd

_PHRASES = re.compile(r"\b(NATIONAL ASSOCIATION|N A)\b")
_DROP = {"THE", "INC", "INCORPORATED", "CORP", "CORPORATION", "CO", "COMPANY", "LLC", "LTD", "FSB", "SSB",
         "HOLDING", "HOLDINGS", "GROUP", "BANCORPORATION", "BANCORP", "BCORP", "BANCSHARES", "BANKSHARES",
         "FINANCIAL", "FINL", "SERVICES", "AND", "DE"}


def norm(name) -> str:
    s = re.sub(r"[^A-Z0-9 ]", " ", str(name).upper().replace("&", " AND "))
    s = _PHRASES.sub(" ", re.sub(r"\s+", " ", s))
    return " ".join(t for t in s.split() if t not in _DROP)


def key_table(inst: pd.DataFrame) -> pd.Series:
    """normalised name -> CERT, unambiguous names only."""
    bank = pd.DataFrame({"key": inst["NAME"].map(norm), "CERT": inst["CERT"]})
    hc = (inst.dropna(subset=["NAMEHCR"]).sort_values(["ACTIVE", "ASSET"], ascending=False)
          .drop_duplicates("NAMEHCR"))
    t = pd.concat([bank, pd.DataFrame({"key": hc["NAMEHCR"].map(norm), "CERT": hc["CERT"]})]).drop_duplicates()
    t = t[t["key"].str.len() >= 4].merge(inst[["CERT", "ACTIVE"]], on="CERT")
    # a name shared with old, closed charters (e.g. "BANK OF AMERICA") goes to the one active bank
    t["n_active"] = t.groupby("key")["ACTIVE"].transform(lambda a: (a == 1).sum())
    t = t[(t.groupby("key")["CERT"].transform("nunique") == 1) | ((t["n_active"] == 1) & (t["ACTIVE"] == 1))]
    return t.drop_duplicates("key").set_index("key")["CERT"]


def match(names: pd.Series, inst: pd.DataFrame) -> pd.Series:
    """CERT for each name (Int64, NA when unmatched or ambiguous)."""
    return names.map(norm).map(key_table(inst)).astype("Int64")
