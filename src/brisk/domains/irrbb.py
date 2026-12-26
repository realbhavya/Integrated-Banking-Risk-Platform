"""Interest-rate risk in the banking book (IRRBB).

EVE sensitivity under the six Basel IRRBB shocks (BCBS d368, USD calibration: parallel 200bp,
short 300bp, long 150bp) using call-report repricing/maturity buckets, plus 1-year NII gap
sensitivity and unrealised securities losses.

Assumptions (documented, simple, conservative):
  * Each bucket is a zero-coupon position at its midpoint: dPV = PV * (exp(-shock(t) * t) - 1).
  * Mortgage assets: prepayment caps effective tenor at 7y (5-15y bucket) and 9y (>15y bucket).
  * Non-maturity deposits: 60% reprice overnight, 40% behave as 3y core deposits.
"""
import numpy as np
import pandas as pd

from .. import lake
from . import score

MID = {"3LES": 0.125, "3T12": 0.625, "1T3": 2.0, "3T5": 4.0, "5T15": 10.0, "OV15": 20.0}
MTG_CAP = {"5T15": 7.0, "OV15": 9.0}
ASSET_GROUPS = {"LNRS": True, "LNOT": False, "SCNM": False, "SCPT": True}  # prefix -> mortgage?
CD_MID = {"3LES": 0.125, "3T12": 0.625, "1T3": 2.0, "OV3": 4.0}
FHLB = {"OTBFH1L": 0.5, "OTBFH1T3": 2.0, "OTBFH3T5": 4.0, "OTBFHOV5": 7.0}
NMD_SPLIT = ((0.6, 0.0), (0.4, 3.0))
SPEC = {"eve_worst_to_t1": False, "ul_to_t1": True, "nii_up200_to_nii": False, "sec_duration": True}


def shocks(t: np.ndarray) -> dict[str, np.ndarray]:
    s, l = 0.03 * np.exp(-t / 4), 0.015 * (1 - np.exp(-t / 4))
    return {"parallel_up": np.full_like(t, 0.02), "parallel_down": np.full_like(t, -0.02),
            "short_up": s, "short_down": -s,
            "steepener": -0.65 * s + 0.9 * l, "flattener": 0.8 * s - 0.6 * l}


def positions(fin: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray]:
    """Return (asset amounts, asset tenors, liability amounts, liability tenors); rows = fin rows."""
    a_cols, a_t = [], []
    for pre, mtg in ASSET_GROUPS.items():
        for b, t in MID.items():
            a_cols.append(pre + b)
            a_t.append(MTG_CAP.get(b, t) if mtg else t)
    A = fin[a_cols].fillna(0).copy()
    A["SCO3YLES"], A["SCOOV3Y"] = fin["SCO3YLES"].fillna(0), fin["SCOOV3Y"].fillna(0)
    a_t += [1.5, 6.0]
    A["CASH"] = fin["CHBALI"].fillna(0) + fin["FREPO"].fillna(0)
    a_t.append(0.0)

    L = pd.DataFrame(index=fin.index)
    l_t = []
    for b, t in CD_MID.items():
        L["CD" + b] = fin["CD" + b + "S"].fillna(0) + fin["CD" + b].fillna(0)
        l_t.append(t)
    for c, t in FHLB.items():
        L[c] = fin[c].fillna(0)
        l_t.append(t)
    nmd = (fin["DEP"] - fin["NTRTIME"].fillna(0)).clip(lower=0).fillna(0)
    for i, (w, t) in enumerate(NMD_SPLIT):
        L[f"NMD{i}"] = w * nmd
        l_t.append(t)
    return A, np.array(a_t), L, np.array(l_t)


def eve_changes(A, a_t, L, l_t) -> pd.DataFrame:
    out = {}
    for name in shocks(a_t):
        da = (A.to_numpy() * (np.exp(-shocks(a_t)[name] * a_t) - 1)).sum(axis=1)
        dl = (L.to_numpy() * (np.exp(-shocks(l_t)[name] * l_t) - 1)).sum(axis=1)
        out[f"eve_{name}"] = da - dl
    return pd.DataFrame(out, index=A.index)


def nii_gap_change(A, a_t, L, l_t, shock=0.02, nmd_beta=0.4) -> np.ndarray:
    """12-month NII change: repricing gap x shock x fraction of the year after repricing."""
    wa = np.clip(1 - a_t, 0, None)
    wl = np.clip(1 - l_t, 0, None)
    beta = np.array([nmd_beta if c.startswith("NMD") else 1.0 for c in L.columns])
    return (A.to_numpy() * wa).sum(axis=1) * shock - (L.to_numpy() * wl * beta).sum(axis=1) * shock


def securities_duration(fin: pd.DataFrame) -> pd.Series:
    A, a_t, _, _ = positions(fin)
    sec = [i for i, c in enumerate(A.columns) if c.startswith("SC")]
    amt = A.iloc[:, sec].to_numpy()
    tot = amt.sum(axis=1)
    return pd.Series(np.where(tot > 0, (amt * a_t[sec]).sum(axis=1) / np.where(tot > 0, tot, 1), np.nan), index=fin.index)


def mortgage_share(fin: pd.DataFrame) -> pd.Series:
    """Share of debt securities that are mortgage-backed (reprice with mortgage rates, not Treasuries)."""
    A, _, _, _ = positions(fin)
    sec = A.filter(regex="^SC")
    mtg = A.filter(regex="^SC(PT|O)").sum(axis=1)
    return (mtg / sec.sum(axis=1).where(sec.sum(axis=1) > 0)).fillna(0.5)


def calibrate_duration(fin: pd.DataFrame, macro: pd.DataFrame, d0="2021-12-31", d1="2022-12-31") -> float:
    """Scale on bucket-midpoint duration so predicted securities value changes match the actual
    change in unrealised losses over the 2022 rate shock (dollar-weighted, through the origin).
    Midpoint tenors overstate the duration of amortising / prepayable securities."""
    a = fin[fin["REPDTE"] == pd.Timestamp(d0)].set_index("CERT")
    b = fin[fin["REPDTE"] == pd.Timestamp(d1)].set_index("CERT")
    ul = lambda x: (x["SCAA"] - x["SCAF"]).fillna(0) + (x["SCHA"] - x["SCHF"]).fillna(0)
    actual = (ul(b) - ul(a)).dropna()
    m0, m1 = (macro.set_index("date").loc[pd.Timestamp(d)] for d in (d0, d1))
    mtg = mortgage_share(a.reset_index()).set_axis(a.index)
    dy = (mtg * (m1["mort"] - m0["mort"]) + (1 - mtg) * (m1["t5y"] - m0["t5y"]
          + 0.25 * ((m1["bbb"] - m1["t10y"]) - (m0["bbb"] - m0["t10y"])))) / 100
    pred = (securities_duration(a.reset_index()).set_axis(a.index).fillna(3.0) * dy * a["SC"].fillna(0)).reindex(actual.index)
    ok = pred.notna() & (pred > 0)
    return float(actual[ok].sum() / pred[ok].sum())


def compute(fin: pd.DataFrame) -> pd.DataFrame:
    A, a_t, L, l_t = positions(fin)
    out = pd.concat([fin[["CERT", "REPDTE"]], eve_changes(A, a_t, L, l_t)], axis=1)
    t1 = fin["RBCT1J"].where(fin["RBCT1J"] > 0)
    eve = out.filter(like="eve_")
    out["eve_worst"] = eve.min(axis=1)
    out["eve_worst_scenario"] = eve.idxmin(axis=1).str.replace("eve_", "")
    out["eve_worst_to_t1"] = out["eve_worst"] / t1
    out["eve_outlier"] = out["eve_worst_to_t1"] < -0.15   # Basel supervisory outlier test
    out["nii_up200"] = nii_gap_change(A, a_t, L, l_t)
    out["nii_up200_to_nii"] = out["nii_up200"] / (fin["NIMQ"] * 4).where(fin["NIMQ"] > 0)
    out["sec_duration"] = securities_duration(fin)
    return out


def run() -> pd.DataFrame:
    fin = lake.read("silver", "financials")
    g = lake.read("gold", "features", columns=["CERT", "REPDTE", "peer_group", "ul_to_t1", "unrealized_loss"])
    k = calibrate_duration(fin, lake.read("silver", "macro_history"))
    lake.write(pd.DataFrame({"param": ["duration_scale"], "value": [k]}), "gold", "irrbb_calibration")
    out = compute(fin).merge(g, on=["CERT", "REPDTE"], how="inner")
    out["score"] = score(out, SPEC)
    lake.write(out.drop(columns="peer_group"), "gold", "risk_irrbb")
    return out
