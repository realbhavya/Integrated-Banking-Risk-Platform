"""Bank-quarter ratio engineering (CAMELS-style) and peer-relative scoring."""
import numpy as np
import pandas as pd

from . import lake

LOAN_MIX = {
    "mix_res": ["LNRERES"], "mix_cld": ["LNRECONS"], "mix_multi": ["LNREMULT"],
    "mix_nonres": ["LNRENRES"], "mix_farm": ["LNREAG", "LNAG"], "mix_ci": ["LNCI"], "mix_cons": ["LNCON"],
}

# Features the early-warning model and anomaly detector use
EWS_FEATURES = [
    "log_assets", "tce_ratio", "lev_ratio", "npl_ratio", "nco_rate", "alll_ratio", "texas_ratio",
    "pd30_ratio", "roa", "nim", "eff_ratio", "liquid_ratio", "uninsured_ratio", "brokered_ratio",
    "ldr", "wholesale_ratio", "sec_ratio", "ul_to_t1", "cre_to_cap", "cld_to_cap", "loan_hhi",
    "asset_growth", "loan_growth", "ore_ratio",
]


def div(a, b):
    return a / b.where(b != 0)


def build(fin: pd.DataFrame) -> pd.DataFrame:
    f = fin
    g = pd.DataFrame({"CERT": f["CERT"], "REPDTE": f["REPDTE"]})
    loans = f["LNLSGR"]
    t1_alll = f["RBCT1J"].fillna(f["EQ"] - f["INTAN"]) + f["LNLSRES"].fillna(0)

    g["assets"] = f["ASSET"]
    g["loans"] = loans
    g["log_assets"] = np.log(f["ASSET"].clip(lower=1))
    # Capital
    g["cet1_ratio"] = f["IDT1CER"] / 100
    g["lev_ratio"] = f["RBC1AAJ"] / 100
    g["t1_rbc_ratio"] = f["RBC1RWAJ"] / 100
    g["tce_ratio"] = div(f["EQ"] - f["INTAN"].fillna(0), f["ASSET"] - f["INTAN"].fillna(0))
    # Asset quality
    g["npl_ratio"] = div(f["NCLNLS"], loans)
    g["nco_rate"] = div(f["NTLNLSQ"] * 4, loans)          # annualised quarterly NCO
    g["alll_ratio"] = div(f["LNLSRES"], loans)
    g["alll_coverage"] = div(f["LNLSRES"], f["NCLNLS"])
    g["texas_ratio"] = div(f["NCLNLS"] + f["ORE"].fillna(0), f["EQ"] - f["INTAN"].fillna(0) + f["LNLSRES"].fillna(0))
    g["pd30_ratio"] = div(f["P3ASSET"], f["ASSET"])
    g["ore_ratio"] = div(f["ORE"], f["ASSET"])
    # Earnings
    g["roa"] = div(f["NETINCQ"] * 4, f["ASSET"])
    g["nim"] = div(f["NIMQ"] * 4, f["ERNAST"])
    g["eff_ratio"] = div(f["NONIXQ"], f["NIMQ"] + f["NONIIQ"])
    g["ppnr_rate"] = div((f["NIMQ"] + f["NONIIQ"] - f["NONIXQ"]) * 4, f["ASSET"])
    # Liquidity / funding
    liquid = f["CHBAL"].fillna(0) + f["FREPO"].fillna(0) + f["SC"].fillna(0) - f["SCPLEDGE"].fillna(0)
    g["liquid_ratio"] = div(liquid, f["ASSET"])
    g["uninsured_ratio"] = div(f["DEPUNINS"], f["DEP"])
    g["brokered_ratio"] = div(f["BRO"], f["DEP"])
    g["ldr"] = div(f["LNLSNET"], f["DEP"])
    g["wholesale_ratio"] = div(f["OTHBRF"].fillna(0) + f["FFPUR"].fillna(0), f["ASSET"])
    g["core_dep_ratio"] = div(f["COREDEP"], f["ASSET"])
    # Interest-rate / securities
    g["sec_ratio"] = div(f["SC"], f["ASSET"])
    g["unrealized_loss"] = (f["SCAA"] - f["SCAF"]).fillna(0) + (f["SCHA"] - f["SCHF"]).fillna(0)
    g["ul_to_t1"] = div(g["unrealized_loss"], f["RBCT1J"])
    # Concentration
    g["cre_to_cap"] = div(f["LNRECONS"].fillna(0) + f["LNREMULT"].fillna(0) + f["LNRENROT"].fillna(0), t1_alll)
    g["cld_to_cap"] = div(f["LNRECONS"], t1_alll)
    for k, cols in LOAN_MIX.items():
        g[k] = div(f[cols].fillna(0).sum(axis=1), loans).clip(0, 1)
    g["mix_other"] = (1 - g[list(LOAN_MIX)].sum(axis=1)).clip(0, 1)
    shares = g[list(LOAN_MIX) + ["mix_other"]]
    g["loan_hhi"] = (shares ** 2).sum(axis=1).where(loans > 0)

    # Growth vs one year earlier (by date, robust to missing quarters)
    prev = fin[["CERT", "REPDTE", "ASSET", "LNLSGR", "RBCT1J"]].copy()
    prev["REPDTE"] = prev["REPDTE"] + pd.DateOffset(years=1) + pd.offsets.MonthEnd(0)
    g = g.merge(prev.rename(columns={"ASSET": "a_prev", "LNLSGR": "l_prev", "RBCT1J": "t1_prev"}),
                on=["CERT", "REPDTE"], how="left")
    g["asset_growth"] = div(g["assets"], g["a_prev"]) - 1
    g["loan_growth"] = div(g["loans"], g["l_prev"]) - 1
    g = g.drop(columns=["a_prev", "l_prev", "t1_prev"])
    # 4-quarter average NCO: smoother persistence term for the credit satellite model
    g = g.sort_values(["CERT", "REPDTE"])
    g["nco_4q"] = g.groupby("CERT")["nco_rate"].transform(lambda s: s.rolling(4, min_periods=2).mean())
    return g.replace([np.inf, -np.inf], np.nan)


def add_failure_label(g: pd.DataFrame, failures: pd.DataFrame, horizon_days: int = 365) -> pd.DataFrame:
    fd = failures.groupby("CERT")["FAILDATE"].max()
    g = g.copy()
    g["faildate"] = g["CERT"].map(fd)
    days = (g["faildate"] - g["REPDTE"]).dt.days
    g["fail_next_4q"] = ((days > 0) & (days <= horizon_days)).astype(int)
    return g


def peer_pct(df: pd.DataFrame, col: str, higher_is_riskier: bool = True) -> pd.Series:
    """Percentile (0-100) of a metric within (quarter, peer group). 100 = riskiest."""
    pct = df.groupby(["REPDTE", "peer_group"])[col].rank(pct=True) * 100
    return pct if higher_is_riskier else 100 - pct


def run() -> pd.DataFrame:
    fin = lake.read("silver", "financials")
    g = add_failure_label(build(fin), lake.read("silver", "failures"))
    lake.write(g, "gold", "features")
    return g
