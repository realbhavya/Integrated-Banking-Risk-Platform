"""Peer groups = regulatory size band x business model (KMeans on loan-book mix)."""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from .. import lake
from ..features import LOAN_MIX

MIX = list(LOAN_MIX) + ["mix_other", "sec_ratio"]
NAMES = {"mix_res": "Residential", "mix_cld": "Construction", "mix_multi": "Multifamily",
         "mix_nonres": "CRE", "mix_farm": "Agricultural", "mix_ci": "Commercial",
         "mix_cons": "Consumer", "mix_other": "Diversified", "sec_ratio": "Securities-heavy"}
# $ thousands; FDIC/FFIEC size tiers
BANDS = [0, 1e5, 1e6, 1e7, 1e8, np.inf]
MIN_PEERS = 10
BAND_LABELS = ["<$100M", "$100M-1B", "$1-10B", "$10-100B", ">$100B"]


def assign(g: pd.DataFrame, k: int = 8, seed: int = 0) -> pd.DataFrame:
    g = g.copy()
    # a 4-quarter average of the loan mix, so one odd quarter does not move a bank to another peer group
    sm = g.sort_values(["CERT", "REPDTE"]).groupby("CERT")[MIX].transform(lambda s: s.rolling(4, min_periods=1).mean())
    x = sm.reindex(g.index).fillna(0).to_numpy()
    sample = x[np.random.default_rng(seed).choice(len(x), min(len(x), 100_000), replace=False)]
    km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(sample)
    # name each cluster by the mix component most above the overall average
    rel = km.cluster_centers_ - sample.mean(axis=0)
    names = [NAMES[MIX[i]] for i in rel.argmax(axis=1)]
    g["business_model"] = np.array(names)[km.predict(x)]
    g["size_band"] = pd.cut(g["assets"], BANDS, labels=BAND_LABELS).astype(str)
    # banks over $10B are compared by size only ($10-100B vs >$100B), never lumped with each other
    big = g["size_band"].isin([">$100B", "$10-100B"])
    g["peer_group"] = np.where(big, g["size_band"], g["size_band"] + " " + g["business_model"])
    # tiny groups give meaningless percentiles: fall back to the size band, or all $10B+ banks together
    n = g.groupby(["REPDTE", "peer_group"])["CERT"].transform("size")
    fallback = np.where(big, "$10B+", g["size_band"] + " Mixed")
    g["peer_group"] = np.where(n < MIN_PEERS, fallback, g["peer_group"])
    return g


def run() -> pd.DataFrame:
    g = assign(lake.read("gold", "features"))
    lake.write(g, "gold", "features")
    return g
