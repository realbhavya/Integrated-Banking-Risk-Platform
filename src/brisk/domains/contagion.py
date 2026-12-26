"""Systemic / contagion risk: a bank knowledge graph and DebtRank distress propagation
(Battiston et al., 2012, Sci. Rep. 2:541).

W[i, j] = share of j's capital lost if i is fully distressed. Edge types:
  * cross_guarantee: banks under one holding company. FDIC cross-guarantee (12 USC 1815(e)) makes
    affiliates liable for FDIC losses on a failed sibling, assessed pro rata to capital:
    W = min(1, LGD x assets_i / sum of siblings' tier 1).
  * market_corr: listed banks whose 1-year daily return correlation > 0.6 (information channel),
    normalised so each bank's incoming weights sum to at most CORR_SCALE.
  * lookalike: 5 nearest banks on the 2023 run profile (uninsured share, unrealised losses,
    CRE concentration, securities share, liquidity, size): depositors run on look-alikes.
  Information-channel weights are scaled by min(1, assets_src / assets_dst).
Edge weights for the two information channels are assumptions (see CORR_SCALE, LOOK_SCALE).
"""
import networkx as nx
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.neighbors import NearestNeighbors

from .. import lake
from . import score

FDIC_LGD = 0.15     # FDIC loss on failed-bank assets (typical recent resolutions: 10-25%)
CORR_SCALE = 0.05
LOOK_SCALE = 0.03
LOOK_FEATURES = ["uninsured_ratio", "ul_to_t1", "cre_to_cap", "sec_ratio", "liquid_ratio", "log_assets"]
SPEC = {"vulnerability": True, "debtrank_impact": True}


def debtrank(W: sparse.csr_matrix, h0: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, float]:
    """Return final distress h and DebtRank R = sum(h*v) - sum(h0*v). Each node propagates once."""
    h = np.clip(h0.astype(float), 0, 1)
    distressed = h > 0
    inactive = np.zeros_like(distressed)
    WT = W.T.tocsr()
    while distressed.any():
        push = np.where(distressed, h, 0.0)
        h_new = np.minimum(1.0, h + WT @ push)
        inactive |= distressed
        distressed = (h_new > h) & ~inactive
        h = h_new
    return h, float(h @ v - np.clip(h0, 0, 1) @ v)


def build_edges(snap: pd.DataFrame, prices: pd.DataFrame | None) -> pd.DataFrame:
    idx = pd.Series(range(len(snap)), index=snap["CERT"].values)
    a = snap["assets"].to_numpy()
    t1 = snap["tier1"].to_numpy()
    edges = []
    # cross-guarantee among holding-company siblings
    for _, grp in snap.dropna(subset=["RSSDHCR"]).groupby("RSSDHCR"):
        if len(grp) < 2:
            continue
        ids = idx[grp["CERT"]].to_numpy()
        for i in ids:
            # FDIC loss on i is assessed across the affiliates pro rata to capital, so every
            # sibling loses the same fraction of its capital
            others = t1[ids[ids != i]].sum()
            for j in ids:
                if i != j and others > 0:
                    edges.append((i, j, "cross_guarantee", min(1.0, FDIC_LGD * a[i] / others)))
    # market correlation among listed banks
    if prices is not None and len(prices):
        px = prices.pivot_table(index="date", columns="CERT", values="close").sort_index()
        corr = np.log(px).diff().tail(250).corr(min_periods=200)
        for cj in corr.columns:
            src = [ci for ci in corr.columns if ci != cj and corr.loc[ci, cj] > 0.6 and ci in idx]
            if cj not in idx or not src:
                continue
            # normalise per receiving bank: losing all correlated peers costs at most CORR_SCALE of
            # capital, so the channel doesn't grow with how many tickers happen to be covered
            total = sum(corr.loc[ci, cj] for ci in src)
            j = idx[cj]
            for ci in src:
                i = idx[ci]
                edges.append((i, j, "market_corr", CORR_SCALE * corr.loc[ci, cj] / total * min(1.0, a[i] / a[j])))
    # look-alike run-profile neighbours
    x = snap[LOOK_FEATURES].fillna(snap[LOOK_FEATURES].median())
    x = ((x - x.mean()) / x.std()).clip(-5, 5).to_numpy()
    dist, nbr = NearestNeighbors(n_neighbors=6).fit(x).kneighbors(x)
    for i in range(len(snap)):
        for d, j in zip(dist[i, 1:], nbr[i, 1:]):
            # a small look-alike's distress moves a big bank less: scale by relative size
            edges.append((j, i, "lookalike", LOOK_SCALE / (1 + d) * min(1.0, a[j] / a[i])))
    return pd.DataFrame(edges, columns=["src", "dst", "type", "weight"])


def weight_matrix(edges: pd.DataFrame, n: int) -> sparse.csr_matrix:
    # parallel edges of different types add up (coo -> csr sums duplicates), capped at 1
    W = sparse.coo_matrix((edges["weight"], (edges["src"], edges["dst"])), shape=(n, n)).tocsr()
    W.data = np.minimum(W.data, 1.0)
    return W


def snapshot(repdte=None) -> pd.DataFrame:
    if repdte is None:
        repdte = lake.read("gold", "features", columns=["REPDTE"])["REPDTE"].max()
    g = lake.read("gold", "features", repdte=repdte)
    fin = lake.read("silver", "financials", columns=["CERT", "REPDTE", "RBCT1J"], repdte=repdte)
    inst = lake.read("silver", "institutions", columns=["CERT", "NAME", "STALP", "RSSDHCR", "NAMEHCR"])
    s = g.merge(fin, on=["CERT", "REPDTE"]).merge(inst, on="CERT", how="left")
    s = s[(s["assets"] > 0) & (s["RBCT1J"] > 0)].rename(columns={"RBCT1J": "tier1"})
    return s.reset_index(drop=True)


def build(repdte=None):
    snap = snapshot(repdte)
    prices = lake.read("silver", "prices") if lake.exists("silver", "prices") else None
    if prices is not None:
        prices = prices[prices["date"] <= snap["REPDTE"].iloc[0]]
    edges = build_edges(snap, prices)
    return snap, edges, weight_matrix(edges, len(snap))


def run() -> pd.DataFrame:
    snap, edges, W = build()
    v = snap["assets"].to_numpy() / snap["assets"].sum()
    impact = np.full(len(snap), np.nan)
    for i in np.flatnonzero(snap["assets"] > 1e6):  # banks > $1bn: single-bank default scenarios
        h0 = np.zeros(len(snap))
        h0[i] = 1.0
        impact[i] = debtrank(W, h0, v)[1]
    G = nx.from_pandas_edgelist(edges, "src", "dst", ["weight", "type"], create_using=nx.DiGraph)
    pr = nx.pagerank(G, weight="weight")
    out = snap[["CERT", "REPDTE", "peer_group", "NAME", "RSSDHCR"]].copy()
    out["debtrank_impact"] = impact
    out["vulnerability"] = np.asarray(W.sum(axis=0)).ravel()  # incoming weight
    out["degree"] = np.bincount(edges["src"], minlength=len(snap)) + np.bincount(edges["dst"], minlength=len(snap))
    out["pagerank"] = [pr.get(i, 0.0) for i in range(len(snap))]
    out["hc_siblings"] = out.groupby("RSSDHCR")["CERT"].transform("size").fillna(1).astype(int) - 1
    out["score"] = score(out, SPEC)
    edges = edges.assign(src_cert=snap["CERT"].to_numpy()[edges["src"]], dst_cert=snap["CERT"].to_numpy()[edges["dst"]])
    lake.write(edges[["src_cert", "dst_cert", "type", "weight"]], "gold", "graph_edges")
    lake.write(out.drop(columns=["peer_group", "NAME", "RSSDHCR"]), "gold", "risk_contagion")
    return out
