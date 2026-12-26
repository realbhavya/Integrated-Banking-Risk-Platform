"""Cross-risk knowledge graph: how shocks travel from drivers through bank risk states to outcomes.

Layers (gold.kg_nodes / gold.kg_edges):
  causal   factor:* / event:*  ->  state:*  ->  outcome:*   weights are fitted coefficients or the
           calibrated engine assumptions they come from (the `evidence` column names the source)
  bank     bank -> holding company, bank -> county (deposit share), bank -> bank (contagion edges),
           bank -> risk state / event type (the bank's exposure), incident -> bank, disaster -> county

explain(cert, scenario) answers "how would this shock reach this bank": the bank's stressed loss split
into shock -> channel -> outcome paths that sum exactly to the engine's total, plus the evidence
(incidents, enforcement, disasters in its footprint, the banks it would catch contagion from).
"""
import logging

import numpy as np
import pandas as pd

from .. import lake

log = logging.getLogger(__name__)

NODES = {
    "factor:unemp": "Unemployment", "factor:hpi": "House prices", "factor:crei": "CRE prices",
    "factor:bbb_spread": "Credit spreads", "factor:rates": "Interest rates", "factor:vix": "Market panic (VIX)",
    "factor:equity": "Equity prices",
    "event:cyber_incident": "Cyber incident", "event:disaster": "Climate disaster", "event:enforcement": "Enforcement action",
    "state:asset_quality": "Asset quality", "state:unrealised_losses": "Unrealised securities losses",
    "state:deposit_pressure": "Deposit pressure", "state:capital": "Capital",
    "outcome:credit_loss": "Credit losses", "outcome:capital_depletion": "Capital depletion",
    "outcome:liquidity_stress": "Liquidity stress", "outcome:customer_harm": "Customer harm",
    "outcome:regulatory_exposure": "Regulatory exposure",
}

# loss column -> path through the causal layer (labels), used by explain()
CHANNELS = {
    "credit_loss": ["factor:unemp|factor:hpi|factor:crei|factor:bbb_spread", "state:asset_quality", "outcome:credit_loss", "outcome:capital_depletion"],
    "climate_loss": ["event:disaster", "state:asset_quality", "outcome:credit_loss", "outcome:capital_depletion"],
    "market_loss": ["factor:rates|factor:equity", "state:unrealised_losses", "outcome:capital_depletion"],
    "op_loss": ["factor:vix", "Operational losses", "outcome:capital_depletion"],
    "cyber_loss": ["event:cyber_incident", "Incident cost", "outcome:capital_depletion"],
    "realised_sec_loss": ["state:deposit_pressure", "outcome:liquidity_stress", "Securities sold at a loss", "outcome:capital_depletion"],
    "fire_sale_loss": ["state:deposit_pressure", "outcome:liquidity_stress", "Fire-sale price impact", "outcome:capital_depletion"],
    "loan_sale_loss": ["state:deposit_pressure", "outcome:liquidity_stress", "Emergency loan sales", "outcome:capital_depletion"],
    "contagion_loss": ["Distress at linked banks", "Contagion (DebtRank)", "outcome:capital_depletion"],
}


def label(node: str) -> str:
    return " / ".join(NODES.get(n, n) for n in node.split("|"))


def causal_edges() -> pd.DataFrame:
    sat = lake.read("gold", "sat_coefs").set_index(["model", "term"])["coef"]
    run = lake.read("gold", "run_model").set_index("term")["coef"]
    k = lake.read("gold", "irrbb_calibration").set_index("param")["value"]["duration_scale"]
    clim = lake.read("gold", "climate_model").set_index(["model", "term"])
    cy = lake.read("gold", "cyber_event_study").set_index("metric")
    from ..stress.engine import Params
    P = Params()
    c = lambda m, t: f"coef {clim.loc[(m, t), 'coef']:.4g} (t={clim.loc[(m, t), 't']:.1f})"
    dep_ev = cy.loc["abnormal_dep_growth_2q"]
    E = [
        ("factor:unemp", "state:asset_quality", sat[("nco", "unemp")] + sat[("nco", "cons_x_unemp")], "credit satellite: unemp + consumer-mix x unemp"),
        ("factor:hpi", "state:asset_quality", sat[("nco", "hpi_g4")], "credit satellite: house-price growth"),
        ("factor:crei", "state:asset_quality", sat[("nco", "crei_g4")] + sat[("nco", "cre_x_crei")], "credit satellite: CRE prices + CRE-mix x CRE prices"),
        ("factor:bbb_spread", "state:asset_quality", sat[("nco", "bbb_spread")], "credit satellite: BBB spread"),
        ("factor:rates", "state:unrealised_losses", k, "duration scale calibrated on the 2022 rate shock"),
        ("factor:vix", "state:deposit_pressure", 1 / (P.panic_vix[1] - P.panic_vix[0]), f"run intensity ramps over VIX {P.panic_vix}"),
        ("factor:equity", "outcome:capital_depletion", P.trading_equity_beta, "trading-book equity beta (assumption)"),
        ("state:unrealised_losses", "state:deposit_pressure", run["unins_x_ul"], "2023 run model: uninsured share x unrealised loss / capital"),
        ("event:disaster", "state:asset_quality", clim.loc[("nco", "dis_4q"), "coef"], f"climate FE regression, NCO: {c('nco', 'dis_4q')}"),
        ("event:disaster", "state:deposit_pressure", -clim.loc[("deposits", "dis_q"), "coef"], f"climate FE regression, deposit growth: {c('deposits', 'dis_q')}"),
        ("event:cyber_incident", "state:deposit_pressure", -dep_ev["mean"], f"event study, abnormal deposit growth {dep_ev['mean']:.3f} (se {dep_ev['se']:.3f}, n={int(dep_ev['n'])})"),
        ("event:cyber_incident", "outcome:capital_depletion", P.cyber_loss_bi, "direct incident cost / business indicator (assumption)"),
        ("event:enforcement", "outcome:customer_harm", 1.0, "OCC restitution and consumer-law actions"),
        ("event:enforcement", "outcome:regulatory_exposure", 1.0, "regulatory-exposure model (OCC labels)"),
        ("state:asset_quality", "outcome:credit_loss", 1.0, "provisioning: reserve = next 4 quarters of NCO"),
        ("outcome:credit_loss", "outcome:capital_depletion", 1 - 0.21, "after-tax loss hits CET1"),
        ("state:deposit_pressure", "outcome:liquidity_stress", 1.0, "outflow funded by cash, sales, borrowing, loan sales"),
        ("outcome:liquidity_stress", "outcome:capital_depletion", P.loan_haircut, "realised losses, fire-sale impact, loan haircut"),
        ("outcome:capital_depletion", "state:deposit_pressure", P.undercap_run, "undercapitalised banks lose this share of uninsured deposits"),
        ("outcome:capital_depletion", "outcome:regulatory_exposure", 1.0, "CET1 below minimum triggers prompt corrective action"),
        ("outcome:liquidity_stress", "outcome:customer_harm", 1.0, "depositors at banks that fail or freeze"),
        ("outcome:customer_harm", "outcome:regulatory_exposure", 1.0, "consumer harm drives enforcement (regulatory model input)"),
        ("state:capital", "outcome:capital_depletion", 1.0, "capital absorbs losses"),
    ]
    return pd.DataFrame(E, columns=["src", "dst", "weight", "evidence"]).assign(rel="causes", layer="causal")


def bank_layer(repdte) -> tuple[pd.DataFrame, pd.DataFrame]:
    s = lake.read("gold", "risk_summary", repdte=repdte)
    inst = lake.read("silver", "institutions", columns=["CERT", "RSSDHCR", "NAMEHCR"])
    s = s.merge(inst[["CERT", "RSSDHCR"]], on="CERT", how="left")
    bank = "bank:" + s["CERT"].astype(str)
    nodes = [pd.DataFrame({"id": bank, "type": "bank", "label": s["NAME"]})]
    hc = s.dropna(subset=["RSSDHCR"])
    nodes.append(pd.DataFrame({"id": "hc:" + hc["RSSDHCR"].astype(str), "type": "holding_company",
                               "label": hc["NAMEHCR"]}).drop_duplicates("id"))
    edges = [pd.DataFrame({"src": "bank:" + hc["CERT"].astype(str), "dst": "hc:" + hc["RSSDHCR"].astype(str),
                           "rel": "owned_by", "weight": 1.0, "evidence": "FDIC RSSDHCR"})]

    sod = lake.read("silver", "sod")
    fp = sod[(sod["year"] == sod["year"].max()) & sod["CERT"].isin(s["CERT"])]
    fp = fp.assign(share=fp["dep"] / fp.groupby("CERT")["dep"].transform("sum"))
    edges.append(pd.DataFrame({"src": "bank:" + fp["CERT"].astype(str), "dst": "county:" + fp["fips"], "rel": "takes_deposits_in",
                               "weight": fp["share"], "evidence": f"FDIC Summary of Deposits {sod['year'].max()}"}))
    nodes.append(pd.DataFrame({"id": "county:" + fp["fips"].unique(), "type": "county", "label": fp["fips"].unique()}))

    ge = lake.read("gold", "graph_edges")
    edges.append(pd.DataFrame({"src": "bank:" + ge["src_cert"].astype(str), "dst": "bank:" + ge["dst_cert"].astype(str),
                               "rel": ge["type"], "weight": ge["weight"], "evidence": "contagion graph"}))

    feats = lake.read("gold", "features", columns=["CERT", "REPDTE", "uninsured_ratio", "ul_to_t1", "cre_to_cap"], repdte=repdte)
    clim = lake.read("gold", "risk_climate", columns=["CERT", "REPDTE", "top_risk_share"], repdte=repdte)
    cyb = lake.read("gold", "risk_cyber", columns=["CERT", "REPDTE", "score"], repdte=repdte)
    x = feats.merge(clim, on=["CERT", "REPDTE"], how="left").merge(cyb, on=["CERT", "REPDTE"], how="left")
    for col, node, ev in (("uninsured_ratio", "state:deposit_pressure", "uninsured deposit share"),
                          ("ul_to_t1", "state:unrealised_losses", "unrealised loss / Tier 1"),
                          ("cre_to_cap", "state:asset_quality", "CRE / (Tier 1 + ALLL)"),
                          ("top_risk_share", "event:disaster", "deposits in top-decile NRI counties"),
                          ("score", "event:cyber_incident", "cyber risk score / 100")):
        v = x[["CERT", col]].dropna()
        w = v[col] / 100 if col == "score" else v[col]
        edges.append(pd.DataFrame({"src": "bank:" + v["CERT"].astype(str), "dst": node, "rel": "exposed_to",
                                   "weight": w.astype(float), "evidence": ev}))

    ev = lake.read("silver", "cyber_events")
    ev = ev[ev["CERT"].isin(s["CERT"])]
    iid = "cyber:" + ev["CERT"].astype(str) + ":" + ev["date"].dt.strftime("%Y-%m-%d")
    nodes.append(pd.DataFrame({"id": iid, "type": "cyber_incident", "label": ev["org"] + " (" + ev["source"] + ")"}).drop_duplicates("id"))
    edges += [pd.DataFrame({"src": iid, "dst": "bank:" + ev["CERT"].astype(str), "rel": "struck", "weight": 1.0, "evidence": ev["source"]}),
              pd.DataFrame({"src": iid, "dst": "event:cyber_incident", "rel": "instance_of", "weight": 1.0, "evidence": ev["source"]})]

    dis = lake.read("silver", "disasters")
    dis = dis[(dis["date"] > pd.Timestamp(repdte) - pd.DateOffset(years=3)) & dis["fips"].isin(fp["fips"])]
    did = "disaster:" + dis["disaster"].astype(str)
    nodes.append(pd.DataFrame({"id": did, "type": "disaster", "label": dis["type"] + " " + dis["date"].dt.strftime("%Y-%m")}).drop_duplicates("id"))
    edges += [pd.DataFrame({"src": did, "dst": "county:" + dis["fips"], "rel": "struck", "weight": 1.0, "evidence": "OpenFEMA"}),
              pd.DataFrame({"src": did.drop_duplicates(), "dst": "event:disaster", "rel": "instance_of", "weight": 1.0, "evidence": "OpenFEMA"})]
    return pd.concat(nodes, ignore_index=True), pd.concat(edges, ignore_index=True)


def run() -> tuple[pd.DataFrame, pd.DataFrame]:
    repdte = lake.read("gold", "risk_summary", columns=["REPDTE"])["REPDTE"].max()
    causal = causal_edges()
    bn, be = bank_layer(repdte)
    nodes = pd.concat([pd.DataFrame({"id": list(NODES), "type": [k.split(":")[0] for k in NODES], "label": list(NODES.values())}), bn],
                      ignore_index=True).drop_duplicates("id")
    edges = pd.concat([causal, be.assign(layer="bank")], ignore_index=True)
    edges["weight"] = edges["weight"].astype(float)
    lake.write(nodes, "gold", "kg_nodes")
    lake.write(edges.assign(as_of=repdte), "gold", "kg_edges")
    log.info("knowledge graph: %d nodes, %d edges (%d causal)", len(nodes), len(edges), len(causal))
    return nodes, edges


def channel_paths(paths: pd.DataFrame) -> list[dict]:
    """One bank's stress paths -> loss by channel along its causal path. Losses are clipped at zero
    per quarter exactly as stress.engine.summarise does, so the channels sum to total_loss."""
    out = []
    for col, path in CHANNELS.items():
        if col not in paths:
            continue
        loss = float(paths[col].clip(lower=0).sum())
        if loss > 0:
            out.append({"channel": col, "path": [label(n) for n in path], "loss": loss})
    return sorted(out, key=lambda d: -d["loss"])


def explain(cert: int, scenario: str = "severely_adverse") -> dict:
    flt = [("CERT", "==", int(cert)), ("scenario", "==", scenario)]
    paths = pd.read_parquet(lake.path("gold", "stress_paths"), filters=flt)
    summ = pd.read_parquet(lake.path("gold", "stress_summary"), filters=flt)
    if summ.empty:
        return {}
    r = summ.iloc[0]
    edges = lake.read("gold", "kg_edges")
    src = edges[(edges["dst"] == f"bank:{cert}") & (edges["layer"] == "bank") & edges["src"].str.startswith("bank:")]
    src = src.groupby("src")["weight"].sum().sort_values(ascending=False).head(5)
    nodes = lake.read("gold", "kg_nodes").set_index("id")["label"]
    mine = edges[edges["src"] == f"bank:{cert}"]
    footprint = mine.loc[mine["rel"] == "takes_deposits_in", "dst"]
    hits = edges[(edges["rel"] == "struck") & edges["dst"].isin(footprint)]["src"].unique()
    incidents = edges[(edges["rel"] == "struck") & (edges["dst"] == f"bank:{cert}")]["src"]
    channels = channel_paths(paths)
    return {
        "cert": int(cert), "scenario": scenario,
        "total_loss": float(r["total_loss"]), "standalone_sum": float(r["standalone_sum"]),
        "compounding": float(r["total_loss"] - r["standalone_sum"]),
        "multiplier": None if pd.isna(r["multiplier"]) else float(r["multiplier"]),
        "channels": channels,
        "outcomes": {"min_cet1_ratio": float(r["min_cet1_ratio"]),
                     "breach_quarter": None if pd.isna(r["breach_quarter"]) else int(r["breach_quarter"]),
                     "regulatory_exposure": None if pd.isna(r.get("reg_exposure")) else float(r["reg_exposure"]),
                     "customer_deposits_affected": float(r.get("customer_deposits_affected", 0.0) or 0.0)},
        "exposures": {e.dst: float(e.weight) for e in mine[mine["rel"] == "exposed_to"].itertuples()},
        "contagion_sources": [{"bank": nodes.get(k, k), "weight": float(v)} for k, v in src.items()],
        "cyber_incidents": [nodes.get(i, i) + " " + i.rsplit(":", 1)[-1] for i in incidents],
        "disasters_in_footprint_3y": [nodes.get(d, d) for d in hits],
    }
