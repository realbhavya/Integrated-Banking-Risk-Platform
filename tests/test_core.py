"""Unit tests for the math the platform's conclusions rest on. No network, no data lake."""
import re
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

import brisk
from brisk.config import FDIC_FIELDS
from brisk.domains import contagion, irrbb, operational
from brisk.domains.liquidity import run_rate
from brisk.features import build
from brisk.stress import engine


def test_debtrank_three_node_chain():
    # A -> B (0.5), B -> C (0.5): A defaults; B loses 50% of capital, C 25%
    W = sparse.csr_matrix(np.array([[0, 0.5, 0], [0, 0, 0.5], [0, 0, 0]]))
    v = np.array([0.5, 0.3, 0.2])
    h, R = contagion.debtrank(W, np.array([1.0, 0, 0]), v)
    assert h == pytest.approx([1.0, 0.5, 0.25])
    assert R == pytest.approx(0.5 * 0.3 + 0.25 * 0.2)


def test_debtrank_cycle_propagates_once():
    # cycle A <-> B, weight 1 (Battiston et al. 2012): B's distress echoes back to A once (0.3 + 0.3),
    # but A, already inactive, does not pass it on again, so the loop terminates
    W = sparse.csr_matrix(np.array([[0, 1.0], [1.0, 0]]))
    h, _ = contagion.debtrank(W, np.array([0.3, 0]), np.array([0.5, 0.5]))
    assert h == pytest.approx([0.6, 0.3])


def test_business_indicator_marginal_coefficients():
    # $ thousands: 12% to $1bn, 15% to $30bn, 18% above
    assert operational.bic([2e6])[0] == pytest.approx(1e6 * 0.12 + 1e6 * 0.15)
    assert operational.bic([4e7])[0] == pytest.approx(1e6 * 0.12 + 2.9e7 * 0.15 + 1e7 * 0.18)
    assert operational.bic([0])[0] == 0


def test_eve_parallel_up_single_bucket():
    A = pd.DataFrame({"x": [100.0]})
    L = pd.DataFrame({"y": [0.0]})
    eve = irrbb.eve_changes(A, np.array([2.0]), L, np.array([1.0]))
    assert eve["eve_parallel_up"].iloc[0] == pytest.approx(100 * (np.exp(-0.02 * 2) - 1))
    assert eve["eve_parallel_down"].iloc[0] > 0


def test_basel_shock_shapes():
    s = irrbb.shocks(np.array([0.0, 30.0]))
    assert s["short_up"][0] == pytest.approx(0.03)        # full short shock at t=0
    assert s["short_up"][1] == pytest.approx(0, abs=1e-4)  # decays at the long end
    assert s["steepener"][0] < 0 < s["steepener"][1]


def _fin_row(**kw):
    row = {f: 0.0 for f in FDIC_FIELDS}
    row.update(CERT=1, REPDTE=pd.Timestamp("2024-12-31"), **kw)
    return pd.DataFrame([row])


def test_ratio_engineering():
    fin = _fin_row(ASSET=1000, LNLSGR=600, NCLNLS=12, NTLNLSQ=1.5, EQ=100, INTAN=10, DEP=800,
                   DEPUNINS=200, SCAA=300, SCAF=280, SCHA=0, SCHF=0, RBCT1J=90, LNRECONS=50,
                   LNREMULT=50, LNRENROT=100, LNLSRES=10)
    g = build(fin).iloc[0]
    assert g["npl_ratio"] == pytest.approx(12 / 600)
    assert g["nco_rate"] == pytest.approx(1.5 * 4 / 600)
    assert g["tce_ratio"] == pytest.approx(90 / 990)
    assert g["uninsured_ratio"] == pytest.approx(0.25)
    assert g["ul_to_t1"] == pytest.approx(20 / 90)
    assert g["cre_to_cap"] == pytest.approx(200 / 100)


def test_run_rate_is_bounded_and_monotone():
    b = pd.Series({"uninsured_ratio": 0.0, "ul_to_t1": 0.0, "unins_x_ul": 0.5})
    lo = run_rate(b, np.array([0.8]), np.array([0.1]))
    hi = run_rate(b, np.array([0.8]), np.array([1.5]))
    assert 0 <= lo[0] < hi[0] <= 0.9


def _toy_bank_state(n=3):
    s = pd.DataFrame({
        "CERT": range(n), "loans": 600.0, "assets": 1000.0, "RWAJT": 700.0, "RBCT1C": 80.0,
        "DEP": 850.0, "uninsured_ratio": [0.1, 0.5, 0.9], "sec_duration": 4.0, "bi": 50.0, "TRADE": 0.0,
        "mtg_share": 0.5, "LNLSRES": 8.0, "SC": 300.0, "SCAF": 100.0, "SCAA": 100.0, "SCHA": 200.0,
        "SCHF": [200.0, 170.0, 120.0], "CHBAL": 20.0, "FREPO": 0.0, "SCPLEDGE": 50.0,
        "nco_rate": 0.005, "ppnr_rate": 0.012, "alpha_nco": 0.001, "alpha_ppnr": 0.003,
        "mix_res": 0.3, "mix_cld": 0.05, "mix_multi": 0.05, "mix_nonres": 0.2, "mix_ci": 0.2, "mix_cons": 0.1,
    })
    for i in range(4):
        s[f"nco_l{i}"] = 0.005
    return s


def _toy_macro(q=9, vix=60.0):
    m = pd.DataFrame({"date": pd.date_range("2026-03-31", periods=q, freq="QE"), "unemp": 9.0, "hpi_g4": -15.0,
                      "crei_g4": -20.0, "bbb_spread": 5.0, "t3m": 0.1, "term_spread": 2.0, "gdp_4q": -3.0,
                      "unemp_d4": 3.0, "vix": vix, "t5y": 1.5, "t10y": 2.0, "bbb": 7.0, "mort": 6.0, "dow": 40000.0})
    m0 = m.iloc[0].copy()
    m0[["vix", "t5y", "t10y", "bbb", "mort", "dow"]] = [20.0, 3.5, 4.0, 5.0, 6.0, 60000.0]
    return m, m0


def test_stress_engine_converges_and_compounds(monkeypatch):
    coefs = {"nco": pd.Series({"nco_4q": 0.7, "unemp": 0.0, "hpi_g4": -1e-4, "crei_g4": -2e-4,
                               "bbb_spread": 1e-3, "cre_x_crei": 1e-4, "cons_x_unemp": 1e-4}),
             "ppnr": pd.Series({"ppnr_lag": 0.5, "t3m": 5e-4, "term_spread": 7e-4, "gdp_4q": -2e-4,
                                "unemp_d4": 0.0, "vix": -4e-5})}
    monkeypatch.setattr(engine, "_coefs", coefs.get)
    s = _toy_bank_state()
    macro, m0 = _toy_macro()
    W = sparse.csr_matrix(np.array([[0, 0.3, 0.3], [0.3, 0, 0.3], [0.3, 0.3, 0]]))
    run_b = pd.Series({"const": 0.0, "uninsured_ratio": 0.0, "ul_to_t1": 0.0, "unins_x_ul": 0.5})
    paths = engine.simulate(s, macro, m0, W, run_b)
    assert len(paths) == 9 * 3 and np.isfinite(paths[engine.LOSS_COLS + ["cet1"]].to_numpy()).all()
    summ = engine.summarise(paths, s).set_index("CERT")
    alone = sum(engine.summarise(engine.simulate(s, macro, m0, W, run_b, frozenset({c})), s)
                .set_index("CERT")["total_loss"] for c in engine.STANDALONE)
    # the run-prone, loss-heavy bank compounds; the safe bank does not lose less than standalone
    assert summ.loc[2, "total_loss"] > alone.loc[2] * 1.01
    assert summ.loc[0, "total_loss"] >= alone.loc[0] * 0.999
    # calm markets: no panic, so no deposit outflow
    calm, m0c = _toy_macro(vix=15.0)
    assert engine.simulate(s, calm, m0c, W, run_b, frozenset({"liquidity"}))["deposit_outflow"].sum() == 0


def test_ticker_maps_bank_without_holding_company():
    from brisk.ingest.market import map_tickers
    inst = pd.DataFrame({"CERT": [1, 2, 3], "ACTIVE": [1, 1, 0], "ASSET": [9e7, 5e7, 9e9], "RSSDHCR": [pd.NA, 7, 8],
                         "NAME": ["Zions Bancorporation, N.A.", "Small Bank", "Old Merged Bank"],
                         "NAMEHCR": [None, "WELLS FARGO&COMPANY", "WELLS FARGO&COMPANY"]})
    t = map_tickers(inst).set_index("ticker")
    assert t.loc["ZION", "CERT"] == 1   # matched on its own name
    assert t.loc["WFC", "CERT"] == 2    # inactive bigger bank is ignored


def test_stress_overlays_cyber_and_climate(monkeypatch):
    coefs = {"nco": pd.Series({"nco_4q": 0.7, "unemp": 0.0, "hpi_g4": -1e-4, "crei_g4": -2e-4,
                               "bbb_spread": 1e-3, "cre_x_crei": 1e-4, "cons_x_unemp": 1e-4}),
             "ppnr": pd.Series({"ppnr_lag": 0.5, "t3m": 5e-4, "term_spread": 7e-4, "gdp_4q": -2e-4,
                                "unemp_d4": 0.0, "vix": -4e-5})}
    monkeypatch.setattr(engine, "_coefs", coefs.get)
    s = _toy_bank_state()
    macro, m0 = _toy_macro(vix=15.0)  # calm markets: any outflow comes from the overlays
    W = sparse.csr_matrix(np.array([[0, 0.3, 0.3], [0.3, 0, 0.3], [0.3, 0.3, 0]]))
    run_b = pd.Series({"const": 0.0, "uninsured_ratio": 0.0, "ul_to_t1": 0.0, "unins_x_ul": 0.5})
    shock = {"cyber_hit": np.array([False, False, True]), "cyber_run": 0.05,
             "climate_share": np.array([0.0, 0.5, 1.0]), "climate_beta": 0.01, "climate_run": 0.01}
    base = engine.simulate(s, macro, m0, W, run_b)
    p = engine.simulate(s, macro, m0, W, run_b, shock=shock)
    assert np.isfinite(p[engine.LOSS_COLS + ["cet1"]].to_numpy()).all()
    cy = p.pivot(index="quarter", columns="CERT", values="cyber_loss")
    assert cy.loc[1, 2] > 0 and cy.loc[1, [0, 1]].sum() == 0 and cy.loc[2:].to_numpy().sum() == 0
    cl = p.pivot(index="quarter", columns="CERT", values="climate_loss")
    assert (cl.loc[1:4, 0] == 0).all() and (cl.loc[1:4, 2] > cl.loc[1:4, 1]).all() and cl.loc[5:].to_numpy().sum() == 0
    assert p.groupby("CERT")["deposit_outflow"].sum()[2] > base.groupby("CERT")["deposit_outflow"].sum()[2]
    assert engine.summarise(p, s)["total_loss"].sum() > engine.summarise(base, s)["total_loss"].sum()


def test_kg_channel_paths_sum_to_engine_total():
    from brisk.graph.knowledge import channel_paths
    paths = pd.DataFrame({"CERT": 1, "quarter": [1, 2, 3], "cet1": 1.0, "cet1_ratio": 0.1, "ppnr": 0.0,
                          "deposit_outflow": 0.0, **{c: 0.0 for c in engine.LOSS_COLS}})
    paths["credit_loss"] = [5.0, 3.0, 1.0]
    paths["market_loss"] = [-4.0, 2.0, 0.0]   # a gain in quarter 1 must not offset other channels
    paths["contagion_loss"] = [0.0, 0.5, 0.0]
    total = engine.summarise(paths, pd.DataFrame({"CERT": [1], "RBCT1C": [10.0], "RWAJT": [100.0]}))["total_loss"].iloc[0]
    ch = channel_paths(paths)
    assert sum(c["loss"] for c in ch) == pytest.approx(total)
    assert ch[0]["channel"] == "credit_loss" and ch[0]["path"][-1] == "Capital depletion"


def test_name_matching_unambiguous_and_active_tiebreak():
    from brisk.ingest import names
    inst = pd.DataFrame({"CERT": [1, 2, 3, 4, 5], "ACTIVE": [1, 0, 1, 1, 0], "ASSET": [9e8, 1e6, 5e5, 4e5, 1e5],
                         "NAME": ["Bank of America, National Association", "Bank of America", "First National Bank",
                                  "First National Bank", "Tiny Savings Bank"],
                         "NAMEHCR": ["BANK OF AMERICA CORP", None, None, None, None]})
    m = names.match(pd.Series(["BANK OF AMERICA, N.A.", "First National Bank", "Tiny Savings Bank, Inc.", "Acme Corp"]), inst)
    assert m.tolist()[0] == 1                       # old closed charter with the same name loses to the active one
    assert pd.isna(m.iloc[1])                       # two active banks share the name: dropped, not guessed
    assert m.iloc[2] == 5 and pd.isna(m.iloc[3])


def test_deposit_weighted_hazard_two_counties():
    from brisk.domains.climate import footprint
    sod = pd.DataFrame({"CERT": [1, 1, 2], "year": 2024, "fips": ["01001", "01003", "01001"], "dep": [300.0, 100.0, 50.0]})
    nri = pd.DataFrame({"fips": ["01001", "01003"] + [f"9{i:04d}" for i in range(8)],
                        "eal_rate": [0.001, 0.005] + [0.0] * 8, "nri_score": [10.0, 99.0] + [5.0] * 8})
    fp = footprint(sod, nri).set_index("CERT")
    assert fp.loc[1, "eal_rate"] == pytest.approx((300 * 0.001 + 100 * 0.005) / 400)
    assert fp.loc[1, "top_risk_share"] == pytest.approx(0.25) and fp.loc[2, "top_risk_share"] == 0


def test_changepoint_finds_step_and_ignores_noise():
    from brisk.models.changepoint import breaks
    rng = np.random.default_rng(0)
    step = np.r_[rng.normal(0.02, 0.005, 30), rng.normal(-0.05, 0.005, 20)]
    assert any(abs(x - 30) <= 1 for x in breaks(step))
    false_alarms = np.mean([len(breaks(rng.normal(0.0, 0.01, 50))) > 0 for _ in range(100)])
    assert false_alarms < 0.10


def test_psi_stable_vs_shifted():
    from brisk.domains.model_risk import psi
    rng = np.random.default_rng(1)
    ref = pd.Series(rng.normal(0, 1, 5000))
    assert psi(ref, pd.Series(rng.normal(0, 1, 5000))) < 0.05
    assert psi(ref, pd.Series(rng.normal(1.0, 1, 5000))) > 0.25


def test_cfpb_reader_counts_and_skips(tmp_path, monkeypatch):
    from brisk.ingest import cfpb
    f = tmp_path / "complaints.csv"
    f.write_text("Date received,Product,Company,Timely response?,Complaint ID\n"
                 "2023-01-05,Mortgage,BANK A,Yes,1\n2023-02-10,Card,BANK A,No,2\n2023-04-01,Card,BANK A,Yes,3\n")
    cq = cfpb.company_quarters(f, chunksize=2).set_index("REPDTE")
    assert cq.loc["2023-03-31", "complaints"] == 2 and cq.loc["2023-03-31", "untimely"] == 1
    assert cq.loc["2023-06-30", "complaints"] == 1
    monkeypatch.setattr(cfpb, "DATA", tmp_path / "nothing_here")
    assert cfpb.ingest_complaints() is None


def test_streamlit_theme_matches_design_tokens():
    # config.toml cannot read CSS variables, so it repeats token values; fail when they drift
    d = Path(brisk.__file__).parent / "dashboard"
    theme = tomllib.loads((d / ".streamlit" / "config.toml").read_text(encoding="utf-8"))["theme"]
    tokens = set(re.findall(r":\s*(#[0-9a-f]{6});", (d / "design-tokens.css").read_text(encoding="utf-8")))
    assert {v for k, v in theme.items() if k.endswith("Color")} <= tokens
