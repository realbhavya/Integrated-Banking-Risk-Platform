"""Cross-risk stress engine driven by the Federal Reserve's supervisory scenarios.

Each quarter, for every bank at once (vectorised):
  first round   credit  : NCO satellite model -> charge-offs; provisions keep ALLL = next-4q NCOs
                market  : AFS fair-value change (duration x 5y yield move) + trading loss on equity falls
                op      : Basel SA business indicator x historical loss rate, scaled by VIX
                PPNR    : PPNR satellite model (earnings offset, always on)
  second round  liquidity : run model (2023-calibrated) on uninsured share x (unrealised loss / CET1),
                            scaled by market panic (VIX); full uninsured flight once CET1 < 4.5%
                            -> outflow funded by cash, then securities sales (realising HTM losses,
                            system-wide fire-sale price impact on AFS), then borrowing, then loan sales
                contagion : DebtRank on the bank graph, seeded by each bank's capital depletion
  The second round is iterated to a fixed point within each quarter, so losses that trigger runs
  that trigger losses compound. The scenario jumps off from the quarter before it starts, as the Fed does.

Overlay scenarios on the baseline macro path:
  cyber_outage      banks in the top decile of cyber risk suffer an incident in quarter 1: a direct loss
                    (cyber_loss_bi x annual business indicator, an assumption) and a deposit outflow
                    equal to the adverse end of the measured incident effect (domains.cyber event study),
                    which then runs through the same funding, fire-sale and contagion mechanics
  climate_physical  a major disaster declared in every top-decile NRI county: extra charge-offs for four
                    quarters and a deposit outflow, each = the adverse end (estimate + 1.96 se) of the
                    fitted disaster effect (domains.climate) x the bank's share of deposits there
Outcomes beyond capital: banks breaching CET1 minimum (prompt corrective action, i.e. regulatory
exposure), deposits of customers at disrupted or breaching banks (customer harm).

Compounding multiplier = integrated losses / sum of losses from each channel run alone.
"""
from dataclasses import dataclass

import mlflow
import numpy as np
import pandas as pd

from .. import lake
from ..config import CET1_MIN, MLFLOW_URI, TAX_RATE
from ..domains import contagion, credit
from ..domains.capital import PPNR_X
from ..domains.irrbb import mortgage_share, securities_duration
from ..domains.liquidity import run_rate

STANDALONE = ("credit", "market", "operational", "liquidity")
OVERLAYS = {"cyber_outage": "cyber", "climate_physical": "climate"}
ALL = frozenset(STANDALONE + ("contagion", "cyber", "climate"))


@dataclass(frozen=True)
class Params:
    horizon: int = 9                 # quarters, as in DFAST/CCAR
    cblr_rwa_density: float = 0.65   # RWA/assets proxy for community-bank-leverage-ratio filers
    trading_equity_beta: float = 0.25
    op_loss_rate: float = 0.015      # annual op losses / BI (loss-data studies: ~1-2% of gross income)
    price_impact: float = 0.01 / 5e8  # per $k sold system-wide: $500bn of sales -> 1% price drop
    borrow_capacity: float = 0.10    # FHLB / discount-window capacity as share of loans
    loan_haircut: float = 0.15       # loss on emergency loan sales
    undercap_run: float = 0.5        # uninsured run share once CET1 < minimum
    aoci_assets: float = 7e8         # $700bn: only advanced-approaches banks recognise AFS AOCI in CET1
    # run intensity 0 at VIX <= 20; full at 26.5 = 2023Q1 peak VIX, the run model's calibration quarter
    panic_vix: tuple = (20.0, 26.5)
    # direct incident cost / annual BI. Anchor: Capital One 2019 breach, ~$0.4bn all-in (remediation, $190m
    # class settlement, $80m OCC penalty) on ~$28bn of gross income, i.e. ~1.5% (assumption, not estimated)
    cyber_loss_bi: float = 0.015
    cyber_top_pct: float = 0.90       # banks hit in cyber_outage: cyber score at or above this percentile
    contagion_scale: float = 1.0      # multiplies every graph edge weight (sensitivity only)
    tol: float = 1e-4
    max_iter: int = 50


def load_state(repdte) -> tuple[pd.DataFrame, object]:
    snap, edges, W = contagion.build(repdte)
    cols = ["CERT", "REPDTE", "RBCT1C", "RWAJT", "LNLSRES", "SCAF", "SCAA", "SCHA", "SCHF", "SC", "SCPLEDGE",
            "CHBAL", "FREPO", "DEP", "DEPUNINS", "TRADE"]
    fin = lake.read("silver", "financials", repdte=repdte)
    fin = fin[cols].assign(sec_duration=securities_duration(fin).values, mtg_share=mortgage_share(fin).values)
    s = snap.merge(fin, on=["CERT", "REPDTE"], how="left")
    op = lake.read("gold", "risk_operational", columns=["CERT", "REPDTE", "bi"], repdte=repdte)
    s = s.merge(op, on=["CERT", "REPDTE"], how="left")
    alpha = lake.read("gold", "sat_alpha").pivot(index="CERT", columns="model", values="alpha")
    s = s.merge(alpha.add_prefix("alpha_"), left_on="CERT", right_index=True, how="left")
    for c in ("alpha_nco", "alpha_ppnr"):  # banks without enough history: peer-group median
        s[c] = s[c].fillna(s.groupby("peer_group")[c].transform("median")).fillna(s[c].median())
    # CBLR banks (~40% of charters) report only Tier 1 leverage: use Tier 1 as CET1 and an RWA proxy
    s["cblr_proxy"] = s["RWAJT"].isna() | (s["RWAJT"] <= 0)
    s["RBCT1C"] = s["RBCT1C"].where(s["RBCT1C"] > 0, s["tier1"])
    s["RWAJT"] = s["RWAJT"].where(~s["cblr_proxy"], Params.cblr_rwa_density * s["assets"])
    nco = lake.read("gold", "features", columns=["CERT", "REPDTE", "nco_rate"])
    last4 = nco[(nco["REPDTE"] <= repdte) & (nco["REPDTE"] > pd.Timestamp(repdte) - pd.DateOffset(years=1))]
    last4 = last4.pivot(index="CERT", columns="REPDTE", values="nco_rate").sort_index(axis=1)
    s = s.merge(last4.set_axis([f"nco_l{i}" for i in range(last4.shape[1])], axis=1), left_on="CERT", right_index=True, how="left")
    # bucket-midpoint duration x scale calibrated on the 2022 rate shock (see irrbb.calibrate_duration)
    s["sec_duration"] *= lake.read("gold", "irrbb_calibration").set_index("param")["value"]["duration_scale"]
    keep = (s["RBCT1C"] > 0) & (s["DEP"] > 0) & (s["loans"] >= 0)
    return s[keep].reset_index(drop=True), W[keep.to_numpy()][:, keep.to_numpy()]


def _coefs(model: str) -> pd.Series:
    c = lake.read("gold", "sat_coefs")
    return c[c["model"] == model].set_index("term")["coef"]


def nco_path(s: pd.DataFrame, macro: pd.DataFrame) -> np.ndarray:
    last4 = s.filter(like="nco_l").fillna(s["nco_rate"].median()).to_numpy().T
    return credit.project(s["alpha_nco"].to_numpy(), _coefs("nco"), last4, s[credit.MIX], macro)


def ppnr_path(s: pd.DataFrame, macro: pd.DataFrame, b: pd.Series) -> np.ndarray:
    rate = s["ppnr_rate"].fillna(s["ppnr_rate"].median()).clip(-0.05, 0.08).to_numpy()
    out = []
    for _, m in macro.iterrows():
        x = {"ppnr_lag": rate, **{k: m[k] for k in PPNR_X if k != "ppnr_lag"}}
        rate = s["alpha_ppnr"].to_numpy() + sum(b[k] * x[k] for k in PPNR_X)
        out.append(rate)
    return np.array(out)


def simulate(s: pd.DataFrame, macro: pd.DataFrame, m0: pd.Series, W, run_b: pd.Series,
             channels=ALL, P: Params = Params(), shock: dict | None = None) -> pd.DataFrame:
    """Run one scenario. macro: one row per quarter; m0: the jump-off macro row.
    shock: optional overlay {cyber_hit, cyber_run} and/or {climate_share, climate_beta}."""
    n, H = len(s), len(macro)
    shock = shock or {}
    if P.contagion_scale != 1.0:
        W = W.copy()
        W.data = np.minimum(W.data * P.contagion_scale, 1.0)
    cyber_on = "cyber" in channels and "cyber_hit" in shock
    climate_on = "climate" in channels and "climate_share" in shock
    cyber_hit = np.asarray(shock.get("cyber_hit", np.zeros(n, bool)))
    run_add = np.zeros(n)  # overlay deposit outflow (share of deposits), on top of the run model
    if cyber_on:
        run_add = run_add + shock["cyber_run"] * cyber_hit
    if climate_on:
        run_add = run_add + shock["climate_run"] * np.asarray(shock["climate_share"])
    f = lambda c: s[c].fillna(0).to_numpy(dtype=float)
    loans, assets, rwa, cet1_0 = f("loans"), f("assets"), f("RWAJT"), f("RBCT1C")
    dep0, unins_ratio = f("DEP"), s["uninsured_ratio"].fillna(0).clip(0, 1).to_numpy()
    dur, bi, trade = s["sec_duration"].fillna(3.0).to_numpy(), f("bi"), f("TRADE")
    aoci = assets >= P.aoci_assets
    mtg = s["mtg_share"].fillna(0.5).to_numpy()
    v = assets / assets.sum()

    # Credit: provisions keep the allowance equal to the next four quarters of charge-offs
    macro_ext = pd.concat([macro, pd.concat([macro.iloc[[-1]]] * 4)], ignore_index=True)
    nco_q = nco_path(s, macro_ext) / 4 * loans if "credit" in channels else np.zeros((H + 4, n))
    clim_q = np.zeros((H + 4, n))
    if climate_on:
        clim_q[:4] = shock["climate_beta"] * np.asarray(shock["climate_share"]) / 4 * loans
    nco_q = nco_q + clim_q
    alll = f("LNLSRES")
    ppnr_q = ppnr_path(s, macro, _coefs("ppnr")) / 4 * assets

    # carried state
    cet1 = cet1_0.copy()
    sec = f("SC")
    afs = f("SCAF")
    # unrealised losses outside CET1: HTM, plus AFS where AOCI is filtered out of regulatory capital
    ul = (f("SCHA") - f("SCHF")) + np.where(aoci, 0.0, f("SCAA") - f("SCAF"))
    cash = f("CHBAL") + f("FREPO")
    unpledged = np.clip(sec - f("SCPLEDGE"), 0, None)
    borrow = P.borrow_capacity * loans
    loans_left = loans.copy()
    run_cum = np.zeros(n)
    contagion_cum = np.zeros(n)
    prev = m0
    rows = []
    for t in range(H):
        m = macro.iloc[t]
        # MBS reprice with mortgage rates (spread widens in stress); other debt with 5y Treasuries
        # plus a quarter of the BBB spread move (munis, corporates, ABS)
        d_spread = (m["bbb"] - m["t10y"]) - (prev["bbb"] - prev["t10y"])
        dy = (mtg * (m["mort"] - prev["mort"]) + (1 - mtg) * (m["t5y"] - prev["t5y"] + 0.25 * d_spread)) / 100
        prov = np.zeros(n)
        if "credit" in channels or clim_q.any():
            # reserve builds to cover the next 4 quarters' charge-offs; no releases under stress
            target = np.maximum(alll, nco_q[t + 1:t + 5].sum(axis=0))
            prov = nco_q[t] + target - alll
            alll = target
        market = np.zeros(n)
        if "market" in channels:
            # AFS moves hit CET1 only where AOCI is recognised; elsewhere they stay unrealised (run trigger)
            market = np.where(aoci, dur * dy * afs, 0.0) + trade * max(0.0, -(m["dow"] / prev["dow"] - 1)) * P.trading_equity_beta
        oploss = P.op_loss_rate * bi / 4 * np.clip(m["vix"] / 20, 1, 3) if "operational" in channels else np.zeros(n)
        cyber_loss = P.cyber_loss_bi * bi * cyber_hit if (cyber_on and t == 0) else np.zeros(n)
        climate_loss = clim_q[t]
        ul = ul + dur * dy * np.where(aoci, np.clip(sec - afs, 0, None), sec)
        first = prov + market + oploss + cyber_loss

        outflow = realised = fire = loan_loss = contag = np.zeros(n)
        sold = np.zeros(n)
        for _ in range(P.max_iter):
            cet1_q = cet1 + (1 - TAX_RATE) * (ppnr_q[t] - first - realised - fire - loan_loss) - contag
            new_out, new_sold, new_real, new_fire, new_ll = (np.zeros(n) for _ in range(5))
            if "liquidity" in channels or run_add.any():
                target = run_add.copy()
                if "liquidity" in channels:
                    ul_left = ul - realised
                    panic = np.clip((m["vix"] - P.panic_vix[0]) / (P.panic_vix[1] - P.panic_vix[0]), 0, 1)
                    target = np.clip(target + panic * run_rate(run_b, unins_ratio, ul_left / np.maximum(cet1_q, 1.0)), 0, 0.9)
                    target = np.where(cet1_q / rwa < CET1_MIN, np.maximum(target, P.undercap_run * unins_ratio), target)
                new_out = np.clip(target - run_cum, 0, None) * dep0
                need = new_out - np.minimum(new_out, cash)
                new_sold = np.minimum(need, unpledged)
                need = need - new_sold
                need = need - np.minimum(need, borrow)
                new_ll = np.minimum(need, loans_left) * P.loan_haircut
                per_dollar = np.divide(ul, sec, out=np.zeros(n), where=sec > 0)
                new_real = new_sold * per_dollar
                # price impact on what is sold, and on marked AFS holdings where AOCI counts
                new_fire = P.price_impact * new_sold.sum() * (new_sold + np.where(aoci, np.clip(afs, 0, None), 0.0))
            new_contag = np.zeros(n)
            if "contagion" in channels:
                # DebtRank distress = relative capital depletion (net of earnings) before contagion
                cet1_pre = cet1 - contagion_cum + (1 - TAX_RATE) * (ppnr_q[t] - first - new_real - new_fire - new_ll)
                h0 = np.clip(1 - cet1_pre / cet1_0, 0, 1)
                h, _ = contagion.debtrank(W, h0, v)
                new_contag = np.clip((h - h0) * cet1_0 - contagion_cum, 0, None)
            delta = np.abs(new_out - outflow).sum() + np.abs(new_contag - contag).sum()
            outflow, sold, realised, fire, loan_loss, contag = new_out, new_sold, new_real, new_fire, new_ll, new_contag
            if delta <= P.tol * cet1_0.sum():
                break

        # commit the quarter
        cet1 = cet1 + (1 - TAX_RATE) * (ppnr_q[t] - first - realised - fire - loan_loss) - contag
        used_cash = np.minimum(outflow, cash)
        cash, unpledged = cash - used_cash, unpledged - sold
        frac_afs = np.divide(afs, sec, out=np.zeros(n), where=sec > 0)
        borrowed = np.minimum(np.clip(outflow - used_cash - sold, 0, None), borrow)
        borrow = borrow - borrowed
        loans_left = loans_left - loan_loss / P.loan_haircut
        ul, sec, afs = ul - realised, sec - sold, afs - sold * frac_afs
        run_cum = run_cum + outflow / dep0
        contagion_cum = contagion_cum + contag
        rows.append(pd.DataFrame({
            "CERT": s["CERT"], "quarter": t + 1, "date": m["date"], "cet1": cet1, "cet1_ratio": cet1 / rwa,
            "ppnr": ppnr_q[t], "credit_loss": prov - climate_loss, "climate_loss": climate_loss,
            "market_loss": market, "op_loss": oploss, "cyber_loss": cyber_loss,
            "deposit_outflow": outflow, "realised_sec_loss": realised, "fire_sale_loss": fire,
            "loan_sale_loss": loan_loss, "contagion_loss": contag,
        }))
        prev = m
    return pd.concat(rows, ignore_index=True)


LOSS_COLS = ["credit_loss", "climate_loss", "market_loss", "op_loss", "cyber_loss", "realised_sec_loss",
             "fire_sale_loss", "loan_sale_loss", "contagion_loss"]


def summarise(paths: pd.DataFrame, s: pd.DataFrame) -> pd.DataFrame:
    # losses only: gains (e.g. AFS rallies when rates fall) offset via capital, not via "loss"
    p = paths.assign(total_loss=paths[LOSS_COLS].clip(lower=0).sum(axis=1))
    agg = p.groupby("CERT").agg(min_cet1_ratio=("cet1_ratio", "min"), total_loss=("total_loss", "sum"),
                                **{c: (c, "sum") for c in LOSS_COLS + ["ppnr", "deposit_outflow"]})
    breach = p[p["cet1_ratio"] < CET1_MIN].groupby("CERT")["quarter"].min().rename("breach_quarter")
    out = agg.join(breach)
    start = s.set_index("CERT")
    out["start_cet1_ratio"] = start["RBCT1C"] / start["RWAJT"]
    out["cet1_drawdown_pp"] = (out["start_cet1_ratio"] - out["min_cet1_ratio"]) * 100
    return out.reset_index()


def setup(name: str, P: Params = Params()):
    """Macro path, jump-off row, bank state, graph and overlay shock for one scenario."""
    scen_all, hist = lake.read("silver", "macro_scenarios"), lake.read("silver", "macro_history")
    if name.startswith("replay_"):  # historical replay: actual macro from Jan 1 of that year
        yr = int(name.split("_")[1])
        macro = hist[hist["date"] > f"{yr - 1}-12-31"].head(P.horizon).reset_index(drop=True)
    else:
        base = "baseline" if name in OVERLAYS else name
        macro = scen_all[scen_all["scenario"] == base].sort_values("horizon").head(P.horizon).reset_index(drop=True)
    jump = macro["date"].iloc[0] - pd.offsets.QuarterEnd(1)
    m0 = hist[hist["date"] == jump].iloc[0]
    s, W = load_state(jump)
    shock = {}
    if OVERLAYS.get(name) == "cyber":
        cy = lake.read("gold", "risk_cyber", columns=["CERT", "REPDTE", "score"], repdte=jump).set_index("CERT")["score"]
        sc = s["CERT"].map(cy)
        shock = {"cyber_hit": (sc >= sc.quantile(P.cyber_top_pct)).to_numpy(),
                 "cyber_run": float(lake.read("gold", "cyber_event_study")["stress_outflow"].iloc[0])}
    elif OVERLAYS.get(name) == "climate":
        cl = lake.read("gold", "risk_climate", columns=["CERT", "REPDTE", "top_risk_share"], repdte=jump).set_index("CERT")
        cm = lake.read("gold", "climate_model").set_index(["model", "term"])
        nco, dep = cm.loc[("nco", "dis_4q")], cm.loc[("deposits", "dis_q")]
        # adverse end of each estimate, floored at zero, as for the cyber deposit effect
        shock = {"climate_share": s["CERT"].map(cl["top_risk_share"]).fillna(0).to_numpy(),
                 "climate_beta": max(0.0, float(nco["coef"] + 1.96 * nco["se"])),
                 "climate_run": max(0.0, float(-(dep["coef"] - 1.96 * dep["se"])))}
    return macro, m0, jump, s, W, shock


def outcomes(summ: pd.DataFrame, s: pd.DataFrame, shock: dict, jump) -> pd.DataFrame:
    """Regulatory exposure and customer harm alongside the capital results."""
    op = lake.read("gold", "risk_operational", columns=["CERT", "REPDTE", "reg_pd_4q", "consumer_pd_4q"], repdte=jump)
    summ = summ.merge(op.drop(columns="REPDTE"), on="CERT", how="left")
    breach = summ["breach_quarter"].notna()
    summ["reg_exposure"] = np.where(breach, 1.0, summ["reg_pd_4q"])  # breach = prompt corrective action
    hit = pd.Series(np.asarray(shock.get("cyber_hit", np.zeros(len(s), bool))), index=s["CERT"])
    dep = s.set_index("CERT")["DEP"]
    summ["cyber_hit"] = summ["CERT"].map(hit).fillna(False).astype(bool)
    summ["customer_deposits_affected"] = np.where(breach | summ["cyber_hit"], summ["CERT"].map(dep), 0.0)
    return summ


def system_metrics(integ, summ, s, sa_sum) -> dict:
    sysm = {
        "banks": len(s),
        "system_start_cet1": float(s["RBCT1C"].sum() / s["RWAJT"].sum()),
        "system_min_cet1": float(integ.groupby("quarter")["cet1"].sum().min() / s["RWAJT"].sum()),
        "banks_breaching": int(summ["breach_quarter"].notna().sum()),
        "assets_breaching_bn": float(s.set_index("CERT").loc[summ.loc[summ["breach_quarter"].notna(), "CERT"], "assets"].sum() / 1e6),
        "integrated_loss_bn": float(summ["total_loss"].sum() / 1e6),
        "standalone_sum_bn": float(sa_sum.sum() / 1e6),
    }
    sysm["system_multiplier"] = sysm["integrated_loss_bn"] / sysm["standalone_sum_bn"]
    return sysm


def run_scenario(name: str, run_b: pd.Series, P: Params = Params(), standalone_cache: dict | None = None, prepared=None):
    macro, m0, jump, s, W, shock = prepared or setup(name, P)
    channels = STANDALONE + ((OVERLAYS[name],) if name in OVERLAYS else ())
    integ = simulate(s, macro, m0, W, run_b, ALL, P, shock)
    summ = summarise(integ, s)
    standalone = dict(standalone_cache or {})
    for ch in channels:
        if ch not in standalone:
            standalone[ch] = summarise(simulate(s, macro, m0, W, run_b, frozenset({ch}), P, shock), s).set_index("CERT")["total_loss"]
    sa = pd.concat({ch: standalone[ch] for ch in channels}, axis=1)
    sa_sum = sa.sum(axis=1)
    summ = summ.join(sa.add_prefix("standalone_"), on="CERT")
    summ["standalone_sum"] = summ["CERT"].map(sa_sum)
    material = summ["standalone_sum"] > 0.01 * summ["CERT"].map(s.set_index("CERT")["RBCT1C"])
    summ["multiplier"] = summ["total_loss"] / summ["standalone_sum"].where(material)
    summ = outcomes(summ, s, shock, jump)
    sysm = system_metrics(integ, summ, s, sa_sum)
    sysm |= {"cyber_loss_bn": float(summ["cyber_loss"].sum() / 1e6), "climate_loss_bn": float(summ["climate_loss"].sum() / 1e6),
             "banks_cyber_hit": int(summ["cyber_hit"].sum()),
             "customer_deposits_affected_bn": float(summ["customer_deposits_affected"].sum() / 1e6)}
    return integ, summ, sysm, jump, standalone


def run(scenarios=("baseline", "severely_adverse", "replay_2022", "cyber_outage", "climate_physical"),
        P: Params = Params()) -> pd.DataFrame:
    run_b = lake.read("gold", "run_model").set_index("term")["coef"]
    paths_all, summ_all, sys_rows = [], [], []
    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment("stress_tests")
    for name in scenarios:
        integ, summ, sysm, jump, _ = run_scenario(name, run_b, P)
        with mlflow.start_run(run_name=f"{name}_{jump.date()}"):
            mlflow.log_params({**P.__dict__, "scenario": name, "jump_off": str(jump.date())})
            mlflow.log_metrics(sysm)
        paths_all.append(integ.assign(scenario=name))
        summ_all.append(summ.assign(scenario=name, jump_off=jump))
        sys_rows.append({"scenario": name, "jump_off": jump, **sysm})
    lake.write(pd.concat(paths_all, ignore_index=True), "gold", "stress_paths")
    lake.write(pd.concat(summ_all, ignore_index=True), "gold", "stress_summary")
    system = pd.DataFrame(sys_rows)
    lake.write(system, "gold", "stress_system")
    return system


# One-at-a-time assumption sensitivity (tornado) on the severely adverse scenario
SENSITIVITY = {
    "price_impact": (Params.price_impact * 0.5, Params.price_impact * 2),
    "loan_haircut": (0.075, 0.30),
    "undercap_run": (0.25, 0.75),
    "borrow_capacity": (0.05, 0.20),
    "panic_vix": ((20.0, 23.0), (20.0, 30.0)),
    "contagion_scale": (0.5, 2.0),
}


def sensitivity(scenario: str = "severely_adverse") -> pd.DataFrame:
    """Re-run the scenario with each assumption at a low and a high value. Standalone credit, market
    and operational losses do not depend on these assumptions, so they are computed once."""
    from dataclasses import replace
    run_b = lake.read("gold", "run_model").set_index("term")["coef"]
    prepared = setup(scenario)  # sensitivity params don't change the bank state, graph or overlay
    _, base_summ, base_sys, jump, standalone = run_scenario(scenario, run_b, prepared=prepared)
    fixed = {k: v for k, v in standalone.items() if k != "liquidity"}
    rows = [{"param": "base", "setting": "base", **base_sys}]
    mins = [base_summ.set_index("CERT")["min_cet1_ratio"].rename("base")]
    for param, values in SENSITIVITY.items():
        for setting, val in zip(("low", "high"), values):
            _, summ, sysm, _, _ = run_scenario(scenario, run_b, replace(Params(), **{param: val}), fixed, prepared)
            rows.append({"param": param, "setting": setting, "value": str(val), **sysm})
            mins.append(summ.set_index("CERT")["min_cet1_ratio"].rename(f"{param}_{setting}"))
    # all assumptions at their pessimistic / benign end together: one-at-a-time bars miss compounding between them
    adverse = dict(price_impact=SENSITIVITY["price_impact"][1], loan_haircut=SENSITIVITY["loan_haircut"][1],
                   undercap_run=SENSITIVITY["undercap_run"][1], borrow_capacity=SENSITIVITY["borrow_capacity"][0],
                   panic_vix=SENSITIVITY["panic_vix"][1], contagion_scale=SENSITIVITY["contagion_scale"][1])
    benign = dict(price_impact=SENSITIVITY["price_impact"][0], loan_haircut=SENSITIVITY["loan_haircut"][0],
                  undercap_run=SENSITIVITY["undercap_run"][0], borrow_capacity=SENSITIVITY["borrow_capacity"][1],
                  panic_vix=SENSITIVITY["panic_vix"][0], contagion_scale=SENSITIVITY["contagion_scale"][0])
    for setting, kw in (("adverse", adverse), ("benign", benign)):
        _, _, sysm, _, _ = run_scenario(scenario, run_b, replace(Params(), **kw), fixed, prepared)
        rows.append({"param": "joint", "setting": setting, "value": "all", **sysm})
    tor = pd.DataFrame(rows).assign(scenario=scenario, jump_off=jump)
    lake.write(tor, "gold", "stress_sensitivity")
    m = pd.concat(mins, axis=1)
    rng = pd.DataFrame({"CERT": m.index, "jump_off": jump, "min_cet1_lo": m.min(axis=1).values,
                        "min_cet1_hi": m.max(axis=1).values})
    rng["stress_range_pp"] = (rng["min_cet1_hi"] - rng["min_cet1_lo"]) * 100
    lake.write(rng, "gold", "stress_bank_range")
    return tor
