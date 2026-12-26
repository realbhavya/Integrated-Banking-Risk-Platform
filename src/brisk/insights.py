"""Rule-based inferences over the numbers the dashboard already shows. Deterministic: every statement
carries its evidence, so an LLM (narrate.py) may rephrase but never invent. Each insight is
{severity: High|Medium|Info, headline, evidence, action}."""
import pandas as pd

from .glossary import metric_label, readable_list

ELEVATED = 75        # peer percentile treated as elevated (convention, not a regulatory limit)
WATCH = 50           # peer median
BANDS = {"watch": 55.0, "elevated": 63.0, "watch_lift": 3.0, "elevated_lift": 8.0}  # replaced by set_bands()


def set_bands(b: dict | None):
    """Composite thresholds calibrated against past failures (pipeline.composite_bands)."""
    if b and b.get("elevated") == b.get("elevated"):
        BANDS.update({k: float(b[k]) for k in BANDS if k in b and b[k] == b[k]})
TREND_PTS = 10       # composite move over 4 quarters worth flagging
PD_VS_PEERS = 2.0    # PD at least this many times the peer median
ANOMALY = 95         # anomaly percentile treated as unusual
PSI_SHIFTED = 0.25   # common industry threshold for a drifted model input
CET1_MIN = 0.045     # regulatory minimum CET1 ratio
_ORDER = {"High": 0, "Medium": 1, "Info": 2}

# domain -> (metric column, label, format, meaning when high/low)
DRIVERS = {
    "credit": ("npl_ratio", "NPL ratio", "{:.2%}"),
    "liquidity": ("uninsured_ratio", "uninsured deposit share", "{:.0%}"),
    "capital": ("cet1_ratio", "CET1 ratio", "{:.1%}"),
    "irrbb": ("eve_worst_to_t1", "worst-case rate shock / Tier 1", "{:.0%}"),
}
ACTIONS = {
    "credit": "Review loan-book quality and reserves; request a breakdown of delinquent loans by segment.",
    "market": "Check securities holdings and hedges; estimate losses if forced to sell.",
    "liquidity": "Test funding under a deposit outflow; check contingent borrowing capacity.",
    "irrbb": "Review duration of assets versus deposits and hedging of rate exposure.",
    "capital": "Assess capital plan and distance to the 4.5% CET1 minimum under stress.",
    "concentration": "Look at the largest loan and funding concentrations.",
    "operational": "Review open enforcement actions and complaint trends.",
    "contagion": "Review exposure to the connected banks listed under contagion links.",
    "cyber": "Check incident-response and outage-recovery readiness.",
    "climate": "Check insurance and loan exposure in recently disaster-hit counties.",
    "model_risk": "Treat stress results as a range, not a point estimate.",
}


def _i(severity, headline, evidence, action=""):
    return {"severity": severity, "headline": headline, "evidence": evidence, "action": action}


def _sort(items):
    return sorted(items, key=lambda x: _ORDER[x["severity"]])


def _ord(n):
    n = round(n)
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def why_sentence(bd, top=2, min_pts=1.0):
    """Names the metrics that lift a domain score most above a peer-median bank."""
    if bd is None or bd.empty:
        return ""
    hot = bd[bd["above_neutral"] >= min_pts].head(top)
    return "; ".join(f"{metric_label(r.metric)} ({_ord(r.percentile)} percentile, +{r.above_neutral:.1f} points)" for r in hot.itertuples())


def bank_insights(b, hist, cps, fc, peers, details, labels, why=None):
    """b: latest summary row; hist: score history; cps: change-points; fc: forecasts; peers: peer table;
    details: {domain: latest metrics row}; labels: domain -> display name."""
    out = []
    comp = b["composite_score"]
    if comp >= BANDS["elevated"]:
        out.append(_i("High", f"Overall risk is elevated: composite score {comp:.1f}",
                      f"At or above {BANDS['elevated']:.1f}, where banks historically failed within a year about {BANDS['elevated_lift']:.0f}x as often as average ({b['peer_group']}).",
                      "Prioritise for review."))
    elif comp >= BANDS["watch"]:
        out.append(_i("Medium", f"Overall risk is on the watch list: composite score {comp:.1f}",
                      f"At or above {BANDS['watch']:.1f}, where banks historically failed about {BANDS['watch_lift']:.0f}x as often as average; elevated starts at {BANDS['elevated']:.1f}.",
                      "Review the top domains below."))
    elif comp >= WATCH:
        out.append(_i("Info", f"Overall risk is around or above the peer middle: composite score {comp:.1f}",
                      f"Peer median is {WATCH}; the watch band starts at {BANDS['watch']:.1f}."))
    else:
        out.append(_i("Info", f"Overall risk is below the peer middle: composite score {comp:.0f}",
                      f"Peer median is {WATCH}."))
    doms = sorted(((b.get(f"{d}_score"), d) for d in labels), key=lambda x: (x[0] != x[0], -(x[0] or 0)))
    for s, d in [x for x in doms if x[0] == x[0] and x[0] >= WATCH][:3]:
        ev = f"{labels[d]} scores {s:.0f}, riskier than {s:.0f}% of peers."
        if d in DRIVERS and d in details and DRIVERS[d][0] in details[d] and details[d][DRIVERS[d][0]] == details[d][DRIVERS[d][0]]:
            col, name, fmt = DRIVERS[d]
            ev += f" Key metric: {name} {fmt.format(details[d][col])}."
        if why and why.get(d):
            ev += f" Largest contributors to the score (association, not proven cause): {why[d]}."
        out.append(_i("High" if s >= ELEVATED else "Medium", f"{labels[d]} is a main driver of risk", ev, ACTIONS.get(d, "")))
    if len(hist) >= 5:
        delta = hist["composite_score"].iloc[-1] - hist["composite_score"].iloc[-5]
        if abs(delta) >= TREND_PTS:
            up = delta > 0
            out.append(_i("Medium" if up else "Info", f"Composite score has {'risen' if up else 'fallen'} {abs(delta):.0f} points in 4 quarters",
                          f"From {hist['composite_score'].iloc[-5]:.0f} to {hist['composite_score'].iloc[-1]:.0f}.",
                          "Find which domain moved most." if up else ""))
    recent = cps[cps["risky"] & (cps["REPDTE"] > hist["REPDTE"].max() - pd.DateOffset(years=1))]
    if len(recent):
        names = readable_list(", ".join(sorted(set(recent["series"]))))
        out.append(_i("Info", f"Possible worsening regime shift in the last year: {names}",
                      f"{len(recent)} risky change-point(s) detected; the series moved to a worse average level. "
                      "These flags also fire on shuffled data (see Model validation), so one flag alone is weak evidence.",
                      "Confirm on the raw series before acting; check whether it is structural (new business) or deteriorating credit."))
    pd4 = b["pd_4q"]
    if pd4 == pd4 and len(peers) > 2:
        med = peers["pd_4q"].median()
        if pd4 >= 0.01 and med > 0 and pd4 >= PD_VS_PEERS * med:
            out.append(_i("High", f"Failure probability is {pd4 / med:.1f}x the peer median",
                          f"PD {pd4:.2%} versus peer median {med:.2%}.", "Compare with the watchlist."))
    an = b["anomaly_pctile"]
    if an == an and an >= ANOMALY:
        out.append(_i("Medium", f"Balance sheet is unusual versus peers (anomaly percentile {an:.0f})",
                      f"Ratios standing out: {readable_list(b['anomaly_drivers']) or 'not listed'}. A fixed 5% of banks is at or above {ANOMALY} every quarter by construction, so this is a rank of unusualness, not proof of a problem.", "Look at those ratios first."))
    if len(fc):
        f = fc[fc["target"] == "npl_ratio"]
        if len(f) and f["current"].iloc[0] > 0 and f["forecast"].iloc[0] > 1.2 * f["current"].iloc[0]:
            out.append(_i("Medium", "Bad loans are forecast to rise over the next four quarters",
                          f"NPL ratio {f['current'].iloc[0]:.2%} now, {f['forecast'].iloc[0]:.2%} forecast.", ACTIONS["credit"]))
    return _sort(out)


def watchlist_insights(wl):
    if wl.empty:
        return []
    top = wl.iloc[0]
    share = wl["assets"].sum()
    out = [_i("High" if top["pd_4q"] >= 0.1 else "Medium",
              f"Highest failure probability: {top['NAME']} at {top['pd_4q']:.1%}",
              f"Median across the {len(wl)} listed banks is {wl['pd_4q'].median():.2%}.", "Start review here.")]
    small = (wl["assets"] < 1e5).sum()
    if small:
        out.append(_i("Info", f"{small} of {len(wl)} listed banks have under $100m in assets",
                      "Very small banks can show high PD from a single bad loan or thin data; weigh by size.",
                      "Use assets and peer group to decide where to look."))
    un = (wl["anomaly_pctile"] >= ANOMALY).sum()
    out.append(_i("Info", f"{un} of {len(wl)} listed banks also have unusual balance sheets",
                  f"Anomaly percentile {ANOMALY} or above; combined assets of the list ${share / 1e6:,.1f}bn."))
    return out


def stress_insights(srow, path, losses):
    """srow: scenario row; path: system path by quarter ($k); losses: column -> label."""
    out = []
    tot = {lbl: max(path[c].clip(lower=0).sum(), 0) for c, lbl in losses.items() if c in path}
    s = sum(tot.values())
    if s > 0:
        k, v = max(tot.items(), key=lambda x: x[1])
        out.append(_i("Info", f"{k} is the biggest loss channel: {v / s:.0%} of losses",
                      f"Integrated losses ${srow['integrated_loss_bn']:,.0f}bn.", "Focus mitigation on this channel first."))
    low, start = srow["system_min_cet1"], srow["system_start_cet1"]
    out.append(_i("Info", f"System CET1 falls from {start:.1%} to {low:.1%}",
                  f"That is {low - CET1_MIN:.1%} above the {CET1_MIN:.1%} minimum at the low point.",
                  "The system is resilient at the aggregate; look at individual banks." if low > CET1_MIN + 0.03 else
                  "Thin aggregate buffer; examine capital planning."))
    n = int(srow["banks_breaching"])
    if n:
        out.append(_i("High" if n > 0.02 * srow["banks"] else "Medium", f"{n:,} of {int(srow['banks']):,} banks fall below {CET1_MIN:.1%} CET1",
                      f"Their combined assets are ${srow['assets_breaching_bn']:,.1f}bn.", "See Most vulnerable banks."))
    m = srow["system_multiplier"]
    if m == m and m > 1.02:
        out.append(_i("Medium", f"Risks compound: losses are {m:.2f}x the sum of the channels run alone",
                      f"The extra {(m - 1):.0%} comes from interaction (fire sales, contagion).",
                      "Do not size losses channel by channel."))
    return _sort(out)


def kg_insights(ex):
    if not ex:
        return []
    out = []
    ch = sorted(ex["channels"], key=lambda c: -c["loss"])
    tot = sum(c["loss"] for c in ch) or 1
    if ch:
        out.append(_i("Info", f"Most of this bank's loss arrives via {ch[0]['channel'].replace('_', ' ')}: {ch[0]['loss'] / tot:.0%}",
                      f"Path: {' > '.join(ch[0]['path'])}.", "Mitigate along this path."))
    o = ex["outcomes"]
    if o["breach_quarter"]:
        out.append(_i("High", f"Falls below 4.5% CET1 in quarter {o['breach_quarter']}", f"Lowest ratio {o['min_cet1_ratio']:.1%}.",
                      "Capital action would be needed."))
    else:
        out.append(_i("Info", "Stays above 4.5% CET1 in this scenario", f"Lowest ratio {o['min_cet1_ratio']:.1%}."))
    if ex["compounding"] > 0.05 * ex["standalone_sum"] > 0:
        out.append(_i("Medium", "Interaction between risks adds noticeable losses",
                      f"Compounding is {ex['compounding'] / ex['standalone_sum']:.0%} of the channels' standalone sum."))
    if ex["contagion_sources"]:
        s0 = ex["contagion_sources"][0]
        out.append(_i("Info", f"Strongest contagion link: {s0['bank']}", f"Link weight {s0['weight']:.4f}.", "Watch this bank's health."))
    return _sort(out)


def model_insights(psi, sens, bt, metric="system_multiplier"):
    out = []
    shifted = psi[psi["psi"] > PSI_SHIFTED]
    if len(shifted):
        top = ", ".join(shifted["feature"].head(3))
        out.append(_i("Medium", f"{len(shifted)} model inputs have drifted (PSI over {PSI_SHIFTED})",
                      f"Largest: {top}. Reference period ends {psi['reference'].iloc[0]}.", "Consider retraining before relying on current scores."))
    else:
        out.append(_i("Info", "No model input has drifted beyond the threshold", f"PSI is at or under {PSI_SHIFTED} for every input."))
    base = sens[sens["param"] == "base"][metric].iloc[0]
    joint = sens[sens["param"] == "joint"].set_index("setting")
    sens = sens[sens["param"] != "joint"]
    sp = sens[sens["param"] != "base"].pivot(index="param", columns="setting", values=metric)
    rng = (sp.max(axis=1) - sp.min(axis=1)).sort_values(ascending=False)
    if len(rng) and rng.iloc[0] > 0:
        out.append(_i("Info", f"Most influential assumption: {rng.index[0].replace('_', ' ')}",
                      f"Moving it between low and high shifts {metric.replace('_', ' ')} by {rng.iloc[0]:.4g} (base {base:.4g}).",
                      "Treat results as a range." if rng.iloc[0] > 0.05 * abs(base) else "Results are robust to assumptions."))
    if len(joint) == 2:
        lo, hi = sorted((float(joint.loc["adverse", metric]), float(joint.loc["benign", metric])))
        out.append(_i("Medium" if abs(hi - lo) > 0.05 * abs(base) else "Info", f"With every assumption moved together, {metric.replace('_', ' ')} ranges {lo:.4g} to {hi:.4g}",
                      f"Base {base:.4g}. One-at-a-time bars miss how assumptions compound.", "Quote the stress result as this range, not the base value."))
    if len(bt):
        top = int((bt["pd_pctile"] >= 90).sum())
        out.append(_i("Info", f"{top} of {len(bt)} banks that failed in 2023 were in the top 10% of model risk a year earlier",
                      f"Lowest rank among them: percentile {bt['pd_pctile'].min():.0f}.",
                      "Anecdotal: five failures cannot support a statistical claim, and absolute PDs were low. Use rank, not level."))
    return _sort(out)
