"""Plain-language meaning of every factor on the dashboard. One source for tooltips, the glossary
expanders and the LLM prompt. Each entry: what it is, why it matters, how to read a value."""
import re

GLOSSARY = {
    "composite_score": ("Composite risk score",
        "Average of the bank's 10 risk-domain scores (model risk is excluded), each a percentile rank within its peer group.",
        "Shows how much of the bank's risk is above what similar banks carry.",
        "0-100 average of the 10 domain percentiles; 50 = typical. Watch and elevated bands are calibrated on history: the score from which banks failed within a year 3x and 8x as often as average. Averaging compresses scores toward 50, so the bands sit near 55 and 63, not 75."),
    "peer_percentile": ("Peer percentile",
        "The bank's rank among banks of similar size and business model, not an absolute measure.",
        "A bank can look weak against all banks yet be normal for its peers (and the reverse).",
        "92 means riskier than 92% of peers."),
    "pd_4q": ("4-quarter failure PD",
        "Model-estimated probability that the bank fails within four quarters.",
        "The headline early-warning number. Rank matters more than the absolute level.",
        "Compare with the peer median and the watchlist. See Model validation for out-of-time accuracy."),
    "anomaly": ("Anomaly percentile",
        "How unusual the bank's ratios are as a combination, compared with its peers.",
        "Catches odd balance sheets that no single ratio flags.",
        "95 and above is unusual. The listed drivers are the ratios that stand out most."),
    "peer_group": ("Peer group",
        "Banks of similar size band and business model, used as the comparison set for every percentile.",
        "Percentiles only mean something against the right comparison set.", "A label, e.g. $1-10B Residential."),
    "credit": ("Credit risk", "Chance that borrowers do not repay.",
        "Loan losses are the most common cause of bank failure.", "Look at NPL ratio, net charge-offs, Texas ratio."),
    "market": ("Market risk", "Losses from moves in prices, rates and spreads on securities and trading assets.",
        "Unrealised losses shrink capital the moment they must be realised.", "High = exposed to price swings."),
    "liquidity": ("Liquidity risk", "Ability to meet withdrawals without selling assets at a loss.",
        "Runs, not losses, ended SVB and several 2023 failures.", "Watch uninsured deposit share and loan-to-deposit ratio."),
    "irrbb": ("Interest rate risk (IRRBB)", "Sensitivity of the bank's economic value and income to interest-rate changes in its banking book.",
        "Long fixed-rate assets funded by short deposits lose value when rates rise.", "EVE worst case relative to Tier 1 capital."),
    "capital": ("Capital risk", "Thinness of the loss-absorbing buffer relative to risk-weighted assets.",
        "Capital is what stands between losses and failure.", "Lower capital ratios give a higher score."),
    "concentration": ("Concentration risk", "Reliance on a few loan types, borrowers or funding sources.",
        "One shock can hit everything at once.", "High = less diversified."),
    "operational": ("Operational risk", "Losses from failed processes, people, systems, fraud or legal action.",
        "Enforcement actions and complaints often precede wider trouble.", "High = more incidents or actions relative to peers."),
    "contagion": ("Contagion risk", "Exposure to losses spreading from other banks through links in the system graph.",
        "A healthy bank can be hurt by connected weak banks.", "High = strongly linked to risky banks."),
    "cyber": ("Cyber risk", "Likelihood and cost of a cyber incident, calibrated on past incidents.",
        "Outages can trigger deposit outflows.", "High = more exposed than peers."),
    "climate": ("Climate risk", "Exposure of the bank's lending footprint to disasters (FEMA events in its counties).",
        "Physical damage raises loan losses locally.", "High = footprint hit more often."),
    "model_risk": ("Model risk", "How much the bank's stress results change when model assumptions change.",
        "Results that swing with assumptions deserve less trust.", "High = sensitive."),
    "cet1": ("CET1 ratio", "Common equity Tier 1 capital divided by risk-weighted assets: the purest loss buffer.",
        "Below 4.5% the bank breaches the regulatory minimum.", "Higher is safer. Compare with the 4.5% line."),
    "breach": ("CET1 breach", "A bank whose CET1 ratio falls below 4.5% in the scenario.",
        "Breaches are where regulators would act and depositors worry.", "Count of banks and the first quarter it happens."),
    "multiplier": ("Compounding multiplier", "Integrated losses divided by the sum of losses if each risk channel ran alone.",
        "Above 1.0x means risks amplify each other, so channel-by-channel analysis understates losses.", "1.05x = 5% extra loss from interaction."),
    "integrated_loss": ("Integrated losses", "Total scenario losses with all risk channels interacting.",
        "The system-level size of the shock.", "Compare with system capital."),
    "change_point": ("Regime shift (PELT)", "A statistically detected point where a series moves to a new average level.",
        "Early sign that a bank's behaviour changed, before the level looks alarming.", "'Risky' = the shift is in the worsening direction."),
    "psi": ("Feature drift (PSI)", "Population Stability Index: how far a model input has moved since training.",
        "Drifted inputs make a model's output less reliable.", "Under 0.10 stable; 0.10-0.25 watch; over 0.25 shifted."),
    "nco": ("Net charge-off rate", "Loans written off minus recoveries, as a share of loans, annualised.",
        "Direct measure of realised credit losses.", "Compare projected with actual in the replay."),
    "npl": ("NPL ratio", "Non-performing loans as a share of loans.", "Early sign of credit trouble.", "Rising quarter on quarter is the warning."),
    "uninsured": ("Uninsured deposit share", "Deposits above the insurance limit, as a share of total deposits.",
        "Uninsured depositors are first to leave in a panic.", "Higher = more run risk."),
    "ul_t1": ("Unrealised loss / Tier 1", "Paper losses on securities relative to Tier 1 capital.",
        "If forced to sell, these losses hit capital directly.", "Higher = less buffer."),
    "contagion_source": ("Contagion links", "Banks whose weakness would transmit losses to this bank; weight = strength of link.",
        "Shows who this bank depends on.", "Larger weight = stronger channel."),
    "backtest": ("2023 backtest", "Model trained on data through 2021, then ranked banks at 2022-Q4; shows where the banks that failed in 2023 landed.",
        "The honest test of an early-warning model: it did not see the outcome.", "Higher percentile = flagged earlier."),
}


def term(key: str) -> tuple[str, str, str, str]:
    return GLOSSARY[key]


def tip(key: str) -> str:
    """Hover text: what it is, why it matters, how to read it."""
    _, what, why, read = GLOSSARY[key]
    return ab(f"{what} {why} {read}")


def entries(keys: list[str]) -> list[tuple[str, str, str, str]]:
    return [GLOSSARY[k] for k in keys if k in GLOSSARY]


# Underlying metrics and model features: name -> (label, what it measures, higher means). Used by the
# "why is this score high" breakdown. Definitions follow the domain module docstrings.
METRICS = {
    "dep_growth": ("Deposit growth", "Growth in total deposits.", "faster inflow (a sudden drop is the warning)"),
    "npl_ratio": ("NPL ratio", "Loans 90+ days past due or not accruing, as a share of loans.", "more bad loans"),
    "nco_rate": ("Net charge-off rate", "Loans written off net of recoveries, annualised, as a share of loans.", "more realised credit losses"),
    "texas_ratio": ("Texas ratio", "Bad assets divided by tangible capital plus loan-loss reserves.", "bad assets are large relative to the cushion"),
    "pd30_ratio": ("30-89 days past due", "Loans 30-89 days late, as a share of loans: the early stage of delinquency.", "more loans starting to slip"),
    "alll_coverage": ("Reserve coverage", "Loan-loss reserves relative to non-performing loans.", "a thicker reserve cushion (so lower risk)"),
    "alll_ratio": ("Reserve ratio", "Loan-loss reserves as a share of loans.", "a thicker reserve cushion"),
    "loan_growth": ("Loan growth", "Year-on-year growth in loans.", "faster growth, which often means looser underwriting"),
    "asset_growth": ("Asset growth", "Year-on-year growth in total assets.", "faster growth than peers"),
    "var99_hs": ("Equity VaR 99%", "Worst one-day stock loss expected on 99% of days (historical simulation), for listed banks.", "a more volatile share price"),
    "es975_hs": ("Expected shortfall 97.5%", "Average loss on the worst 2.5% of days (FRTB measure).", "heavier tail losses"),
    "afs_up200_to_t1": ("Securities loss if rates +2% / Tier 1", "Estimated fall in available-for-sale securities if rates rise 200bp, relative to Tier 1 capital.", "rate rises would eat more capital"),
    "trading_ratio": ("Trading assets / assets", "Trading assets as a share of total assets.", "more exposure to market prices"),
    "lcr_proxy": ("Liquidity coverage proxy", "Liquid assets relative to estimated 30-day stressed outflows (an LCR-style approximation).", "more liquidity (so lower risk)"),
    "uninsured_ratio": ("Uninsured deposit share", "Deposits above the insurance limit as a share of deposits.", "more deposits that can run"),
    "brokered_ratio": ("Brokered deposit share", "Deposits gathered through brokers, as a share of deposits.", "less sticky funding"),
    "wholesale_ratio": ("Wholesale funding share", "Funding from borrowings and large market sources, as a share of assets.", "more reliance on funding that can disappear"),
    "ldr": ("Loan-to-deposit ratio", "Loans divided by deposits.", "less liquid balance sheet"),
    "liquid_ratio": ("Liquid assets share", "Cash and easily sold securities as a share of assets.", "more liquidity (so lower risk)"),
    "run_rate_2023": ("Modelled run rate", "Deposit outflow the model expects, calibrated on the March 2023 bank run, from uninsured share and unrealised losses.", "a larger expected outflow in a panic"),
    "eve_worst_to_t1": ("Worst-case rate shock / Tier 1", "Change in economic value of equity under the worst of six Basel rate shocks, relative to Tier 1 (a loss is negative).", "a smaller loss (so lower risk)"),
    "ul_to_t1": ("Unrealised loss / Tier 1", "Paper losses on securities relative to Tier 1 capital.", "more capital at risk if securities must be sold"),
    "nii_up200_to_nii": ("Income change if rates +2%", "Change in net interest income over a year if rates rise 200bp, relative to current NII.", "income gains from rising rates (so lower risk)"),
    "sec_duration": ("Securities duration", "Average sensitivity of the securities portfolio to rate moves, in years.", "bigger losses per rate rise"),
    "cet1_ratio": ("CET1 ratio", "Common equity Tier 1 capital over risk-weighted assets.", "a thicker buffer (so lower risk)"),
    "lev_ratio": ("Leverage ratio", "Tier 1 capital over total assets.", "a thicker buffer (so lower risk)"),
    "tce_ratio": ("Tangible common equity ratio", "Common equity net of intangibles, over tangible assets.", "a thicker buffer"),
    "cet1_ul_adj": ("CET1 after unrealised losses", "CET1 ratio if securities losses were fully recognised.", "a thicker buffer even after paper losses"),
    "roa": ("Return on assets", "Profit as a share of assets.", "more profit to absorb losses (so lower risk)"),
    "nim": ("Net interest margin", "Net interest income as a share of earning assets.", "stronger core earnings"),
    "eff_ratio": ("Efficiency ratio", "Operating costs as a share of revenue.", "a costlier bank"),
    "sec_ratio": ("Securities share", "Securities as a share of assets.", "more of the balance sheet in securities"),
    "ore_ratio": ("Foreclosed property share", "Other real estate owned as a share of assets.", "more repossessed property"),
    "log_assets": ("Size (log assets)", "Natural log of total assets.", "a larger bank"),
    "cre_to_cap": ("CRE loans / capital", "Commercial real estate loans relative to Tier 1 capital plus reserves (guidance level: 300%).", "more exposure to one property cycle"),
    "cld_to_cap": ("Construction loans / capital", "Construction and land development loans relative to capital plus reserves (guidance level: 100%).", "more exposure to building cycles"),
    "loan_hhi": ("Loan concentration (HHI)", "Herfindahl index across eight loan categories.", "a less diversified loan book"),
    "op_charge_to_t1": ("Operational capital charge / Tier 1", "Basel standardised operational-risk capital, from the bank's fee, interest and trading income, relative to Tier 1.", "operational risk takes more capital"),
    "enf_severity_3y": ("Enforcement severity (3y)", "Sum of severity scores of OCC enforcement actions started in the last 3 years.", "more or tougher supervisory actions"),
    "enf_active": ("Active enforcement actions", "Number of OCC actions currently open.", "more open supervisory issues"),
    "consumer_actions_3y": ("Consumer-law actions (3y)", "OCC actions citing consumer law, unfair practices, overdrafts, lending rules or restitution in the last 3 years.", "more consumer-protection problems"),
    "reg_pd_4q": ("Enforcement-action probability", "Model probability that an OCC enforcement action starts in the next 4 quarters.", "supervisors are more likely to act"),
    "consumer_pd_4q": ("Consumer-law action probability", "Model probability of a consumer-law or restitution action in the next 4 quarters.", "more likely consumer-harm action"),
    "complaints_per_bn": ("CFPB complaints per $bn deposits", "Consumer complaints in the last 4 quarters per billion dollars of deposits.", "more unhappy customers relative to size"),
    "vulnerability": ("Incoming contagion weight", "Sum of loss shares this bank would take from other distressed banks.", "more exposed to others' failures"),
    "debtrank_impact": ("DebtRank impact", "How much system distress spreads if this bank is distressed.", "a more systemically damaging bank"),
    "cyber_events_3y": ("Cyber incidents (3y)", "Breach notices and SEC cyber disclosures matched to the bank in the last 3 years.", "more past incidents"),
    "it_actions_3y": ("IT supervisory actions (3y)", "OCC actions citing IT controls, information security or third-party risk in the last 3 years.", "weaker IT supervision record"),
    "eal_rate": ("Expected annual disaster loss", "Deposit-weighted FEMA expected annual building loss rate of the counties where it takes deposits.", "a more disaster-prone footprint"),
    "top_risk_share": ("Deposits in highest-risk counties", "Share of deposits in the top 10% of counties by FEMA risk score.", "more concentrated in risky places"),
    "dis_4q": ("Disaster exposure (4q)", "Share of deposits in counties with a climate-related major disaster declaration in the last 4 quarters.", "recently hit"),
    "pd_disagreement": ("Model disagreement", "Gap between the percentile ranks of the main failure model and the simpler logistic challenger.", "the two models see this bank differently"),
    "out_of_support": ("Out-of-range inputs", "Share of model inputs outside the range seen in training.", "models are extrapolating"),
    "stress_range_pp": ("Stress-result spread", "Spread of the bank's lowest stressed CET1 across assumption settings, in percentage points.", "results depend heavily on assumptions"),
}


def metric_label(name: str) -> str:
    return METRICS[name][0] if name in METRICS else name.replace("_", " ")


def metric_tip(name: str) -> str:
    return ab(f"{METRICS[name][1]} Higher means {METRICS[name][2]}.") if name in METRICS else ""


# Abbreviations used in labels and text.
ABBR = {
    "PD": "probability of default", "CET1": "common equity Tier 1", "NPL": "non-performing loans", "NCO": "net charge-offs",
    "PELT": "Pruned Exact Linear Time", "IRRBB": "interest rate risk in the banking book", "PSI": "Population Stability Index",
    "EVE": "economic value of equity", "NII": "net interest income", "LDR": "loan-to-deposit ratio", "ROA": "return on assets",
    "CRE": "commercial real estate", "CLD": "construction and land development", "HHI": "Herfindahl-Hirschman Index",
    "LCR": "liquidity coverage ratio", "VaR": "value at risk", "PPNR": "pre-provision net revenue",
    "FDIC": "Federal Deposit Insurance Corporation", "OCC": "Office of the Comptroller of the Currency",
    "CFPB": "Consumer Financial Protection Bureau", "SHAP": "SHapley Additive exPlanations",
}
_RE = re.compile(r"(?<![\w(])(" + "|".join(sorted(map(re.escape, ABBR), key=len, reverse=True)) + r")(?![\w])")


def ab(text):
    """Put the full form right after the first use of each abbreviation: 'CET1' -> 'CET1 (common equity Tier 1)'.
    Leaves it alone when the text already spells it out (followed by '(' or ':', or itself in brackets)."""
    if not isinstance(text, str):
        return text
    seen = set()

    def sub(m):
        k, rest = m.group(1), text[m.end():]
        if k in seen or rest.lstrip().startswith(("(", ":")) or rest.startswith(")"):
            return k
        seen.add(k)
        return f"{k} ({ABBR[k]})"
    return _RE.sub(sub, text)


# Raw table column names -> readable names, so a column reads "Failure probability, next 4 quarters (pd_4q)".
COLUMNS = {
    "pd_4q": "Failure probability, next 4 quarters", "composite_score": "Composite risk score", "anomaly_pctile": "Anomaly percentile",
    "anomaly_drivers": "Ratios that look unusual", "pd_pctile": "Failure-probability percentile (all banks)",
    "peer_pctile": "Failure-probability percentile (peers)", "fail_next_4q": "Failed within 4 quarters (1 = yes)",
    "pd_logit": "Failure probability, logistic challenger", "assets": "Total assets ($ thousands)", "CERT": "FDIC certificate",
    "NAME": "Bank", "STALP": "State", "REPDTE": "Report date", "peer_group": "Peer group", "target": "Quantity forecast",
    "current": "Current value", "forecast": "Forecast", "horizon_date": "Forecast date", "series": "Series", "before": "Average before",
    "after": "Average after", "shift": "Size of shift", "risky": "Worsening shift", "feature": "Model input", "psi": "Population Stability Index",
    "status": "Status", "reference": "Training period", "src_cert": "From (certificate)", "dst_cert": "To (certificate)",
    "src_name": "From bank", "dst_name": "To bank", "weight": "Link strength", "type": "Link type",
    "start_cet1_ratio": "Starting common equity Tier 1 ratio", "min_cet1_ratio": "Lowest common equity Tier 1 ratio",
    "cet1_drawdown_pp": "Capital drawdown (percentage points)", "breach_quarter": "First quarter below 4.5%",
    "total_loss": "Integrated loss ($ thousands)", "standalone_sum": "Sum of channels alone ($ thousands)", "multiplier": "Compounding multiplier",
    "credit_score": "Credit score", "liquidity_score": "Liquidity score", "irrbb_score": "Interest-rate (IRRBB) score",
    "capital_score": "Capital score", "quarter": "Quarter", "experiment": "Experiment", "run_name": "Run", "metric": "Metric", "value": "Value",
    "reg_pd_4q": "Enforcement-action probability, next 4 quarters", "consumer_pd_4q": "Consumer-law action probability, next 4 quarters",
    "cet1": "Common equity Tier 1 capital ($ thousands)", "credit_loss": "Credit loss", "market_loss": "Market loss", "op_loss": "Operational loss",
    "cyber_loss": "Cyber loss", "climate_loss": "Climate loss", "liquidity_loss": "Liquidity loss", "contagion_loss": "Contagion loss",
    "ppnr": "Pre-provision net revenue (PPNR)", "pd_disagreement": "Model disagreement",
}


def col_label(raw: str) -> str:
    """'Readable name (raw_name)' for known columns and metrics, otherwise the raw name unchanged."""
    name = COLUMNS.get(raw) or (METRICS[raw][0] if raw in METRICS else None)
    return f"{name} ({raw})" if name and name != raw else raw


def readable_list(csv: str) -> str:
    """'npl_ratio, ul_to_t1' -> 'NPL ratio, Unrealised loss / Tier 1'."""
    return ", ".join(metric_label(p.strip()) for p in (csv or "").split(",") if p.strip())
