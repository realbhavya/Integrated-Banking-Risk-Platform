# Integrated Banking Risk Intelligence Platform

Risk scoring, failure early warning, forecasting and **cross-risk stress testing for every FDIC-insured
US bank** (about 4,300 today; 715k bank-quarters since 2001), built entirely on free public data, with
an explainable analyst dashboard, a REST API and MLflow-tracked models.

## Demo

![Dashboard demo: searching a bank, hovering charts and definitions, switching stress scenarios, and reading the model-validation page](docs/demo/demo.gif)

*A 70-second captioned walkthrough with a visible cursor: searching a bank, hovering definitions and charts, changing the history window, opening the score breakdown, switching stress scenarios, tracing a shock through the knowledge graph and reading the model-validation page. [Full-quality MP4](docs/demo/demo.mp4) (100 seconds, 1280x720).*

![Bank profile page](docs/screenshots/bank-profile.png)

**Stack:** Python 3.12 · Parquet lake (bronze / silver / gold) + DuckDB · scikit-learn, LightGBM,
statsmodels, ruptures · NetworkX + SciPy · MLflow · FastAPI · Streamlit + Plotly · Docker

---

## Contents

1. [Demo](#demo)
2. [What it does](#what-it-does)
3. [Screenshots](#screenshots)
4. [Headline results](#headline-results)
5. [Quick start](#quick-start)
6. [Using the dashboard](#using-the-dashboard)
7. [Architecture](#architecture)
8. [Data sources](#data-sources)
9. [Methodology](#methodology)
10. [Validation and honest limits](#validation-and-honest-limits)
11. [Keeping data fresh](#keeping-data-fresh)
12. [Configuration](#configuration)
13. [CLI and API reference](#cli-and-api-reference)
14. [Project layout](#project-layout)
15. [Testing](#testing)
16. [Docker](#docker)
17. [Known gaps and roadmap](#known-gaps-and-roadmap)
18. [Disclaimer and data credits](#disclaimer-and-data-credits)

---

## What it does

- **Scores every bank on eleven risk domains**: the eight banking risk areas (credit, market,
  liquidity, capital, operational, cyber, climate, model risk) plus interest-rate risk in the banking
  book, concentration and contagion. Each domain score is a peer percentile (100 = riskiest in the
  bank's peer group).
- **Early warning.** A LightGBM model estimates the probability a bank fails within four quarters,
  with a logistic challenger, an anomaly detector and change-point detection on key series.
- **Forecasting.** Four-quarter-ahead forecasts of charge-offs, deposit growth and non-performing loans.
- **Cross-risk stress testing.** A vectorised nine-quarter engine driven by the Federal Reserve's
  supervisory scenarios, a 2022 rate-shock replay, and cyber and climate overlays. It iterates second-round
  effects (deposit runs, fire sales, contagion through a bank graph) to a fixed point.
- **Knowledge graph.** Traces how a shock moves from its driver through asset quality and deposit
  pressure to credit losses, capital depletion and regulatory exposure, with the evidence for every edge.
- **Explainability built in.**
  - Plain-language definitions on hover for every metric and abbreviation.
  - A "Key takeaways" panel on every page: rule-based, deterministic findings with evidence and a suggested action.
  - Optional AI-written summary using **your own** API key (Anthropic, OpenAI, Gemini or any OpenAI-compatible
    endpoint). A reply is discarded, and the rule-based text shown with the reason, if it adds numbers or causal claims not in the data.
  - "Why is this score high?" breaks any domain score into exact per-metric points, and model drivers use exact TreeSHAP.
- **Model validation and model risk (SR 11-7 style).** Champion-vs-challenger benchmarks, ROC / precision-recall /
  calibration / capture curves, crisis-versus-calm tests, feature drift (PSI), a change-point false-alarm test
  and an assumption-sensitivity range for stress results.
- **Fresh by default.** The platform pulls only data it does not already hold and recomputes only when something changed.

## Screenshots

| Stress tests | Model validation |
|---|---|
| ![Stress tests](docs/screenshots/stress-tests.png) | ![Model validation](docs/screenshots/model-validation.png) |

## Headline results

Real data, reproducible with `brisk all`. Figures are out of time unless marked in-sample. Read them together
with [Validation and honest limits](#validation-and-honest-limits).

| Check | Result |
|---|---|
| Failure early warning, trained ≤2008Q4 with a 12-month label gap, tested 2010–12 (855 failures) | **AUC 0.988**, 96% of failures in the riskiest 5% of scores; PR-AUC 0.52. Challengers land in the same range (logistic regression PR-AUC 0.60, extra trees 0.59) |
| Same model in a calm period (trained ≤2017, tested 2019–22, 40 failures) | AUC 0.975, PR-AUC 0.33, 78% of failures in the riskiest 5%. Predicted level 0.019% vs actual 0.049%: **use PD to rank banks, not as an exact probability** |
| 2023 failures, model trained on data ≤2021, scored on 2022-Q4 (5 failures) | AUC 0.91. Signature in the riskiest 5.5% of banks, First Republic 11%, **SVB only 21%**. Anecdotal: five events cannot support a statistical claim |
| SVB / Signature / First Republic on cross-domain metrics, 2022-Q4 (no model fitting) | CET1 after unrealised securities losses **2.7% / 7.6% / 6.4%**, worse than 99% / 91% / 96% of banks; uninsured deposits worse than ≥98% of banks |
| Composite risk score as a failure predictor | AUC 0.86, weaker than the failure model because averaging 10 domains dilutes the signal. Watch / elevated bands are calibrated on history: from 55 and 63, where banks failed within a year 3× and 8× as often as average |
| Change-point detection (PELT) | 79% of 589 failed banks had a worsening shift in the two years before failure vs 47% of survivors (lift 1.69). **A shuffled-quarters test shows the flags fire on chance too**: real-to-chance ratio 1.69 (deposit growth), 1.31 (unrealised loss), 1.14 (NPL) and 0.83 (uninsured share), so a single flag is weak evidence |
| Four-quarter-ahead forecasts (rolling-origin backtest 2012 / 16 / 20 / 23) | RMSE below naive persistence by 21% (NCO rate), 19% (deposit growth), 11% (NPL ratio) |
| Regulatory exposure: P(OCC enforcement action in 4 quarters), train ≤2015, test 2016+ | AUC 0.81 (base rate 3.2%); consumer-harm actions AUC 0.84 (base rate 0.4%) |
| Credit model "GFC replay": 2007-Q4 balance sheets, actual 2008–10 macro | Projected industry NCO rate 1.0% → 2.5% peak vs actual 1.0% → 3.0% |
| Fed 2026 Severely Adverse, 4,338 banks | System CET1 14.3% → 13.5%; 40 banks fall below 4.5%. The decline is smaller than the Fed's published aggregate because there is no global market shock or counterparty-default component |
| Compounding multiplier (integrated losses ÷ sum of channels run alone) | **1.05×** for the system; 1.00× baseline; up to 13× for individual run-prone banks |
| Stress sensitivity | Only the contagion edge weights move the system result: ×0.5 / ×2 gives 1.02× / 1.07× and 24 / 53 banks breaching. With **all assumptions moved together**, banks breaching range 24 to 53 and the multiplier 1.02× to 1.07× |

Three findings from the cross-risk data, reported as measured:

- **Cyber.** Across 87 matched bank incidents, deposits showed no measurable flight (−0.1pp abnormal growth,
  t = −0.2). Charge-offs rose 0.2pp relative to peers (t = 1.8); listed banks lost 0.8% of market value around
  disclosure (t = −1.7, n = 33). The cyber-outage scenario costs $4.0bn and does not compound in a calm economy (1.003×).
- **Climate.** Major disaster declarations in a bank's counties have **not** raised its charge-offs (t = −0.4 across
  349k bank-quarters), suggesting insurance and federal aid absorb the damage. Deposit growth is 0.2pp lower in hit
  counties (t = −5.1). The physical-climate scenario costs only $0.6bn system-wide.
- **The 2023 failures.** A credit-style model trained on earlier failures ranks SVB as only moderately risky.
  Liquidity, interest-rate and model-risk views flag it: its inputs sat outside the models' training range more than
  98% of banks' did. That is the case for an *integrated* platform.

## Quick start

Requires Python 3.11 to 3.13. The first full run downloads public data (about 15 minutes) and needs a few GB of disk.

```bash
uv venv --python 3.12 && uv pip install -e ".[dev]"     # or: python -m venv .venv && pip install -e ".[dev]"
brisk all                  # ingest (cached) → build → train → stress
brisk dashboard            # http://localhost:8501
brisk api                  # http://localhost:8000/docs
mlflow ui --backend-store-uri sqlite:///mlflow.db        # experiments, metrics, artefacts
```

Steps also run one at a time: `brisk ingest --since 2001`, `brisk build`, `brisk train`, `brisk stress`.
For customer-harm data, download the CFPB complaints CSV (zip) to `data/manual/complaints.csv.zip` before
ingesting. It is streamed, so the 6 GB file needs little memory; the pipeline skips it when absent.

> The dashboard must start from `src/brisk/dashboard/` so Streamlit finds its theme. `brisk dashboard` does this for you.

## Using the dashboard

| Page | What you get |
|---|---|
| **Bank profile** | Search any bank. Composite score, failure probability and anomaly percentile with sparklines; a now-vs-year-ago chart across the 11 domains; top alerts; key takeaways; composite history with calibrated watch / elevated bands and regime-shift markers; failure-probability history with the in-sample years shaded; actual metric values against peers and the whole system; forecasts; a "Why is this score high?" breakdown; model drivers |
| **Watchlist** | The banks with the highest four-quarter failure probability, plotted against composite score and size, with takeaways and CSV export |
| **Stress tests** | Choose a scenario. System CET1 path, banks breaching, integrated losses and compounding multiplier; losses by channel per quarter; any bank's CET1 path; the most vulnerable banks |
| **Knowledge graph** | A Sankey of how a shock reaches a chosen bank, its outcomes and exposures, contagion sources, cyber incidents and nearby disasters, and the causal edges with their evidence |
| **Model validation & model risk** | Champion-vs-challenger benchmark and curves, crisis-versus-calm test, composite validation, stress sensitivity with the joint range, feature drift, model inventory, 2023 backtest, change-point false-alarm test, and what the failure label cannot see |

Header controls: history range (1Y / 3Y / 10Y / All), CSV export, and a data-freshness badge. The sidebar's
**AI summary settings** accept a provider, model and API key. The key lives only in your browser session; it is
never written to disk or logged (or set an environment variable instead, see [Configuration](#configuration)).

## Architecture

```
ingest ──► bronze (raw) ──► silver (typed panels, events) ──► gold (features, scores, results)
                                   │
   features + peer groups (size band × KMeans business model, smoothed over 4 quarters)
                                   │
 early warning · anomaly · forecasting · change-points · 11 risk domains (MLflow-tracked)
                                   │
   bank graph + DebtRank ──► cross-risk stress engine (Fed scenarios, 2022 replay, cyber, climate)
                                   │
        sensitivity (tornado + joint range) ──► model risk ──► knowledge graph
                                   │
        validation (benchmark, regimes, composite bands) · explain (TreeSHAP)
                                   │
                FastAPI (/docs)  ·  Streamlit dashboard  ·  MLflow UI
```

| Module | What it does |
|---|---|
| `domains/credit.py` | Asset-quality metrics and a loan-weighted fixed-effects NCO model on Fed macro variables, with LightGBM as an out-of-time challenger |
| `domains/market.py` | 1-day VaR 99% / ES 97.5% (historical and EWMA) on bank equities; AFS mark-to-market loss under +200bp |
| `domains/liquidity.py` | LCR-style proxy, funding mix, and a deposit-run model calibrated on the March 2023 run |
| `domains/irrbb.py` | EVE under the six Basel IRRBB shocks; duration scale calibrated to the actual 2022 change in unrealised losses |
| `domains/capital.py` | CET1, leverage, buffers, CET1 after unrealised losses, asset-weighted PPNR model |
| `domains/concentration.py` | CRE and construction exposure against the 2006 guidance, loan-book HHI |
| `domains/operational.py` | Basel III SA Business Indicator capital, OCC enforcement history, regulatory-exposure and consumer-harm models, CFPB complaint intensity |
| `domains/contagion.py` | Graph edges (holding-company links, return correlation, run-profile similarity) and DebtRank |
| `domains/cyber.py` | Incident history, OCC IT findings, and an incident event study that calibrates the cyber stress channel |
| `domains/climate.py` | Deposit-weighted county hazard, disaster exposure, fixed-effects estimates of disaster effects on NCO and deposits |
| `domains/model_risk.py` | Model inventory from MLflow, PSI feature drift, per-bank champion/challenger disagreement, out-of-support share, stress range |
| `models/early_warning.py` | P(failure within 4 quarters): LightGBM plus logistic challenger, out-of-time validation with a label gap |
| `models/validation.py` | Benchmark against challengers, crisis-versus-calm regimes, exits without failure |
| `models/forecast.py` | Global LightGBM four-quarter forecasts with a rolling-origin backtest vs naive and AR(1) |
| `models/changepoint.py` | PELT on each bank's series, validated against failures, with a shuffled-quarters false-alarm test |
| `models/anomaly.py` | Isolation Forest on peer-relative levels and shifts, with top drivers |
| `explain.py` | Exact score breakdowns and TreeSHAP drivers for the three production models |
| `stress/engine.py` | Vectorised nine-quarter projection; second round solved to a fixed point each quarter; overlays; tornado and joint sensitivity |
| `graph/knowledge.py` | Cross-risk knowledge graph (11k nodes, 77k edges) and `explain(cert, scenario)` |
| `freshness.py` | Incremental refresh, staging recompute and atomic swap |
| `insights.py`, `narrate.py` | Deterministic findings; optional LLM rephrasing with grounding checks |

## Data sources

All free. Pulled automatically unless noted. **No API key is needed for any source.**

| Source | Used for |
|---|---|
| FDIC BankFind API: `financials`, `institutions`, `failures` | 112 call-report fields per bank-quarter; holding-company links; 590 failures since 2001 as labels |
| FDIC Summary of Deposits | Each bank's deposits by county: its physical footprint |
| FEMA National Risk Index; OpenFEMA disaster declarations | County hazard scores; 26k county-level weather and climate disasters since 2000 |
| Federal Reserve stress-test files (Historic, Baseline, Severely Adverse) | Macro history for the satellite models and the scenario paths |
| OCC enforcement-action export | Formal actions, penalties, BSA/AML, IT/GLBA, consumer-law matters for national banks |
| California AG breach notices; SEC 8-K Item 1.05 (EDGAR full-text search) | Real cyber incidents: 136 notices matched to 51 banks |
| CFPB consumer complaint database (**manual download**) | Complaint intensity per $bn of deposits |
| Yahoo Finance via `yfinance` | Daily prices of 44 listed bank holding companies |

Dollar amounts are in $ thousands, as reported in call reports. Outside organisation names are matched to banks by
normalised name; names shared by more than one active bank are dropped, not guessed, and breaches at non-bank
parent companies are excluded.

## Methodology

### Scores
- **Domain score** = mean peer percentile of the domain's metrics within (quarter, peer group). A bank must report at
  least half of a domain's metrics to be scored.
- **Peer groups** = size band × business model (KMeans on a four-quarter average loan mix). Banks over $10B are
  grouped by size only ($10-100B and >$100B); groups under 10 members fall back to a wider group.
- **Composite** = mean of the 10 domain scores (model risk excluded). Averaging compresses scores toward 50, so
  *watch* and *elevated* bands are calibrated on history: the lowest scores from which the next-year failure rate is at
  least 3× and 8× the overall rate. They are stored in `gold.composite_bands` and re-derived on every build.
- Scores are **relative by construction**. They cannot show the whole system worsening, so the dashboard also plots
  raw metric values against peers and the all-bank median.

### Failure model
LightGBM on 24 CAMELS-style ratios; label = failed within 365 days of the report date. Out-of-time tests drop the
12 months of training rows whose labels would look into the test window. The production model trains on every quarter
whose label window has fully elapsed.

### Stress engine, one quarter
1. **First round.** Charge-offs come from the NCO model; provisions keep reserves at four quarters of forward losses.
   Securities reprice by duration × rate move (AFS losses hit CET1 only above $700bn of assets, the AOCI rule).
   Trading, operational, cyber and disaster losses are added; the PPNR model offsets them.
2. **Second round, iterated to convergence.** Run intensity = uninsured share × unrealised losses / CET1, scaled by
   VIX, with full uninsured flight below 4.5% CET1. Outflows are met from cash, then securities sales (which realise
   losses and move prices), then borrowing, then loan sales at a haircut. **DebtRank** spreads capital depletion
   through the bank graph.
3. **Outputs.** Each bank's CET1 path and breach quarter, customer deposits at disrupted banks, losses by channel,
   and the integrated-vs-standalone multiplier.

### Knowledge graph
Drivers (unemployment, house and CRE prices, spreads, rates, VIX, cyber incidents, disasters, enforcement) link to risk
states (asset quality, unrealised losses, deposit pressure, capital) and outcomes (credit losses, capital depletion,
liquidity stress, customer harm, regulatory exposure). Each causal edge carries its weight and evidence: a fitted
coefficient with its t-statistic, or the engine assumption it encodes. `explain()` splits a bank's stressed loss into
channel paths that sum exactly to the engine's total.

## Validation and honest limits

This project was independently reviewed for logical loopholes, and the findings drove changes. What is and is not
established:

**Fixed during review**
- Out-of-time tests used to leak future labels; they now keep a 12-month gap. This cut the production model's PR-AUC
  from 0.67 to 0.52 and reversed the earlier conclusion that LightGBM was near the best: logistic regression and
  extra trees score higher on PR-AUC. The production model is unchanged and the benchmark is on the dashboard.
- The composite's fixed 75 "elevated" line was unreachable (maximum score 74.6); bands are now data-calibrated.
- Peer groups were unstable between builds and lumped a $10B bank with a $2T one; they are now smoothed and split by size.
- The failure probability is validated in a crisis and a calm period; its level does not transfer between them.
- Change-point flags now carry a measured false-alarm rate; the AI-summary guard rejects unsupported causal wording.
- The 2023 backtest is labelled anecdotal (five failures).

**Still true**
- **Failure labels see only formal failures.** About 10.6 banks left the data without failing for every one that failed.
  A distressed bank absorbed by a merger looks like a healthy negative, so recorded failure rates are a floor.
- **The model leans on solvency.** Texas ratio and leverage carry about half of its gain, so much of the signal is
  already-visible insolvency. Removing solvency and asset-quality features leaves AUC at 0.98 in the crisis test.
- **Historical PDs are in-sample.** The dashboard shades and labels them; true out-of-sample PD history would need a
  rolling retrain per quarter.
- **Composite bands are calibrated in-sample** over all years and dominated by the 2009-12 wave. Treat them as triage.
- **Stress parameters are judgement, not estimates** (all in `stress.engine.Params` and `domains.contagion`): fire-sale
  depth, loan haircut, borrowing capacity, operational loss rate, contagion edge scales, the VIX panic gate, the cyber
  incident cost. Quote stress results as the **joint range**, not the base value. There are no management actions, no
  global market shock or counterparty-default component, balance sheets and RWA are held constant, and the loss
  response is estimated from one historical cycle. About 40% of charters file under the CBLR; for them Tier 1 stands in
  for CET1 and RWA ≈ 65% of assets.
- **Reporting lag.** Banks file 30 to 60 days after quarter end, so scores describe the quarter-end, not today.
- **Cyber coverage is partial** (California notices and SEC filers, matched by name); most banks have no recorded
  incident, which is not evidence they had none. Climate covers physical risk only.
- **Customer-harm and regulatory labels exist only for OCC-supervised banks;** CFPB complaints match about 7% of volume.
- **Anomaly percentile always flags 5% of banks** by construction; it ranks unusualness, it does not prove a problem.
- **Attributions are associative.** TreeSHAP and score breakdowns say what drove a number, not what causes risk.
- **PSI** compares the latest quarter with all training history, so structural growth (e.g. `log_assets`) shows as drift.
- A small peer fallback group (`<$100M Mixed`) has only 4 banks.
- The run model is a cross-section of one episode (2023-Q1); the failed banks' points are in-sample.
- The 2022 replay does not breach SVB: its one-day run is faster than quarterly granularity can show.
- The credit satellite, climate and cyber models have not been independently reviewed.

## Keeping data fresh

`brisk refresh` pulls only what is new and recomputes only when something changed:

- a call-report quarter once enough banks have filed; price and disaster days since the last pull; other sources on a
  time-to-live and only written when their content changed;
- build / train / stress rerun on a **staging copy**, with the results swapped in per file, atomically, only if all succeed;
- a lock file ensures only one refresh runs however many people open the app.

`brisk refresh --check` shows what is due; `--force` pulls everything. The dashboard starts a refresh in the background
when opened and data is due (at most once per `BRISK_PROBE_HOURS`), shows a status badge, and switches to the new data
without a restart. Quarters FDIC restates later are not re-fetched; delete that quarter's `data/bronze/fin_*.parquet`
and the next refresh pulls it again. The CFPB complaints file is still manual.

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `BRISK_DATA` | `./data` | Data lake location |
| `MLFLOW_TRACKING_URI` | `sqlite:///mlflow.db` | MLflow backend |
| `BRISK_AUTO_REFRESH` | `1` | Set `0` to stop the dashboard starting refreshes |
| `BRISK_PROBE_HOURS` | `6` | Minimum hours between freshness probes |
| `BRISK_SEC_UA` | generic | Contact string declared to the SEC (optional) |
| `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `GEMINI_API_KEY`, `BRISK_LLM_KEY` | unset | Optional key for AI summaries; can also be typed into the sidebar for the session |

Never commit keys. The dashboard does not store the key it is given.

## CLI and API reference

```
brisk ingest [--since 2001]   pull public data into bronze/silver
brisk build                   features and peer groups
brisk train                   early warning, anomaly, forecasts, change-points, domains, summary, explain, validation
brisk explain                 per-bank feature contributions for the three production models
brisk validate                benchmark the failure model against challengers
brisk stress                  scenarios, sensitivity, model risk, knowledge graph
brisk refresh [--check|--force]
brisk api | brisk dashboard | brisk all
```

**API** (`http://localhost:8000/docs`): banks `/banks?q=`, `/banks/{cert}` (+ `/history`, `/risk/{domain}`, `/peers`,
`/graph`, `/forecasts`, `/changepoints`); `/watchlist`; `/alerts/changepoints`; stress `/stress`, `/stress/{scenario}`,
`/stress/{scenario}/{cert}`, `/stress-sensitivity`; knowledge graph `/kg/causal`, `/kg/explain?cert=&scenario=`,
`/kg/evidence`; models `/models/inventory`, `/models/psi`, `/models/ews/backtest-2023`.
Domains: `credit market liquidity irrbb capital concentration operational contagion cyber climate model_risk`.
Scenarios: `baseline severely_adverse replay_2022 cyber_outage climate_physical`. Try cert `24735` (Silicon Valley Bank).

## Project layout

```
src/brisk/
  ingest/        public-data pullers (FDIC, Fed, OCC, FEMA, SEC, CFPB, markets)
  domains/       the 11 risk-domain scorers
  models/        early warning, validation, forecast, change-point, anomaly, peers
  stress/        stress engine and sensitivity
  graph/         knowledge graph
  dashboard/     Streamlit app, charts, theme tokens, .streamlit/config.toml
  explain.py  insights.py  narrate.py  glossary.py  freshness.py  service.py  api.py  cli.py  pipeline.py
tests/           47 tests
docs/screenshots/
DESIGN.md        the dashboard's design system
```

## Testing

```bash
pytest          # 47 tests: engine maths, ratios, change-points, insights, explanations, freshness, theme drift
```

Unit tests cover the stress engine (convergence, compounding), DebtRank, Basel shocks, change-point detection, score
decomposition (points sum exactly to stored scores), the freshness logic, insight rules and the AI-summary guard.
There are no browser tests; dashboard pages were checked with Streamlit's headless `AppTest` and screenshots.

## Docker

```bash
docker compose run --rm pipeline          # build the data (or run `brisk all` on the host)
docker compose up -d api dashboard mlflow # API :8000, dashboard :8501, MLflow :5001
```

Containers share `./data` with the host. MLflow tracking is kept separate: container runs go to
`./mlflow/mlflow.db` and `./mlruns`; host runs go to `./mlflow.db`. Don't copy the host database into `mlflow/`: its
artefact paths are Windows paths the container cannot reach. The compose file has not been exercised since the
dashboard redesign.

## Known gaps and roadmap

- Decide whether to promote a challenger (logistic regression or extra trees) as production model.
- Rolling retrain for genuinely out-of-sample PD history.
- Automatic CFPB download; re-fetch of restated quarters.
- Workspace selector and Filter controls from the original design brief; shorter history ranges (1D / 7D / 30D).
- Mobile-width layout has not been checked.

## Licence

Released under the [MIT License](LICENSE).

## Disclaimer and data credits

This is an analytical and educational project built on public data. It is **not** investment, credit, supervisory or
regulatory advice, and its scores are not a substitute for a bank's own risk management or a supervisor's judgement.
Models can be wrong, data lags, and the stress results rest on assumptions listed above.

Data courtesy of the FDIC, the Federal Reserve, the OCC, FEMA, the SEC, the California Attorney General, the CFPB and
Yahoo Finance. Please observe each source's terms of use.
