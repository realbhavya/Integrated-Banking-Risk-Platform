"""Streamlit dashboard: brisk dashboard  (http://localhost:8501)."""
import html
import re
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.colors import hex_to_rgb

from brisk import service as svc
from brisk import explain, freshness, insights as ins
from brisk.dashboard import charts
from brisk.domains import DOMAINS
from brisk.glossary import COLUMNS, GLOSSARY, METRICS, ab, col_label, entries, metric_label, readable_list, tip
from brisk.narrate import PROVIDERS, narrate, resolve_key

st.set_page_config(page_title="Banking Risk Intelligence", layout="wide")

HERE = Path(__file__).parent
# Mercury design (DESIGN.md): Plotly needs literal colours, so read them from the token file
COLOR = dict(re.findall(r"--color-([\w-]+):\s*([^;]+);", (HERE / "design-tokens.css").read_text(encoding="utf-8")))
st.html(HERE / "design-tokens.css")
st.html(HERE / "style.css")

# Validated categorical slots (dataviz reference palette), assigned in fixed order, never cycled
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
LOSSES = {"credit_loss": "Credit", "climate_loss": "Climate", "market_loss": "Market", "op_loss": "Operational",
          "cyber_loss": "Cyber", "liquidity_loss": "Liquidity (sales, fire sales)", "contagion_loss": "Contagion"}
SCEN_LABEL = {"baseline": "Fed baseline", "severely_adverse": "Fed severely adverse", "replay_2022": "2022 rate-shock replay",
              "cyber_outage": "Cyber outage", "climate_physical": "Climate disasters"}
DLABEL = {"irrbb": "Interest rate (IRRBB)", "model_risk": "Model risk"}
SERIES_LABEL = {"dep_growth": "Deposit growth (q/q)", "uninsured_ratio": "Uninsured share, q/q change",
                "npl_ratio": "Non-performing loans (NPL) ratio, quarter-on-quarter change", "ul_to_t1": "Unrealised loss / Tier 1, q/q change"}
charts.init(COLOR, SLOTS)
BANDS = svc.composite_bands()
ins.set_bands(BANDS)
charts.set_bands(BANDS)
DOM_NAME = {d: DLABEL.get(d, d.capitalize()) for d in DOMAINS}
PLOT = dict(width="stretch", config=charts.CONFIG)
breakdown = st.cache_data(explain.domain_breakdown)
model_drivers = st.cache_data(explain.model_drivers)


def mkd(body, *a, **k):
    return st.markdown(ab(body), *a, **k)


def cap(body, *a, **k):
    return st.caption(ab(body), *a, **k)


def hdr(body, *a, **k):
    return st.header(ab(body), *a, **k)


def note(body, *a, **k):
    return st.info(ab(body), *a, **k)


def warn(body, *a, **k):
    return st.warning(ab(body), *a, **k)


def metric(col, label, value, help=None, **k):
    return col.metric(ab(label), value, help=ab(help) if help else help, border=True, **k)


def explain_panel(items, keys):
    """Key takeaways (rule-based facts, optionally rephrased by the user's LLM) plus a glossary for this tab."""
    with st.container(border=True):
        mkd("**Key takeaways**")
        if not items:
            cap("Nothing to summarise yet.")
        else:
            defs = " ".join(f"{n}: {w} {y} {r}" for n, w, y, r in entries(keys))
            with st.spinner("Writing summary..."):
                text, src, note = narrate(items, defs, *LLM)
            if src == "llm":
                mkd(text)
                cap(f"Written by {LLM[1] or PROVIDERS[LLM[0]][0]}. Every number comes from the data below.")
            else:
                cap(note + " Showing the rule-based summary.")
            mkd("\n\n".join(f"**{i['severity']}** · {i['headline']}. {i['evidence']}" + (f" *{i['action']}*" if i["action"] else "") for i in items))
    with st.expander("What these terms mean"):
        mkd("\n\n".join(f"**{n}**: {w} {y} *{r}*" for n, w, y, r in entries(keys)))


def show(df, column_config=None, **kw):
    """st.dataframe with readable headers: 'Failure probability, next 4 quarters (pd_4q)' instead of 'pd_4q'."""
    df = pd.DataFrame(df) if isinstance(df, list) else df
    cfg = {c: (st.column_config.DatetimeColumn(ab(col_label(c)), format="YYYY-MM-DD") if str(df[c].dtype).startswith("datetime")
               else st.column_config.Column(ab(col_label(c)))) for c in df.columns if col_label(c) != c or str(df[c].dtype).startswith("datetime")}
    for k, v in (column_config or {}).items():
        v = dict(v)
        if k in COLUMNS or k in METRICS:
            v["label"] = ab(col_label(k))
        cfg[k] = v
    st.dataframe(df, column_config=cfg, **kw)


def how_to_read(text):
    cap("How to read this: " + text)


def money_bn(x):
    return f"${x / 1e6:,.1f}bn"


def table(rows, none="none", **kwargs):
    """Short lists as a static table: it wraps long labels, where st.dataframe cut them off."""
    if rows:
        st.table(rows, border="horizontal", **kwargs)
    else:
        st.write(none)


freshness.maybe_start_refresh()  # at most one background refresh per probe interval, whoever opens the app
_seen = st.cache_resource(lambda: {"v": freshness.status()["version"]})()


def _agree_with_data():
    """After a refresh publishes new files, drop cached results so the next read uses them."""
    v = freshness.status()["version"]
    if _seen["v"] != v:
        st.cache_data.clear()
        _seen["v"] = v
        return True
    return False


_agree_with_data()
ICON = {  # Lucide line icons (24px grid, 2px stroke)
    "shield": '<path d="M20 13c0 5-3.5 7.5-7.66 8.95a1 1 0 0 1-.67-.01C7.5 20.5 4 18 4 13V6a1 1 0 0 1 1-1c2 0 4.5-1.2 6.24-2.72a1.17 1.17 0 0 1 1.52 0C14.51 3.81 17 5 19 5a1 1 0 0 1 1 1z"/><path d="m9 12 2 2 4-4"/>',
    "user": '<path d="M19 21v-2a4 4 0 0 0-4-4H9a4 4 0 0 0-4 4v2"/><circle cx="12" cy="7" r="4"/>',
}


def svg(name, size=18):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
            f'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">{ICON[name]}</svg>')


PAGES = ["Bank profile", "Watchlist", "Stress tests", "Knowledge graph", "Model validation & model risk"]
for _k in ("bank_search", "bank_pick"):  # keep these across pages: Streamlit drops the state of widgets that are not drawn
    if _k in st.session_state:
        st.session_state[_k] = st.session_state[_k]
with st.sidebar:
    st.html(f'<div class="brisk-brand"><span class="brisk-logo">{svg("shield")}</span><span class="brisk-name"><b>brisk</b>'
            '<small>Banking risk intelligence</small></span></div>')
    page = st.radio("Navigation", PAGES, key="page", label_visibility="collapsed")
    with st.expander("AI summary settings"):
        cap("Add your own API key to have a language model write the summaries. Only the short findings text and "
            "definitions are sent, never the raw tables. The key stays in this session and is not saved. "
            "Without a key the dashboard shows a rule-based summary and says so.")
        prov = st.selectbox("Provider", list(PROVIDERS))
        model = st.text_input("Model", placeholder=PROVIDERS[prov][0] or "required")
        typed = st.text_input("API key", type="password", help="Or set " + PROVIDERS[prov][1] + " in the environment.")
        base_url = st.text_input("Base URL", placeholder="https://api.openai.com/v1") if prov == "OpenAI-compatible" else ""
    _fs = freshness.status()
    st.html(f'<div class="brisk-profile"><span class="brisk-avatar">{svg("user")}</span><span class="brisk-name">'
            f'<b>Public data workspace</b><small>Call reports to {_fs["as_of"]}</small></span></div>')
LLM = (prov, model, resolve_key(prov, typed), base_url)


@st.fragment(run_every=30)
def status_badge():
    if _agree_with_data():
        st.rerun()
    fs = freshness.status()
    kind, text = {"refreshing": ("warning", "Refreshing data"), "failed": ("danger", "Refresh failed")}.get(fs["status"], ("success", "Data up to date"))
    st.html(f'<span class="badge badge-{kind}"><i></i>{text}</span>')


RANGES = {"1Y": 1, "3Y": 3, "10Y": 10, "All": None}
head_title, head_badge, head_range, head_export = st.columns([5, 2, 3, 1.6], vertical_alignment="center")
with head_title:
    st.title(page)
    _lag = (pd.Timestamp.today().normalize() - svc.latest_date()).days
    cap(f"All FDIC-insured banks · call reports through {svc.latest_date():%Y-%m-%d} ({_lag} days old; banks file 30-60 days after quarter end, "
        f"so scores describe the quarter-end, not today) · scores are peer percentiles (100 = riskiest in peer group)")
with head_badge:
    status_badge()
with head_range:
    RANGE = (st.segmented_control("History range", list(RANGES), default="10Y", key="range", label_visibility="collapsed") or "10Y") if page == PAGES[0] else "10Y"
export_slot = head_export.empty()


def export(df, name):
    export_slot.download_button("Export", df.to_csv(index=False), file_name=f"{name}.csv", mime="text/csv", icon=":material/download:",
                                key=f"export_{name}")


@st.fragment(run_every=30)
def data_banner():
    if _agree_with_data():
        st.rerun()
    fs = freshness.status()
    if fs["status"] == "refreshing":
        note(f"Newer data is being loaded ({fs['step'] or 'starting'}). You are viewing data as of {fs['as_of']}; "
             "this page switches over when it finishes.")
    elif fs["status"] == "failed":
        warn(f"The last data refresh failed: {fs['error']} Showing data as of {fs['as_of']}.")
    elif fs["error"]:
        cap(fs["error"])


data_banner()


def event_stream():
    """Technical log: the data refresh log, monospace, newest last."""
    rows = []
    for ln in (freshness._paths()[2].read_text(encoding="utf-8", errors="replace").splitlines()[-400:] if freshness._paths()[2].exists() else []):
        m = re.match(r"(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)[,.]\d+ (\w+) ([\w.]+): (.*)", ln)
        if m:
            rows.append(m.groups())
    body = "".join(f'<div class="log-row"><span class="log-ts">{html.escape(t)}</span><span class="log-lvl log-{lvl.lower()}">{lvl}</span>'
                   f'<span class="log-src">{html.escape(src)}</span><span class="log-msg">{html.escape(msg)}</span></div>' for t, lvl, src, msg in rows[-12:])
    with st.expander("Event stream: data refresh log"):
        st.html(f'<div class="log">{body or "<div class=log-row>No refresh has run yet.</div>"}</div>')
        fs = freshness.status()
        show(pd.DataFrame([{"Source": k, "Last pulled": v.get("last_pulled", ""), "Last changed": v.get("changed") or "",
                            "Newest record": v.get("mark", ""), "Rows": v.get("rows")} for k, v in fs["sources"].items()]),
             width="stretch", hide_index=True)


cert = st.session_state.get("cert")

if page == PAGES[0]:
    pick_a, pick_b = st.columns(2)
    text = pick_a.text_input("Search bank name or FDIC certificate", "Wells Fargo", key="bank_search")
    hits = svc.search(text)
    if hits.empty:
        note("No bank matches that search. Try part of the name, or the FDIC certificate number.")
    else:
        choice = pick_b.selectbox("Bank", hits.itertuples(), key="bank_pick", format_func=lambda r: f"{r.NAME} ({r.STALP}) · cert {r.CERT}")
        cert = int(choice.CERT)
        st.session_state["cert"] = cert
        b = svc.bank(cert).iloc[0]
        h, cps, fc, pr = svc.history(cert), svc.changepoints(cert), svc.forecasts(cert), svc.peers(cert)
        details = {d: svc.domain_detail(cert, d).iloc[0] for d in ins.DRIVERS if not svc.domain_detail(cert, d).empty}
        top_doms = sorted((d for d in DOMAINS if b.get(f"{d}_score", float("nan")) >= ins.WATCH), key=lambda d: -b[f"{d}_score"])[:3]
        why = {d: ins.why_sentence(breakdown(cert, d)) for d in top_doms}
        years = RANGES[RANGE]
        hh = h if years is None else h[h["REPDTE"] > h["REPDTE"].max() - pd.DateOffset(years=years)]

        def spark(col):
            v = h[col].dropna().tail(20)
            return v.tolist() if len(v) > 2 else None

        def move(col, fmt, scale=1.0):
            v = h[col].dropna()
            return None if len(v) < 5 else fmt.format((v.iloc[-1] - v.iloc[-5]) * scale)

        c = st.columns(4)
        metric(c[0], "Total assets", money_bn(b["assets"]), help="Latest reported total assets.")
        metric(c[1], "Composite risk score", f"{b['composite_score']:.0f}", help=tip("composite_score"),
               delta=move("composite_score", "{:+.0f} pts vs 1 year ago"), delta_color="blue", chart_data=spark("composite_score"), chart_type="line")
        metric(c[2], "4-quarter failure probability (PD)" + (" (in-sample)" if b["in_sample"] else ""),
               f"{b['pd_4q']:.2%}" if b["pd_4q"] == b["pd_4q"] else "n/a",
               help=tip("pd_4q") + (" In-sample: this quarter's outcome was in the training data. See Model validation "
                                    "for out-of-time results." if b["in_sample"] else ""),
               delta=move("pd_4q", "{:+.2f} pp vs 1 year ago", 100), delta_color="blue", chart_data=spark("pd_4q"), chart_type="line")
        metric(c[3], "Anomaly percentile", f"{b['anomaly_pctile']:.0f}" if b["anomaly_pctile"] == b["anomaly_pctile"] else "n/a",
               help=tip("anomaly"), delta=move("anomaly_pctile", "{:+.0f} pts vs 1 year ago"), delta_color="blue",
               chart_data=spark("anomaly_pctile"), chart_type="line")
        cap(f"{b['peer_group']} peer group · report date {b['REPDTE']:%Y-%m-%d} · {b['CITY']}, {b['STALP']} · holding company: {b['NAMEHCR'] or 'none'}"
            + (f" · unusual vs peers on: {readable_list(b['anomaly_drivers'])}" if b["anomaly_drivers"] else ""))

        left, right = st.columns([2, 1])
        with left:
            hdr("Risk by domain: now vs a year ago")
            doms = [d for d in DOMAINS if f"{d}_score" in b]
            before = [h[f"{d}_score"].iloc[-5] if len(h) >= 5 else float("nan") for d in doms]
            st.plotly_chart(charts.domain_compare(doms, [b[f"{d}_score"] for d in doms], before, DOM_NAME), **PLOT)
            how_to_read("each pair is one risk domain: gray is a year ago, blue is now, as a rank against peers. "
                        "Above the red dashed line (top quartile, 75) is high for that domain. Hover a bar for what the domain measures.")
        with right:
            hdr("Composite risk and top alerts")
            st.plotly_chart(charts.donut(b["composite_score"], "Composite"), **PLOT)
            bank_items = ins.bank_insights(b, h, cps, fc, pr, details, DOM_NAME, why)
            mkd("\n\n".join(f"**{i['severity']}** · {i['headline']}" for i in bank_items[:4]))
            cap("Full findings and what to do next are listed below.")

        explain_panel(bank_items, ["composite_score", "peer_percentile", "pd_4q", "anomaly", "change_point"] + DOMAINS)

        hdr("Composite score and detected regime shifts")
        st.plotly_chart(charts.score_history(hh, cps[cps["REPDTE"] >= hh["REPDTE"].min()], SERIES_LABEL.get), **PLOT)
        how_to_read("the line is the overall score over time; triangles mark a worsening regime shift; "
                    "the axis is zoomed to where the score moves; the dotted line is the peer median and the red band, when shown, is the elevated zone. "
                    "Change the history range at the top right, or drag on the chart to zoom.")
        left_c, right_c = st.columns(2)
        with left_c:
            hdr("Failure probability over time")
            st.plotly_chart(charts.pd_history(hh), **PLOT)
            how_to_read("the shaded years are ones whose outcomes the model was trained on, so their probabilities look better than a real forecast would have. "
                        "Only the unshaded recent quarters are genuinely out of sample.")
        with right_c:
            hdr("Actual values against peers and the whole system")
            RAW = {c: m for c, m in {"cet1_ratio": "CET1 ratio", "npl_ratio": "Non-performing loans ratio", "uninsured_ratio": "Uninsured deposit share",
                                     "ul_to_t1": "Unrealised loss / Tier 1", "roa": "Return on assets", "ldr": "Loan-to-deposit ratio",
                                     "liquid_ratio": "Liquid assets ratio", "nim": "Net interest margin"}.items()}
            rcol = st.selectbox("Metric", list(RAW), format_func=RAW.get, key="raw_metric")
            mv = svc.metric_vs_peers(cert, rcol)
            if not mv.empty:
                mv = mv[mv["REPDTE"] >= hh["REPDTE"].min()]
                st.plotly_chart(charts.metric_vs_peers(mv, RAW[rcol], pct=True), **PLOT)
                how_to_read("raw values, not ranks. Scores above compare a bank with its peers each quarter, so they cannot show the whole system worsening; "
                            "the dotted line (all banks) can.")
        export(pr, "nearest_peers")

        f1, f2 = st.columns(2)
        with f1:
            hdr("4-quarter-ahead forecasts")
            show(fc[["target", "current", "forecast", "horizon_date"]], width="stretch", hide_index=True,
                         column_config={"target": st.column_config.Column("Target", help="The quantity being forecast: net charge-offs, deposit growth or NPL ratio."),
                                        "current": st.column_config.Column("Current", help="Latest reported value."),
                                        "forecast": st.column_config.Column("Forecast", help="Model estimate four quarters ahead. A forecast above current means worsening for NCO and NPL."),
                                        "horizon_date": st.column_config.Column("Horizon", help="Quarter the forecast applies to.")})
        with f2:
            hdr("Regime shifts (PELT: Pruned Exact Linear Time change-point detection)")
            show(cps.assign(series=cps["series"].map(SERIES_LABEL))[["series", "REPDTE", "before", "after", "risky"]],
                         width="stretch", hide_index=True,
                         column_config={"before": st.column_config.Column("Before", help="Average level before the shift."),
                                        "after": st.column_config.Column("After", help="Average level after the shift."),
                                        "risky": st.column_config.Column("Risky", help=tip("change_point"))})

        hdr("Why is a risk score high?")
        scored = [d for d in DOMAINS if b.get(f"{d}_score", float("nan")) == b.get(f"{d}_score", float("nan"))]
        dom = st.selectbox("Risk domain", DOMAINS, index=DOMAINS.index(max(scored, key=lambda d: b[f"{d}_score"])),
                           format_func=lambda d: f"{DLABEL.get(d, d.capitalize())} ({b[f'{d}_score']:.0f})" if d in scored else DLABEL.get(d, d.capitalize()))
        if dom in GLOSSARY:
            cap(f"{GLOSSARY[dom][1]} {GLOSSARY[dom][2]}")
        bd = breakdown(cert, dom)
        if bd.empty:
            note("No metric breakdown is available for this bank and domain.")
        else:
            sc = bd["points"].sum()
            lead = ins.why_sentence(bd)
            mkd(f"**{DOM_NAME[dom]} scores {sc:.0f}.** " + (f"It is pushed up mainly by {lead}." if lead else
                        "No single metric is far above a typical peer; the score reflects several metrics close to the peer middle."))
            cap(f"The score is the plain average of the bank's peer percentile on each metric below ({len(bd)} metrics). "
                       f"Bars show how many points each adds above a peer-median bank.")
            d1, d2 = st.columns([3, 2])
            with d1:
                st.plotly_chart(charts.score_drivers(bd), **PLOT)
            with d2:
                tbl = bd.assign(metric=bd["metric"].map(metric_label))[["metric", "value", "peer_median", "percentile", "points"]]
                show(tbl, width="stretch", hide_index=True, column_config={
                    "metric": st.column_config.Column("Metric", help="Hover the bars for what each metric means."),
                    "value": st.column_config.NumberColumn("Bank", format="%.4g"),
                    "peer_median": st.column_config.NumberColumn("Peer median", format="%.4g"),
                    "percentile": st.column_config.NumberColumn("Percentile", format="%.0f", help="Riskier than this % of peers."),
                    "points": st.column_config.NumberColumn("Points", format="%.1f", help="Percentile divided by the number of metrics; the points add up to the domain score.")})
        with st.expander("All raw values for this domain"):
            show(svc.domain_detail(cert, dom).T.rename(columns={0: "value"}).astype(str), width="stretch")

        hdr("What drives the model-based scores?")
        mopts = list(explain.MODELS)
        mdl = st.selectbox("Model", mopts, index=mopts.index("reg_pd_4q") if dom == "operational" else 0,
                           format_func=lambda m: f"{metric_label(m)} ({m})")
        md = model_drivers(cert, mdl)
        if md.empty:
            note("No model drivers yet. Run `brisk explain` to generate them.")
        else:
            st.plotly_chart(charts.model_drivers(md), **PLOT)
            how_to_read("each bar is how much that input moved this bank's modelled probability up (right) or down (left), in log-odds, "
                        "for the latest quarter. It shows direction and relative size, not percentage points, and describes what the "
                        "model associates with risk, not causes. Hover for the bank's value.")

        p1, p2 = st.columns(2)
        with p1:
            hdr("Nearest peers")
            show(pr, width="stretch", hide_index=True,
                         column_config={"composite_score": st.column_config.Column("Composite", help=tip("composite_score")),
                                        "pd_4q": st.column_config.Column("Failure PD", help=tip("pd_4q"))})
        with p2:
            hdr("Contagion links (strongest)")
            show(svc.graph(cert), width="stretch", hide_index=True,
                         column_config={"weight": st.column_config.Column("Weight", help=tip("contagion_source"))})

if page == PAGES[1]:
    hdr("Early-warning watchlist: highest 4-quarter failure probability")
    n = st.slider("Number of banks to show", 10, 200, 50)
    wl = svc.watchlist(n)
    export(wl, "watchlist")
    explain_panel(ins.watchlist_insights(wl), ["pd_4q", "composite_score", "anomaly", "peer_group"])
    st.plotly_chart(charts.watch_scatter(wl), **PLOT)
    how_to_read("each dot is a bank; higher means more likely to fail, further right means riskier than peers, bigger means larger assets. Hover for details.")
    show(wl, width="stretch", hide_index=True,
                 column_config={"pd_4q": st.column_config.ProgressColumn("Failure PD", format="%.3f", min_value=0, max_value=1, help=tip("pd_4q")),
                                "assets": st.column_config.NumberColumn("Assets ($k)", format="%d"),
                                "composite_score": st.column_config.Column("Composite", help=tip("composite_score")),
                                "anomaly_pctile": st.column_config.Column("Anomaly pctile", help=tip("anomaly")),
                                "anomaly_drivers": st.column_config.Column("Anomaly drivers", help="The ratios that make this bank unusual versus peers.")})

if page == PAGES[2]:
    sysdf = svc.scenarios()
    scen = st.radio("Scenario", list(sysdf["scenario"]), horizontal=True, format_func=lambda s: SCEN_LABEL.get(s, s),
                    index=list(sysdf["scenario"]).index("severely_adverse") if "severely_adverse" in set(sysdf["scenario"]) else 0)
    srow = sysdf[sysdf["scenario"] == scen].iloc[0]
    path = svc.stress_system_path(scen)
    explain_panel(ins.stress_insights(srow, path, LOSSES), ["cet1", "breach", "multiplier", "integrated_loss", "nco"])
    c = st.columns(4)
    metric(c[0], "System CET1 (common equity Tier 1) at low point", f"{srow['system_min_cet1']:.1%}", help=tip("cet1"))
    metric(c[1], "Banks below 4.5% CET1 (common equity Tier 1)", f"{srow['banks_breaching']:,}", help=tip("breach"),
           delta=f"of {srow['banks']:,} banks tested", delta_color="off")
    metric(c[2], "Integrated losses", f"${srow['integrated_loss_bn']:,.0f}bn", help=tip("integrated_loss"))
    metric(c[3], "Compounding multiplier", f"{srow['system_multiplier']:.2f}x", help=tip("multiplier"))
    cap(f"Jump-off {srow['jump_off']:%Y-%m-%d}; 9-quarter horizon.")

    left, right = st.columns(2)
    with left:
        hdr("Losses by channel, per quarter")
        st.plotly_chart(charts.losses_stack(path, LOSSES), **PLOT)
        how_to_read("each colour is a risk channel and the legend gives its share of all losses; the figure above each bar is the quarter's total. Channels with no losses are hidden. Hover a quarter for the split.")
    with right:
        hdr("Bank CET1 ratio path")
        top = svc.stress_top(scen, 200)
        pick = st.selectbox("Bank (most vulnerable first)", top.itertuples(), format_func=lambda r: f"{r.NAME} · cert {r.CERT}")
        bp = svc.stress_bank(scen, int(pick.CERT))
        brq = top.loc[top["CERT"] == int(pick.CERT), "breach_quarter"].iloc[0]
        st.plotly_chart(charts.cet1_path(bp, None if brq != brq else int(brq)), **PLOT)
        how_to_read("the line is the bank's capital ratio through the scenario; red dots and the red band are below the 4.5% minimum, and the labels give the starting and lowest points.")
    hdr("Most vulnerable banks")
    export(svc.stress_top(scen, 50), "most_vulnerable_banks")
    show(svc.stress_top(scen, 50), width="stretch", hide_index=True,
                 column_config={"min_cet1_ratio": st.column_config.Column("Lowest CET1", help=tip("cet1")),
                                "breach_quarter": st.column_config.Column("Breach quarter", help=tip("breach")),
                                "multiplier": st.column_config.Column("Multiplier", help=tip("multiplier")),
                                "cet1_drawdown_pp": st.column_config.Column("CET1 drawdown (pp)", help="Percentage points of CET1 lost from start to lowest point."),
                                "total_loss": st.column_config.Column("Total loss ($k)", help=tip("integrated_loss"))})
    with st.expander("System path table"):
        show(path, width="stretch", hide_index=True)

if page == PAGES[3]:
    hdr("How a shock reaches a bank")
    cap("The bank selected on the Bank profile page. Each band is a loss channel through the cross-risk graph; "
               "widths are the bank's stressed losses, which sum to the engine's total.")
    kscen = st.radio("Shock", list(SCEN_LABEL), horizontal=True, format_func=SCEN_LABEL.get, index=1, key="kg_scen")
    ex = svc.explain(cert, kscen) if cert else {}
    if not cert:
        note("Pick a bank on the Bank profile page first.")
    elif not ex:
        note("No stress result for this bank under this shock. It may lack jump-off quarter data.")
    else:
        explain_panel(ins.kg_insights(ex), ["integrated_loss", "multiplier", "cet1", "contagion_source", "breach"])
        c = st.columns(4)
        metric(c[0], "Integrated loss", money_bn(ex["total_loss"]), help=tip("integrated_loss"))
        metric(c[1], "Sum of channels alone", money_bn(ex["standalone_sum"]), help="Losses if each risk channel ran on its own.")
        metric(c[2], "Compounding", money_bn(ex["compounding"]), help=tip("multiplier"))
        metric(c[3], "Lowest CET1 ratio", f"{ex['outcomes']['min_cet1_ratio']:.1%}", help=tip("cet1"))
        labels, idx, src, dst, val, hover = [], {}, [], [], [], []
        for chn in ex["channels"]:
            for a, b2 in zip(chn["path"][:-1], chn["path"][1:]):
                for n in (a, b2):
                    if n not in idx:
                        idx[n] = len(labels)
                        labels.append(n)
                src.append(idx[a]); dst.append(idx[b2]); val.append(chn["loss"] / 1e3)
                hover.append(chn["channel"].replace("_", " "))
        if val:
            fig = go.Figure(go.Sankey(node=dict(label=[l.replace(" / ", "<br>") for l in labels], color=COLOR["primary"], pad=34, thickness=16, line=dict(width=0), hovertemplate="%{label}: $%{value:,.1f}m<extra></extra>"),
                                      link=dict(source=src, target=dst, value=val, color=f"rgba{(*hex_to_rgb(COLOR['primary']), 0.25)}",
                                                customdata=hover, hovertemplate="%{customdata}: $%{value:,.1f}m<extra></extra>")))
            charts.base(fig, 620, "closest")
            fig.update_layout(margin=dict(l=10, r=10, t=10, b=30), font=dict(size=12))
            st.plotly_chart(fig, **PLOT)
            how_to_read("shocks on the left flow through risks to capital depletion on the right; thicker bands carry more loss.")
        k1, k2 = st.columns(2)
        with k1:
            mkd("**Outcomes**")
            o = ex["outcomes"]
            table({"First quarter below 4.5% CET1 (common equity Tier 1)": str(o["breach_quarter"] or "no breach"),
                   "Regulatory exposure (P action or PCA)": "n/a" if o["regulatory_exposure"] is None
                   else f"{o['regulatory_exposure']:.1%}",
                   "Customer deposits affected ($k)": f"{o['customer_deposits_affected']:,.0f}"}, hide_header=True)
            mkd("**Exposures**")
            table({k: f"{v:.3f}" for k, v in ex["exposures"].items()}, hide_header=True)
        with k2:
            mkd("**Contagion sources** (strongest incoming links)")
            table([{"bank": s["bank"], "weight": f"{s['weight']:.4f}"} for s in ex["contagion_sources"]], hide_index=True)
            mkd("**Cyber incidents on record**")
            table(ex["cyber_incidents"], "none matched", hide_index=True, hide_header=True)
            mkd("**Climate disasters in its counties (3 years)**")
            table(ex["disasters_in_footprint_3y"][:15], "none found", hide_index=True, hide_header=True)
    with st.expander("Causal layer: every edge and the evidence behind its weight"):
        show(svc.causal_graph(), width="stretch", hide_index=True)
    with st.expander("Estimated cyber and climate effects"):
        evd = svc.evidence()
        show(evd["cyber_event_study"], width="stretch", hide_index=True)
        show(evd["climate_model"], width="stretch", hide_index=True)

if page == PAGES[4]:
    sens, psi_df, bt = svc.stress_sensitivity(), svc.model_psi(), svc.ews_backtest()
    export(bt, "ews_backtest_2023")
    explain_panel(ins.model_insights(psi_df, sens, bt), ["psi", "backtest", "multiplier", "model_risk", "nco"])
    if all(svc.q("SELECT count(*) n FROM information_schema.tables WHERE table_name = ?", [t])["n"].iloc[0] for t in ("gold_model_benchmark", "gold_model_curves", "gold_model_importance")):
        bench, cv = svc.q("SELECT * FROM gold_model_benchmark"), svc.q("SELECT * FROM gold_model_curves")
        imp = svc.q("SELECT * FROM gold_model_importance")
        imp["label"] = imp["feature"].map(metric_label)
        r0 = bench.iloc[0]
        hdr("Early-warning model: champion vs challengers (out of time)")
        cap(f"Trained on data through 2008Q4 (12-month gap so no label looks into the test period), tested on 2010Q1-2012Q4: "
            f"{int(r0['test_rows']):,} bank-quarters, {int(r0['test_failures'])} failures. Crisis-era result; see the calm-period test below.")
        best = bench.sort_values("pr_auc", ascending=False).iloc[0]
        prod = bench[bench["model"].str.endswith("(production)")].iloc[0]
        c = st.columns(4)
        metric(c[0], "Champion AUC (area under ROC curve)", f"{prod['auc']:.3f}", help="Chance a failing bank is ranked riskier than a healthy one. 0.5 is a coin flip, 1.0 is perfect.")
        metric(c[1], "Champion PR-AUC (precision-recall)", f"{prod['pr_auc']:.3f}", help="Area under the precision-recall curve. Failures are rare, so this is the harder, more honest score.")
        metric(c[2], "Failures caught in the riskiest 5%", f"{prod['recall_top5pct']:.1%}", help="Share of all failures found by reviewing only the top 5% of banks by risk.")
        metric(c[3], "Best PR-AUC in benchmark", f"{best['pr_auc']:.3f}", help=f"Held by: {best['model']}")
        b1, b2 = st.columns(2)
        with b1:
            st.plotly_chart(charts.benchmark_bars(bench, "pr_auc", "PR-AUC (higher is better)"), **PLOT)
        with b2:
            st.plotly_chart(charts.benchmark_bars(bench, "auc", "AUC (higher is better)"), **PLOT)
        how_to_read("the blue bar is the model in production; the others are challengers trained on identical data. Small gaps mean the choice of algorithm matters less than the data.")
        t1, t2 = st.columns(2)
        with t1:
            hdr("ROC curve: catching failures vs false alarms")
            st.plotly_chart(charts.model_curve(cv, "roc", "False alarm rate (false positive rate)", "Failures caught (true positive rate)", diagonal=True), **PLOT)
        with t2:
            hdr("Precision-recall curve")
            st.plotly_chart(charts.model_curve(cv, "pr", "Recall (share of failures found)", "Precision (share of flags that fail)"), **PLOT)
        how_to_read("a curve hugging the top-left corner (ROC) or top-right (precision-recall) is better. Hover to read exact trade-offs.")
        t3, t4 = st.columns(2)
        with t3:
            hdr("Calibration: do predicted probabilities match reality?")
            st.plotly_chart(charts.model_curve(cv, "calibration", "Average predicted failure probability", "Observed failure rate", diagonal=True), **PLOT)
        with t4:
            hdr("Cumulative capture by risk decile")
            st.plotly_chart(charts.model_curve(cv, "capture", "Banks reviewed, riskiest first (%)", "Share of all failures found"), **PLOT)
        how_to_read("calibration: points on the dashed line mean a bank scored 5% fails about 5% of the time. Capture: the steeper the rise, the fewer banks you must review to find the failures.")
        t5, t6 = st.columns(2)
        with t5:
            hdr("Stability: AUC in each test quarter")
            st.plotly_chart(charts.auc_by_quarter(cv), **PLOT)
        with t6:
            hdr("What the champion relies on (share of model gain)")
            st.plotly_chart(charts.importance_bars(imp), **PLOT)
        how_to_read("a flat, high AUC line means the model works in every quarter, not just on average. Gain share shows which inputs split the data most, not which cause failure.")
        show(bench[["model", "auc", "pr_auc", "recall_top5pct", "brier", "log_loss"]], width="stretch", hide_index=True,
             column_config={"auc": st.column_config.NumberColumn("AUC", format="%.4f"),
                            "pr_auc": st.column_config.NumberColumn("PR-AUC", format="%.4f"),
                            "recall_top5pct": st.column_config.NumberColumn("Failures caught in riskiest 5%", format="%.3f"),
                            "brier": st.column_config.NumberColumn("Brier score (lower is better)", format="%.4f", help="Mean squared error of the predicted probabilities."),
                            "log_loss": st.column_config.NumberColumn("Log loss (lower is better)", format="%.4f")})
    if all(svc.q("SELECT count(*) n FROM information_schema.tables WHERE table_name = ?", [t])["n"].iloc[0] for t in ("gold_model_regimes", "gold_composite_bands")):
        rg = svc.q("SELECT * FROM gold_model_regimes")
        hdr("Does the failure probability carry over from crisis to calm?")
        show(rg[["regime", "train_through", "failures", "actual_rate", "mean_predicted", "auc", "pr_auc", "recall_top5pct"]], width="stretch", hide_index=True,
             column_config={"actual_rate": st.column_config.NumberColumn("Actual failure rate", format="%.5f"),
                            "mean_predicted": st.column_config.NumberColumn("Average predicted PD", format="%.5f"),
                            "auc": st.column_config.NumberColumn("AUC", format="%.3f"),
                            "pr_auc": st.column_config.NumberColumn("PR-AUC", format="%.3f"),
                            "recall_top5pct": st.column_config.NumberColumn("Failures caught in riskiest 5%", format="%.3f")})
        cap("Same model, same method, two eras (each trained only on the years before, with a 12-month gap). The ranking holds in both, but "
            "precision is much lower in the calm period, where failures are rare, and the predicted level can sit off the actual rate. "
            "Use the PD to rank banks; treat its absolute value as approximate.")
        cb = svc.composite_bands()
        if cb:
            hdr("Is the composite score a useful early warning?")
            c = st.columns(4)
            metric(c[0], "Composite AUC vs failures", f"{cb['composite_auc']:.3f}", help="Chance a failing bank scores above a healthy one on the composite, compared with the failure model above. Weaker, because equal-weighting 10 domains dilutes the signal.")
            metric(c[1], "Watch band starts at", f"{cb['watch']:.1f}", help=f"Banks at or above this failed within a year {cb['watch_lift']:.1f}x as often as average.")
            metric(c[2], "Elevated band starts at", f"{cb['elevated']:.1f}", help=f"Banks at or above this failed within a year {cb['elevated_lift']:.1f}x as often as average.")
            metric(c[3], "Banks in watch or elevated now", f"{cb['share_watch_now']:.1%}", help=f"{cb['share_elevated_now']:.1%} are in the elevated band.")
            cap("Bands are calibrated on past failures, pooled over all years and dominated by the 2009-2012 wave, and are measured in-sample. "
                "Use them as a triage rule; the failure model is the better predictor.")
    hdr("Stress-test sensitivity to assumptions (severely adverse)")
    sens_metric = st.radio("Metric", ["system_multiplier", "system_min_cet1", "banks_breaching"], horizontal=True,
                      format_func={"system_multiplier": "Compounding multiplier", "system_min_cet1": "System CET1 low",
                                   "banks_breaching": "Banks breaching"}.get)
    base = float(sens.loc[sens["param"] == "base", sens_metric].iloc[0])
    t = sens[~sens["param"].isin(["base", "joint"])].pivot(index="param", columns="setting", values=sens_metric)
    t["lo"], t["hi"] = t[["low", "high"]].min(axis=1), t[["low", "high"]].max(axis=1)
    t = t.sort_values("hi", key=lambda s: (t["hi"] - t["lo"]))
    mt = {"system_multiplier": ("Compounding multiplier", ".3f"), "system_min_cet1": ("System CET1 low", ".3f"),
          "banks_breaching": ("Banks breaching", ".0f")}[sens_metric]
    st.plotly_chart(charts.sensitivity(t, base, *mt), **PLOT)
    sw = (t["hi"] - t["lo"]).sort_values(ascending=False)
    if sw.sum() > 0:
        cap(f"Most influential assumption: {sw.index[0].replace('_', ' ')}, {sw.iloc[0] / sw.sum():.0%} of the total swing; "
            f"the least influential, {sw.index[-1].replace('_', ' ')}, is {"under 1%" if sw.iloc[-1] / sw.sum() < 0.01 else format(sw.iloc[-1] / sw.sum(), ".0%")}.")
    how_to_read("bars show how far the result moves from the base case (the black line) when one assumption is set low (gray) or high (blue). Longer bars mean the result depends more on that assumption; the percentage is its share of the total swing.")
    jt = sens[sens["param"] == "joint"].set_index("setting")
    if len(jt) == 2:
        j = st.columns(3)
        fmt = ".0f" if sens_metric == "banks_breaching" else ".3f"
        metric_card = {"system_multiplier": "Compounding multiplier", "system_min_cet1": "System CET1 low", "banks_breaching": "Banks breaching"}[sens_metric]
        metric(j[0], f"{metric_card}: all assumptions benign", format(jt.loc["benign", sens_metric], fmt), help="Every assumption at its favourable end together.")
        metric(j[1], f"{metric_card}: base case", format(base, fmt))
        metric(j[2], f"{metric_card}: all assumptions adverse", format(jt.loc["adverse", sens_metric], fmt), help="Every assumption at its pessimistic end together.")
        cap("The bars above move one assumption at a time. These cards move all of them together, which is the honest range to quote. "
            "The model does not include management actions (capital raises, dividend cuts, asset sales ahead of time), so it overstates losses a real bank would manage, "
            "and it uses one historical cycle to estimate how losses respond to the economy.")
    m1, m2 = st.columns(2)
    with m1:
        hdr("Feature drift (PSI: Population Stability Index), training vs latest quarter")
        st.plotly_chart(charts.psi_bars(psi_df, {f: metric_label(f) for f in psi_df["feature"]}), **PLOT)
        show(psi_df, width="stretch", hide_index=True,
                     column_config={"psi": st.column_config.NumberColumn("PSI", format="%.3f", help=tip("psi"))})
    with m2:
        hdr("Model inventory (latest MLflow runs)")
        inv = svc.model_inventory()
        show(inv[["experiment", "run_name", "metric", "value"]], width="stretch", hide_index=True, height=420)
    hdr("2023 failures: early-warning backtest (model trained on data through 2021)")
    show(bt, width="stretch", hide_index=True,
                 column_config={"pd_pctile": st.column_config.Column("PD percentile", help=tip("backtest")),
                                "peer_pctile": st.column_config.Column("Peer percentile", help=tip("peer_percentile"))})
    cap("pd_pctile = rank of the bank's 2022-Q4 failure probability among all banks. "
               "Full metrics, coefficients and artefacts are in MLflow (mlflow ui).")
    rp = svc.q("SELECT * FROM gold_nco_gfc_replay")
    hdr("Credit model GFC replay: projected vs actual industry net charge-off rate")
    st.plotly_chart(charts.replay(rp), **PLOT)
    how_to_read("the dashed line is what the credit model projected; the solid line is what happened. Close lines mean the model is trustworthy.")

if page == PAGES[4]:
    if svc.q("SELECT count(*) n FROM information_schema.tables WHERE table_name = 'gold_changepoint_null'")["n"].iloc[0]:
        cn = svc.q("SELECT * FROM gold_changepoint_null")
        hdr("How often do regime-shift flags fire by chance?")
        show(cn.assign(series=cn["series"].map(lambda s: SERIES_LABEL.get(s, s)))[["series", "real", "shuffled", "real_to_shuffled", "banks_tested"]],
             width="stretch", hide_index=True,
             column_config={"real": st.column_config.NumberColumn("Banks with a break (real history)", format="%.2f"),
                            "shuffled": st.column_config.NumberColumn("Banks with a break (quarters shuffled)", format="%.2f"),
                            "real_to_shuffled": st.column_config.NumberColumn("Real / chance", format="%.2f"),
                            "banks_tested": st.column_config.NumberColumn("Banks tested")})
        cap("Shuffling each bank's quarters keeps every value but removes any real regime, so breaks found there are chance. "
            "A ratio near 1 means that series' flags are mostly noise; well above 1 means they reflect structure. Treat a single flag as a prompt to look, not a finding.")
    if svc.q("SELECT count(*) n FROM information_schema.tables WHERE table_name = 'gold_exit_summary'")["n"].iloc[0]:
        ex_ = svc.q("SELECT * FROM gold_exit_summary")
        hdr("What the failure label cannot see: banks that left without failing")
        st.plotly_chart(charts.exits_bars(ex_), **PLOT)
        nf, nl = int(ex_.loc[ex_["type"] == "Failed", "banks"].sum()), int(ex_.loc[ex_["type"] != "Failed", "banks"].sum())
        how_to_read(f"{nl:,} banks stopped filing without a formal failure for every {nf:,} that failed ({nl / max(nf, 1):.0f} to 1). "
                    "Most were healthy mergers, but a distressed bank sold under supervisory pressure counts as a healthy negative in training, "
                    "so recorded failure rates are a floor, not the full distress rate.")

event_stream()
st.html('<footer class="brisk-footer">Built on public data: FDIC, Federal Reserve, OCC, FEMA, SEC, '
        "California AG, CFPB and Yahoo Finance.</footer>")
