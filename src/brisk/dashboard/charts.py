"""Chart builders: one shared look, rich hover text, range controls. Colours come from the token file via init()."""
import plotly.graph_objects as go

from brisk.glossary import GLOSSARY, ab, metric_label, metric_tip

CONFIG = {"displaylogo": False, "responsive": True, "modeBarButtonsToRemove": ["lasso2d", "select2d"]}
ELEVATED = 75   # domain scores: top quartile of a peer group
COMP = {"watch": 55.0, "elevated": 63.0}  # composite bands, calibrated on failures (set_bands)
CET1_MIN = 4.5
C: dict = {}
SLOTS: list = []


def set_bands(b):
    if b and b.get("elevated") == b.get("elevated"):
        COMP.update({k: float(b[k]) for k in COMP if k in b and b[k] == b[k]})


def init(color: dict, slots: list):
    C.update(color)
    SLOTS[:] = slots


def base(fig, height=360, hover="x unified"):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=30, b=10), hovermode=hover, plot_bgcolor=C["surface"],
                      paper_bgcolor=C["surface"], font=dict(color=C["text"], family="Inter, sans-serif", size=12), legend=dict(orientation="h", y=-0.25),
                      hoverlabel=dict(bgcolor=C["text"], font=dict(color=C["surface"]), align="left"))
    fig.update_xaxes(showgrid=False, linecolor=C["border"])
    fig.update_yaxes(gridcolor=C["border"], griddash="4px,4px", gridwidth=1, zerolinecolor=C["border-strong"])  # dashed grid
    for ax in (fig.layout.xaxis, fig.layout.yaxis):  # spell out abbreviations in axis titles
        if ax.title.text:
            ax.title.text = ab(ax.title.text)
    return fig


def domain_bars(doms, scores, labels):
    order = sorted(((s, d) for s, d in zip(scores, doms) if s == s), reverse=True)
    ys = [labels.get(d, d) for _, d in order]
    fig = go.Figure(go.Bar(
        x=[s for s, _ in order], y=ys, orientation="h",
        marker_color=[C["primary"] if s >= ELEVATED else C["border-strong"] for s, _ in order],
        text=[f"{s:.0f}" for s, _ in order], textposition="outside", cliponaxis=False,
        customdata=[ab(GLOSSARY[d][1]) if d in GLOSSARY else "" for _, d in order],
        hovertemplate="<b>%{y}</b><br>Riskier than %{x:.0f}% of peers<br>%{customdata}<extra></extra>"))
    fig.add_vline(x=50, line=dict(color=C["border-strong"], dash="dot", width=1), annotation_text="peer median", annotation_position="bottom")
    fig.add_vline(x=ELEVATED, line=dict(color=C["primary"], dash="dash", width=1), annotation_text="elevated", annotation_position="top")
    fig.update_xaxes(range=[0, 108], title="Peer percentile (100 = riskiest)")
    fig.update_yaxes(autorange="reversed")
    return base(fig, max(300, 34 * len(ys) + 90), "closest")


def score_history(h, cps, series_label):
    h = h.sort_values("REPDTE")
    y = h["composite_score"]
    lo = max(0.0, min(float(y.min()), 50.0) - 6)
    hi = min(100.0, max(float(y.max()), 50.0) + 8)
    fig = go.Figure()
    # elevated band only when the data comes near it; otherwise it just squashes the line
    el, wa = COMP["elevated"], COMP["watch"]
    if hi >= wa - 3:
        hi = max(hi, el + 4)
        fig.add_hrect(y0=wa, y1=el, fillcolor=C["warning"], opacity=0.08, line_width=0)
        fig.add_hrect(y0=el, y1=hi, fillcolor=C["danger"], opacity=0.07, line_width=0)
        fig.add_hline(y=wa, line=dict(color=C["warning"], dash="dash", width=1), annotation_text=f"watch ({wa:.0f}+)",
                      annotation_position="bottom left", annotation_font=dict(size=11, color=C["warning"]))
        fig.add_hline(y=el, line=dict(color=C["danger"], dash="dash", width=1), annotation_text=f"elevated ({el:.0f}+)",
                      annotation_position="top left", annotation_font=dict(size=11, color=C["danger"]))
    fig.add_hline(y=50, line=dict(color=C["border-strong"], dash="dot", width=1), annotation_text="peer median (50)",
                  annotation_position="bottom right", annotation_font=dict(size=11, color=C["text-secondary"]))
    fig.add_scatter(x=h["REPDTE"], y=y, name="Composite score", mode="lines", line=dict(color=C["primary"], width=2.5),
                    fill="tozeroy", fillcolor="rgba(59,130,246,0.08)",
                    hovertemplate="%{x|%b %Y}: <b>%{y:.1f}</b><extra></extra>")
    risky = cps[cps["risky"]].copy()
    if len(risky):
        risky = (risky.assign(label=risky["series"].map(series_label)).groupby("REPDTE")["label"]
                 .agg(lambda v: "<br>".join(sorted(set(map(str, v))))).reset_index())
        at = y.set_axis(h["REPDTE"]).groupby(level=0).last()
        risky["y"] = at.reindex(risky["REPDTE"], method="nearest").to_numpy()  # sit on the line, not in a corner
        fig.add_scatter(x=risky["REPDTE"], y=risky["y"], mode="markers", name="Worsening regime shift",
                        marker=dict(size=12, color=C["warning"], symbol="triangle-down", line=dict(color=C["surface"], width=1.5)),
                        customdata=risky["label"],
                        hovertemplate="%{x|%b %Y}: worsening shift in<br>%{customdata}<extra></extra>")
    last = h.iloc[-1]
    fig.add_annotation(x=last["REPDTE"], y=float(last["composite_score"]), text=f"now {last['composite_score']:.0f}", showarrow=True,
                       ax=30, ay=-30, arrowhead=0, arrowcolor=C["text-secondary"], font=dict(size=11, color=C["text"]))
    for k, name in ((int(y.reset_index(drop=True).idxmax()), "high"), (int(y.reset_index(drop=True).idxmin()), "low")):
        row = h.iloc[k]
        fig.add_annotation(x=row["REPDTE"], y=float(row["composite_score"]), text=f"{name} {row['composite_score']:.0f}", showarrow=True,
                           ax=0, ay=-26 if name == "high" else 26, arrowhead=0, arrowcolor=C["border-strong"],
                           font=dict(size=11, color=C["text-secondary"]))
    fig.update_yaxes(title="Composite score (100 = riskiest in peer group)", range=[lo, hi])
    fig.update_xaxes(tickformat="%Y", hoverformat="%b %Y")
    fig = base(fig, 420, "x unified")
    fig.update_layout(legend=dict(orientation="h", y=1.08, x=0), margin=dict(l=10, r=20, t=40, b=10))
    return fig


def pd_history(h):
    """Failure probability over time; the shaded years are ones the model was trained on (in-sample)."""
    h = h.dropna(subset=["pd_4q"])
    fig = go.Figure()
    ins_ = h[h["in_sample"].astype(bool)]
    if len(ins_):
        fig.add_vrect(x0=ins_["REPDTE"].min(), x1=ins_["REPDTE"].max(), fillcolor=C["track"], opacity=0.7, line_width=0,
                      annotation_text="model saw these outcomes (in-sample)", annotation_position="top left",
                      annotation_font=dict(size=11, color=C["text-secondary"]))
    fig.add_scatter(x=h["REPDTE"], y=h["pd_4q"], mode="lines", name="4-quarter failure probability",
                    line=dict(color=C["primary"], width=2.5), hovertemplate="%{x|%b %Y}: <b>%{y:.3%}</b><extra></extra>")
    fig.update_yaxes(title="4-quarter failure probability", tickformat=".2%", rangemode="tozero")
    fig.update_xaxes(tickformat="%Y")
    fig = base(fig, 320, "x unified")
    fig.update_layout(showlegend=False, margin=dict(l=10, r=20, t=30, b=10))
    return fig


def metric_vs_peers(d, label, pct=False):
    fmt = ".2%" if pct else ".4g"
    fig = go.Figure()
    fig.add_scatter(x=d["REPDTE"], y=d["peer_q3"], mode="lines", line=dict(width=0), hoverinfo="skip", showlegend=False)
    fig.add_scatter(x=d["REPDTE"], y=d["peer_q1"], mode="lines", line=dict(width=0), fill="tonexty", fillcolor="rgba(134,142,150,0.15)",
                    name="Peer middle half (25th-75th)", hoverinfo="skip")
    fig.add_scatter(x=d["REPDTE"], y=d["all_median"], name="All banks, median", line=dict(color=C["warning"], width=1.5, dash="dot"),
                    hovertemplate=f"All banks median: %{{y:{fmt}}}<extra></extra>")
    fig.add_scatter(x=d["REPDTE"], y=d["peer_median"], name="Peer group median", line=dict(color=C["text-secondary"], width=2, dash="dash"),
                    hovertemplate=f"Peer median: %{{y:{fmt}}}<extra></extra>")
    fig.add_scatter(x=d["REPDTE"], y=d["bank"], name="This bank", line=dict(color=C["primary"], width=3),
                    hovertemplate=f"This bank: <b>%{{y:{fmt}}}</b><extra></extra>")
    fig.update_yaxes(title=label, tickformat=".1%" if pct else None)
    fig.update_xaxes(tickformat="%Y")
    fig = base(fig, 360, "x unified")
    fig.update_layout(legend=dict(orientation="h", y=1.12, x=0), margin=dict(l=10, r=20, t=40, b=10))
    return fig


def exits_bars(d):
    fig = go.Figure()
    for t, col in (("Left without failing", C["bar-gray"]), ("Failed", C["danger"])):
        g = d[d["type"] == t]
        fig.add_bar(x=g["year"], y=g["banks"], name=t, marker_color=col, hovertemplate=f"{t}: %{{y}} banks<extra></extra>")
    fig.update_layout(barmode="stack")
    fig.update_yaxes(title="Banks that stopped filing call reports")
    fig.update_xaxes(dtick=2)
    return base(fig, 300, "x unified")


def watch_scatter(wl):
    fig = go.Figure(go.Scatter(
        x=wl["composite_score"], y=wl["pd_4q"], mode="markers", text=wl["NAME"],
        marker=dict(size=(wl["assets"].clip(lower=1) ** 0.25).clip(upper=60) / 3 + 6, color=C["primary"], opacity=0.6,
                    line=dict(color=C["surface"], width=1)),
        customdata=wl[["assets", "peer_group", "anomaly_pctile"]].to_numpy(),
        hovertemplate="<b>%{text}</b><br>Composite %{x:.0f} · PD %{y:.1%}<br>Assets $%{customdata[0]:,.0f}k<br>"
                      "%{customdata[1]}<br>Anomaly pctile %{customdata[2]:.0f}<extra></extra>"))
    fig.add_vline(x=COMP["elevated"], line=dict(color=C["danger"], dash="dot", width=1), annotation_text="elevated")
    fig.add_vline(x=COMP["watch"], line=dict(color=C["warning"], dash="dot", width=1), annotation_text="watch")
    fig.update_xaxes(title="Composite risk score (average of 10 domain percentiles)", range=[20, 80])
    fig.update_yaxes(title="4-quarter failure probability", tickformat=".0%")
    return base(fig, 380, "closest")


def losses_stack(path, losses):
    fig = go.Figure()
    cols = {c: path[c].clip(lower=0) / 1e6 for c in losses}
    total = sum(cols.values())
    grand = float(total.sum()) or 1.0
    # channels that never lose anything only add noise to the legend and the hover card
    for i, (col, label) in enumerate(losses.items()):
        if cols[col].sum() <= 0.0005 * grand:
            continue
        share = cols[col].sum() / grand
        fig.add_bar(x=path["quarter"], y=cols[col], name=f"{label} ({share:.0%})", marker_color=SLOTS[i],
                    marker_line=dict(color=C["surface"], width=1.5),
                    hovertemplate=f"{label}: $%{{y:,.1f}}bn<extra></extra>")
    fig.add_scatter(x=path["quarter"], y=total, name="Quarterly total", mode="text", text=[f"${v:,.0f}bn" for v in total],
                    textposition="top center", textfont=dict(size=11, color=C["text"]), showlegend=False,
                    hovertemplate="Total: $%{y:,.1f}bn<extra></extra>")
    fig.update_layout(barmode="stack", legend=dict(orientation="h", y=-0.22, title_text="Channel (share of nine-quarter losses)"))
    fig.update_xaxes(title="Quarter of the scenario", dtick=1)
    fig.update_yaxes(title="Losses ($bn)", rangemode="tozero")
    fig = base(fig, 430)
    fig.update_yaxes(range=[0, float(total.max()) * 1.18])
    return fig


def cet1_path(bp, breach_q=None):
    y = bp["cet1_ratio"] * 100
    q = bp["quarter"]
    below = y < CET1_MIN
    lo = min(float(y.min()), 0) - 3
    hi = max(float(y.max()), CET1_MIN) + 3
    fig = go.Figure()
    fig.add_hrect(y0=lo, y1=CET1_MIN, fillcolor=C["danger"], opacity=0.07, line_width=0)
    fig.add_hline(y=CET1_MIN, line=dict(color=C["danger"], dash="dash", width=1), annotation_text="4.5% minimum",
                  annotation_position="top right", annotation_font=dict(size=11, color=C["danger"]))
    fig.add_scatter(x=q, y=y, name="CET1 ratio", mode="lines", line=dict(color=C["primary"], width=2.5), hoverinfo="skip")
    fig.add_scatter(x=q, y=y, name="CET1 ratio", mode="markers", showlegend=False,
                    marker=dict(size=9, color=[C["danger"] if b else C["primary"] for b in below], line=dict(color=C["surface"], width=1.5)),
                    customdata=["below minimum" if b else "above minimum" for b in below],
                    hovertemplate="Quarter %{x}: <b>%{y:.2f}%</b> (%{customdata})<extra></extra>")
    fig.add_annotation(x=q.iloc[0], y=float(y.iloc[0]), text=f"start {y.iloc[0]:.1f}%", showarrow=True, ax=0, ay=-28, font=dict(size=11),
                       arrowcolor=C["text-secondary"], arrowhead=0)
    k = int(y.reset_index(drop=True).idxmin())
    fig.add_annotation(x=q.iloc[k], y=float(y.iloc[k]), text=f"low {y.iloc[k]:.1f}% (Q{q.iloc[k]})", showarrow=True, ax=-10, ay=-32, xanchor="right",
                       font=dict(size=11, color=C["danger"] if below.iloc[k] else C["text"]), arrowcolor=C["text-secondary"], arrowhead=0)
    if breach_q:
        fig.add_vline(x=breach_q, line=dict(color=C["danger"], dash="dot", width=1), annotation_text=f"first breach: Q{breach_q}",
                      annotation_position="bottom right", annotation_font=dict(size=11, color=C["danger"]))
    fig.update_xaxes(title="Quarter of the scenario", dtick=1)
    fig.update_yaxes(title="CET1 (common equity Tier 1) ratio", ticksuffix="%", range=[lo, hi])
    fig = base(fig, 430, "closest")
    fig.update_layout(showlegend=False)
    return fig


def sensitivity(t, base_val, title="Result", fmt=".3f"):
    """Tornado: change in the result versus the base case when each assumption is moved low and high."""
    names = [str(i).replace("_", " ").capitalize() for i in t.index]
    dlo, dhi = t["low"] - base_val, t["high"] - base_val
    swing = (t["hi"] - t["lo"])
    total = float(swing.sum()) or 1.0
    fig = go.Figure()
    for d, nm, col, setting in ((dlo, "Assumption set low", C["bar-gray"], "low"), (dhi, "Assumption set high", C["primary"], "high")):
        fig.add_bar(y=names, x=d, name=nm, orientation="h", marker_color=col, customdata=t[setting],
                    hovertemplate="<b>%{y}</b><br>" + nm.lower() + f": {title} %{{customdata:{fmt}}} (%{{x:+{fmt}}} vs base)<extra></extra>")
    fig.add_vline(x=0, line=dict(color=C["text"], width=1))
    fig.update_layout(barmode="overlay", legend=dict(orientation="h", y=-0.28))
    for n, sw in zip(names, swing):
        fig.add_annotation(y=n, x=1, xref="paper", xanchor="left", text="<1% of swing" if sw / total < 0.01 else f"{sw / total:.0%} of swing", showarrow=False, font=dict(size=11, color=C["text-secondary"]))
    fig = base(fig, max(300, 70 + 48 * len(names)), "closest")
    fig.update_layout(margin=dict(l=10, r=120, t=20, b=10))
    fig.update_xaxes(title=f"Change in {title.lower()} versus the base case ({base_val:{fmt}})", showgrid=True, gridcolor=C["border"],
                     griddash="4px,4px", zeroline=False)
    fig.update_yaxes(showgrid=False)
    return fig


def replay(rp):
    fig = go.Figure()
    for col, color in (("projected", C["primary"]), ("actual", SLOTS[1])):
        fig.add_scatter(x=rp["date"], y=rp[col] * 100, name=col.capitalize(), line=dict(color=color, width=2, dash="solid" if col == "actual" else "dash"),
                        hovertemplate=f"{col.capitalize()}: %{{y:.2f}}%<extra></extra>")
    fig.update_yaxes(title="Annualised net charge-off (NCO) rate (%)")
    fig.update_xaxes(tickformat="%b %Y")
    return base(fig, 420)


def score_drivers(bd):
    """Points each metric adds above (or below) what a peer-median bank would get."""
    d = bd.sort_values("above_neutral")
    fig = go.Figure(go.Bar(
        x=d["above_neutral"], y=[metric_label(m) for m in d["metric"]], orientation="h",
        marker_color=[C["primary"] if v > 0 else C["border-strong"] for v in d["above_neutral"]],
        text=[f"{v:+.1f}" for v in d["above_neutral"]], textposition="outside", cliponaxis=False,
        customdata=[[m, v, pm, p, metric_tip(m)] for m, v, pm, p in zip(d["metric"], d["value"], d["peer_median"], d["percentile"])],
        hovertemplate="<b>%{y}</b><br>Bank %{customdata[1]:.4g} vs peer median %{customdata[2]:.4g}<br>"
                      "Riskier than %{customdata[3]:.0f}% of peers<br>%{customdata[4]}<extra></extra>"))
    fig.add_vline(x=0, line=dict(color=C["text"], width=1))
    fig.update_xaxes(title="Points above a peer-median bank (right = pushes the score up)")
    return base(fig, max(240, 56 * len(d) + 90), "closest")


def model_drivers(d, top=8):
    """Top features raising or lowering a modelled probability (log-odds contributions)."""
    d = d[d["feature"] != "(baseline)"].head(top).sort_values("contribution")
    fig = go.Figure(go.Bar(
        x=d["contribution"], y=[metric_label(f) for f in d["feature"]], orientation="h",
        marker_color=[C["primary"] if v > 0 else C["border-strong"] for v in d["contribution"]],
        text=[f"{v:+.2f}" for v in d["contribution"]], textposition="outside", cliponaxis=False,
        customdata=[[v, metric_tip(f)] for f, v in zip(d["feature"], d["value"])],
        hovertemplate="<b>%{y}</b><br>This bank: %{customdata[0]:.4g}<br>Effect on log-odds: %{x:+.2f}<br>%{customdata[1]}<extra></extra>"))
    fig.add_vline(x=0, line=dict(color=C["text"], width=1))
    fig.update_xaxes(title="Effect on the model's log-odds (right = raises the probability)")
    return base(fig, max(260, 44 * len(d) + 90), "closest")


def domain_compare(doms, now, before, labels):
    """Grouped bars: each domain's score a year ago (gray) and now (blue), with the top-quartile (75) line."""
    names = [labels.get(d, d) for d in doms]
    fig = go.Figure()
    fig.add_bar(x=names, y=before, name="A year ago", marker=dict(color=C["bar-gray"], cornerradius=2), width=0.28,
                hovertemplate="%{x}<br>A year ago: <b>%{y:.0f}</b><extra></extra>")
    fig.add_bar(x=names, y=now, name="Now", marker=dict(color=C["primary"], cornerradius=2), width=0.28,
                customdata=[ab(GLOSSARY[d][1]) if d in GLOSSARY else "" for d in doms],
                hovertemplate="%{x}<br>Now: <b>%{y:.0f}</b> (riskier than %{y:.0f}% of peers)<br>%{customdata}<extra></extra>")
    fig.add_hline(y=ELEVATED, line=dict(color=C["danger"], dash="dash", width=1))
    fig.add_annotation(x=1, xref="paper", xanchor="right", y=ELEVATED, yshift=10, text="top quartile", showarrow=False, font=dict(size=11, color=C["danger"]))
    fig.update_layout(barmode="group", bargap=0.35, bargroupgap=0.08)
    fig.update_yaxes(range=[0, 105], title="Peer percentile (100 = riskiest)")
    fig.update_xaxes(tickangle=-30)
    return base(fig, 380, "x")


def donut(value, label, color=None):
    """Minimal donut with the value in the centre and a small uppercase caption."""
    color = color or C["primary"]
    fig = go.Figure(go.Pie(values=[value, max(0, 100 - value)], hole=0.78, sort=False, direction="clockwise", rotation=0,
                           marker=dict(colors=[color, C["track"]], line=dict(color=C["surface"], width=0)), textinfo="none",
                           hovertemplate="%{value:.0f}<extra></extra>", showlegend=False))
    fig.add_annotation(text=f"<b>{value:.0f}</b>", x=0.5, y=0.54, showarrow=False, font=dict(size=30, color=C["text"]))
    fig.add_annotation(text=label.upper(), x=0.5, y=0.38, showarrow=False, font=dict(size=10, color=C["text-secondary"]))
    fig.update_layout(height=230, margin=dict(l=8, r=8, t=8, b=8), paper_bgcolor=C["surface"], plot_bgcolor=C["surface"])
    return fig


def _model_colors(models):
    # production is the strong blue, the rest recede so the champion stays the reference
    pal = [C["text-secondary"], "#8b5cf6", "#14b8a6", C["warning"], "#ec4899"]
    out, i = {}, 0
    for m in sorted(models):
        if m.endswith("(production)"):
            out[m] = C["primary"]
        else:
            out[m] = pal[i % len(pal)]; i += 1
    return out


def model_curve(cv, kind, title_x, title_y, diagonal=None, height=340, pct_x=False):
    """ROC / precision-recall / calibration / decile-capture lines, one per model."""
    d = cv[cv["curve"] == kind]
    cols = _model_colors(list(dict.fromkeys(cv["model"])))
    if kind == "calibration":  # the rank-average ensemble outputs ranks, not probabilities
        d = d[~d["model"].str.startswith("Ensemble")]
    fig = go.Figure()
    for m, g in d.groupby("model", sort=False):
        prod = m.endswith("(production)")
        fig.add_scatter(x=g["x"], y=g["y"], name=m, mode="lines+markers" if kind == "calibration" else "lines",
                        line=dict(color=cols[m], width=3 if prod else 1.6), marker=dict(size=6),
                        hovertemplate=f"{m}<br>{title_x}: %{{x:.3f}}<br>{title_y}: %{{y:.3f}}<extra></extra>")
    if diagonal:
        fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", name="Perfect / no skill", line=dict(color=C["border-strong"], dash="dash", width=1), hoverinfo="skip")
    base(fig, height, "closest")
    fig.update_layout(legend=dict(orientation="h", y=-0.28, font=dict(size=11)))
    fig.update_xaxes(title=title_x, showgrid=True, gridcolor=C["border"], griddash="4px,4px")
    fig.update_yaxes(title=title_y, rangemode="tozero")
    if kind == "calibration":  # zoom to where the probabilities actually are
        top = float(max(d["x"].max(), d["y"].max())) * 1.1
        fig.update_xaxes(range=[0, top]); fig.update_yaxes(range=[0, top])
        fig.layout.shapes = ()
        fig.data[-1].update(x=[0, top], y=[0, top]) if diagonal else None
    if kind == "capture":  # curves start at the origin so the early steepness is visible
        for t in fig.data:
            t.update(x=[0, *t.x], y=[0, *t.y])
        fig.update_xaxes(range=[0, 100]); fig.update_yaxes(range=[0, 1.02], tickformat=".0%")
    return fig


def auc_by_quarter(cv):
    d = cv[cv["curve"] == "auc_by_quarter"]
    cols = _model_colors(list(dict.fromkeys(d["model"])))
    fig = go.Figure()
    for m, g in d.groupby("model", sort=False):
        fig.add_scatter(x=g["label"], y=g["y"], name=m, line=dict(color=cols[m], width=3 if m.endswith("(production)") else 1.4),
                        hovertemplate=f"{m}<br>%{{x}}: AUC %{{y:.3f}}<extra></extra>")
    base(fig, 340, "x unified")
    fig.update_layout(legend=dict(orientation="h", y=-0.28, font=dict(size=11)))
    fig.update_yaxes(title="Area under ROC curve (AUC) in that quarter", range=[max(0.9, float(d["y"].min()) - 0.01), 1.0])
    return fig


def benchmark_bars(bench, metric, label):
    b = bench.sort_values(metric)
    cols = _model_colors(list(b["model"]))
    fig = go.Figure(go.Bar(y=b["model"], x=b[metric], orientation="h", marker_color=[cols[m] for m in b["model"]],
                           text=b[metric].map("{:.3f}".format), textposition="outside", cliponaxis=False,
                           hovertemplate="%{y}<br>" + label + ": %{x:.4f}<extra></extra>"))
    base(fig, 300, "closest")
    lo = float(b[metric].min())
    fig.update_xaxes(range=[lo - (1 - lo) * 0.8 if metric == "auc" else 0, float(b[metric].max()) * 1.08 if metric != "auc" else 1.0],
                     title=label, showgrid=True, gridcolor=C["border"], griddash="4px,4px")
    fig.update_layout(margin=dict(l=10, r=40, t=10, b=10))
    return fig


def importance_bars(imp, top=12):
    d = imp.head(top).iloc[::-1]
    fig = go.Figure(go.Bar(y=d["label"], x=d["share"] * 100, orientation="h", marker_color=C["primary"],
                           hovertemplate="%{y}<br>%{x:.1f}% of model gain<extra></extra>"))
    base(fig, 360, "closest")
    fig.update_xaxes(title="Share of model gain (%)", showgrid=True, gridcolor=C["border"], griddash="4px,4px")
    return fig


def psi_bars(psi_df, labels):
    d = psi_df.sort_values("psi").tail(14)
    color = {"stable": C["success"], "monitor": C["warning"], "shifted": C["danger"]}
    fig = go.Figure(go.Bar(y=[labels.get(f, f) for f in d["feature"]], x=d["psi"], orientation="h",
                           marker_color=[color.get(s, C["primary"]) for s in d["status"]], customdata=d["status"],
                           hovertemplate="%{y}<br>PSI %{x:.3f} (%{customdata})<extra></extra>"))
    for x in (0.10, 0.25):
        fig.add_vline(x=x, line=dict(color=C["text"], dash="dash", width=1))
    base(fig, 400, "closest")
    fig.update_xaxes(title="PSI (dashed: 0.10 monitor, 0.25 shifted)", type="log" if float(d["psi"].max()) > 1.5 else "linear",
                     showgrid=True, gridcolor=C["border"], griddash="4px,4px")
    return fig
