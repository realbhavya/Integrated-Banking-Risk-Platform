"""Read-side queries over the gold layer (DuckDB on Parquet). Shared by the API and the dashboard."""
import json
import pandas as pd

from . import freshness, lake
from .domains import DOMAINS


_conn: dict = {}


def _con():
    """One DuckDB connection, rebuilt when a data refresh has published new files (state.json version changes)."""
    v = freshness.read_state()["version"]
    if _conn.get("v") != v:
        _conn.update(c=lake.connect(), v=v)
    return _conn["c"]


def q(sql: str, params: list | None = None) -> pd.DataFrame:
    return _con().cursor().execute(sql, params or []).df()


def records(df: pd.DataFrame) -> list[dict]:
    return json.loads(df.to_json(orient="records", date_format="iso"))


def latest_date() -> pd.Timestamp:
    return q("SELECT max(REPDTE) d FROM gold_risk_summary")["d"].iloc[0]


def search(text: str = "", limit: int = 25) -> pd.DataFrame:
    """Each bank's most recent record, so failed/merged banks (e.g. SVB) stay searchable."""
    return q("""SELECT CERT, NAME, CITY, STALP, REPDTE, assets, peer_group, composite_score, pd_4q
                FROM gold_risk_summary WHERE NAME ILIKE ? OR CAST(CERT AS VARCHAR) = ?
                QUALIFY row_number() OVER (PARTITION BY CERT ORDER BY REPDTE DESC) = 1
                ORDER BY assets DESC LIMIT ?""", [f"%{text}%", text, limit])


def bank(cert: int) -> pd.DataFrame:
    return q("SELECT * FROM gold_risk_summary WHERE CERT = ? ORDER BY REPDTE DESC LIMIT 1", [cert])


def history(cert: int) -> pd.DataFrame:
    cols = ", ".join(f"{d}_score" for d in DOMAINS)
    return q(f"""SELECT REPDTE, {cols}, composite_score, pd_4q, in_sample, anomaly_pctile FROM gold_risk_summary
                 WHERE CERT = ? ORDER BY REPDTE""", [cert])


def domain_detail(cert: int, domain: str) -> pd.DataFrame:
    if domain not in DOMAINS:
        raise KeyError(domain)
    return q(f"SELECT * FROM gold_risk_{domain} WHERE CERT = ? ORDER BY REPDTE DESC LIMIT 1", [cert])


def peers(cert: int, limit: int = 15) -> pd.DataFrame:
    """Same peer group, latest quarter, nearest in size."""
    return q("""WITH me AS (SELECT * FROM gold_risk_summary WHERE CERT = ? ORDER BY REPDTE DESC LIMIT 1)
                SELECT s.CERT, s.NAME, s.STALP, s.assets, s.composite_score, s.pd_4q,
                       s.credit_score, s.liquidity_score, s.irrbb_score, s.capital_score
                FROM gold_risk_summary s, me
                WHERE s.REPDTE = me.REPDTE AND s.peer_group = me.peer_group
                ORDER BY abs(ln(s.assets) - ln(me.assets)) LIMIT ?""", [cert, limit])


def watchlist(n: int = 50) -> pd.DataFrame:
    return q("""SELECT CERT, NAME, STALP, assets, peer_group, pd_4q, composite_score, anomaly_pctile, anomaly_drivers
                FROM gold_risk_summary WHERE REPDTE = (SELECT max(REPDTE) FROM gold_risk_summary)
                ORDER BY pd_4q DESC LIMIT ?""", [n])


def graph(cert: int, limit: int = 40) -> pd.DataFrame:
    return q("""SELECT e.src_cert, e.dst_cert, e.type, e.weight, a.NAME src_name, b.NAME dst_name
                FROM gold_graph_edges e
                LEFT JOIN silver_institutions a ON a.CERT = e.src_cert
                LEFT JOIN silver_institutions b ON b.CERT = e.dst_cert
                WHERE e.src_cert = ? OR e.dst_cert = ? ORDER BY e.weight DESC LIMIT ?""", [cert, cert, limit])


def scenarios() -> pd.DataFrame:
    return q("SELECT * FROM gold_stress_system")


def stress_top(scenario: str, n: int = 25) -> pd.DataFrame:
    return q("""SELECT s.CERT, i.NAME, s.start_cet1_ratio, s.min_cet1_ratio, s.cet1_drawdown_pp, s.breach_quarter,
                       s.total_loss, s.standalone_sum, s.multiplier
                FROM gold_stress_summary s LEFT JOIN silver_institutions i USING (CERT)
                WHERE s.scenario = ? ORDER BY s.min_cet1_ratio LIMIT ?""", [scenario, n])


def stress_bank(scenario: str, cert: int) -> pd.DataFrame:
    return q("SELECT * FROM gold_stress_paths WHERE scenario = ? AND CERT = ? ORDER BY quarter", [scenario, cert])


def stress_system_path(scenario: str) -> pd.DataFrame:
    return q("""SELECT quarter, sum(cet1) cet1, sum(credit_loss) credit_loss, sum(market_loss) market_loss,
                       sum(op_loss) op_loss, sum(cyber_loss) cyber_loss, sum(climate_loss) climate_loss,
                       sum(realised_sec_loss + fire_sale_loss + loan_sale_loss) liquidity_loss,
                       sum(contagion_loss) contagion_loss, sum(ppnr) ppnr
                FROM gold_stress_paths WHERE scenario = ? GROUP BY quarter ORDER BY quarter""", [scenario])


def forecasts(cert: int) -> pd.DataFrame:
    return q("SELECT * FROM gold_forecasts WHERE CERT = ?", [cert])


def changepoints(cert: int) -> pd.DataFrame:
    return q("SELECT * FROM gold_changepoints WHERE CERT = ? ORDER BY REPDTE", [cert])


def changepoint_alerts(n: int = 50) -> pd.DataFrame:
    """Risky regime shifts that began in the last 4 quarters (real-time: no later data exists)."""
    return q("""SELECT c.*, i.NAME FROM gold_changepoints c LEFT JOIN silver_institutions i USING (CERT)
                WHERE c.risky AND c.REPDTE > (SELECT max(REPDTE) FROM gold_risk_summary) - INTERVAL 1 YEAR
                  AND i.ACTIVE = 1
                ORDER BY abs(c.shift) DESC LIMIT ?""", [n])


def causal_graph() -> pd.DataFrame:
    return q("""SELECT e.src, a.label src_label, e.dst, b.label dst_label, e.weight, e.evidence
                FROM gold_kg_edges e JOIN gold_kg_nodes a ON a.id = e.src JOIN gold_kg_nodes b ON b.id = e.dst
                WHERE e.layer = 'causal'""")


def explain(cert: int, scenario: str) -> dict:
    from .graph import knowledge
    return knowledge.explain(cert, scenario)


def model_inventory() -> pd.DataFrame:
    return q("SELECT experiment, run_name, metric, value, start_time FROM gold_model_inventory")


def composite_bands() -> dict | None:
    """Data-calibrated watch/elevated composite thresholds (gold.composite_bands), or None before the first build."""
    try:
        return q("SELECT * FROM gold_composite_bands").iloc[0].to_dict()
    except Exception:
        return None


def metric_vs_peers(cert: int, col: str) -> pd.DataFrame:
    """One bank's raw metric over time next to its peer group's median and quartiles and the all-bank median.
    Raw values, not percentiles, so a system-wide shift is visible."""
    if not col.replace("_", "").isalnum():
        raise KeyError(col)
    pg = q("SELECT peer_group FROM gold_features WHERE CERT = ? ORDER BY REPDTE DESC LIMIT 1", [cert])
    if pg.empty:
        return pd.DataFrame()
    return q(f"""SELECT f.REPDTE,
                   max(CASE WHEN f.CERT = ? THEN f.{col} END) AS bank,
                   median(CASE WHEN f.peer_group = ? THEN f.{col} END) AS peer_median,
                   quantile_cont(CASE WHEN f.peer_group = ? THEN f.{col} END, 0.25) AS peer_q1,
                   quantile_cont(CASE WHEN f.peer_group = ? THEN f.{col} END, 0.75) AS peer_q3,
                   median(f.{col}) AS all_median
                 FROM gold_features f WHERE f.assets > 0 GROUP BY f.REPDTE ORDER BY f.REPDTE""",
             [cert] + [pg["peer_group"].iloc[0]] * 3)


def model_psi() -> pd.DataFrame:
    return q("SELECT * FROM gold_model_psi ORDER BY psi DESC")


def stress_sensitivity() -> pd.DataFrame:
    return q("SELECT * FROM gold_stress_sensitivity")


def evidence() -> dict:
    """Estimated cross-risk effects that calibrate the cyber and climate channels."""
    return {"cyber_event_study": records(q("SELECT * FROM gold_cyber_event_study")),
            "climate_model": records(q("SELECT * FROM gold_climate_model"))}


def ews_backtest() -> pd.DataFrame:
    return q("""SELECT b.*, i.NAME FROM gold_ews_backtest_2023 b LEFT JOIN silver_institutions i USING (CERT)
                WHERE b.fail_next_4q = 1 ORDER BY pd_4q DESC""")
