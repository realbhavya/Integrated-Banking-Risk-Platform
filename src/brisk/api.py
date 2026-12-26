"""REST API over the gold layer. Run: brisk api  (docs at /docs)."""
from fastapi import FastAPI, HTTPException, Query

from . import service as svc
from .domains import DOMAINS

app = FastAPI(title="Integrated Banking Risk Intelligence API", version="0.2.0",
              description="Eleven risk domains, early-warning PDs, forecasts, change-points, peer analysis, a "
                          "cross-risk knowledge graph and Fed-scenario plus cyber/climate stress tests for every "
                          "FDIC-insured bank. Dollar amounts are in $ thousands.")


def _one(df, what: str):
    if df.empty:
        raise HTTPException(404, f"{what} not found")
    return svc.records(df)[0]


@app.get("/health")
def health():
    return {"status": "ok", "latest_quarter": str(svc.latest_date().date())}


@app.get("/banks")
def search(q: str = "", limit: int = Query(25, le=200)):
    return svc.records(svc.search(q, limit))


@app.get("/banks/{cert}")
def bank(cert: int):
    return _one(svc.bank(cert), f"bank {cert}")


@app.get("/banks/{cert}/history")
def history(cert: int):
    return svc.records(svc.history(cert))


@app.get("/banks/{cert}/risk/{domain}")
def domain(cert: int, domain: str):
    if domain not in DOMAINS:
        raise HTTPException(404, f"domain must be one of {DOMAINS}")
    return _one(svc.domain_detail(cert, domain), f"{domain} for bank {cert}")


@app.get("/banks/{cert}/peers")
def peers(cert: int, limit: int = Query(15, le=100)):
    return svc.records(svc.peers(cert, limit))


@app.get("/banks/{cert}/graph")
def graph(cert: int, limit: int = Query(40, le=500)):
    return svc.records(svc.graph(cert, limit))


@app.get("/watchlist")
def watchlist(n: int = Query(50, le=500)):
    return svc.records(svc.watchlist(n))


@app.get("/stress")
def scenarios():
    return svc.records(svc.scenarios())


@app.get("/stress/{scenario}")
def stress(scenario: str, n: int = Query(25, le=500)):
    return {"system_path": svc.records(svc.stress_system_path(scenario)),
            "most_vulnerable": svc.records(svc.stress_top(scenario, n))}


@app.get("/stress/{scenario}/{cert}")
def stress_bank(scenario: str, cert: int):
    df = svc.stress_bank(scenario, cert)
    if df.empty:
        raise HTTPException(404, "no stress path for that scenario/bank")
    return svc.records(df)


@app.get("/banks/{cert}/forecasts")
def forecasts(cert: int):
    return svc.records(svc.forecasts(cert))


@app.get("/banks/{cert}/changepoints")
def changepoints(cert: int):
    return svc.records(svc.changepoints(cert))


@app.get("/alerts/changepoints")
def changepoint_alerts(n: int = Query(50, le=500)):
    return svc.records(svc.changepoint_alerts(n))


@app.get("/kg/causal")
def causal_graph():
    return svc.records(svc.causal_graph())


@app.get("/kg/explain")
def explain(cert: int, scenario: str = "severely_adverse"):
    out = svc.explain(cert, scenario)
    if not out:
        raise HTTPException(404, "no stress result for that scenario/bank")
    return out


@app.get("/kg/evidence")
def evidence():
    return svc.evidence()


@app.get("/models/inventory")
def model_inventory():
    return svc.records(svc.model_inventory())


@app.get("/models/psi")
def model_psi():
    return svc.records(svc.model_psi())


@app.get("/stress-sensitivity")
def stress_sensitivity():
    return svc.records(svc.stress_sensitivity())


@app.get("/models/ews/backtest-2023")
def ews_backtest():
    return svc.records(svc.ews_backtest())
