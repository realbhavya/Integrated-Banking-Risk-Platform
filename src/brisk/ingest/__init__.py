from . import cfpb, climate, cyber, fdic, fed, market, occ


def run_all(since: int = 2001) -> None:
    fdic.ingest_institutions()
    fdic.ingest_failures()
    fed.ingest_scenarios()
    occ.ingest_enforcement()
    market.ingest_prices()
    climate.run()
    cyber.ingest_cyber()
    cfpb.ingest_complaints()
    fdic.ingest_financials(since)  # slowest last: ~100 quarterly pulls, cached per quarter
