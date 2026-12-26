"""brisk CLI: ingest | build | train | explain | stress | refresh | api | dashboard | all"""
import argparse
import logging
import os
import subprocess
import sys
from pathlib import Path


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="brisk", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, help_ in [("ingest", "pull FDIC, Fed, OCC, market, climate, cyber and CFPB data"), ("build", "features + peer groups"),
                        ("train", "EWS, anomaly, forecasts, change-points, risk domains, summary"), ("refresh", "pull only new data and recompute if anything changed (--check to just look)"), ("validate", "benchmark the early-warning model against challengers out of time"), ("explain", "per-bank feature contributions behind the failure and regulatory-action probabilities"), ("stress", "Fed, cyber and climate stress tests, sensitivity, model risk, knowledge graph"),
                        ("api", "serve FastAPI on :8000"), ("dashboard", "serve Streamlit on :8501"),
                        ("all", "ingest -> build -> train -> stress")]:
        p = sub.add_parser(name, help=help_)
        if name == "refresh":
            p.add_argument("--check", action="store_true", help="report what is due, change nothing")
            p.add_argument("--force", action="store_true", help="pull every source and recompute")
        if name in ("ingest", "all"):
            p.add_argument("--since", type=int, default=2001, help="first call-report year")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

    from . import ingest, pipeline
    if args.cmd == "ingest":
        ingest.run_all(args.since)
    elif args.cmd == "build":
        pipeline.build()
    elif args.cmd == "train":
        pipeline.train()
    elif args.cmd == "refresh":
        from . import freshness
        if args.check:
            print(freshness.probe()); print(freshness.status())
        else:
            print(freshness.refresh(force=args.force))
    elif args.cmd == "validate":
        from .models import validation
        print(validation.run().round(4).to_string())
    elif args.cmd == "explain":
        from . import explain
        explain.run()
    elif args.cmd == "stress":
        print(pipeline.stress().T.to_string())
    elif args.cmd == "api":
        import uvicorn
        uvicorn.run("brisk.api:app", host="0.0.0.0", port=8000)
    elif args.cmd == "dashboard":
        app = Path(__file__).parent / "dashboard" / "app.py"
        sys.exit(subprocess.call([sys.executable, "-m", "streamlit", "run", str(app), "--server.port", "8501"], cwd=app.parent))  # Streamlit reads .streamlit/config.toml from the cwd
    elif args.cmd == "all":
        pipeline.run_all(args.since)


if __name__ == "__main__":
    main()
