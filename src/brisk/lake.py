"""Parquet lake: bronze (raw) / silver (clean) / gold (features, results). DuckDB reads it in place."""
from pathlib import Path

import duckdb
import pandas as pd

from .config import DATA

LAYERS = ("bronze", "silver", "gold")


def path(layer: str, table: str) -> Path:
    assert layer in LAYERS, layer
    return DATA / layer / f"{table}.parquet"


def write(df: pd.DataFrame, layer: str, table: str) -> Path:
    p = path(layer, table)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(p)  # atomic swap so readers never see a half-written file
    return p


def read(layer: str, table: str, columns=None, repdte=None) -> pd.DataFrame:
    """repdte: read only that quarter (row-group filter pushdown keeps memory low)."""
    filters = [("REPDTE", "==", pd.Timestamp(repdte))] if repdte is not None else None
    return pd.read_parquet(path(layer, table), columns=columns, filters=filters)


def exists(layer: str, table: str) -> bool:
    return path(layer, table).exists()


def connect() -> duckdb.DuckDBPyConnection:
    """In-memory DuckDB with a view per parquet table, named <layer>_<table>."""
    con = duckdb.connect()
    for layer in LAYERS:
        for p in sorted((DATA / layer).glob("*.parquet")):
            con.execute(f"CREATE VIEW {layer}_{p.stem} AS SELECT * FROM read_parquet('{p.as_posix()}')")
    return con
