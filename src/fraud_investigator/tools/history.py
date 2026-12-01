"""Prior transaction history lookup with strict as-of filtering."""

from pathlib import Path

import polars as pl

HISTORY_COLUMNS = (
    "TransactionID",
    "TransactionDT",
    "TransactionAmt",
    "ProductCD",
    "DeviceType",
    "DeviceInfo",
    "P_emaildomain",
    "R_emaildomain",
    "addr1",
)


def get_account_history(
    uid: str,
    as_of_dt: int,
    limit: int = 50,
    parquet_path: Path = Path("data/processed/transactions.parquet"),
) -> dict[str, object]:
    """Return up to ``limit`` transactions strictly before the flagged transaction time."""
    if limit < 1:
        raise ValueError("limit must be at least 1")

    history = (
        pl.scan_parquet(parquet_path)
        .filter((pl.col("uid") == uid) & (pl.col("TransactionDT") < as_of_dt))
        .sort("TransactionDT", descending=True)
        .select(HISTORY_COLUMNS)
        .limit(limit)
        .collect()
    )
    timestamps = (
        history.get_column("TransactionDT") if history.height else pl.Series([], dtype=pl.Int64)
    )
    span_days = (timestamps.max() - timestamps.min()) / 86_400 if history.height > 1 else 0.0
    return {
        "uid": uid,
        "as_of_dt": as_of_dt,
        "count": history.height,
        "span_days": span_days,
        "rows": history.to_dicts(),
    }
