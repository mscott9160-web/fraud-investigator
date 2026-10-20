"""Time-based model dataset preparation."""

import polars as pl

IDENTIFIER_COLUMNS = {"TransactionID", "uid"}
LABEL_COLUMN = "isFraud"
TIME_COLUMN = "TransactionDT"


def numeric_feature_columns(schema: pl.Schema) -> list[str]:
    """Return numeric, non-identifier columns suitable for the initial model."""
    excluded = IDENTIFIER_COLUMNS | {LABEL_COLUMN}
    return [
        name
        for name, dtype in schema.items()
        if name not in excluded and dtype.is_numeric()
    ]


def split_by_time(
    frame: pl.DataFrame, holdout_fraction: float = 0.2
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Split rows chronologically; the latest fraction is a strictly held-out window."""
    if not 0 < holdout_fraction < 1:
        raise ValueError("holdout_fraction must be between 0 and 1")
    if TIME_COLUMN not in frame.columns:
        raise ValueError(f"Missing required time column: {TIME_COLUMN}")

    split_dt = frame.get_column(TIME_COLUMN).quantile(1 - holdout_fraction, interpolation="linear")
    if split_dt is None:
        raise ValueError("Cannot split an empty dataset")
    train = frame.filter(pl.col(TIME_COLUMN) < split_dt)
    holdout = frame.filter(pl.col(TIME_COLUMN) >= split_dt)
    return train, holdout