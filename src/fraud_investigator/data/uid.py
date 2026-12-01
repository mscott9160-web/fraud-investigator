"""Synthetic account-key construction for IEEE-CIS transactions."""

import polars as pl

UID_COLUMNS = ("card1", "addr1", "P_emaildomain")


def add_uid(transactions: pl.DataFrame) -> pl.DataFrame:
    """Return transactions with a uid when all account-key fields are present."""
    missing_columns = set(UID_COLUMNS).difference(transactions.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Cannot construct uid; missing required columns: {missing}")

    return transactions.with_columns(
        pl.concat_str([pl.col(column) for column in UID_COLUMNS], separator="|").alias("uid")
    )
