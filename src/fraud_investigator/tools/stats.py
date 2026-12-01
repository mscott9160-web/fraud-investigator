"""Transaction comparison statistics computed without exposing labels."""

from pathlib import Path

import polars as pl


def compare_stats(
    transaction_id: int, parquet_path: Path = Path("data/processed/transactions.parquet")
) -> dict[str, object]:
    """Compare a transaction with prior account activity and the transaction population."""
    transactions = pl.scan_parquet(parquet_path)
    current = transactions.filter(pl.col("TransactionID") == transaction_id).collect()
    if current.is_empty():
        raise ValueError(f"Unknown transaction_id: {transaction_id}")

    transaction = current.row(0, named=True)
    timestamp = transaction["TransactionDT"]
    amount = transaction["TransactionAmt"]
    uid = transaction["uid"]
    if uid is None:
        return insufficient_history_result(transaction_id)

    history = transactions.filter(
        (pl.col("uid") == uid) & (pl.col("TransactionDT") < timestamp)
    ).collect()
    if history.is_empty():
        return insufficient_history_result(transaction_id)

    amount_mean = history.get_column("TransactionAmt").mean()
    amount_std = history.get_column("TransactionAmt").std()
    last_timestamp = history.get_column("TransactionDT").max()
    summary = transactions.select(
        (pl.col("TransactionAmt") <= amount).mean().alias("amount_percentile")
    ).collect()
    return {
        "transaction_id": transaction_id,
        "insufficient_history": history.height < 2,
        "history_count": history.height,
        "amount_z_score": (amount - amount_mean) / amount_std if amount_std else None,
        "amount_percentile": summary.item(),
        "seconds_since_last_transaction": timestamp - last_timestamp,
        "velocity_1h": history.filter(pl.col("TransactionDT") >= timestamp - 3_600).height,
        "velocity_24h": history.filter(pl.col("TransactionDT") >= timestamp - 86_400).height,
        "velocity_7d": history.filter(pl.col("TransactionDT") >= timestamp - 604_800).height,
        "new_device": is_new(history, "DeviceInfo", transaction["DeviceInfo"]),
        "new_email": is_new(history, "P_emaildomain", transaction["P_emaildomain"]),
        "new_address": is_new(history, "addr1", transaction["addr1"]),
        "account_age_days": (timestamp - history.get_column("TransactionDT").min()) / 86_400,
    }


def insufficient_history_result(transaction_id: int) -> dict[str, object]:
    """Return explicit insufficient-history output for ungroupable or new accounts."""
    return {
        "transaction_id": transaction_id,
        "insufficient_history": True,
        "history_count": 0,
        "amount_z_score": None,
        "amount_percentile": None,
        "seconds_since_last_transaction": None,
        "velocity_1h": 0,
        "velocity_24h": 0,
        "velocity_7d": 0,
        "new_device": None,
        "new_email": None,
        "new_address": None,
        "account_age_days": 0.0,
    }


def is_new(history: pl.DataFrame, column: str, current_value: object) -> bool | None:
    """Report whether a non-null current value has not occurred in prior account history."""
    if current_value is None:
        return None
    return current_value not in history.get_column(column).drop_nulls().to_list()
