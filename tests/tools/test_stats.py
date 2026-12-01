from pathlib import Path

import polars as pl

from fraud_investigator.tools.stats import compare_stats


def write_transactions(path: Path) -> None:
    pl.DataFrame(
        {
            "TransactionID": [1, 2, 3, 4],
            "TransactionDT": [100, 200, 300, 400],
            "TransactionAmt": [10.0, 20.0, 100.0, 999.0],
            "DeviceInfo": ["known", "known", "new", "future"],
            "P_emaildomain": ["mail.test"] * 4,
            "addr1": [100.0] * 4,
            "uid": ["account-a", "account-a", "account-a", "account-a"],
            "isFraud": [0, 0, 0, 1],
        }
    ).write_parquet(path)


def test_compare_stats_uses_only_prior_account_history(tmp_path: Path) -> None:
    parquet_path = tmp_path / "transactions.parquet"
    write_transactions(parquet_path)

    result = compare_stats(3, parquet_path=parquet_path)

    assert result["history_count"] == 2
    assert result["seconds_since_last_transaction"] == 100
    assert result["velocity_1h"] == 2
    assert result["new_device"] is True
    assert result["new_email"] is False
    assert "isFraud" not in result


def test_compare_stats_marks_new_account_as_insufficient_history(tmp_path: Path) -> None:
    parquet_path = tmp_path / "transactions.parquet"
    write_transactions(parquet_path)

    result = compare_stats(1, parquet_path=parquet_path)

    assert result["insufficient_history"] is True
    assert result["history_count"] == 0
