from pathlib import Path

import polars as pl
import pytest

from fraud_investigator.tools.history import get_account_history


def write_transactions(path: Path) -> None:
    pl.DataFrame(
        {
            "TransactionID": [1, 2, 3, 4],
            "TransactionDT": [100, 200, 300, 400],
            "TransactionAmt": [10.0, 20.0, 30.0, 40.0],
            "ProductCD": ["W", "W", "W", "W"],
            "DeviceType": ["desktop"] * 4,
            "DeviceInfo": ["device"] * 4,
            "P_emaildomain": ["mail.test"] * 4,
            "R_emaildomain": [None] * 4,
            "addr1": [100.0] * 4,
            "uid": ["account-a", "account-a", "account-a", "account-b"],
            "isFraud": [0, 0, 1, 0],
        }
    ).write_parquet(path)


def test_get_account_history_excludes_current_and_future_rows(tmp_path: Path) -> None:
    parquet_path = tmp_path / "transactions.parquet"
    write_transactions(parquet_path)

    result = get_account_history("account-a", as_of_dt=300, parquet_path=parquet_path)

    assert result["count"] == 2
    assert [row["TransactionID"] for row in result["rows"]] == [2, 1]
    assert all(row["TransactionDT"] < 300 for row in result["rows"])
    assert all("isFraud" not in row for row in result["rows"])


def test_get_account_history_applies_limit_and_reports_span(tmp_path: Path) -> None:
    parquet_path = tmp_path / "transactions.parquet"
    write_transactions(parquet_path)

    result = get_account_history("account-a", as_of_dt=350, limit=2, parquet_path=parquet_path)

    assert result["count"] == 2
    assert [row["TransactionID"] for row in result["rows"]] == [3, 2]
    assert result["span_days"] == pytest.approx(100 / 86_400)


def test_get_account_history_rejects_non_positive_limit(tmp_path: Path) -> None:
    parquet_path = tmp_path / "transactions.parquet"
    write_transactions(parquet_path)

    with pytest.raises(ValueError, match="limit"):
        get_account_history("account-a", as_of_dt=300, limit=0, parquet_path=parquet_path)
