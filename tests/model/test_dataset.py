import polars as pl
import pytest

from fraud_investigator.model.dataset import numeric_feature_columns, split_by_time


def test_split_by_time_keeps_the_latest_rows_in_holdout() -> None:
    frame = pl.DataFrame(
        {"TransactionDT": [10, 20, 30, 40, 50], "TransactionAmt": [1, 2, 3, 4, 5]}
    )

    train, holdout = split_by_time(frame, holdout_fraction=0.4)

    assert train.get_column("TransactionDT").to_list() == [10, 20, 30]
    assert holdout.get_column("TransactionDT").to_list() == [40, 50]
    assert train.get_column("TransactionDT").max() < holdout.get_column("TransactionDT").min()


def test_split_by_time_rejects_invalid_fraction() -> None:
    frame = pl.DataFrame({"TransactionDT": [10, 20]})

    with pytest.raises(ValueError, match="holdout_fraction"):
        split_by_time(frame, holdout_fraction=1)


def test_numeric_feature_columns_excludes_labels_and_identifiers() -> None:
    schema = pl.Schema(
        {"TransactionID": pl.Int64, "isFraud": pl.Int64, "uid": pl.String, "C1": pl.Float64}
    )

    assert numeric_feature_columns(schema) == ["C1"]