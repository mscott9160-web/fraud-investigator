import polars as pl
import pytest

from fraud_investigator.data.uid import add_uid


def test_add_uid_uses_card_address_and_email() -> None:
    transactions = pl.DataFrame(
        {
            "card1": [1001, 1002],
            "addr1": [500, 600],
            "P_emaildomain": ["example.com", "mail.test"],
        }
    )

    result = add_uid(transactions)

    assert result.get_column("uid").to_list() == ["1001|500|example.com", "1002|600|mail.test"]


def test_add_uid_is_null_when_an_account_key_field_is_missing() -> None:
    transactions = pl.DataFrame(
        {
            "card1": [1001, 1002],
            "addr1": [500, None],
            "P_emaildomain": ["example.com", "mail.test"],
        }
    )

    result = add_uid(transactions)

    assert result.get_column("uid").to_list() == ["1001|500|example.com", None]


def test_add_uid_rejects_missing_required_columns() -> None:
    transactions = pl.DataFrame({"card1": [1001], "addr1": [500]})

    with pytest.raises(ValueError, match="P_emaildomain"):
        add_uid(transactions)
