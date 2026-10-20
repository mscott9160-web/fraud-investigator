import zipfile
from pathlib import Path

import polars as pl

from fraud_investigator.data.ingest import build_transactions_parquet, download_raw_data


def test_build_transactions_parquet_joins_identity_and_adds_uid(tmp_path: Path) -> None:
    transactions_path = tmp_path / "train_transaction.csv"
    identity_path = tmp_path / "train_identity.csv"
    output_path = tmp_path / "processed" / "transactions.parquet"
    pl.DataFrame(
        {
            "TransactionID": [1, 2],
            "TransactionDT": [10, 20],
            "card1": [1001, 1002],
            "addr1": [500, 600],
            "P_emaildomain": ["example.com", "mail.test"],
        }
    ).write_csv(transactions_path)
    pl.DataFrame(
        {"TransactionID": [1], "DeviceType": ["desktop"]}
    ).write_csv(identity_path)

    processed = build_transactions_parquet(transactions_path, identity_path, output_path)

    assert output_path.exists()
    assert processed.get_column("DeviceType").to_list() == ["desktop", None]
    assert processed.get_column("uid").to_list() == ["1001|500|example.com", "1002|600|mail.test"]
    assert pl.read_parquet(output_path).equals(processed)


def test_download_raw_data_uses_installed_kaggle_cli(tmp_path: Path, monkeypatch) -> None:
    commands: list[list[str]] = []

    def record_command(command: list[str], check: bool) -> None:
        commands.append(command)
        filename = command[5]
        with zipfile.ZipFile(tmp_path / f"{filename}.zip", "w") as archive:
            archive.writestr(filename, "TransactionID\n1\n")

    monkeypatch.setattr("fraud_investigator.data.ingest.subprocess.run", record_command)

    download_raw_data(tmp_path)

    assert len(commands) == 2
    assert all(command[0].endswith("kaggle.exe") for command in commands)
    assert all(
        command[1:4] == ["competitions", "download", "ieee-fraud-detection"]
        for command in commands
    )


def test_download_raw_data_extracts_cached_archives(tmp_path: Path, monkeypatch) -> None:
    for filename in ("train_transaction.csv", "train_identity.csv"):
        with zipfile.ZipFile(tmp_path / f"{filename}.zip", "w") as archive:
            archive.writestr(filename, "TransactionID\n1\n")
    monkeypatch.setattr(
        "fraud_investigator.data.ingest.subprocess.run",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("download should not run")),
    )

    download_raw_data(tmp_path)

    filenames = ("train_transaction.csv", "train_identity.csv")
    assert all((tmp_path / filename).exists() for filename in filenames)