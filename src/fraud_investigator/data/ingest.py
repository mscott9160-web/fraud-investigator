"""Download and convert the IEEE-CIS training data into a local Parquet store."""

import argparse
import subprocess
import sys
import zipfile
from pathlib import Path

import polars as pl

from fraud_investigator.data.uid import add_uid

COMPETITION = "ieee-fraud-detection"
RAW_FILENAMES = ("train_transaction.csv", "train_identity.csv")


def download_raw_data(raw_dir: Path) -> None:
    """Download required training CSV files to a local ignored directory."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    kaggle_cli = Path(sys.executable).with_name("kaggle.exe")
    for filename in RAW_FILENAMES:
        destination = raw_dir / filename
        if destination.exists():
            continue
        archive_path = raw_dir / f"{filename}.zip"
        if not archive_path.exists():
            subprocess.run(
                [
                    str(kaggle_cli),
                    "competitions",
                    "download",
                    COMPETITION,
                    "-f",
                    filename,
                    "-p",
                    str(raw_dir),
                ],
                check=True,
            )
        with zipfile.ZipFile(archive_path) as archive:
            archive.extract(filename, raw_dir)


def build_transactions_parquet(
    transaction_csv: Path, identity_csv: Path, output_path: Path
) -> pl.DataFrame:
    """Join IEEE-CIS training CSVs, construct uid, and write the local Parquet store."""
    transactions = pl.read_csv(transaction_csv)
    identity = pl.read_csv(identity_csv)
    processed = add_uid(transactions.join(identity, on="TransactionID", how="left"))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    processed.write_parquet(output_path)
    return processed


def parse_args() -> argparse.Namespace:
    """Parse local data locations for CLI execution."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/transactions.parquet"))
    parser.add_argument("--skip-download", action="store_true")
    return parser.parse_args()


def main() -> None:
    """Download and process the IEEE-CIS training data."""
    args = parse_args()
    if not args.skip_download:
        download_raw_data(args.raw_dir)
    processed = build_transactions_parquet(
        args.raw_dir / "train_transaction.csv",
        args.raw_dir / "train_identity.csv",
        args.output,
    )
    print(f"Wrote {processed.height:,} transactions to {args.output}")


if __name__ == "__main__":
    main()
