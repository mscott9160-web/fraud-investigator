# Data

The project uses the IEEE-CIS Fraud Detection competition dataset. Raw files are obtained locally through `make data` after the owner accepts the competition rules and adds the Kaggle token at `~/.kaggle/kaggle.json`.

The processed transaction store is Parquet and is queried with Polars lazy scans. The initial account key is `card1 + addr1 + P_emaildomain`, represented as `card1|addr1|P_emaildomain`. It is null when any constituent is missing so unrelated incomplete records are never grouped into one synthetic account.

## Ingestion Evidence

The first local ingestion ran on 2026-10-20 against the IEEE-CIS training files:

- Transactions: 590,540
- Transactions with a UID: 432,668 (73.27%)
- Distinct UIDs: 73,408
- Median transactions per UID: 2
- Fraud rate: 3.499%
- TransactionDT range: 86,400 to 15,811,131

The low median history length is expected from the conservative key and must be handled explicitly by later comparison tools as insufficient history rather than fabricated evidence.

Run `python -m fraud_investigator.data.ingest` (or `make data` where GNU Make is available) to download the two training CSVs into `data/raw/`, left-join identity data on `TransactionID`, build `uid`, and write `data/processed/transactions.parquet`.

No raw or processed data belongs in Git.
