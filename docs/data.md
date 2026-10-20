# Data

The project uses the IEEE-CIS Fraud Detection competition dataset. Raw files are obtained locally through `make data` after the owner accepts the competition rules and adds the Kaggle token at `~/.kaggle/kaggle.json`.

The processed transaction store will be Parquet and queried with Polars lazy scans. The initial account key is `card1 + addr1 + P_emaildomain`; coverage statistics will be recorded here after ingestion.

No raw or processed data belongs in Git.
