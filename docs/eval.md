# Evaluation

PR-AUC is the primary metric and ROC-AUC is secondary.

## Sprint 1 Model

The initial XGBoost model uses 401 numeric, non-identifier features. `TransactionID`, `uid`, and `isFraud` are excluded from the feature matrix. Null numeric values remain missing values for XGBoost to handle.

The dataset is sorted by `TransactionDT` and partitioned chronologically:

- Training: first 60%, 354,324 rows
- Validation: next 20%, 118,108 rows
- Held out: latest 20%, 118,108 rows

No random train/test split is used. The flag threshold is selected on validation only, then held fixed for the final held-out evaluation.

| Partition | PR-AUC | ROC-AUC |
| --- | ---: | ---: |
| Validation | 0.5475 | 0.9079 |
| Held out | 0.4663 | 0.8780 |

The validation-selected threshold is 0.4422, using a minimum validation precision target of 0.20 and choosing the eligible threshold with highest recall. The model artifact is stored locally as `models/risk_model.ubj`, alongside `feature_list.json` and `metrics.json`; all are excluded from Git.
