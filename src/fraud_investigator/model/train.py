"""Train a time-split XGBoost fraud risk model from local Parquet data."""

import argparse
import json
from pathlib import Path

import polars as pl
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from xgboost import XGBClassifier

from fraud_investigator.model.dataset import LABEL_COLUMN, numeric_feature_columns, split_by_time


def select_threshold(labels: list[int], scores: list[float], min_precision: float = 0.2) -> float:
    """Choose the lowest validation threshold meeting the requested precision."""
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    candidates = [
        (threshold, achieved_recall)
        for threshold, achieved_precision, achieved_recall in zip(thresholds, precision, recall)
        if achieved_precision >= min_precision
    ]
    if not candidates:
        return 0.5
    return max(candidates, key=lambda candidate: candidate[1])[0]


def metrics(labels: list[int], scores: list[float]) -> dict[str, float]:
    """Return the required ranking metrics for a labeled data partition."""
    return {
        "pr_auc": float(average_precision_score(labels, scores)),
        "roc_auc": float(roc_auc_score(labels, scores)),
    }


def prepare_matrix(frame: pl.DataFrame, features: list[str]) -> tuple[object, list[int]]:
    """Fill numeric nulls and return model inputs with labels."""
    matrix = frame.select(pl.col(features).fill_null(float("nan"))).to_numpy()
    labels = frame.get_column(LABEL_COLUMN).to_list()
    return matrix, labels


def train_model(
    parquet_path: Path, model_path: Path, feature_path: Path, metrics_path: Path
) -> dict[str, float | int]:
    """Train chronologically and evaluate only on the final held-out time window."""
    frame = pl.read_parquet(parquet_path).sort("TransactionDT")
    train_validation, holdout = split_by_time(frame, holdout_fraction=0.2)
    train, validation = split_by_time(train_validation, holdout_fraction=0.25)
    features = numeric_feature_columns(frame.schema)
    train_matrix, train_labels = prepare_matrix(train, features)
    validation_matrix, validation_labels = prepare_matrix(validation, features)
    holdout_matrix, holdout_labels = prepare_matrix(holdout, features)

    fraud_count = sum(train_labels)
    scale_pos_weight = (len(train_labels) - fraud_count) / fraud_count
    model = XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="aucpr",
        scale_pos_weight=scale_pos_weight,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(train_matrix, train_labels)
    validation_scores = model.predict_proba(validation_matrix)[:, 1].tolist()
    threshold = select_threshold(validation_labels, validation_scores)
    holdout_scores = model.predict_proba(holdout_matrix)[:, 1].tolist()
    result: dict[str, float | int] = {
        "feature_count": len(features),
        "train_rows": len(train_labels),
        "validation_rows": len(validation_labels),
        "holdout_rows": len(holdout_labels),
        "validation_threshold": threshold,
        "validation_pr_auc": metrics(validation_labels, validation_scores)["pr_auc"],
        "validation_roc_auc": metrics(validation_labels, validation_scores)["roc_auc"],
        "holdout_pr_auc": metrics(holdout_labels, holdout_scores)["pr_auc"],
        "holdout_roc_auc": metrics(holdout_labels, holdout_scores)["roc_auc"],
    }
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(model_path)
    feature_path.write_text(json.dumps(features, indent=2), encoding="utf-8")
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def parse_args() -> argparse.Namespace:
    """Parse local input and artifact locations."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/processed/transactions.parquet"))
    parser.add_argument("--model", type=Path, default=Path("models/risk_model.ubj"))
    parser.add_argument("--features", type=Path, default=Path("models/feature_list.json"))
    parser.add_argument("--metrics", type=Path, default=Path("models/metrics.json"))
    return parser.parse_args()


def main() -> None:
    """Run model training and print saved held-out metrics."""
    args = parse_args()
    result = train_model(args.data, args.model, args.features, args.metrics)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
