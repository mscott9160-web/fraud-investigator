"""XGBoost transaction scoring tool with feature-contribution explanations."""

import json
from pathlib import Path

import numpy as np
import polars as pl
from xgboost import DMatrix, XGBClassifier


def score_transaction(
    transaction_id: int,
    parquet_path: Path = Path("data/processed/transactions.parquet"),
    model_path: Path = Path("models/risk_model.ubj"),
    feature_path: Path = Path("models/feature_list.json"),
    metrics_path: Path = Path("models/metrics.json"),
) -> dict[str, object]:
    """Score one transaction and return its top five XGBoost contribution drivers."""
    features = json.loads(feature_path.read_text(encoding="utf-8"))
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    transaction = (
        pl.scan_parquet(parquet_path)
        .filter(pl.col("TransactionID") == transaction_id)
        .select(features)
        .collect()
    )
    if transaction.is_empty():
        raise ValueError(f"Unknown transaction_id: {transaction_id}")

    values = transaction.fill_null(float("nan")).to_numpy()
    model = XGBClassifier()
    model.load_model(model_path)
    score = float(model.predict_proba(values)[0, 1])
    contributions = model.get_booster().predict(
        DMatrix(values, feature_names=features), pred_contribs=True
    )[0]
    top_drivers = contribution_drivers(features, contributions)
    return {
        "transaction_id": transaction_id,
        "score": score,
        "threshold": metrics["validation_threshold"],
        "top_drivers": top_drivers,
    }


def contribution_drivers(
    features: list[str], contributions: np.ndarray
) -> list[dict[str, float | str]]:
    """Return the five strongest non-bias feature contributions by absolute value."""
    pairs = zip(features, contributions[:-1])
    ranked = sorted(pairs, key=lambda pair: abs(pair[1]), reverse=True)[:5]
    return [{"feature": feature, "contribution": float(value)} for feature, value in ranked]
