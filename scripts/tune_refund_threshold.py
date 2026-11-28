"""Tune the current refund model threshold on the chronological validation period."""

from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
from pyspark.sql import SparkSession
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score

from project_config import (
    ML_REPORTS_DIR,
    REFUND_DATA_DIR,
    REFUND_MODEL_FEATURES,
    REFUND_THRESHOLD_FILE,
    REFUND_VALIDATION_START,
    REFUND_XGBOOST_MODEL,
    create_spark_session,
    ensure_directory,
    require_columns,
    require_path,
)


THRESHOLDS = (0.01, 0.02, 0.03, 0.05, 0.075, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50)


def load_validation_frame(spark: SparkSession) -> pd.DataFrame:
    require_path(REFUND_DATA_DIR, "Refund feature dataset")
    dataframe = spark.read.parquet(str(REFUND_DATA_DIR))
    required = ("Date", "Refund_Label", *REFUND_MODEL_FEATURES)
    require_columns(dataframe.columns, required, "Refund feature dataset")
    result = dataframe.select(*required).toPandas()
    result["Date"] = pd.to_datetime(result["Date"], errors="raise")
    validation = result[
        (result["Date"] >= REFUND_VALIDATION_START) & (result["Date"] < "2025-01-01")
    ].copy()
    if validation.empty or validation["Refund_Label"].nunique() < 2:
        raise ValueError("Validation data must contain rows from both target classes.")
    return validation.sort_values("Date").reset_index(drop=True)


def main() -> None:
    require_path(REFUND_XGBOOST_MODEL, "Saved XGBoost refund model")
    spark = create_spark_session("RefundThresholdTuning")
    try:
        validation = load_validation_frame(spark)
    finally:
        spark.stop()

    model = joblib.load(REFUND_XGBOOST_MODEL)
    features = list(REFUND_MODEL_FEATURES)
    actual = validation["Refund_Label"].astype(int)
    probabilities = model.predict_proba(validation[features])[:, 1]
    results = []
    for threshold in THRESHOLDS:
        predictions = (probabilities >= threshold).astype(int)
        results.append(
            {
                "Threshold": threshold,
                "Precision": float(precision_score(actual, predictions, zero_division=0)),
                "Recall": float(recall_score(actual, predictions, zero_division=0)),
                "F1_Score": float(f1_score(actual, predictions, zero_division=0)),
                "Predicted_Refunds": int(predictions.sum()),
            }
        )
    comparison = pd.DataFrame(results).sort_values("F1_Score", ascending=False).reset_index(drop=True)
    best_threshold = float(comparison.loc[0, "Threshold"])

    ensure_directory(ML_REPORTS_DIR)
    comparison.to_csv(ML_REPORTS_DIR / "refund_threshold_comparison.csv", index=False)
    metrics = {
        "best_threshold": best_threshold,
        "validation_records": int(len(validation)),
        "validation_refunds": int(actual.sum()),
        "validation_PR_AUC": float(average_precision_score(actual, probabilities)),
        "validation_ROC_AUC": float(roc_auc_score(actual, probabilities)),
    }
    with REFUND_THRESHOLD_FILE.open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4)
    print(comparison.to_string(index=False))
    print("Selected threshold:", best_threshold)


if __name__ == "__main__":
    main()
