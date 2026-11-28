"""Evaluate the exploratory refund classifier on the untouched 2025 test period."""

from __future__ import annotations

import json

import joblib
import pandas as pd
from pyspark.sql import SparkSession
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from project_config import (
    ML_REPORTS_DIR,
    REFUND_DATA_DIR,
    REFUND_MODEL_FEATURES,
    REFUND_TEST_START,
    REFUND_THRESHOLD_FILE,
    REFUND_XGBOOST_MODEL,
    create_spark_session,
    ensure_directory,
    require_columns,
    require_path,
)


def load_test_frame(spark: SparkSession) -> pd.DataFrame:
    require_path(REFUND_DATA_DIR, "Refund feature dataset")
    dataframe = spark.read.parquet(str(REFUND_DATA_DIR))
    required = ("Date", "Refund_Label", *REFUND_MODEL_FEATURES)
    require_columns(dataframe.columns, required, "Refund feature dataset")
    result = dataframe.select(*required).toPandas()
    result["Date"] = pd.to_datetime(result["Date"], errors="raise")
    test = result[result["Date"] >= REFUND_TEST_START].copy()
    if test.empty or test["Refund_Label"].nunique() < 2:
        raise ValueError("Final test data must contain rows from both target classes.")
    return test.sort_values("Date").reset_index(drop=True)


def main() -> None:
    require_path(REFUND_XGBOOST_MODEL, "Saved XGBoost refund model")
    require_path(REFUND_THRESHOLD_FILE, "Refund threshold metrics")
    spark = create_spark_session("FinalRefundEvaluation")
    try:
        test = load_test_frame(spark)
    finally:
        spark.stop()

    with REFUND_THRESHOLD_FILE.open(encoding="utf-8") as file:
        threshold = float(json.load(file)["best_threshold"])
    model = joblib.load(REFUND_XGBOOST_MODEL)
    features = list(REFUND_MODEL_FEATURES)
    actual = test["Refund_Label"].astype(int)
    probabilities = model.predict_proba(test[features])[:, 1]
    predictions = (probabilities >= threshold).astype(int)
    matrix = confusion_matrix(actual, predictions)

    results = {
        "Model": "XGBoost",
        "Test_Period": f"{REFUND_TEST_START} to 2025-12-31",
        "Test_Records": int(len(actual)),
        "Actual_Refunds": int(actual.sum()),
        "Selected_Threshold": threshold,
        "Accuracy": float(accuracy_score(actual, predictions)),
        "PR_AUC": float(average_precision_score(actual, probabilities)),
        "ROC_AUC": float(roc_auc_score(actual, probabilities)),
        "Precision": float(precision_score(actual, predictions, zero_division=0)),
        "Recall": float(recall_score(actual, predictions, zero_division=0)),
        "F1_Score": float(f1_score(actual, predictions, zero_division=0)),
        "Confusion_Matrix": matrix.tolist(),
    }

    ensure_directory(ML_REPORTS_DIR)
    with (ML_REPORTS_DIR / "final_refund_test_metrics.json").open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)
    pd.DataFrame(
        {
            "Date": test["Date"],
            "Actual_Refund": actual,
            "Refund_Probability": probabilities,
            "Predicted_Refund": predictions,
        }
    ).to_csv(ML_REPORTS_DIR / "final_refund_test_predictions.csv", index=False)

    print("\n===== FINAL 2025 TEST RESULTS =====")
    for name, value in results.items():
        print(f"{name}: {value}")
    print("\n===== CLASSIFICATION REPORT =====")
    print(classification_report(actual, predictions, zero_division=0))


if __name__ == "__main__":
    main()
