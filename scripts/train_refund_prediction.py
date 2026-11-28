"""Train the current exploratory XGBoost refund-event classifier."""

from __future__ import annotations

import json

import joblib
import pandas as pd
from pyspark.sql import SparkSession
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier

from project_config import (
    ML_REPORTS_DIR,
    REFUND_CATEGORICAL_FEATURES,
    REFUND_DATA_DIR,
    REFUND_MODEL_FEATURES,
    REFUND_MODELS_DIR,
    REFUND_NUMERIC_FEATURES,
    REFUND_TEST_START,
    REFUND_TRAIN_END,
    REFUND_VALIDATION_START,
    REFUND_XGBOOST_MODEL,
    create_spark_session,
    ensure_directory,
    require_columns,
    require_path,
)


def build_preprocessor() -> ColumnTransformer:
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", min_frequency=20)),
        ]
    )
    numeric_pipeline = Pipeline(steps=[("imputer", SimpleImputer(strategy="median"))])
    return ColumnTransformer(
        transformers=[
            ("categorical", categorical_pipeline, list(REFUND_CATEGORICAL_FEATURES)),
            ("numeric", numeric_pipeline, list(REFUND_NUMERIC_FEATURES)),
        ]
    )


def load_refund_frame(spark: SparkSession) -> pd.DataFrame:
    require_path(REFUND_DATA_DIR, "Refund feature dataset")
    dataframe = spark.read.parquet(str(REFUND_DATA_DIR))
    required = ("Date", "Refund_Label", *REFUND_MODEL_FEATURES)
    require_columns(dataframe.columns, required, "Refund feature dataset")
    result = dataframe.select(*required).toPandas()
    result["Date"] = pd.to_datetime(result["Date"], errors="raise")
    return result.sort_values("Date").reset_index(drop=True)


def main() -> None:
    spark = create_spark_session("RetailRefundPrediction")
    try:
        dataframe = load_refund_frame(spark)
    finally:
        spark.stop()

    train = dataframe[dataframe["Date"] < REFUND_TRAIN_END].copy()
    if train.empty:
        raise ValueError(f"No training rows were found before {REFUND_TRAIN_END}.")
    features = list(REFUND_MODEL_FEATURES)
    x_train = train[features]
    y_train = train["Refund_Label"].astype(int)
    positive_count = int((y_train == 1).sum())
    negative_count = int((y_train == 0).sum())
    if positive_count == 0 or negative_count == 0:
        raise ValueError("Refund training data must contain both refund and non-refund rows.")

    scale_weight = negative_count / positive_count
    model = XGBClassifier(
        n_estimators=250,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=3,
        reg_lambda=1,
        scale_pos_weight=scale_weight,
        objective="binary:logistic",
        eval_metric="aucpr",
        tree_method="hist",
        n_jobs=4,
        random_state=42,
    )
    pipeline = Pipeline(steps=[("preprocessor", build_preprocessor()), ("model", model)])

    print("Training records:", len(train))
    print("Training refunds:", positive_count)
    print("Scale positive weight:", round(scale_weight, 2))
    pipeline.fit(x_train, y_train)

    ensure_directory(REFUND_MODELS_DIR)
    ensure_directory(ML_REPORTS_DIR)
    joblib.dump(pipeline, REFUND_XGBOOST_MODEL)
    metadata = {
        "model": "XGBoost Classifier",
        "training_start": str(train["Date"].min().date()),
        "training_end": str(train["Date"].max().date()),
        "training_records": int(len(train)),
        "training_refunds": positive_count,
        "training_payments": negative_count,
        "scale_pos_weight": float(scale_weight),
        "validation_period": f"{REFUND_VALIDATION_START} to 2024-12-31",
        "final_test_period": f"{REFUND_TEST_START} to 2025-12-31",
    }
    with (ML_REPORTS_DIR / "refund_training_metadata.json").open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4)
    print(f"Saved exploratory refund model to: {REFUND_XGBOOST_MODEL}")


if __name__ == "__main__":
    main()
