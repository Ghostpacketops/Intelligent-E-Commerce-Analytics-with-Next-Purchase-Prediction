
import os
import json
import joblib
import numpy as np
import pandas as pd

from pyspark.sql import SparkSession
from catboost import CatBoostClassifier

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# --------------------------------------------------
# 1. PATHS AND FEATURES
# --------------------------------------------------

DATA_PATH = "data/processed/refund_prediction"

XGB_PATH = "models/refund_prediction/xgboost_refund_model.pkl"
CAT_PATH = "models/refund_prediction/catboost_refund_model.cbm"
RF_PATH = "models/refund_prediction/random_forest_refund_model.pkl"

OUTPUT_DIR = "reports/ml"
os.makedirs(OUTPUT_DIR, exist_ok=True)

categorical_features = [
    "Category",
    "Item",
    "Price Point Name",
    "SKU",
    "Payment Method",
    "Device Name",
    "Location"
]

numeric_features = [
    "Unit Price",
    "Year",
    "Month",
    "DayOfWeek",
    "Hour"
]

features = categorical_features + numeric_features

# --------------------------------------------------
# 2. LOAD VALIDATION DATA
# --------------------------------------------------

print("Loading validation data...")

spark = (
    SparkSession.builder
    .appName("RefundThresholdOptimization")
    .master("local[2]")
    .config("spark.driver.memory", "4g")
    .config("spark.sql.shuffle.partitions", "8")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

df = spark.read.parquet(DATA_PATH)

pdf = df.select(
    ["Date", "Refund_Label"] + features
).toPandas()

spark.stop()

pdf["Date"] = pd.to_datetime(pdf["Date"])
pdf = pdf.sort_values("Date").reset_index(drop=True)

validation_df = pdf[
    (pdf["Date"] >= "2024-11-07") &
    (pdf["Date"] < "2025-01-01")
].copy()

X_val = validation_df[features].copy()
y_val = validation_df["Refund_Label"].astype(int)

print("\n===== VALIDATION DATA =====")
print("Records:", len(validation_df))
print("Refunds:", int(y_val.sum()))
print("Payments:", int((y_val == 0).sum()))

if y_val.nunique() < 2:
    raise ValueError("Validation data must contain both classes.")

# --------------------------------------------------
# 3. LOAD MODELS
# --------------------------------------------------

print("\nLoading trained models...")

xgb_model = joblib.load(XGB_PATH)

cat_model = CatBoostClassifier()
cat_model.load_model(CAT_PATH)

rf_model = joblib.load(RF_PATH)

# CatBoost requires categorical values as strings
X_val_cat = X_val.copy()

for col in categorical_features:
    X_val_cat[col] = (
        X_val_cat[col]
        .fillna("__MISSING__")
        .astype(str)
    )

# --------------------------------------------------
# 4. GET VALIDATION PROBABILITIES
# --------------------------------------------------

print("\nGenerating validation probabilities...")

probabilities = {
    "XGBoost": xgb_model.predict_proba(X_val)[:, 1],
    "CatBoost": cat_model.predict_proba(X_val_cat)[:, 1],
    "Random Forest": rf_model.predict_proba(X_val)[:, 1]
}

# --------------------------------------------------
# 5. OPTIMIZE THRESHOLD BY MAXIMUM F1
# --------------------------------------------------

results = []

for model_name, probs in probabilities.items():

    precision_values, recall_values, thresholds = (
        precision_recall_curve(y_val, probs)
    )

    f1_values = (
        2 * precision_values[:-1] * recall_values[:-1]
        / (
            precision_values[:-1] +
            recall_values[:-1] +
            1e-12
        )
    )

    best_index = int(np.argmax(f1_values))
    best_threshold = float(thresholds[best_index])

    predictions = (probs >= best_threshold).astype(int)

    cm = confusion_matrix(
        y_val,
        predictions,
        labels=[0, 1]
    )

    result = {
        "Model": model_name,
        "Best_Threshold": best_threshold,
        "PR_AUC": float(average_precision_score(y_val, probs)),
        "ROC_AUC": float(roc_auc_score(y_val, probs)),
        "Precision": float(
            precision_score(y_val, predictions, zero_division=0)
        ),
        "Recall": float(
            recall_score(y_val, predictions, zero_division=0)
        ),
        "F1_Score": float(
            f1_score(y_val, predictions, zero_division=0)
        ),
        "Predicted_Refunds": int(predictions.sum()),
        "Confusion_Matrix": cm.tolist()
    }

    results.append(result)

    print(f"\n===== {model_name} =====")
    for key, value in result.items():
        print(f"{key}: {value}")

# --------------------------------------------------
# 6. SAVE RESULTS
# --------------------------------------------------

comparison = pd.DataFrame(results)

comparison = comparison.sort_values(
    "F1_Score",
    ascending=False
).reset_index(drop=True)

comparison.insert(
    0,
    "Validation_Rank",
    range(1, len(comparison) + 1)
)

comparison.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "refund_threshold_optimization.csv"
    ),
    index=False
)

with open(
    os.path.join(
        OUTPUT_DIR,
        "refund_threshold_optimization.json"
    ),
    "w"
) as file:
    json.dump(
        results,
        file,
        indent=4
    )

print("\n===== THRESHOLD COMPARISON =====")
print(comparison.to_string(index=False))

print("\nThreshold comparison CSV saved.")
print("Threshold comparison JSON saved.")
print("\nREFUND THRESHOLD OPTIMIZATION COMPLETED!")
