
import os
import json
import joblib
import pandas as pd
import numpy as np

from pyspark.sql import SparkSession
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    average_precision_score,
    roc_auc_score
)

# 1. Load saved model
print("Loading trained refund model...")

model = joblib.load(
    "models/refund_prediction/xgboost_refund_model.pkl"
)

# 2. Load 2025 test data
spark = (
    SparkSession.builder
    .appName("RefundFinalEvaluation")
    .master("local[2]")
    .config("spark.driver.memory", "4g")
    .config("spark.sql.shuffle.partitions", "8")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

print("Loading processed refund data...")

df = spark.read.parquet("data/processed/refund_prediction")

features = [
    "Category",
    "Item",
    "Price Point Name",
    "SKU",
    "Payment Method",
    "Device Name",
    "Location",
    "Unit Price",
    "Year",
    "Month",
    "DayOfWeek",
    "Hour"
]

pdf = df.filter(
    (df["Date"] >= "2025-01-01") &
    (df["Date"] < "2026-01-01")
).select(
    ["Date", "Refund_Label"] + features
).toPandas()

spark.stop()

pdf["Date"] = pd.to_datetime(pdf["Date"])
pdf = pdf.sort_values("Date").reset_index(drop=True)

if pdf.empty:
    raise ValueError("No 2025 test records found.")

X_test = pdf[features]
y_test = pdf["Refund_Label"].astype(int)

print("\n===== FINAL TEST DATA =====")
print("Records:", len(pdf))
print("Refunds:", int(y_test.sum()))
print("Payments:", int((y_test == 0).sum()))
print("Date range:", pdf["Date"].min().date(),
      "to", pdf["Date"].max().date())

# 3. Load validation-selected threshold
with open(
    "reports/ml/refund_threshold_metrics.json",
    "r"
) as file:
    threshold_data = json.load(file)

threshold = float(threshold_data["best_threshold"])

print("\nSelected validation threshold:", threshold)

# 4. Final predictions
print("\nGenerating final test predictions...")

probabilities = model.predict_proba(X_test)[:, 1]
predictions = (probabilities >= threshold).astype(int)

# 5. Metrics
metrics = {
    "model": "XGBoost Refund Classifier",
    "test_period": "2025-01-01 to 2025-12-31",
    "test_records": int(len(y_test)),
    "actual_refunds": int(y_test.sum()),
    "actual_payments": int((y_test == 0).sum()),
    "threshold": threshold,
    "accuracy": float(accuracy_score(y_test, predictions)),
    "precision": float(precision_score(
        y_test, predictions, zero_division=0
    )),
    "recall": float(recall_score(
        y_test, predictions, zero_division=0
    )),
    "f1_score": float(f1_score(
        y_test, predictions, zero_division=0
    )),
    "pr_auc": float(average_precision_score(
        y_test, probabilities
    )),
    "roc_auc": float(roc_auc_score(
        y_test, probabilities
    ))
}

cm = confusion_matrix(y_test, predictions)

metrics["confusion_matrix"] = cm.tolist()

# 6. Save outputs
os.makedirs("reports/ml", exist_ok=True)

with open(
    "reports/ml/refund_final_test_metrics.json",
    "w"
) as file:
    json.dump(metrics, file, indent=4)

report = classification_report(
    y_test,
    predictions,
    target_names=["Payment", "Refund"],
    zero_division=0
)

with open(
    "reports/ml/refund_final_classification_report.txt",
    "w"
) as file:
    file.write(report)

results = pdf[["Date", "Refund_Label"]].copy()
results["Refund_Probability"] = probabilities
results["Predicted_Refund"] = predictions

results.to_csv(
    "reports/ml/refund_final_test_predictions.csv",
    index=False
)

# 7. Display results
print("\n===== FINAL TEST METRICS (2025) =====")

for key, value in metrics.items():
    print(f"{key}: {value}")

print("\n===== CLASSIFICATION REPORT =====")
print(report)

print("\n===== CONFUSION MATRIX =====")
print(cm)

print("\nFinal metrics saved.")
print("Classification report saved.")
print("Test predictions saved.")

print("\nREFUND MODEL FINAL TESTING COMPLETED!")
