
import os
import json
import time
import joblib
import numpy as np
import pandas as pd

from pyspark.sql import SparkSession

from catboost import CatBoostClassifier
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score
)

# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

DATA_PATH = "data/processed/refund_prediction"
XGB_MODEL_PATH = "models/refund_prediction/xgboost_refund_model.pkl"

OUTPUT_DIR = "reports/ml"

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

os.makedirs(OUTPUT_DIR, exist_ok=True)

# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

print("\nLoading refund dataset...")

spark = (
    SparkSession.builder
    .appName("RefundModelBenchmark")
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

# --------------------------------------------------
# 3. CHRONOLOGICAL SPLIT
# --------------------------------------------------

train_df = pdf[
    pdf["Date"] < "2024-11-07"
].copy()

validation_df = pdf[
    (pdf["Date"] >= "2024-11-07") &
    (pdf["Date"] < "2025-01-01")
].copy()

X_train = train_df[features].copy()
y_train = train_df["Refund_Label"].astype(int)

X_val = validation_df[features].copy()
y_val = validation_df["Refund_Label"].astype(int)

print("\n===== DATA SPLIT =====")
print("Training records:", len(X_train))
print("Validation records:", len(X_val))
print("Training refunds:", int(y_train.sum()))
print("Validation refunds:", int(y_val.sum()))

# --------------------------------------------------
# 4. EVALUATION FUNCTION
# --------------------------------------------------

results = []

def evaluate_model(name, probabilities, training_time):

    predictions = (probabilities >= 0.50).astype(int)

    result = {
        "Model": name,
        "Training_Time_Seconds": (
    round(training_time, 2)
    if training_time is not None
    else None
),
        "PR_AUC": float(
            average_precision_score(y_val, probabilities)
        ),
        "ROC_AUC": float(
            roc_auc_score(y_val, probabilities)
        ),
        "Precision": float(
            precision_score(y_val, predictions, zero_division=0)
        ),
        "Recall": float(
            recall_score(y_val, predictions, zero_division=0)
        ),
        "F1_Score": float(
            f1_score(y_val, predictions, zero_division=0)
        )
    }

    results.append(result)

    print("\n", name)
    for key, value in result.items():
        print(f"{key}: {value}")

# --------------------------------------------------
# 5. XGBOOST BASELINE
# --------------------------------------------------

print("\n===== XGBOOST BASELINE =====")

xgb_model = joblib.load(XGB_MODEL_PATH)

xgb_probabilities = xgb_model.predict_proba(X_val)[:, 1]

xgb_time = None
evaluate_model(
    "XGBoost",
    xgb_probabilities,
    xgb_time
)

del xgb_model
del xgb_probabilities

# --------------------------------------------------
# 6. CATBOOST MODEL
# --------------------------------------------------

print("\n===== TRAINING CATBOOST =====")

X_train_cat = X_train.copy()
X_val_cat = X_val.copy()

for col in categorical_features:
    X_train_cat[col] = (
        X_train_cat[col].fillna("__MISSING__").astype(str)
    )
    X_val_cat[col] = (
        X_val_cat[col].fillna("__MISSING__").astype(str)
    )

cat_model = CatBoostClassifier(
    iterations=500,
    depth=7,
    learning_rate=0.05,
    loss_function="Logloss",
    eval_metric="PRAUC",
    auto_class_weights="Balanced",
    random_seed=42,
    verbose=100,
    thread_count=4,
    allow_writing_files=False
)

start = time.time()

cat_model.fit(
    X_train_cat,
    y_train,
    cat_features=categorical_features,
    verbose=100
)

cat_time = time.time() - start

cat_probabilities = cat_model.predict_proba(X_val_cat)[:, 1]

evaluate_model(
    "CatBoost",
    cat_probabilities,
    cat_time
)

os.makedirs("models/refund_prediction", exist_ok=True)

cat_model.save_model(
    "models/refund_prediction/catboost_refund_model.cbm"
)

del cat_model
del cat_probabilities

# --------------------------------------------------
# 7. RANDOM FOREST MODEL
# --------------------------------------------------

print("\n===== TRAINING RANDOM FOREST =====")

categorical_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(
            handle_unknown="ignore",
            min_frequency=20
        ))
    ]
)

numeric_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median"))
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("categorical", categorical_pipeline, categorical_features),
        ("numeric", numeric_pipeline, numeric_features)
    ]
)

rf_model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=150,
            max_depth=18,
            min_samples_leaf=5,
            max_features="sqrt",
            class_weight="balanced_subsample",
            n_jobs=4,
            random_state=42
        ))
    ]
)

start = time.time()

rf_model.fit(X_train, y_train)

rf_time = time.time() - start

rf_probabilities = rf_model.predict_proba(X_val)[:, 1]

evaluate_model(
    "Random Forest",
    rf_probabilities,
    rf_time
)

joblib.dump(
    rf_model,
    "models/refund_prediction/random_forest_refund_model.pkl"
)

del rf_model
del rf_probabilities

# --------------------------------------------------
# 8. MODEL COMPARISON
# --------------------------------------------------

comparison = pd.DataFrame(results)

comparison = comparison.sort_values(
    by="PR_AUC",
    ascending=False
).reset_index(drop=True)

comparison.insert(
    0,
    "Validation_Rank",
    range(1, len(comparison) + 1)
)

print("\n===== FINAL MODEL COMPARISON =====")
print(comparison.to_string(index=False))

comparison.to_csv(
    os.path.join(OUTPUT_DIR, "refund_model_comparison.csv"),
    index=False
)

with open(
    os.path.join(OUTPUT_DIR, "refund_model_comparison.json"),
    "w"
) as file:
    json.dump(
        comparison.to_dict(orient="records"),
        file,
        indent=4
    )

print("\nComparison CSV saved.")
print("Comparison JSON saved.")
print("\nREFUND MODEL BENCHMARK COMPLETED!")

