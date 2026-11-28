"""Train and compare chronological daily-sales forecasting models."""

from __future__ import annotations

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from xgboost import XGBRegressor

from project_config import (
    FORECAST_FEATURES,
    FORECAST_TARGET,
    FORECASTING_DIR,
    FORECASTING_MODELS_DIR,
    ML_REPORTS_DIR,
    csv_part_files,
    ensure_directory,
    require_columns,
)


def calculate_wape(actual: np.ndarray, predicted: np.ndarray) -> float:
    denominator = np.abs(actual).sum()
    if denominator == 0:
        return float("nan")
    return float(np.abs(actual - predicted).sum() / denominator * 100)


def load_forecasting_data() -> pd.DataFrame:
    files = csv_part_files(FORECASTING_DIR)
    dataframe = pd.concat((pd.read_csv(file) for file in files), ignore_index=True)
    require_columns(dataframe.columns, ("Date", FORECAST_TARGET, *FORECAST_FEATURES), "Forecasting data")
    dataframe["Date"] = pd.to_datetime(dataframe["Date"], errors="raise")
    dataframe = dataframe.sort_values("Date").reset_index(drop=True)
    if dataframe["Date"].duplicated().any():
        raise ValueError("Forecasting data contains duplicate dates; expected one row per day.")
    if len(dataframe) < 10:
        raise ValueError("Forecasting data needs at least 10 observations for a chronological split.")
    return dataframe


def build_models() -> dict[str, object]:
    return {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=250,
            max_depth=10,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        ),
        "XGBoost": XGBRegressor(
            n_estimators=300,
            max_depth=3,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="reg:squarederror",
            random_state=42,
            n_jobs=4,
        ),
    }


def main() -> None:
    ensure_directory(FORECASTING_MODELS_DIR)
    ensure_directory(ML_REPORTS_DIR)
    dataframe = load_forecasting_data()
    features = list(FORECAST_FEATURES)

    split_index = int(len(dataframe) * 0.80)
    train = dataframe.iloc[:split_index]
    test = dataframe.iloc[split_index:]
    x_train = train[features].astype(float)
    y_train = train[FORECAST_TARGET].astype(float)
    x_test = test[features].astype(float)
    y_test = test[FORECAST_TARGET].astype(float)

    print("Training records:", len(train))
    print("Testing records:", len(test))
    print("Training period:", train["Date"].iloc[0].date(), "to", train["Date"].iloc[-1].date())
    print("Testing period:", test["Date"].iloc[0].date(), "to", test["Date"].iloc[-1].date())

    results: list[dict[str, float | str]] = []
    predictions: dict[str, np.ndarray] = {}
    for name, model in build_models().items():
        print(f"Training {name}...")
        model.fit(x_train, y_train)
        predicted = model.predict(x_test)
        predictions[name] = predicted
        results.append(
            {
                "Model": name,
                "MAE": float(mean_absolute_error(y_test, predicted)),
                "RMSE": float(np.sqrt(mean_squared_error(y_test, predicted))),
                "WAPE_Percent": calculate_wape(y_test.to_numpy(), predicted),
            }
        )
        model_filename = name.lower().replace(" ", "_") + ".joblib"
        joblib.dump(model, FORECASTING_MODELS_DIR / model_filename)

    results_df = pd.DataFrame(results).sort_values("WAPE_Percent").reset_index(drop=True)
    results_df.to_csv(ML_REPORTS_DIR / "model_comparison.csv", index=False)
    best_name = str(results_df.loc[0, "Model"])
    prediction_df = pd.DataFrame(
        {
            "Date": test["Date"].to_numpy(),
            "Actual_Sales": y_test.to_numpy(),
            "Predicted_Sales": predictions[best_name],
        }
    )
    prediction_df.to_csv(ML_REPORTS_DIR / "best_model_predictions.csv", index=False)

    plt.figure(figsize=(14, 6))
    plt.plot(prediction_df["Date"], prediction_df["Actual_Sales"], label="Actual Sales")
    plt.plot(prediction_df["Date"], prediction_df["Predicted_Sales"], label="Predicted Sales")
    plt.title(f"Actual vs Predicted Sales - {best_name}")
    plt.xlabel("Date")
    plt.ylabel("Daily Net Sales ($)")
    plt.xticks(rotation=45)
    plt.legend()
    plt.tight_layout()
    plt.savefig(ML_REPORTS_DIR / "actual_vs_predicted.png", dpi=300)
    plt.close()

    print("\n===== MODEL PERFORMANCE =====")
    print(results_df.to_string(index=False))
    print("Best model:", best_name)


if __name__ == "__main__":
    main()
