"""Compare the saved best forecast with a seasonal-naive Lag-7 baseline."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

from project_config import FORECASTING_DIR, ML_REPORTS_DIR, csv_part_files, require_columns, require_path


def calculate_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    denominator = np.abs(actual).sum()
    if denominator == 0:
        raise ValueError("WAPE cannot be calculated because actual sales sum to zero.")
    return {
        "MAE": float(mean_absolute_error(actual, predicted)),
        "RMSE": float(np.sqrt(mean_squared_error(actual, predicted))),
        "WAPE_Percent": float(np.abs(actual - predicted).sum() / denominator * 100),
    }


def main() -> None:
    prediction_file = require_path(
        ML_REPORTS_DIR / "best_model_predictions.csv", "Best-model prediction file"
    )
    forecasting = pd.concat(
        (pd.read_csv(file) for file in csv_part_files(FORECASTING_DIR)), ignore_index=True
    )
    predictions = pd.read_csv(prediction_file)
    require_columns(forecasting.columns, ("Date", "Lag_7"), "Forecasting data")
    require_columns(
        predictions.columns, ("Date", "Actual_Sales", "Predicted_Sales"), "Best-model predictions"
    )

    forecasting["Date"] = pd.to_datetime(forecasting["Date"], errors="raise")
    predictions["Date"] = pd.to_datetime(predictions["Date"], errors="raise")
    test = predictions.merge(forecasting[["Date", "Lag_7"]], on="Date", how="left", validate="one_to_one")
    if test["Lag_7"].isna().any():
        raise ValueError("Some prediction dates have no Lag_7 baseline value.")

    actual = test["Actual_Sales"].to_numpy(dtype=float)
    results = pd.DataFrame(
        [
            {"Model": "Seasonal Naive (Lag 7)", **calculate_metrics(actual, test["Lag_7"].to_numpy(dtype=float))},
            {"Model": "XGBoost", **calculate_metrics(actual, test["Predicted_Sales"].to_numpy(dtype=float))},
        ]
    )
    results.to_csv(ML_REPORTS_DIR / "baseline_comparison.csv", index=False)
    print("\n===== BASELINE VS ML MODEL =====")
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()
