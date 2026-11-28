"""Create transparent error and bias diagnostics for saved forecast predictions."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from project_config import ML_REPORTS_DIR, ensure_directory, require_columns, require_path


def main() -> None:
    ensure_directory(ML_REPORTS_DIR)
    prediction_file = require_path(
        ML_REPORTS_DIR / "best_model_predictions.csv", "Best-model prediction file"
    )
    dataframe = pd.read_csv(prediction_file)
    require_columns(
        dataframe.columns, ("Date", "Actual_Sales", "Predicted_Sales"), "Best-model predictions"
    )
    dataframe["Date"] = pd.to_datetime(dataframe["Date"], errors="raise")
    dataframe["Error"] = dataframe["Actual_Sales"] - dataframe["Predicted_Sales"]
    dataframe["Absolute_Error"] = dataframe["Error"].abs()
    dataframe["Percentage_Error"] = (
        dataframe["Absolute_Error"] / dataframe["Actual_Sales"].abs().replace(0, np.nan)
    ) * 100
    dataframe["Month"] = dataframe["Date"].dt.to_period("M").astype(str)

    monthly = (
        dataframe.groupby("Month", as_index=False)
        .agg(
            Actual_Sales=("Actual_Sales", "sum"),
            Predicted_Sales=("Predicted_Sales", "sum"),
            MAE=("Absolute_Error", "mean"),
            Total_Absolute_Error=("Absolute_Error", "sum"),
            Total_Error=("Error", "sum"),
        )
        .sort_values("Month")
    )
    monthly["WAPE_Percent"] = (
        monthly["Total_Absolute_Error"] / monthly["Actual_Sales"].abs().replace(0, np.nan)
    ) * 100
    monthly["Net_Deviation_Percent"] = (
        monthly["Total_Error"] / monthly["Actual_Sales"].abs().replace(0, np.nan)
    ) * 100
    monthly.to_csv(ML_REPORTS_DIR / "monthly_error_analysis.csv", index=False)

    print("Mean Absolute Error:", round(dataframe["Absolute_Error"].mean(), 2))
    print("Mean Error (Bias):", round(dataframe["Error"].mean(), 2))
    print("Maximum Absolute Error:", round(dataframe["Absolute_Error"].max(), 2))
    print("\n===== MONTHLY ERROR SUMMARY =====")
    print(monthly.to_string(index=False))

    plt.figure(figsize=(14, 6))
    plt.plot(dataframe["Date"], dataframe["Actual_Sales"], label="Actual")
    plt.plot(dataframe["Date"], dataframe["Predicted_Sales"], label="Predicted")
    plt.title("Actual vs Predicted Daily Sales")
    plt.xlabel("Date")
    plt.ylabel("Sales ($)")
    plt.legend()
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(ML_REPORTS_DIR / "actual_vs_predicted_detailed.png", dpi=300)
    plt.close()

    plt.figure(figsize=(10, 6))
    sns.histplot(dataframe["Error"], bins=30, kde=True)
    plt.axvline(0, linestyle="--")
    plt.title("Forecasting Residual Distribution")
    plt.xlabel("Actual Sales - Predicted Sales ($)")
    plt.tight_layout()
    plt.savefig(ML_REPORTS_DIR / "forecasting_residuals.png", dpi=300)
    plt.close()


if __name__ == "__main__":
    main()
