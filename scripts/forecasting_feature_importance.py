"""Export and plot feature importance for the saved XGBoost forecast model."""

from __future__ import annotations

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from project_config import FORECAST_FEATURES, FORECAST_XGBOOST_MODEL, ML_REPORTS_DIR, ensure_directory, require_path


def main() -> None:
    ensure_directory(ML_REPORTS_DIR)
    require_path(FORECAST_XGBOOST_MODEL, "Saved XGBoost forecasting model")
    model = joblib.load(FORECAST_XGBOOST_MODEL)
    if not hasattr(model, "feature_importances_"):
        raise TypeError("Saved forecasting model does not expose feature_importances_.")
    if len(model.feature_importances_) != len(FORECAST_FEATURES):
        raise ValueError("Saved model feature count does not match the forecasting feature contract.")

    importance = (
        pd.DataFrame({"Feature": FORECAST_FEATURES, "Importance": model.feature_importances_})
        .sort_values("Importance", ascending=False)
        .reset_index(drop=True)
    )
    importance.to_csv(ML_REPORTS_DIR / "feature_importance.csv", index=False)
    print("\n===== FEATURE IMPORTANCE =====")
    print(importance.to_string(index=False))

    plt.figure(figsize=(11, 7))
    sns.barplot(data=importance, x="Importance", y="Feature")
    plt.title("XGBoost - Sales Forecasting Feature Importance")
    plt.xlabel("Importance Score")
    plt.ylabel("Feature")
    plt.tight_layout()
    plt.savefig(ML_REPORTS_DIR / "feature_importance.png", dpi=300)
    plt.close()


if __name__ == "__main__":
    main()
