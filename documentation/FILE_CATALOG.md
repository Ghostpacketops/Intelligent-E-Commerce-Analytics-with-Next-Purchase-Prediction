# File Catalog and Model Inventory

This catalog separates the active retail workflow from retained legacy clickstream material. Paths are relative to the repository root.

## Active retail source code

| File | Role | Main input | Main output |
| --- | --- | --- | --- |
| `app.py` | Streamlit portal for generic company uploads, mapping, validation, preprocessing, dashboards, and Power BI exports. | Company CSV, CSV.GZ, or XLSX file | Company workspace, local database, dashboard, and Power BI export CSVs |
| `platform_core/analytics.py` | Generic data-contract mapping, quality checks, cleaning, aggregates, baseline forecast, and factual insights. | Uploaded tabular data | Canonical clean records and dashboard aggregates |
| `platform_core/storage.py` | Company workspace storage and Power BI export writer. | Canonical clean records | `data/platform/` and `powerbi/live_exports/` |
| `scripts/project_config.py` | Single source of truth for project paths, feature contracts, chronological cut-offs, standard Spark setup, and input guards. | None | Shared configuration used by core scripts |
| `scripts/run_pipeline.py` | Prints the ordered workflow by default; requires `--execute` before it can run scripts. | Stage selection | Dry-run plan or explicitly regenerated artifacts |
| `scripts/quality_check.py` | Audits nulls, date range, event types, payment methods, and categories. | Raw POS CSV | Terminal audit evidence |
| `scripts/duplicate_check.py` | Counts exact duplicate rows and reviews repeated transaction IDs. | Raw POS CSV | Terminal audit evidence |
| `scripts/check_dates.py` | Verifies date bounds in the cleaned dataset. | Cleaned Parquet | Terminal audit evidence |
| `scripts/financial_check.py` | Reconciles gross sales, net sales, tax, collected amount, and gross profit formulas. | Raw POS CSV | Terminal audit evidence |
| `scripts/clean_retail_data.py` | Cleans types/text, derives date-time fields and `IsRefund`, and writes the canonical processed dataset. | Raw POS CSV | `data/processed/retail_clean/` |
| `scripts/verify_cleaned.py` | Checks cleaned-row count, date range, and schema. | Cleaned Parquet | Terminal audit evidence |
| `scripts/inspect_retail.py`, `scripts/inspect_data.py` | Small inspection helpers for source and generated datasets. | Retail data / Parquet | Terminal inspection output |
| `scripts/eda_analysis.py` | Generates monthly, store, category, and refund aggregates. | Cleaned Parquet | `data/processed/analytics/` |
| `scripts/create_visualizations.py` | Produces static EDA charts from the aggregate outputs. | EDA CSV folders | `reports/eda_charts/` |
| `scripts/prepare_forecasting_data.py` | Builds continuous daily sales series and lag/rolling/calendar features. | Cleaned Parquet | `data/processed/forecasting/` |
| `scripts/train_sales_forecasting.py` | Trains and compares three daily-sales regressors using chronological split. | Forecasting CSV | Forecast models, predictions, comparison, chart |
| `scripts/evaluate_forecasting_baseline.py` | Compares XGBoost with a Lag-7 seasonal-naive baseline. | Forecasting CSV and best predictions | `reports/ml/baseline_comparison.csv` |
| `scripts/forecasting_error_analysis.py` | Calculates bias, monthly errors, WAPE, and residual charts. | Best forecast predictions | Monthly errors and charts |
| `scripts/forecasting_feature_importance.py` | Exports XGBoost feature importance and a plot. | Saved XGBoost regressor | Feature-importance CSV and PNG |
| `scripts/prepare_refund_data.py` | Builds the exploratory refund-event feature dataset. | Cleaned Parquet | `data/processed/refund_prediction/` |
| `scripts/train_refund_prediction.py` | Trains chronological XGBoost refund classifier with preprocessing pipeline. | Refund feature Parquet | XGBoost pipeline and metadata |
| `scripts/tune_refund_threshold.py` | Selects a threshold by validation F1. | Saved XGBoost pipeline and refund features | Threshold comparison and JSON |
| `scripts/final_refund_evaluation.py` | Evaluates the XGBoost pipeline on 2025 data. | Refund feature Parquet, model, threshold | Final metrics, predictions, report |
| `scripts/benchmark_refund_models.py` | Benchmarks XGBoost, CatBoost, and Random Forest on the validation period. | Refund feature Parquet | Comparison artifacts and two alternative model files |
| `scripts/optimize_refund_thresholds.py` | Finds best-F1 thresholds for the three benchmark models. | Refund feature Parquet and models | Threshold-optimization artifacts |
| `scripts/evaluate_refund_model.py` | Earlier refund evaluation path retained for comparison; do not mix its outputs with the final evaluation without review. | Refund features and XGBoost model | Alternate evaluation files |
| `scripts/audit_refund_features.py`, `scripts/check_refund_numeric.py`, `scripts/check_refund_link.py` | Helpers for class balance, feature review, numeric checks, and transaction-link feasibility. | Refund / cleaned data | Terminal audit evidence |

## Active data and artifacts

| Path | Contents | Produced or supplied by |
| --- | --- | --- |
| `data/platform/` | Local multi-company SQLite database, cleaned upload copies, and validation audits. | Generic upload portal |
| `powerbi/live_exports/` | Company-aware Power BI source tables refreshed after each upload. | Generic upload portal |
| `data/raw/retail_2025_dataset/01_square_item_sales_detail_24mo.csv.gz` | Canonical raw synthetic POS data. | Supplied dataset |
| `data/raw/retail_2025_dataset/05_validation_report.json` | Source-level dataset validation facts. | Supplied dataset |
| `data/raw/retail_2025_dataset/07_dataset_documentation_and_methodology_v2.pdf` | Source methodology and synthetic-data documentation. | Supplied dataset |
| `data/processed/retail_clean/` | Canonical cleaned retail Parquet data. | `clean_retail_data.py` |
| `data/processed/analytics/` | Power BI source aggregates. | `eda_analysis.py` |
| `data/processed/forecasting/` | Daily forecasting features. | `prepare_forecasting_data.py` |
| `data/processed/refund_prediction/` | Exploratory refund-classification features and label. | `prepare_refund_data.py` |
| `models/forecasting/` | Saved regression models. | `train_sales_forecasting.py` |
| `models/refund_prediction/` | Saved XGBoost, CatBoost, and Random Forest classifier artifacts. | Refund scripts |
| `reports/eda_charts/` | Static retail EDA visualizations. | `create_visualizations.py` |
| `reports/ml/` | Forecast metrics, predictions, plots, refund metrics, threshold comparisons, and model comparisons. | Forecasting and refund scripts |
| `powerbi/Ecommerce_Analytics_Dashboard.pbix` | Power BI dashboard. | Power BI Desktop |

## Model inventory

### Daily sales forecasting

| Model | Library | Purpose | Current status |
| --- | --- | --- | --- |
| Linear Regression | scikit-learn | Transparent baseline regressor. | Evaluated; not best |
| Random Forest Regressor | scikit-learn | Non-linear tree baseline. | Evaluated; not best |
| XGBRegressor | XGBoost | Gradient-boosted daily sales prediction. | Best current model; WAPE 9.39% |
| Seasonal Naive (Lag 7) | Formula baseline | Same-day-last-week comparison. | Baseline WAPE 16.30% |

Forecasting features are `Year`, `Month`, `Day`, `DayOfWeek`, `IsWeekend`, `Lag_1`, `Lag_7`, `Lag_14`, `Lag_28`, `Rolling_Mean_7`, and `Rolling_Mean_28`. The top reported XGBoost feature is `Lag_7`.

### Refund analysis

| Model | Library | Purpose | Current status |
| --- | --- | --- | --- |
| XGBClassifier | XGBoost + scikit-learn pipeline | Main exploratory refund-event classifier. | Final ranking performance is near random; not deployable |
| CatBoostClassifier | CatBoost | Benchmark with categorical features. | Validation PR-AUC remains near prevalence |
| RandomForestClassifier | scikit-learn pipeline | Benchmark model. | Validation PR-AUC remains near prevalence |

The refund workflow uses categorical item/store/payment attributes plus calendar and unit-price features. It uses a chronological split: training through 2024-11-06, validation through 2024-12-31, and final testing in 2025. The model target and business applicability require redesign before any production claim.

## Power BI report inventory

| Page | Current purpose | Required correction |
| --- | --- | --- |
| Category Analysis | Category revenue, gross profit, and total revenue. | Confirm labels and currency formatting. |
| Executive Overview | KPI cards, category slicer, year slicer, monthly trend. | Correct slicer titles/types and chronological trend sorting. |
| Store Performance | Store revenue and gross-profit comparison. | Change Count aggregations to Sum. |
| Refund Analysis | Refund count/value by category and store. | Preserve signed refund values and clarify negative net impact. |
| Forecast Performance | Actual versus predicted sales and feature importance. | Use date-level line chart and Feature-to-Sum-of-Importance bar chart. |

## Legacy material retained locally — not published to GitHub

| Path | What it is | Handling rule |
| --- | --- | --- |
| `app.py` | Current generic company-upload and retail analytics portal. | Use as the project demonstration application. |
| `Notebook/Big_Data_Analytics.ipynb` | Legacy clickstream analysis notebook. | Keep locally only; do not mix with retail results or publish in the clean repository. |
| `Notebook/Training(1).ipynb` | Legacy Spark Random Forest training notebook. | Keep locally only; do not mix with retail results or publish in the clean repository. |
| `RF_model/` | Legacy Spark ML Random Forest artifact. | Keep locally only; do not treat as an active model or publish it. |
| `data_without_purchase_event.csv` | Legacy clickstream input. | Keep locally only; do not treat as current retail data or publish it. |
| `extras/` | Legacy helper scripts and files. | Keep locally only; not used by the active workflow or published. |

## Source-of-truth rules

1. Use the current `reports/ml/` artifacts for model numbers, not older chat notes.
2. Use `data/processed/analytics/` CSV files to reconcile Power BI totals.
3. Use `app.py` for generic company uploads and the active `scripts/` folder for reproducible retail regeneration; do not run legacy notebooks as part of the retail workflow.
4. Do not claim next-purchase prediction, reliable refund prediction, or fully interactive slicers without the missing implementation or direct validation evidence.
