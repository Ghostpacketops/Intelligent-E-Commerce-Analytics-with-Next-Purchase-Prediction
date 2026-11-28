# Project Guide

## 1. Purpose and scope

**Public title:** *Intelligent E-Commerce Analytics with Next-Purchase Prediction*

The active implementation analyses a two-year synthetic multi-store retail POS dataset. It produces retail performance aggregates, daily net-sales forecasts, refund-analysis outputs, and a Power BI report.

The current active scripts do not yet implement a validated next-purchase model for this POS dataset. The older clickstream purchase-prediction application is retained as legacy material and must not be blended into current results. To fully satisfy the public title, a later phase must either build and evaluate a genuine next-purchase model using the retail data or formally narrow the submitted scope.

## 2. System requirements

| Requirement | Verified project target |
| --- | --- |
| Operating system | Windows / PowerShell workflow |
| Python | 3.11.9 |
| Java | Temurin 11.0.22+7 |
| Spark | PySpark 3.5.5 |

Create a clean Python 3.11 environment from the project root:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

`JAVA_HOME` must point to the Temurin 11 installation before running PySpark scripts.

## 3. Data flow and execution order

Run commands from the repository root. Every script uses project-relative paths.

```text
raw retail CSV
  -> clean_retail_data.py
  -> processed retail Parquet
  -> EDA aggregates / forecasting features / refund features
  -> models, metrics, plots, Power BI imports
```

## Generic company upload workflow

The Streamlit platform in `app.py` is the recommended live demonstration entry point. It accepts CSV, CSV.GZ, and XLSX data from a company, maps common headers to the standard contract, validates data quality, removes unusable date/revenue rows and exact duplicates, detects refunds, stores each company in its own local workspace, and writes Power BI-ready data after every upload.

```powershell
python -m streamlit run app.py
```

For the local demonstration, use the preloaded **Synthetic Retail Demo** company or upload another file. The full data contract, security boundary, and Power BI steps are in `documentation/UPLOAD_PLATFORM_GUIDE.md` and `powerbi/POWER_BI_LIVE_SETUP.md`.

To review the complete ordered workflow without changing any data, model, or report, run:

```powershell
python scripts/run_pipeline.py
```

The runner is dry-run by default. `--execute` is intentionally required before it can run a stage; use it only after a backup and only for the stages you intend to regenerate.

### Stage A — validate the supplied raw data

The source used by the active pipeline is:

```text
data/raw/retail_2025_dataset/01_square_item_sales_detail_24mo.csv.gz
```

Run these checks before regeneration or submission:

```powershell
python scripts/quality_check.py
python scripts/duplicate_check.py
python scripts/check_dates.py
python scripts/financial_check.py
```

Expected evidence includes 970,838 records, a 2024-01-01 to 2025-12-31 date range, no exact duplicate rows, and successful financial formula checks. Preserve the terminal output or export it to a dated audit log if the rubric requires evidence.

### Stage B — build the cleaned analytical dataset

```powershell
python scripts/clean_retail_data.py
python scripts/verify_cleaned.py
```

Input: raw compressed POS CSV.  
Output: `data/processed/retail_clean/` in Parquet.

The cleaner trims selected text fields, explicitly converts dates and numeric fields, derives date/time features, derives `IsRefund`, filters rows missing essential values, and writes the clean table. It overwrites the generated Parquet output, so do not run it casually after a submission snapshot has been approved.

### Stage C — create EDA outputs

```powershell
python scripts/eda_analysis.py
python scripts/create_visualizations.py
```

Inputs: cleaned Parquet.  
Outputs: CSV aggregates under `data/processed/analytics/` and charts under `reports/eda_charts/`.

The EDA script produces the four Power BI source aggregates:

- `monthly_performance`: year, month, event type, revenue, gross profit, record count.
- `store_performance`: location, net revenue, gross profit, record count.
- `category_performance`: category, revenue, gross profit, units sold, record count.
- `refund_analysis`: category and location refund counts and signed refund value.

### Stage D — run the sales-forecasting workflow

```powershell
python scripts/prepare_forecasting_data.py
python scripts/train_sales_forecasting.py
python scripts/evaluate_forecasting_baseline.py
python scripts/forecasting_error_analysis.py
python scripts/forecasting_feature_importance.py
```

Inputs: cleaned Parquet.  
Outputs: forecasting CSV, saved regressors, prediction CSV, baseline comparison, monthly errors, feature-importance CSV, and charts.

The preparation script aggregates net sales to a continuous daily series. It creates calendar fields, lags of 1/7/14/28 days, and 7/28-day rolling means using **previous** days only. The first 28 days are removed. Training uses a chronological 80:20 split rather than random sampling.

Interpretation rule: this is a one-step-ahead evaluation because test-time lag values come from prior observed sales. Do not call it a long-horizon future forecast without a recursive or rolling-origin evaluation.

### Stage E — run the refund-analysis workflow

```powershell
python scripts/prepare_refund_data.py
python scripts/train_refund_prediction.py
python scripts/tune_refund_threshold.py
python scripts/final_refund_evaluation.py
```

Optional model-comparison experiments:

```powershell
python scripts/benchmark_refund_models.py
python scripts/optimize_refund_thresholds.py
```

Inputs: cleaned Parquet.  
Outputs: refund feature Parquet, model binaries, threshold comparison, test metrics, predictions, and classification report.

The current result is a **feasibility failure**, not a business-ready refund model. The model has near-random ranking performance and produces an impractically large number of false positives at the selected threshold. Before further tuning, run `python scripts/check_refund_link.py` and redesign the target around a sale that is later refunded, with only sale-time features.

### Stage F — update Power BI from verified files

Open `powerbi/Ecommerce_Analytics_Dashboard.pbix` only after the relevant generated CSVs have been validated. Refresh imports from the project-local output folders and reconcile dashboard totals to the CSV files before capturing screenshots.

Do not manually edit the PBIX binary or generated Spark `part-*` files.

## 4. Power BI remediation checklist

### Correctness first

1. **Store Performance:** select each of the two bar charts and the revenue card. In the Values well, change `Net_Revenue` or `Gross_Profit` from **Count** to **Sum**. Confirm that the visual values are monetary totals, not record counts.
2. **Executive Overview slicers:** rename the Year slicer title to **Select Year** and set it to a list or dropdown. Its current `Between` format is inappropriate for a discrete year field. Ensure the Category slicer title is **Select Category**.
3. **Monthly trend:** use a real year-month/date field on the X-axis, sort ascending chronologically, and do not sort the chart by revenue. Verify that refunds retain their negative sign and are clearly labelled as a net impact.
4. **Forecast Performance:** use a line chart with `Forecast_Predictions[Date]` on a continuous date axis and Actual Sales / Predicted Sales as summed values. Do not leave only the Year level of the automatic date hierarchy active.
5. **Feature importance:** replace the current donut configuration with a horizontal bar chart: `Feature` on the Y-axis and **Sum of `Importance`** on the X-axis, sorted descending.
6. **Filtering model:** the dashboard imports multiple pre-aggregated tables. Test every slicer against every visual. If filters do not propagate, introduce conformed Date and Category dimensions or create a single correctly grained dashboard fact table; do not add relationships merely because column names match.

### Professional presentation standard

- Use a single 16:9 canvas size, a restrained two- or three-colour theme, one typeface family, and a consistent card style.
- Put the report title and a concise reporting period at the top of every page.
- Align visuals to a grid and maintain consistent margins; remove empty text boxes and unused whitespace.
- Use currency format with an explicit `$`, thousands separators, and consistent million abbreviations. Use percentage format for margin and WAPE.
- Add descriptive titles that state the measure and grain, for example *Monthly Net Revenue by Event Type*.
- Keep a short insight/callout only when it is supported by the underlying data. Never call the refund classifier accurate or production-ready.

### Final dashboard validation

- Refresh every source and check that no Power Query error is present.
- Compare category totals, store totals, and KPI totals to the source CSVs.
- Test slicers, cross-highlighting, reset filters, and page navigation.
- Save, close, and reopen the PBIX successfully.
- Capture one final screenshot per page after validation.

## 5. Known limitations and responsible reporting

1. The dataset is synthetic; label it clearly in the report and presentation.
2. The forecasting result is one-step-ahead, not a validated multi-day deployment forecast.
3. The refund classifier is near random and should be reported as an exploratory negative result.
4. The active retail scripts do not currently implement next-purchase prediction.
5. The project contains retained legacy clickstream material. It must be kept separate from current results, metrics, and datasets.

## 6. Planned professionalization sequence

1. Complete the foundation documentation and Git checkpoint.
2. Refactor active scripts around shared paths, constants, logging, schema checks, and a single runner.
3. Correct and restyle the Power BI dashboard after metric reconciliation.
4. Decide and implement a legitimate next-purchase target, or revise the scope before final submission.
5. Produce the report, presentation, screenshot pack, and rubric-to-evidence matrix only from reproducible outputs.

## 7. Git and backup practice

- Work on a branch such as `codex/retail-professionalization`.
- Commit source, `README.md`, `requirements.txt`, `documentation/`, and the PBIX file in small logical commits.
- Keep `data/`, `models/`, and generated `reports/` local by default. Use Git LFS only if the submission repository explicitly requires those artifacts.
- Before retraining or Power BI redesign, retain a dated copy of the current PBIX and metric files outside the repository.
- Never commit `.venv/`, `.venv311/`, secrets, or Spark temporary directories.
