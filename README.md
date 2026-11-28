# Intelligent E-Commerce Analytics Platform

An academic big-data analytics project that examines synthetic multi-store retail point-of-sale data, builds daily sales forecasts, evaluates refund-risk modelling, presents business results in Power BI, and now includes a generic company-data upload and analytics portal.

> **Project-status note:** The active retail pipeline currently implements retail performance analytics, daily sales forecasting, and an exploratory refund classifier. It does **not** yet contain a validated next-purchase prediction model for this retail dataset. Retained legacy clickstream files must not be used as evidence that the active retail pipeline delivers next-purchase prediction.

## What is implemented

- PySpark ingestion, cleaning, quality checks, duplicate checks, date checks, and financial reconciliation.
- Retail EDA outputs for monthly, store, category, and refund performance.
- Daily net-sales forecasting using Linear Regression, Random Forest, and XGBoost with a chronological 80:20 split.
- Forecast comparison, seasonal-naive baseline comparison, error analysis, and feature-importance reporting.
- Refund-classification feasibility evaluation using XGBoost, with CatBoost and Random Forest benchmark experiments.
- A Power BI report with Category Analysis, Executive Overview, Store Performance, Refund Analysis, and Forecast Performance pages.
- A Streamlit upload platform that accepts CSV/XLSX files, maps common business columns, validates and cleans data, maintains company workspaces, and creates Power BI-ready export tables after every upload.

## Generic upload platform

Run the new local application with:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

It supports CSV, CSV.GZ, and Excel uploads from any company, requiring only a date and revenue/sales column. The system provides automatic column mapping, validation, preprocessing, duplicate removal, refund detection, a filtered company dashboard, and a transparent planning baseline. See [the upload-platform guide](documentation/UPLOAD_PLATFORM_GUIDE.md) and [the Power BI setup guide](powerbi/POWER_BI_LIVE_SETUP.md).

## Verified dataset facts

| Item | Value |
| --- | --- |
| Dataset type | Synthetic multi-store retail POS data |
| Records | 970,838 |
| Period | 2024-01-01 to 2025-12-31 |
| Payments / refunds | 961,389 / 9,449 |
| Customer ID coverage | 35% |
| Exact duplicate rows | 0 (reported by the project audit) |

The raw dataset and its methodology document remain local under `data/raw/`. They are intentionally excluded from Git by default; see the project guide for regeneration and submission guidance.

## Current model evidence

### Sales forecasting

The forecasting data uses calendar features, lagged daily net sales, and rolling means calculated from prior days only. The best saved model is XGBoost.

| Model | MAE | RMSE | WAPE |
| --- | ---: | ---: | ---: |
| XGBoost | $6,472.64 | $14,606.60 | 9.39% |
| Random Forest | $7,132.78 | $18,629.30 | 10.34% |
| Linear Regression | $9,449.15 | $23,086.00 | 13.70% |
| Seasonal naive (Lag 7) | $11,237.89 | $26,879.07 | 16.30% |

This is a **one-step-ahead** evaluation because lag features use observed earlier sales. It is not, by itself, proof of multi-day forward forecast performance.

### Refund classification

The current refund model should be treated as a feasibility result, not a deployable predictor:

| Final 2025 test metric | Value |
| --- | ---: |
| ROC-AUC | 0.4991 |
| PR-AUC | 0.0098 |
| Precision | 0.0099 |
| Recall | 0.9726 |
| False positives at selected threshold | 479,116 |

The current target labels refund-event records rather than demonstrably linking an original purchase to a later refund. Before this work is presented as refund prediction, the target must be redesigned using sale-time features and verified transaction linkage.

## Repository map

```text
app.py             Generic Streamlit company-upload, validation, analytics, and Power BI-export portal
platform_core/     Shared ingestion, validation, analytics, local-company storage, and export services
scripts/           Active PySpark, EDA, forecasting, refund-analysis, shared config, and dry-run runner
data/             Local raw and generated datasets (ignored by Git by default)
models/           Local trained model artifacts (ignored by Git by default)
reports/          Local metrics, plots, and predictions (ignored by Git by default)
powerbi/          Ecommerce_Analytics_Dashboard.pbix and live export source tables
Notebook/, RF_model/, extras/  Retained legacy clickstream experiments and assets; not part of the active workflow
```

Detailed script, artifact, and model descriptions are in [documentation/FILE_CATALOG.md](documentation/FILE_CATALOG.md). Run instructions, Power BI remediation guidance, limitations, and validation steps are in [documentation/PROJECT_GUIDE.md](documentation/PROJECT_GUIDE.md).

## Publish on GitHub

This repository is prepared to keep source code and documentation on GitHub while excluding raw data, local company uploads, generated reports, trained models, virtual environments, Power BI exports, and secrets. Follow the complete [GitHub publishing guide](documentation/GITHUB_PUBLISHING_GUIDE.md) before your first push.

Important: never upload a `.env` file, client data, passwords, or API keys. Use [.env.example](.env.example) as a safe configuration template.

## Quick start

Prerequisites:

- Python 3.11.9
- Java Temurin 11.0.22+7
- Windows PowerShell

```powershell
# Create a local Python 3.11 environment
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

# Start the generic upload portal
python -m streamlit run app.py
```

Use the ordered commands in `documentation/PROJECT_GUIDE.md`; do not run model-training scripts before their inputs have been generated.

To review the complete order safely before executing anything:

```powershell
python scripts/run_pipeline.py
```

## Legacy material

`Notebook/`, `RF_model/`, `data_without_purchase_event.csv`, and `extras/` belong to an earlier clickstream purchase-prediction project using 2019 data. They are not part of the active retail pipeline or its reported metrics. `app.py` has been replaced by the generic retail-upload portal.

## Next professionalization steps

1. Version-control the active source, documentation, and Power BI report on a dedicated branch.
2. Correct Power BI numeric aggregation and slicer behaviour before publishing dashboard screenshots.
3. Consolidate repeated script configuration and add lightweight data/schema checks.
4. Decide whether to build a genuine next-purchase model on the retail dataset or adjust the public scope to match the implemented forecasting and refund analyses.
