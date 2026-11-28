# Generic Upload Analytics Platform

## What the new application does

Run the application from the repository root:

```powershell
python -m streamlit run app.py
```

The application accepts a CSV, CSV.GZ, or XLSX file from any company, maps common headers to a standard data contract, validates it, cleans it, stores it in a separate local company workspace, and generates dashboard and Power BI-ready data tables.

Every field is optional. Mapping `Date` enables time trends and the planning baseline; mapping `Revenue / sales amount` enables monetary KPIs and revenue charts. Optional fields such as Gross Profit, Units Sold, Category, Store/Location, Event Type, Transaction ID, Customer ID, Product, and Refund Flag add richer analysis when present.

## Upload workflow

1. Enter the company name and select its CSV, CSV.GZ, or XLSX export.
2. Review the automatic mapping; correct fields if necessary.
3. Review data-quality checks for missing values, invalid date/revenue values, and duplicates.
4. Select whether to replace the current company dataset or append a new batch.
5. Process the file. The system removes unusable date/revenue rows and exact duplicates, detects refunds, creates standard fields, writes the company workspace, and refreshes Power BI export tables.

For each successful upload, the application also creates a new, timestamped copy of the Power BI template under `powerbi/company_reports/`. Existing report copies are never replaced.

## Local data storage

The local demonstration uses `data/platform/analytics.db` and a separate folder for each upload under `data/platform/uploads/`. It provides company-level logical separation inside this local application.

It is not yet a secure internet-facing multi-tenant deployment: true user authentication, role-based access control, encrypted backups, PostgreSQL hosting, and a production identity provider need to be added before opening it to external companies.

## Power BI tables

Every upload refreshes these files under `powerbi/live_exports/`:

- `transactions_clean.csv`
- `monthly_performance.csv`
- `category_performance.csv`
- `store_performance.csv`
- `refund_analysis.csv`
- `daily_performance.csv`
- `refresh_status.csv`

The data is refreshed immediately by the application. In a local Power BI Desktop demo, use **Home → Refresh** after an upload. CSV imports are not a true real-time Power BI connection.

For automatic report-page updates, migrate the same clean and aggregate tables to PostgreSQL, connect Power BI through **DirectQuery**, configure an on-premises gateway for the published semantic model, and enable automatic page refresh. Microsoft documents that automatic page refresh requires DirectQuery; it is unavailable for Import-mode CSV tables.

- [Automatic page refresh in Power BI](https://learn.microsoft.com/power-bi/create-reports/desktop-automatic-page-refresh)
- [Power BI scheduled refresh and gateway setup](https://learn.microsoft.com/power-bi/refresh-scheduled-refresh)

## Responsible model wording

The generic upload application provides automated descriptive analytics and a transparent seasonal planning baseline. It does not automatically train a reliable company-specific forecast or refund model from every uploaded dataset. The existing active retail forecast remains dataset-specific, and the existing refund classifier should remain labelled exploratory.
