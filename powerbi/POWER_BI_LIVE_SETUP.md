# Power BI Live Export Setup

The Streamlit application writes clean, company-aware CSV tables to `powerbi/live_exports/` immediately after every successful upload.

It also creates a new timestamped `.pbix` copy in `powerbi/company_reports/` for each company upload. The original dashboard and all earlier company copies remain unchanged.

## Local presentation setup

1. Open `Ecommerce_Analytics_Dashboard.pbix` in Power BI Desktop.
2. Back up the report before changing any query.
3. Use **Get Data → Text/CSV** to load the relevant file from `powerbi/live_exports/`.
4. Use these standard tables: `monthly_performance`, `category_performance`, `store_performance`, `refund_analysis`, and `daily_performance`.
5. Include `Company` as a report slicer so users see only their own company data.
6. Use **Home → Refresh** after an upload during a local demonstration.

## What counts as real-time Power BI

CSV tables are excellent for a local demonstration but use Import mode. Import mode does not support automatic page refresh.

For an automatic production refresh:

1. Provision PostgreSQL and migrate the clean and aggregate tables from the application database.
2. Connect Power BI using PostgreSQL **DirectQuery**.
3. Publish the report to Power BI Service.
4. Configure its PostgreSQL credentials and an on-premises data gateway where required.
5. Enable **Page refresh** on each DirectQuery report page and set the interval allowed by the workspace/capacity.

The exact refresh limit depends on the Power BI workspace and capacity. Microsoft documents that automatic page refresh works only with DirectQuery sources, while scheduled Import refresh requires a configured gateway/connection.

- [Automatic page refresh](https://learn.microsoft.com/power-bi/create-reports/desktop-automatic-page-refresh)
- [Data refresh](https://learn.microsoft.com/power-bi/connect-data/refresh-data)
- [Scheduled refresh and gateway configuration](https://learn.microsoft.com/power-bi/refresh-scheduled-refresh)
