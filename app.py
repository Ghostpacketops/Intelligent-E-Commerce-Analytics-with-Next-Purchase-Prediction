"""Generic multi-company e-commerce analytics application.

Run with: streamlit run app.py
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from platform_core.analytics import (
    CANONICAL_FIELDS,
    build_insights,
    clean_dataset,
    create_aggregates,
    create_baseline_forecast,
    detect_column_mapping,
    read_tabular_file,
    valid_field_columns,
    validate_dataset,
)
from platform_core.storage import (
    POWERBI_EXPORT_DIR,
    get_latest_upload,
    init_storage,
    list_companies,
    load_company_data,
    refresh_powerbi_exports,
    save_upload,
)


st.set_page_config(
    page_title="E-Commerce Analytics Platform",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    :root { --red: #e50914; --red-dark: #98040b; --ink: #0d0d0f; --panel: #17171b; --muted: #a7a7ad; }
    .stApp { background: radial-gradient(circle at 95% 0%, #3a0609 0%, #111114 32%, #080809 72%); color: #f4f4f5; }
    [data-testid="stSidebar"] { background: linear-gradient(180deg, #0b0b0d 0%, #1b080a 100%); border-right: 1px solid #3d1518; }
    [data-testid="stSidebar"] * { color: #f3f3f4; }
    h1, h2, h3 { color: #ffffff !important; letter-spacing: -0.02em; }
    h1 { border-left: 5px solid #e50914; padding-left: 14px; }
    [data-testid="stMetric"] { background: rgba(26, 26, 30, .94); border: 1px solid #3d2528; border-radius: 14px; padding: 14px; }
    [data-testid="stMetricValue"] { color: #ff4d56; }
    .stButton > button, [data-testid="stDownloadButton"] > button { background: linear-gradient(135deg, #e50914, #a7070e); color: white; border: 0; border-radius: 9px; font-weight: 700; }
    .stButton > button:hover, [data-testid="stDownloadButton"] > button:hover { background: #ff2530; color: white; border: 0; }
    [data-baseweb="select"] > div, [data-baseweb="input"] > div, [data-testid="stTextInput"] input { background: #18181c !important; border-color: #4c2529 !important; color: #f4f4f5 !important; }
    [data-baseweb="popover"] { background: #1a1a1f !important; }
    [data-baseweb="popover"] li { color: #f4f4f5 !important; }
    [data-baseweb="popover"] li:hover { background: #4b1116 !important; }
    [data-testid="stExpander"] { background: rgba(22, 22, 26, .88); border: 1px solid #3a2427; border-radius: 12px; }
    [data-testid="stDataFrame"] { border: 1px solid #3a2427; border-radius: 10px; overflow: hidden; }
    .stCaption, [data-testid="stCaptionContainer"] { color: #b5b5bd !important; }
    </style>
    """,
    unsafe_allow_html=True,
)


def currency(value: float | int | None) -> str:
    if value is None or pd.isna(value):
        return "Not available"
    return f"₹{float(value):,.2f}"


def show_validation(report: dict[str, object]) -> None:
    metrics = st.columns(5)
    metrics[0].metric("Source rows", int(report["source_rows"]))
    metrics[1].metric("Exact duplicates", int(report["exact_duplicates"]))
    metrics[2].metric("Invalid dates", int(report["invalid_dates"]))
    metrics[3].metric("Invalid revenue", int(report["invalid_revenue"]))
    metrics[4].metric("Usable rows", int(report["usable_rows"]))

    if report["missing_required"]:
        missing = ", ".join(str(name) for name in report["missing_required"])
        st.error(f"Map these required fields before processing: {missing}.")
    elif report["usable_rows"] == 0:
        st.error("No usable rows remain after date and revenue validation.")
    else:
        st.success("This file can be processed. The available mappings determine which analytics are shown.")

    for warning in report.get("warnings", []):
        st.warning(str(warning))

    missing_values = pd.DataFrame(
        {
            "Field": list(report["missing_values"].keys()),
            "Missing values": list(report["missing_values"].values()),
        }
    )
    with st.expander("View validation detail"):
        st.dataframe(missing_values, use_container_width=True, hide_index=True)


def mapping_controls(source: pd.DataFrame, auto_mapping: dict[str, str | None], source_key: str) -> dict[str, str | None]:
    selected: dict[str, str | None] = {}
    used_columns: set[str] = set()
    with st.expander("Review automatic column mapping", expanded=True):
        st.caption(
            "Every mapping is optional. Each dropdown only lists columns that match its own heading; choose None when the field is absent."
        )
        left, right = st.columns(2)
        for position, (field, specification) in enumerate(CANONICAL_FIELDS.items()):
            container = left if position % 2 == 0 else right
            candidate = auto_mapping.get(field)
            valid_options = [column for column in valid_field_columns(source, field) if column not in used_columns]
            options = ["— None —", *valid_options]
            index = options.index(candidate) if candidate in options else 0
            value = container.selectbox(
                str(specification["label"]),
                options,
                index=index,
                key=f"mapping_{source_key}_{field}",
            )
            selected[field] = None if value == "— None —" else value
            if selected[field]:
                used_columns.add(selected[field])
    return selected


def upload_page() -> None:
    st.title("Upload, validate, and analyse company data")
    st.write(
        "Upload a CSV or Excel file from any company. The platform maps common column names, "
        "checks quality, standardises the data, produces analytics, and refreshes Power BI-ready exports."
    )

    company_name = st.text_input(
        "Company name",
        placeholder="Example: Acme Retail Pvt Ltd",
        help="A separate company workspace is created from this name.",
    )
    source_file = st.file_uploader("CSV or Excel data file", type=["csv", "gz", "xlsx"])
    replace_company = st.checkbox(
        "Replace this company's existing data",
        value=True,
        help="Recommended for a complete monthly or historical export. Turn it off only to append a new batch.",
    )

    if source_file is None:
        st.info("Supported inputs: CSV, CSV.GZ, and XLSX files. Required analytical fields are a transaction date and revenue/sales amount.")
        return

    try:
        source = read_tabular_file(source_file.name, source_file.getvalue())
    except ValueError as error:
        st.error(str(error))
        return

    st.subheader("1. Source preview")
    st.caption(f"{len(source):,} rows · {len(source.columns):,} columns · file: {source_file.name}")
    st.dataframe(source.head(25), use_container_width=True, hide_index=True)

    mapping = mapping_controls(
        source,
        detect_column_mapping(source.columns),
        f"{source_file.name}_{source_file.size}",
    )
    report = validate_dataset(source, mapping)

    st.subheader("2. Data validation")
    show_validation(report)

    can_process = bool(company_name.strip()) and int(report["usable_rows"]) > 0
    if not company_name.strip():
        st.info("Enter a company name to enable processing.")

    if st.button("Process and save company dataset", type="primary", disabled=not can_process):
        cleaned, audit = clean_dataset(source, mapping)
        saved = save_upload(
            company_name=company_name,
            source_filename=source_file.name,
            cleaned=cleaned,
            audit=audit,
            replace_company=replace_company,
        )
        refresh_powerbi_exports()
        st.session_state["last_upload"] = saved
        report_note = f" A new Power BI report copy was saved at {saved['powerbi_report']}." if saved["powerbi_report"] else ""
        st.success(f"Saved {saved['clean_rows']:,} clean rows for {saved['company_name']} and refreshed Power BI exports.{report_note}")
        st.balloons()

    if st.session_state.get("last_upload"):
        latest = st.session_state["last_upload"]
        with st.expander("Latest processing audit", expanded=True):
            st.json(latest["audit"])


def dashboard_page() -> None:
    st.title("Company analytics dashboard")
    companies = list_companies()
    if not companies:
        st.info("No company data has been processed yet. Start on **Upload & validate**.")
        return

    company_labels = {item["company_name"]: item["company_id"] for item in companies}
    selected_name = st.selectbox("Select company", list(company_labels))
    company_id = company_labels[selected_name]
    data = load_company_data(company_id)
    if data.empty:
        st.warning("This company has no clean records.")
        return

    filter_col, category_col = st.columns(2)
    has_dates = data["Date_Available"].eq(1).any()
    date_range = None
    if has_dates:
        dated_records = data[data["Date_Available"].eq(1)]
        min_date = pd.to_datetime(dated_records["Date"]).min().date()
        max_date = pd.to_datetime(dated_records["Date"]).max().date()
        date_range = filter_col.date_input("Date range", value=(min_date, max_date), min_value=min_date, max_value=max_date)
    else:
        filter_col.info("No date field was mapped, so date filtering is unavailable.")
    categories = sorted(data["Category"].dropna().astype(str).unique().tolist())
    selected_categories = category_col.multiselect("Categories", categories, default=categories)

    filtered = data.copy()
    if isinstance(date_range, tuple) and len(date_range) == 2:
        start, end = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
        filtered = filtered[(filtered["Date"] >= start) & (filtered["Date"] <= end)]
    if selected_categories:
        filtered = filtered[filtered["Category"].isin(selected_categories)]

    if filtered.empty:
        st.warning("No records match the selected filters.")
        return

    aggregates = create_aggregates(filtered)
    summary = aggregates["summary"]
    metrics = st.columns(5)
    metrics[0].metric("Net revenue", currency(summary["net_revenue"]) if summary["revenue_available"] else "Not supplied")
    metrics[1].metric("Gross profit", currency(summary["gross_profit"]) if summary["profit_available"] else "Not supplied")
    metrics[2].metric("Profit margin", f"{summary['profit_margin']:.1f}%" if summary["profit_available"] else "Not supplied")
    metrics[3].metric("Records", f"{summary['record_count']:,}")
    metrics[4].metric("Refund rate", f"{summary['refund_rate']:.2f}%")

    overview_tab, forecast_tab, data_tab = st.tabs(["Overview", "Planning forecast", "Clean data"])
    with overview_tab:
        left, right = st.columns(2)
        left.subheader("Monthly net revenue")
        if aggregates["monthly"].empty:
            left.info("Map both Date and Revenue to view time trends.")
        else:
            monthly = aggregates["monthly"].groupby("Month_Start", as_index=False)["Net_Revenue"].sum()
            left.line_chart(monthly.set_index("Month_Start")["Net_Revenue"])
        category = aggregates["category"].sort_values("Net_Revenue", ascending=False).head(12)
        right.subheader("Top categories by revenue")
        if category.empty:
            right.info("Map Revenue to view category revenue.")
        else:
            right.bar_chart(category.set_index("Category")["Net_Revenue"])

        left, right = st.columns(2)
        stores = aggregates["store"].sort_values("Net_Revenue", ascending=False).head(12)
        left.subheader("Top stores by revenue")
        if stores.empty:
            left.info("Map Revenue to view store revenue.")
        else:
            left.bar_chart(stores.set_index("Store")["Net_Revenue"])
        refunds = aggregates["refund"]
        right.subheader("Refund value by category")
        if refunds.empty:
            right.info("No refunds were detected from negative revenue, refund event types, or a refund flag.")
        else:
            refund_category = refunds.groupby("Category", as_index=False)["Refund_Value"].sum().sort_values("Refund_Value")
            right.bar_chart(refund_category.set_index("Category")["Refund_Value"])

        st.subheader("Automated business observations")
        for insight in build_insights(filtered, aggregates):
            st.write(f"- {insight}")

    with forecast_tab:
        st.caption("This is a transparent 30-day seasonal planning baseline, not a trained forecast model. It uses recent same-weekday sales where available.")
        forecast = create_baseline_forecast(filtered)
        if forecast.empty:
            st.info("At least two dated sales records are needed to create a planning baseline.")
        else:
            historical = aggregates["daily"][["Date", "Net_Revenue"]].copy()
            historical["Series"] = "Actual"
            projection = forecast.rename(columns={"Forecast_Net_Revenue": "Net_Revenue"})
            projection["Series"] = "Projected baseline"
            combined = pd.concat([historical, projection], ignore_index=True)
            st.line_chart(combined.pivot(index="Date", columns="Series", values="Net_Revenue"))
            st.dataframe(forecast, use_container_width=True, hide_index=True)

    with data_tab:
        latest = get_latest_upload(company_id)
        if latest:
            st.caption(f"Latest upload: {latest['source_filename']} · {latest['uploaded_at']}")
        st.dataframe(filtered, use_container_width=True, hide_index=True)
        st.download_button(
            "Download filtered clean data as CSV",
            filtered.to_csv(index=False).encode("utf-8"),
            file_name=f"{company_id}_clean_data.csv",
            mime="text/csv",
        )


def powerbi_page() -> None:
    st.title("Power BI live-data bridge")
    st.write("Every successful upload updates standardised CSV tables in the Power BI export folder. The files are ready for the existing dashboard model or a new generic dashboard.")
    st.code(str(POWERBI_EXPORT_DIR), language=None)
    if st.button("Rebuild Power BI export tables"):
        refresh_powerbi_exports()
        st.success("Power BI export tables were rebuilt from the local company database.")

    status_path = POWERBI_EXPORT_DIR / "refresh_status.csv"
    if status_path.exists():
        st.subheader("Current export status")
        st.dataframe(pd.read_csv(status_path), use_container_width=True, hide_index=True)

    st.subheader("Available Power BI tables")
    st.dataframe(
        pd.DataFrame(
            [
                ("transactions_clean.csv", "Clean record-level data across company workspaces"),
                ("monthly_performance.csv", "Monthly revenue, profit, units, records, and refunds"),
                ("category_performance.csv", "Category performance by company"),
                ("store_performance.csv", "Store performance by company"),
                ("refund_analysis.csv", "Refund counts and signed values by company, category, and store"),
                ("daily_performance.csv", "Daily net-revenue time series for trends and forecasting"),
                ("refresh_status.csv", "Latest export timestamp for refresh monitoring"),
            ],
            columns=["File", "Purpose"],
        ),
        use_container_width=True,
        hide_index=True,
    )
    st.info("For a local Power BI Desktop demonstration, connect the report to these CSV files and select Refresh after an upload. For automatic refresh in the Power BI Service, move the same tables to PostgreSQL and use DirectQuery plus a gateway.")
    st.markdown("Full setup instructions: `powerbi/POWER_BI_LIVE_SETUP.md`.")


def dictionary_page() -> None:
    st.title("Supported data contract")
    st.write("The automatic mapper recognises common names for the following fields. Every field is optional; unavailable analytics are shown only when their supporting fields are mapped.")
    rows = []
    for definition in CANONICAL_FIELDS.values():
        rows.append(
            {
                "Platform field": definition["label"],
                "Required": "Yes" if definition["required"] else "No",
                "Examples it recognises": ", ".join(definition["aliases"][:6]),
            }
        )
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    st.caption("The app removes invalid date/revenue rows and exact duplicates, normalises text and number formats, detects refunds, and keeps original company data isolated by company workspace.")


def main() -> None:
    init_storage()
    with st.sidebar:
        st.title("🛍️ Analytics Platform")
        page = st.radio("Workspace", ["Upload & validate", "Company dashboard", "Power BI bridge", "Data dictionary"])
        st.divider()
        st.caption("Local demonstration build · Company data is stored in separate local workspaces.")

    if page == "Upload & validate":
        upload_page()
    elif page == "Company dashboard":
        dashboard_page()
    elif page == "Power BI bridge":
        powerbi_page()
    else:
        dictionary_page()


if __name__ == "__main__":
    main()
