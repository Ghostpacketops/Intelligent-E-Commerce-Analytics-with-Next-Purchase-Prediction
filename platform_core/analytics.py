"""File ingestion, validation, standardisation, and generic retail analytics."""

from __future__ import annotations

import io
import re
from collections.abc import Iterable

import numpy as np
import pandas as pd


CANONICAL_FIELDS: dict[str, dict[str, object]] = {
    "date": {
        "label": "Date",
        "required": False,
        "aliases": ("date", "order date", "invoice date", "transaction date", "event date", "sale date", "purchase date", "event time", "timestamp", "datetime", "created at"),
    },
    "revenue": {
        "label": "Revenue / sales amount",
        "required": False,
        "aliases": ("net revenue", "net sales", "revenue", "sales", "sale amount", "sales amount", "amount", "total", "total collected", "order total", "total amount"),
    },
    "gross_profit": {
        "label": "Gross profit",
        "required": False,
        "aliases": ("gross profit", "profit", "gross_profit", "profit amount", "margin amount"),
    },
    "units": {
        "label": "Units sold",
        "required": False,
        "aliases": ("units sold", "quantity", "qty", "items sold", "units", "item quantity", "items"),
    },
    "category": {
        "label": "Category",
        "required": False,
        "aliases": ("category", "product category", "category name", "department", "product group"),
    },
    "store": {
        "label": "Store / location",
        "required": False,
        "aliases": ("store", "location", "branch", "outlet", "shop", "store name", "store location"),
    },
    "event_type": {
        "label": "Event / transaction type",
        "required": False,
        "aliases": ("event type", "transaction type", "event", "type", "status", "sale type"),
    },
    "transaction_id": {
        "label": "Transaction ID",
        "required": False,
        "aliases": ("transaction id", "order id", "invoice id", "receipt id", "sale id", "transaction number", "order number"),
    },
    "customer_id": {
        "label": "Customer ID",
        "required": False,
        "aliases": ("customer id", "client id", "user id", "buyer id", "customer", "client"),
    },
    "product": {
        "label": "Product",
        "required": False,
        "aliases": ("product", "product name", "item", "item name", "sku", "product id"),
    },
    "refund_flag": {
        "label": "Refund flag",
        "required": False,
        "aliases": ("is refund", "refund", "refund flag", "return flag", "is returned", "returned"),
    },
}


def normalise_name(value: object) -> str:
    """Create a comparison-safe column name without changing the original header."""
    return re.sub(r"[^a-z0-9]+", "", str(value).strip().lower())


def _parse_numeric(values: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(values):
        return pd.to_numeric(values, errors="coerce")
    text = values.astype("string").str.strip()
    text = text.str.replace(r"^\((.*)\)$", r"-\1", regex=True)
    text = text.str.replace(r"[^0-9.\-]", "", regex=True)
    return pd.to_numeric(text, errors="coerce")


def _parse_dates(values: pd.Series) -> pd.Series:
    return pd.to_datetime(values, errors="coerce")


def _clean_text(values: pd.Series, fallback: str) -> pd.Series:
    result = values.astype("string").str.strip()
    result = result.mask(result.isna() | result.eq(""), fallback)
    return result.astype(str)


def read_tabular_file(filename: str, payload: bytes) -> pd.DataFrame:
    """Read CSV or XLSX input and return a non-empty DataFrame."""
    suffix = filename.rsplit(".", maxsplit=1)[-1].lower() if "." in filename else ""
    is_gzip_csv = filename.lower().endswith(".csv.gz")
    if suffix == "csv" or is_gzip_csv:
        error: Exception | None = None
        for encoding in ("utf-8-sig", "utf-8", "latin-1"):
            try:
                dataframe = pd.read_csv(
                    io.BytesIO(payload),
                    encoding=encoding,
                    sep=None,
                    engine="python",
                    compression="gzip" if is_gzip_csv else None,
                )
                break
            except (UnicodeDecodeError, pd.errors.ParserError) as caught:
                error = caught
        else:
            raise ValueError(f"Could not read this CSV file: {error}")
    elif suffix == "xlsx":
        try:
            dataframe = pd.read_excel(io.BytesIO(payload), engine="openpyxl")
        except ImportError as error:
            raise ValueError("Excel support is unavailable. Install the project requirements, then retry.") from error
        except Exception as error:
            raise ValueError(f"Could not read this Excel file: {error}") from error
    else:
        raise ValueError("Only CSV, CSV.GZ, and XLSX files are supported.")

    if dataframe.empty:
        raise ValueError("The uploaded file has no data rows.")
    if dataframe.columns.duplicated().any():
        duplicates = dataframe.columns[dataframe.columns.duplicated()].tolist()
        raise ValueError(f"The uploaded file has duplicate column names: {duplicates}")
    return dataframe


def detect_column_mapping(columns: Iterable[object]) -> dict[str, str | None]:
    """Match likely source columns to the platform data contract."""
    candidates = [str(column) for column in columns]
    normalised = {column: normalise_name(column) for column in candidates}
    mapping: dict[str, str | None] = {}
    already_used: set[str] = set()

    for field, definition in CANONICAL_FIELDS.items():
        aliases = [normalise_name(alias) for alias in definition["aliases"]]
        scored: list[tuple[int, str]] = []
        for column, candidate in normalised.items():
            if column in already_used:
                continue
            score = 0
            for alias in aliases:
                if candidate == alias:
                    score = max(score, 100)
                elif len(alias) >= 5 and (alias in candidate or candidate in alias):
                    score = max(score, 60)
            if score:
                scored.append((score, column))
        if scored:
            best = max(scored, key=lambda item: (item[0], -len(item[1])))[1]
            mapping[field] = best
            already_used.add(best)
        else:
            mapping[field] = None
    return mapping


def valid_field_columns(dataframe: pd.DataFrame, field: str) -> list[str]:
    """Return only source columns that are credible candidates for one platform field."""
    if field not in CANONICAL_FIELDS:
        return []
    aliases = [normalise_name(alias) for alias in CANONICAL_FIELDS[field]["aliases"]]
    candidates: list[str] = []
    for column in dataframe.columns:
        candidate = normalise_name(column)
        matched = any(candidate == alias or (len(alias) >= 5 and alias in candidate) for alias in aliases)
        if not matched:
            continue
        values = dataframe[column]
        if field == "date" and _parse_dates(values).notna().mean() < 0.60:
            continue
        if field in {"revenue", "gross_profit", "units"} and _parse_numeric(values).notna().mean() < 0.60:
            continue
        candidates.append(str(column))
    return candidates


def validate_dataset(dataframe: pd.DataFrame, mapping: dict[str, str | None]) -> dict[str, object]:
    """Profile a source file without mutating it."""
    missing_required: list[str] = []
    missing_values: dict[str, int] = {}
    for field, column in mapping.items():
        if column:
            missing_values[str(CANONICAL_FIELDS[field]["label"])] = int(dataframe[column].isna().sum())

    invalid_dates = 0
    invalid_revenue = 0
    usable_rows = 0
    if mapping.get("date"):
        invalid_dates = int(_parse_dates(dataframe[mapping["date"]]).isna().sum())
    if mapping.get("revenue"):
        invalid_revenue = int(_parse_numeric(dataframe[mapping["revenue"]]).isna().sum())
    valid_rows = pd.Series(True, index=dataframe.index)
    if mapping.get("date"):
        valid_rows &= _parse_dates(dataframe[mapping["date"]]).notna()
    if mapping.get("revenue"):
        valid_rows &= _parse_numeric(dataframe[mapping["revenue"]]).notna()
    usable_rows = int(valid_rows.sum())

    warnings: list[str] = []
    if dataframe.duplicated().any():
        warnings.append("Exact duplicate source rows will be removed during preprocessing.")
    if mapping.get("gross_profit") is None:
        warnings.append("Gross profit was not mapped, so profit and margin KPIs will show as unavailable.")
    if mapping.get("category") is None:
        warnings.append("Category was not mapped; category analysis will use 'Uncategorised'.")
    if mapping.get("store") is None:
        warnings.append("Store/location was not mapped; store analysis will use 'Unknown store'.")
    if mapping.get("date") is None:
        warnings.append("Date was not mapped; time trends and the planning forecast will be unavailable.")
    if mapping.get("revenue") is None:
        warnings.append("Revenue was not mapped; monetary KPIs and revenue charts will be unavailable.")

    return {
        "source_rows": int(len(dataframe)),
        "source_columns": int(len(dataframe.columns)),
        "exact_duplicates": int(dataframe.duplicated().sum()),
        "invalid_dates": invalid_dates,
        "invalid_revenue": invalid_revenue,
        "usable_rows": usable_rows,
        "missing_required": missing_required,
        "missing_values": missing_values,
        "warnings": warnings,
    }


def clean_dataset(dataframe: pd.DataFrame, mapping: dict[str, str | None]) -> tuple[pd.DataFrame, dict[str, object]]:
    """Standardise a mapped file into the platform's canonical transaction schema."""
    report = validate_dataset(dataframe, mapping)
    source = dataframe.copy()
    clean = pd.DataFrame(index=source.index)
    clean["Date"] = _parse_dates(source[mapping["date"]]) if mapping.get("date") else pd.NaT
    clean["Revenue"] = _parse_numeric(source[mapping["revenue"]]) if mapping.get("revenue") else np.nan
    clean["Gross_Profit"] = _parse_numeric(source[mapping["gross_profit"]]) if mapping.get("gross_profit") else np.nan
    clean["Units_Sold"] = _parse_numeric(source[mapping["units"]]) if mapping.get("units") else np.nan
    clean["Category"] = _clean_text(source[mapping["category"]], "Uncategorised") if mapping.get("category") else "Uncategorised"
    clean["Store"] = _clean_text(source[mapping["store"]], "Unknown store") if mapping.get("store") else "Unknown store"
    clean["Event_Type"] = _clean_text(source[mapping["event_type"]], "Sale") if mapping.get("event_type") else "Sale"
    clean["Transaction_ID"] = _clean_text(source[mapping["transaction_id"]], "Not supplied") if mapping.get("transaction_id") else "Not supplied"
    clean["Customer_ID"] = _clean_text(source[mapping["customer_id"]], "Not supplied") if mapping.get("customer_id") else "Not supplied"
    clean["Product"] = _clean_text(source[mapping["product"]], "Not supplied") if mapping.get("product") else "Not supplied"

    event_text = clean["Event_Type"].str.lower()
    refunds_from_type = event_text.str.contains("refund|return|reversal|chargeback", regex=True, na=False).fillna(False)
    refunds_from_amount = clean["Revenue"].lt(0).fillna(False)
    refunds_from_flag = pd.Series(False, index=clean.index)
    if mapping.get("refund_flag"):
        flag = _clean_text(source[mapping["refund_flag"]], "false").str.lower()
        refunds_from_flag = flag.isin({"1", "true", "yes", "y", "refund", "returned", "return"})
    clean["Is_Refund"] = (refunds_from_type | refunds_from_amount | refunds_from_flag).astype(int)

    clean["Date_Available"] = clean["Date"].notna().astype(int)
    clean["Revenue_Available"] = clean["Revenue"].notna().astype(int)
    valid_rows = pd.Series(True, index=clean.index)
    if mapping.get("date"):
        valid_rows &= clean["Date_Available"].eq(1)
    if mapping.get("revenue"):
        valid_rows &= clean["Revenue_Available"].eq(1)
    before_validity_filter = len(clean)
    clean = clean.loc[valid_rows].copy()
    after_validity_filter = len(clean)
    before_deduplication = len(clean)
    clean = clean.drop_duplicates().copy()
    clean["Date"] = pd.to_datetime(clean["Date"]).dt.normalize().fillna(pd.Timestamp("1970-01-01"))
    clean["Revenue"] = clean["Revenue"].fillna(0.0)
    clean["Year"] = clean["Date"].dt.year.astype(int)
    clean["Month"] = clean["Date"].dt.month.astype(int)
    clean["Month_Name"] = clean["Date"].dt.month_name()
    clean = clean.sort_values("Date").reset_index(drop=True)
    clean.insert(0, "Source_Row", clean.index + 1)

    audit = {
        **report,
        "rows_removed_for_invalid_required_values": int(before_validity_filter - after_validity_filter),
        "rows_removed_as_clean_duplicates": int(before_deduplication - len(clean)),
        "clean_rows": int(len(clean)),
        "date_range": {
            "start": clean.loc[clean["Date_Available"].eq(1), "Date"].min().date().isoformat() if clean["Date_Available"].eq(1).any() else None,
            "end": clean.loc[clean["Date_Available"].eq(1), "Date"].max().date().isoformat() if clean["Date_Available"].eq(1).any() else None,
        },
        "refund_rows": int(clean["Is_Refund"].sum()),
    }
    return clean, audit


def _sum_or_zero(values: pd.Series) -> float:
    value = values.sum(min_count=1)
    return 0.0 if pd.isna(value) else float(value)


def create_aggregates(cleaned: pd.DataFrame) -> dict[str, object]:
    """Build dashboard and Power BI aggregates from canonical clean data."""
    if cleaned.empty:
        empty = pd.DataFrame()
        return {
            "summary": {"net_revenue": 0.0, "gross_profit": None, "profit_available": False, "profit_margin": 0.0, "record_count": 0, "refund_rate": 0.0},
            "monthly": empty, "category": empty, "store": empty, "refund": empty, "daily": empty,
        }

    data = cleaned.copy()
    data["Date"] = pd.to_datetime(data["Date"])
    if "Date_Available" not in data:
        data["Date_Available"] = 1
    if "Revenue_Available" not in data:
        data["Revenue_Available"] = 1
    data["_Profit"] = pd.to_numeric(data["Gross_Profit"], errors="coerce").fillna(0.0)
    data["_Units"] = pd.to_numeric(data["Units_Sold"], errors="coerce").fillna(0.0)
    profit_available = bool(pd.to_numeric(data["Gross_Profit"], errors="coerce").notna().any())
    revenue_available = bool(data["Revenue_Available"].eq(1).any())
    date_available = bool(data["Date_Available"].eq(1).any())
    prefix = ["Company"] if "Company" in data.columns else []
    time_data = data[data["Date_Available"].eq(1) & data["Revenue_Available"].eq(1)].copy()
    revenue_data = data[data["Revenue_Available"].eq(1)].copy()

    monthly_group = [*prefix, "Year", "Month", "Month_Name", "Event_Type"]
    monthly = (
        time_data.groupby(monthly_group, dropna=False)
        .agg(Net_Revenue=("Revenue", _sum_or_zero), Gross_Profit=("_Profit", _sum_or_zero), Units_Sold=("_Units", _sum_or_zero), Record_Count=("Revenue", "size"), Refund_Records=("Is_Refund", "sum"))
        .reset_index()
    )
    monthly["Month_Start"] = pd.to_datetime(dict(year=monthly["Year"], month=monthly["Month"], day=1)) if not monthly.empty else pd.Series(dtype="datetime64[ns]")
    category = (
        revenue_data.groupby([*prefix, "Category"], dropna=False)
        .agg(Net_Revenue=("Revenue", _sum_or_zero), Gross_Profit=("_Profit", _sum_or_zero), Units_Sold=("_Units", _sum_or_zero), Total_Records=("Revenue", "size"))
        .reset_index()
    )
    store = (
        revenue_data.groupby([*prefix, "Store"], dropna=False)
        .agg(Net_Revenue=("Revenue", _sum_or_zero), Gross_Profit=("_Profit", _sum_or_zero), Total_Records=("Revenue", "size"))
        .reset_index()
    )
    refunds = revenue_data[revenue_data["Is_Refund"].eq(1)]
    refund = (
        refunds.groupby([*prefix, "Category", "Store"], dropna=False)
        .agg(Refund_Records=("Revenue", "size"), Refund_Value=("Revenue", _sum_or_zero))
        .reset_index()
        if not refunds.empty else pd.DataFrame(columns=[*prefix, "Category", "Store", "Refund_Records", "Refund_Value"])
    )
    daily = (
        time_data.groupby([*prefix, "Date"], dropna=False)
        .agg(Net_Revenue=("Revenue", _sum_or_zero), Record_Count=("Revenue", "size"), Refund_Records=("Is_Refund", "sum"))
        .reset_index()
        .sort_values("Date")
    )

    revenue = _sum_or_zero(revenue_data["Revenue"]) if revenue_available else None
    profit = _sum_or_zero(revenue_data["_Profit"]) if profit_available and revenue_available else None
    return {
        "summary": {
            "net_revenue": revenue,
            "gross_profit": profit,
            "profit_available": profit_available,
            "revenue_available": revenue_available,
            "date_available": date_available,
            "profit_margin": (profit / revenue * 100) if profit_available and revenue else 0.0,
            "record_count": int(len(data)),
            "refund_rate": float(revenue_data["Is_Refund"].mean() * 100) if not revenue_data.empty else 0.0,
        },
        "monthly": monthly, "category": category, "store": store, "refund": refund, "daily": daily,
    }


def create_baseline_forecast(cleaned: pd.DataFrame, periods: int = 30) -> pd.DataFrame:
    """Create a transparent short-term seasonal baseline for planning, not an ML claim."""
    summary = create_aggregates(cleaned)["summary"] if not cleaned.empty else {}
    if cleaned.empty or not summary.get("date_available") or not summary.get("revenue_available"):
        return pd.DataFrame(columns=["Date", "Forecast_Net_Revenue"])
    daily = create_aggregates(cleaned)["daily"].groupby("Date", as_index=False)["Net_Revenue"].sum().sort_values("Date")
    if len(daily) < 2:
        return pd.DataFrame(columns=["Date", "Forecast_Net_Revenue"])
    calendar = pd.date_range(daily["Date"].min(), daily["Date"].max(), freq="D")
    history = daily.set_index("Date")["Net_Revenue"].reindex(calendar, fill_value=0.0).astype(float)
    baseline = history.tail(min(28, len(history))).mean()
    forecasts: list[dict[str, object]] = []
    for offset in range(1, periods + 1):
        date = history.index.max() + pd.Timedelta(days=offset)
        same_weekday = history[history.index.dayofweek == date.dayofweek].tail(8)
        prediction = float(same_weekday.mean()) if not same_weekday.empty else float(baseline)
        forecasts.append({"Date": date, "Forecast_Net_Revenue": prediction})
    return pd.DataFrame(forecasts)


def build_insights(cleaned: pd.DataFrame, aggregates: dict[str, object]) -> list[str]:
    """Return facts grounded only in the currently selected filtered dataset."""
    summary = aggregates["summary"]
    category = aggregates["category"]
    store = aggregates["store"]
    daily = aggregates["daily"]
    if not summary["revenue_available"]:
        return [f"The selected data contains {summary['record_count']:,} clean records. Revenue was not supplied, so monetary analytics are unavailable."]
    insights = [f"The selected data contains {summary['record_count']:,} clean records with net revenue of ₹{summary['net_revenue']:,.2f}."]
    if not category.empty:
        top_category = category.sort_values("Net_Revenue", ascending=False).iloc[0]
        insights.append(f"Top category: {top_category['Category']} (₹{top_category['Net_Revenue']:,.2f} net revenue).")
    if not store.empty:
        top_store = store.sort_values("Net_Revenue", ascending=False).iloc[0]
        insights.append(f"Top store: {top_store['Store']} (₹{top_store['Net_Revenue']:,.2f} net revenue).")
    if summary["refund_rate"] > 0:
        insights.append(f"Detected refund rate: {summary['refund_rate']:.2f}% of records.")
    if len(daily) >= 2:
        first, last = daily.iloc[0]["Net_Revenue"], daily.iloc[-1]["Net_Revenue"]
        direction = "increased" if last >= first else "decreased"
        insights.append(f"Daily net revenue {direction} from ₹{first:,.2f} on the first recorded day to ₹{last:,.2f} on the latest recorded day.")
    return insights
