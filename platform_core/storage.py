"""Local multi-company storage and Power BI export services."""

from __future__ import annotations

import json
import re
import sqlite3
import uuid
from datetime import UTC, datetime
from pathlib import Path
from shutil import copy2

import pandas as pd

from platform_core.analytics import create_aggregates


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PLATFORM_DATA_DIR = PROJECT_ROOT / "data" / "platform"
UPLOADS_DIR = PLATFORM_DATA_DIR / "uploads"
DATABASE_PATH = PLATFORM_DATA_DIR / "analytics.db"
POWERBI_EXPORT_DIR = PROJECT_ROOT / "powerbi" / "live_exports"
POWERBI_TEMPLATE = PROJECT_ROOT / "powerbi" / "Ecommerce_Analytics_Dashboard.pbix"
COMPANY_REPORTS_DIR = PROJECT_ROOT / "powerbi" / "company_reports"


def _timestamp() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat()


def _slugify(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", value.strip().lower()).strip("-")
    if not slug:
        raise ValueError("Company name must include letters or numbers.")
    return slug[:80]


def _connection() -> sqlite3.Connection:
    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row
    return connection


def init_storage() -> None:
    PLATFORM_DATA_DIR.mkdir(parents=True, exist_ok=True)
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    POWERBI_EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    COMPANY_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with _connection() as connection:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS companies (
                company_id TEXT PRIMARY KEY,
                company_name TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS uploads (
                upload_id TEXT PRIMARY KEY,
                company_id TEXT NOT NULL,
                source_filename TEXT NOT NULL,
                uploaded_at TEXT NOT NULL,
                source_rows INTEGER NOT NULL,
                clean_rows INTEGER NOT NULL,
                audit_json TEXT NOT NULL,
                FOREIGN KEY(company_id) REFERENCES companies(company_id)
            );
            CREATE TABLE IF NOT EXISTS records (
                company_id TEXT NOT NULL,
                upload_id TEXT NOT NULL,
                source_row INTEGER NOT NULL,
                date TEXT NOT NULL,
                year INTEGER NOT NULL,
                month INTEGER NOT NULL,
                month_name TEXT NOT NULL,
                revenue REAL NOT NULL,
                gross_profit REAL,
                units_sold REAL,
                category TEXT NOT NULL,
                store TEXT NOT NULL,
                event_type TEXT NOT NULL,
                transaction_id TEXT NOT NULL,
                customer_id TEXT NOT NULL,
                product TEXT NOT NULL,
                is_refund INTEGER NOT NULL,
                date_available INTEGER NOT NULL DEFAULT 1,
                revenue_available INTEGER NOT NULL DEFAULT 1,
                FOREIGN KEY(company_id) REFERENCES companies(company_id),
                FOREIGN KEY(upload_id) REFERENCES uploads(upload_id)
            );
            CREATE INDEX IF NOT EXISTS idx_records_company_date ON records(company_id, date);
            CREATE INDEX IF NOT EXISTS idx_records_upload ON records(upload_id);
            """
        )
        existing_columns = {row[1] for row in connection.execute("PRAGMA table_info(records)").fetchall()}
        if "date_available" not in existing_columns:
            connection.execute("ALTER TABLE records ADD COLUMN date_available INTEGER NOT NULL DEFAULT 1")
        if "revenue_available" not in existing_columns:
            connection.execute("ALTER TABLE records ADD COLUMN revenue_available INTEGER NOT NULL DEFAULT 1")


def save_upload(
    *,
    company_name: str,
    source_filename: str,
    cleaned: pd.DataFrame,
    audit: dict[str, object],
    replace_company: bool,
) -> dict[str, object]:
    """Persist a clean company batch, its audit record, and its source-independent output."""
    init_storage()
    if cleaned.empty:
        raise ValueError("The cleaned dataset has no rows to save.")
    company_id = _slugify(company_name)
    upload_id = uuid.uuid4().hex
    uploaded_at = _timestamp()
    with _connection() as connection:
        connection.execute(
            "INSERT INTO companies(company_id, company_name, created_at) VALUES (?, ?, ?) "
            "ON CONFLICT(company_id) DO UPDATE SET company_name = excluded.company_name",
            (company_id, company_name.strip(), uploaded_at),
        )
        if replace_company:
            connection.execute("DELETE FROM records WHERE company_id = ?", (company_id,))
            connection.execute("DELETE FROM uploads WHERE company_id = ?", (company_id,))
        connection.execute(
            "INSERT INTO uploads(upload_id, company_id, source_filename, uploaded_at, source_rows, clean_rows, audit_json) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                upload_id,
                company_id,
                source_filename,
                uploaded_at,
                int(audit["source_rows"]),
                int(len(cleaned)),
                json.dumps(audit, default=str),
            ),
        )
        records = cleaned.rename(
            columns={
                "Source_Row": "source_row", "Date": "date", "Year": "year", "Month": "month", "Month_Name": "month_name",
                "Revenue": "revenue", "Gross_Profit": "gross_profit", "Units_Sold": "units_sold", "Category": "category",
                "Store": "store", "Event_Type": "event_type", "Transaction_ID": "transaction_id",
                "Customer_ID": "customer_id", "Product": "product", "Is_Refund": "is_refund",
                "Date_Available": "date_available", "Revenue_Available": "revenue_available",
            }
        ).copy()
        records.insert(0, "upload_id", upload_id)
        records.insert(0, "company_id", company_id)
        records["date"] = pd.to_datetime(records["date"]).dt.strftime("%Y-%m-%d")
        records.to_sql("records", connection, if_exists="append", index=False)

    company_dir = UPLOADS_DIR / company_id / upload_id
    company_dir.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(company_dir / "cleaned_data.csv", index=False)
    (company_dir / "validation_audit.json").write_text(json.dumps(audit, indent=2, default=str), encoding="utf-8")
    report_path = create_company_report_copy(company_id, company_name.strip(), upload_id)
    return {
        "company_id": company_id,
        "company_name": company_name.strip(),
        "upload_id": upload_id,
        "source_filename": source_filename,
        "clean_rows": int(len(cleaned)),
        "powerbi_report": str(report_path) if report_path else None,
        "audit": audit,
    }


def list_companies() -> list[dict[str, str]]:
    init_storage()
    with _connection() as connection:
        rows = connection.execute("SELECT company_id, company_name FROM companies ORDER BY company_name COLLATE NOCASE").fetchall()
    return [dict(row) for row in rows]


def _empty_canonical_frame() -> pd.DataFrame:
    return pd.DataFrame(
        columns=[
            "Company_ID", "Company", "Date", "Year", "Month", "Month_Name", "Revenue", "Gross_Profit",
            "Units_Sold", "Category", "Store", "Event_Type", "Transaction_ID", "Customer_ID", "Product", "Is_Refund", "Date_Available", "Revenue_Available",
        ]
    )


def _load_records(company_id: str | None = None) -> pd.DataFrame:
    init_storage()
    query = (
        "SELECT r.company_id, c.company_name, r.date, r.year, r.month, r.month_name, r.revenue, r.gross_profit, "
        "r.units_sold, r.category, r.store, r.event_type, r.transaction_id, r.customer_id, r.product, r.is_refund, r.date_available, r.revenue_available "
        "FROM records r JOIN companies c ON c.company_id = r.company_id"
    )
    parameters: tuple[str, ...] = ()
    if company_id:
        query += " WHERE r.company_id = ?"
        parameters = (company_id,)
    with _connection() as connection:
        dataframe = pd.read_sql_query(query, connection, params=parameters)
    if dataframe.empty:
        return _empty_canonical_frame()
    dataframe = dataframe.rename(
        columns={
            "company_id": "Company_ID", "company_name": "Company", "date": "Date", "year": "Year", "month": "Month",
            "month_name": "Month_Name", "revenue": "Revenue", "gross_profit": "Gross_Profit", "units_sold": "Units_Sold",
            "category": "Category", "store": "Store", "event_type": "Event_Type", "transaction_id": "Transaction_ID",
            "customer_id": "Customer_ID", "product": "Product", "is_refund": "Is_Refund",
            "date_available": "Date_Available", "revenue_available": "Revenue_Available",
        }
    )
    dataframe["Date"] = pd.to_datetime(dataframe["Date"])
    return dataframe


def load_company_data(company_id: str) -> pd.DataFrame:
    return _load_records(company_id)


def get_latest_upload(company_id: str) -> dict[str, str] | None:
    init_storage()
    with _connection() as connection:
        row = connection.execute(
            "SELECT source_filename, uploaded_at, clean_rows FROM uploads WHERE company_id = ? ORDER BY uploaded_at DESC LIMIT 1",
            (company_id,),
        ).fetchone()
    return dict(row) if row else None


def create_company_report_copy(company_id: str, company_name: str, upload_id: str) -> Path | None:
    """Create a new, never-overwritten Power BI report copy for a processed company upload."""
    init_storage()
    if not POWERBI_TEMPLATE.exists():
        return None
    created = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    safe_name = re.sub(r"[^A-Za-z0-9_-]+", "_", company_name).strip("_") or company_id
    target = COMPANY_REPORTS_DIR / f"{safe_name}_{created}_{upload_id[:8]}.pbix"
    copy2(POWERBI_TEMPLATE, target)
    manifest = target.with_suffix(".json")
    manifest.write_text(
        json.dumps(
            {
                "company_id": company_id,
                "company_name": company_name,
                "upload_id": upload_id,
                "created_at_utc": _timestamp(),
                "powerbi_data_folder": str(POWERBI_EXPORT_DIR),
                "note": "This is an immutable template copy. Open it in Power BI Desktop and refresh/connect it to the live export tables for this company.",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return target


def refresh_powerbi_exports() -> None:
    """Write stable, Power BI-friendly CSVs after each company upload."""
    init_storage()
    data = _load_records()
    outputs: dict[str, pd.DataFrame] = {"transactions_clean.csv": data}
    if data.empty:
        aggregates = {name: pd.DataFrame() for name in ("monthly", "category", "store", "refund", "daily")}
    else:
        aggregates = create_aggregates(data)
    outputs.update(
        {
            "monthly_performance.csv": aggregates["monthly"],
            "category_performance.csv": aggregates["category"],
            "store_performance.csv": aggregates["store"],
            "refund_analysis.csv": aggregates["refund"],
            "daily_performance.csv": aggregates["daily"],
        }
    )
    for filename, dataframe in outputs.items():
        dataframe.to_csv(POWERBI_EXPORT_DIR / filename, index=False)
    status = pd.DataFrame(
        [{"Last_Updated_UTC": _timestamp(), "Company_Count": int(data["Company_ID"].nunique()) if not data.empty else 0, "Clean_Record_Count": int(len(data)), "Storage": "Local SQLite workspace database"}]
    )
    status.to_csv(POWERBI_EXPORT_DIR / "refresh_status.csv", index=False)
