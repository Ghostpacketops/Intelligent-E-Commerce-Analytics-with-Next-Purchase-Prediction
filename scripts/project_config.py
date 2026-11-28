"""Shared paths, feature contracts, and lightweight guards for the retail pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Iterable, Sequence

if TYPE_CHECKING:
    from pyspark.sql import SparkSession


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw" / "retail_2025_dataset"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
ANALYTICS_DIR = PROCESSED_DATA_DIR / "analytics"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
ML_REPORTS_DIR = REPORTS_DIR / "ml"
EDA_REPORTS_DIR = REPORTS_DIR / "eda_charts"

RAW_RETAIL_CSV = RAW_DATA_DIR / "01_square_item_sales_detail_24mo.csv.gz"
CLEAN_RETAIL_DIR = PROCESSED_DATA_DIR / "retail_clean"
FORECASTING_DIR = PROCESSED_DATA_DIR / "forecasting"
REFUND_DATA_DIR = PROCESSED_DATA_DIR / "refund_prediction"

FORECASTING_MODELS_DIR = MODELS_DIR / "forecasting"
REFUND_MODELS_DIR = MODELS_DIR / "refund_prediction"
FORECAST_XGBOOST_MODEL = FORECASTING_MODELS_DIR / "xgboost.joblib"
REFUND_XGBOOST_MODEL = REFUND_MODELS_DIR / "xgboost_refund_model.pkl"
REFUND_THRESHOLD_FILE = ML_REPORTS_DIR / "refund_threshold_metrics.json"

CLEAN_REQUIRED_COLUMNS = (
    "Date",
    "Time",
    "Qty",
    "Unit Price",
    "Gross Sales",
    "Discounts",
    "Net Sales",
    "Tax",
    "Total Collected",
    "Unit Cost",
    "Gross Profit",
    "Transaction ID",
    "Category",
    "Item",
    "Price Point Name",
    "SKU",
    "Payment Method",
    "Device Name",
    "Location",
    "Customer ID",
    "Event Type",
)

FORECAST_FEATURES = (
    "Year",
    "Month",
    "Day",
    "DayOfWeek",
    "IsWeekend",
    "Lag_1",
    "Lag_7",
    "Lag_14",
    "Lag_28",
    "Rolling_Mean_7",
    "Rolling_Mean_28",
)
FORECAST_TARGET = "Daily_Net_Sales"

REFUND_CATEGORICAL_FEATURES = (
    "Category",
    "Item",
    "Price Point Name",
    "SKU",
    "Payment Method",
    "Device Name",
    "Location",
)
REFUND_NUMERIC_FEATURES = (
    "Unit Price",
    "Year",
    "Month",
    "DayOfWeek",
    "Hour",
)
REFUND_MODEL_FEATURES = REFUND_CATEGORICAL_FEATURES + REFUND_NUMERIC_FEATURES

# These fields are retained in the prepared dataset for audit work. They are not
# inputs to the currently saved model; adding them requires retraining and a new evaluation.
REFUND_AUDIT_FEATURES = ("Qty", "Has_Customer_ID")

REFUND_TRAIN_END = "2024-11-07"
REFUND_VALIDATION_START = "2024-11-07"
REFUND_TEST_START = "2025-01-01"


def create_spark_session(app_name: str) -> "SparkSession":
    """Create the project-standard local Spark session."""
    from pyspark.sql import SparkSession

    spark = (
        SparkSession.builder.appName(app_name)
        .master("local[2]")
        .config("spark.driver.memory", "4g")
        .config("spark.sql.shuffle.partitions", "8")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")
    return spark


def require_path(path: Path, description: str) -> Path:
    """Return an existing path or raise a clear, actionable error."""
    if not path.exists():
        raise FileNotFoundError(
            f"{description} was not found: {path}. "
            "Run the preceding pipeline stage or verify the project data location."
        )
    return path


def ensure_directory(path: Path) -> Path:
    """Create an output directory and return it."""
    path.mkdir(parents=True, exist_ok=True)
    return path


def csv_part_files(directory: Path) -> list[Path]:
    """Return Spark CSV part files in deterministic order."""
    require_path(directory, "CSV output directory")
    files = sorted(directory.glob("part-*.csv"))
    if not files:
        raise FileNotFoundError(
            f"No Spark CSV part files were found in {directory}. "
            "Run the generating pipeline stage first."
        )
    return files


def require_columns(
    available_columns: Iterable[str],
    required_columns: Sequence[str],
    dataset_name: str,
) -> None:
    """Fail before a Spark or pandas transformation references missing columns."""
    available = set(available_columns)
    missing = [column for column in required_columns if column not in available]
    if missing:
        raise ValueError(
            f"{dataset_name} is missing required columns: {', '.join(missing)}"
        )
