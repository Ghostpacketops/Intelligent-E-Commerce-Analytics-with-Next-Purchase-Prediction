"""Create the canonical cleaned retail Parquet dataset from the raw POS CSV."""

from pyspark.sql import DataFrame
from pyspark.sql.functions import (
    col,
    concat_ws,
    dayofweek,
    dayofmonth,
    month,
    substring,
    to_date,
    to_timestamp,
    trim,
    year,
)

from project_config import (
    CLEAN_RETAIL_DIR,
    CLEAN_REQUIRED_COLUMNS,
    RAW_RETAIL_CSV,
    create_spark_session,
    require_columns,
    require_path,
)


TEXT_COLUMNS = (
    "Time Zone",
    "Category",
    "Item",
    "Price Point Name",
    "SKU",
    "Transaction ID",
    "Payment Method",
    "Device Name",
    "Location",
    "Customer ID",
    "Event Type",
)
NUMERIC_COLUMNS = (
    "Unit Price",
    "Gross Sales",
    "Discounts",
    "Net Sales",
    "Tax",
    "Total Collected",
    "Unit Cost",
    "Gross Profit",
)
ESSENTIAL_COLUMNS = (
    "Date",
    "Transaction ID",
    "Category",
    "Item",
    "Qty",
    "Net Sales",
    "Event Type",
)


def clean_retail_data(raw_df: DataFrame) -> DataFrame:
    """Standardize source types and add fields used by downstream analytics."""
    require_columns(raw_df.columns, CLEAN_REQUIRED_COLUMNS, "Raw retail dataset")

    dataframe = raw_df
    for column in TEXT_COLUMNS:
        dataframe = dataframe.withColumn(column, trim(col(column)))

    dataframe = (
        dataframe.withColumn("Date", to_date(col("Date"), "yyyy-MM-dd"))
        .withColumn("Qty", col("Qty").cast("integer"))
    )

    for column in NUMERIC_COLUMNS:
        dataframe = dataframe.withColumn(column, col(column).cast("double"))

    dataframe = (
        dataframe.withColumn("Year", year(col("Date")))
        .withColumn("Month", month(col("Date")))
        .withColumn("Day", dayofmonth(col("Date")))
        .withColumn("DayOfWeek", dayofweek(col("Date")))
        .withColumn("Hour", substring(col("Time"), 1, 2).cast("integer"))
        .withColumn(
            "EventTimestamp",
            to_timestamp(
                concat_ws(" ", col("Date").cast("string"), col("Time")),
                "yyyy-MM-dd HH:mm",
            ),
        )
        .withColumn("IsRefund", (col("Event Type") == "Refund").cast("integer"))
    )

    valid_condition = None
    for column in ESSENTIAL_COLUMNS:
        condition = col(column).isNotNull()
        valid_condition = condition if valid_condition is None else valid_condition & condition
    return dataframe.filter(valid_condition)


def main() -> None:
    require_path(RAW_RETAIL_CSV, "Raw retail CSV")
    spark = create_spark_session("RetailDataCleaning")
    try:
        print(f"Reading raw retail dataset: {RAW_RETAIL_CSV}")
        raw_df = (
            spark.read.option("header", True)
            .option("inferSchema", False)
            .csv(str(RAW_RETAIL_CSV))
        )
        clean_df = clean_retail_data(raw_df)

        original_rows = raw_df.count()
        clean_rows = clean_df.count()
        print("\n========== CLEANING SUMMARY ==========")
        print("Original rows:", original_rows)
        print("Clean rows:", clean_rows)
        print("Removed rows:", original_rows - clean_rows)

        print("\nDate range:")
        clean_df.selectExpr("MIN(Date) AS min_date", "MAX(Date) AS max_date").show()
        print("\nEvent type counts:")
        clean_df.groupBy("Event Type").count().show()

        print(f"\nSaving cleaned data to: {CLEAN_RETAIL_DIR}")
        clean_df.write.mode("overwrite").parquet(str(CLEAN_RETAIL_DIR))
        print("CLEANING COMPLETED SUCCESSFULLY!")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
