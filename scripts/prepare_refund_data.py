"""Prepare the exploratory refund-event dataset without signed-value leakage."""

from pyspark.sql import DataFrame
from pyspark.sql.functions import col, dayofweek, month, to_date, when, year

from project_config import (
    CLEAN_RETAIL_DIR,
    REFUND_AUDIT_FEATURES,
    REFUND_CATEGORICAL_FEATURES,
    REFUND_DATA_DIR,
    REFUND_MODEL_FEATURES,
    create_spark_session,
    require_columns,
    require_path,
)


REFUND_PREPARATION_REQUIRED_COLUMNS = (
    "Date",
    "Event Type",
    "Qty",
    "Unit Price",
    "Customer ID",
    *REFUND_CATEGORICAL_FEATURES,
    "Hour",
)


def prepare_refund_dataset(dataframe: DataFrame) -> DataFrame:
    """Create a labelled event table using only configured non-financial features."""
    require_columns(
        dataframe.columns, REFUND_PREPARATION_REQUIRED_COLUMNS, "Cleaned retail dataset"
    )
    prepared = dataframe.withColumn(
        "Refund_Label", when(col("Event Type") == "Refund", 1).otherwise(0)
    )
    prepared = (
        prepared.withColumn("Date", to_date(col("Date")))
        .withColumn("Year", year(col("Date")))
        .withColumn("Month", month(col("Date")))
        .withColumn("DayOfWeek", dayofweek(col("Date")))
        .withColumn("Hour", col("Hour").cast("integer"))
        .withColumn("Has_Customer_ID", when(col("Customer ID").isNotNull(), 1).otherwise(0))
    )
    selected_features = (*REFUND_MODEL_FEATURES, *REFUND_AUDIT_FEATURES)
    return prepared.select("Date", *selected_features, "Refund_Label").dropna(
        subset=("Category", "Qty", "Unit Price", "Location")
    )


def main() -> None:
    require_path(CLEAN_RETAIL_DIR, "Cleaned retail dataset")
    spark = create_spark_session("RefundPredictionDataPreparation")
    try:
        prepared = prepare_refund_dataset(spark.read.parquet(str(CLEAN_RETAIL_DIR)))
        print("\n===== REFUND DATASET SUMMARY =====")
        print("Total records:", prepared.count())
        prepared.groupBy("Refund_Label").count().show()
        print(f"Saving refund feature data to: {REFUND_DATA_DIR}")
        prepared.write.mode("overwrite").parquet(str(REFUND_DATA_DIR))
        print("REFUND DATA PREPARATION COMPLETED!")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
