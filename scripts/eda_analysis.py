"""Generate Power BI-ready retail performance aggregates from cleaned data."""

from pyspark.sql import DataFrame
from pyspark.sql.functions import col, count, round, sum

from project_config import (
    ANALYTICS_DIR,
    CLEAN_RETAIL_DIR,
    create_spark_session,
    require_columns,
    require_path,
)


EDA_REQUIRED_COLUMNS = (
    "Year",
    "Month",
    "Event Type",
    "Net Sales",
    "Gross Profit",
    "Location",
    "Category",
    "Qty",
)


def build_aggregates(dataframe: DataFrame) -> dict[str, DataFrame]:
    """Build the four dashboard source tables at their intended reporting grain."""
    require_columns(dataframe.columns, EDA_REQUIRED_COLUMNS, "Cleaned retail dataset")

    monthly = (
        dataframe.groupBy("Year", "Month", "Event Type")
        .agg(
            round(sum("Net Sales"), 2).alias("Net_Revenue"),
            round(sum("Gross Profit"), 2).alias("Gross_Profit"),
            count("*").alias("Record_Count"),
        )
        .orderBy("Year", "Month", "Event Type")
    )
    store = (
        dataframe.groupBy("Location")
        .agg(
            round(sum("Net Sales"), 2).alias("Net_Revenue"),
            round(sum("Gross Profit"), 2).alias("Gross_Profit"),
            count("*").alias("Total_Records"),
        )
        .orderBy(col("Net_Revenue").desc())
    )
    category = (
        dataframe.groupBy("Category")
        .agg(
            round(sum("Net Sales"), 2).alias("Net_Revenue"),
            round(sum("Gross Profit"), 2).alias("Gross_Profit"),
            sum("Qty").alias("Units_Sold"),
            count("*").alias("Total_Records"),
        )
        .orderBy(col("Net_Revenue").desc())
    )
    refunds = (
        dataframe.filter(col("Event Type") == "Refund")
        .groupBy("Category", "Location")
        .agg(
            count("*").alias("Refund_Records"),
            round(sum("Net Sales"), 2).alias("Refund_Value"),
        )
        .orderBy(col("Refund_Records").desc())
    )
    return {
        "monthly_performance": monthly,
        "store_performance": store,
        "category_performance": category,
        "refund_analysis": refunds,
    }


def main() -> None:
    require_path(CLEAN_RETAIL_DIR, "Cleaned retail dataset")
    spark = create_spark_session("RetailEDA")
    try:
        retail_df = spark.read.parquet(str(CLEAN_RETAIL_DIR))
        aggregates = build_aggregates(retail_df)

        for name, result in aggregates.items():
            output_path = ANALYTICS_DIR / name
            print(f"Writing {name} to: {output_path}")
            result.coalesce(1).write.mode("overwrite").option("header", True).csv(
                str(output_path)
            )
        print("EDA ANALYSIS COMPLETED SUCCESSFULLY!")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
