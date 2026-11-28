"""Build a leakage-aware, daily feature table for sales forecasting."""

from pyspark.sql import DataFrame
from pyspark.sql.functions import (
    avg,
    col,
    dayofmonth,
    dayofweek,
    explode,
    lag,
    max,
    min,
    month,
    sequence,
    sum,
    when,
    year,
)
from pyspark.sql.window import Window

from project_config import (
    CLEAN_RETAIL_DIR,
    FORECASTING_DIR,
    create_spark_session,
    require_columns,
    require_path,
)


def build_forecasting_features(dataframe: DataFrame) -> DataFrame:
    """Create a continuous daily series with lag and rolling-history features."""
    require_columns(dataframe.columns, ("Date", "Net Sales"), "Cleaned retail dataset")
    daily = dataframe.groupBy("Date").agg(sum("Net Sales").alias("Daily_Net_Sales"))
    bounds = daily.agg(min("Date").alias("start"), max("Date").alias("end")).first()
    if bounds["start"] is None or bounds["end"] is None:
        raise ValueError("Cannot build forecast features from an empty daily sales series.")

    calendar = dataframe.sparkSession.createDataFrame(
        [(bounds["start"], bounds["end"])], ["start_date", "end_date"]
    ).select(explode(sequence("start_date", "end_date")).alias("Date"))
    daily = calendar.join(daily, "Date", "left").fillna({"Daily_Net_Sales": 0.0})

    daily = (
        daily.withColumn("Year", year("Date"))
        .withColumn("Month", month("Date"))
        .withColumn("Day", dayofmonth("Date"))
        .withColumn("DayOfWeek", dayofweek("Date"))
        .withColumn("IsWeekend", when(col("DayOfWeek").isin(1, 7), 1).otherwise(0))
    )

    date_window = Window.orderBy("Date")
    daily = (
        daily.withColumn("Lag_1", lag("Daily_Net_Sales", 1).over(date_window))
        .withColumn("Lag_7", lag("Daily_Net_Sales", 7).over(date_window))
        .withColumn("Lag_14", lag("Daily_Net_Sales", 14).over(date_window))
        .withColumn("Lag_28", lag("Daily_Net_Sales", 28).over(date_window))
        .withColumn(
            "Rolling_Mean_7",
            avg("Daily_Net_Sales").over(date_window.rowsBetween(-7, -1)),
        )
        .withColumn(
            "Rolling_Mean_28",
            avg("Daily_Net_Sales").over(date_window.rowsBetween(-28, -1)),
        )
    )

    history_columns = (
        "Lag_1",
        "Lag_7",
        "Lag_14",
        "Lag_28",
        "Rolling_Mean_7",
        "Rolling_Mean_28",
    )
    return daily.dropna(subset=history_columns).orderBy("Date")


def main() -> None:
    require_path(CLEAN_RETAIL_DIR, "Cleaned retail dataset")
    spark = create_spark_session("RetailSalesForecasting")
    try:
        retail_df = spark.read.parquet(str(CLEAN_RETAIL_DIR))
        forecast_df = build_forecasting_features(retail_df)
        print("Usable forecasting records:", forecast_df.count())
        forecast_df.agg(min("Date").alias("Start_Date"), max("Date").alias("End_Date")).show()

        print(f"Writing forecasting features to: {FORECASTING_DIR}")
        forecast_df.coalesce(1).write.mode("overwrite").option("header", True).csv(
            str(FORECASTING_DIR)
        )
        print("FORECASTING DATA PREPARATION COMPLETED!")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
