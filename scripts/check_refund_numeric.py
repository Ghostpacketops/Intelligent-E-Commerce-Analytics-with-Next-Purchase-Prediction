
from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col, min, max, avg, count
)

spark = (
    SparkSession.builder
    .appName("RefundNumericCheck")
    .master("local[2]")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

df = spark.read.parquet(
    "data/processed/refund_prediction"
)

print("\n===== NUMERIC FEATURE COMPARISON =====")

df.groupBy("Refund_Label").agg(
    count("*").alias("Records"),
    min("Qty").alias("Min_Qty"),
    max("Qty").alias("Max_Qty"),
    avg("Qty").alias("Avg_Qty"),
    min("Unit Price").alias("Min_Unit_Price"),
    max("Unit Price").alias("Max_Unit_Price"),
    avg("Unit Price").alias("Avg_Unit_Price"),
    avg("Has_Customer_ID").alias("Customer_ID_Rate")
).show(truncate=False)

print("\n===== REFUND RATE BY CATEGORY =====")

df.groupBy("Category").agg(
    count("*").alias("Records"),
    avg("Refund_Label").alias("Refund_Rate")
).orderBy(
    col("Refund_Rate").desc()
).show(20, truncate=False)

print("\nNUMERIC CHECK COMPLETED!")

spark.stop()
