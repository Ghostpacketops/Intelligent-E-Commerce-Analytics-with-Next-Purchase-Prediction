from pyspark.sql.functions import min, max
from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col, to_date, count, when, trim
)

spark = (
    SparkSession.builder
    .appName("RetailDataQualityAudit")
    .master("local[2]")
    .config("spark.driver.memory", "4g")
    .config("spark.sql.shuffle.partitions", "8")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

path = (
    "data/raw/retail_2025_dataset/"
    "01_square_item_sales_detail_24mo.csv.gz"
)

# Read all columns as strings to prevent incorrect type inference
df = (
    spark.read
    .option("header", True)
    .option("inferSchema", False)
    .csv(path)
)

# Correct date conversion; preserve Time as string
df = df.withColumn(
    "Date",
    to_date(col("Date"), "yyyy-MM-dd")
)

print("\n========== TOTAL ROWS ==========")
print(df.count())

print("\n========== NULL VALUES ==========")

null_counts = df.select([
    count(
        when(
            col(c).isNull() | (trim(col(c)) == ""),
            c
        )
    ).alias(c)
    for c in df.columns
])

null_counts.show(truncate=False)

print("\n========== DATE RANGE ==========")


df.agg(
    count("*").alias("total_records"),
    min("Date").alias("start_date"),
    max("Date").alias("end_date")
).show(truncate=False)

print("\n========== EVENT TYPES ==========")
df.groupBy("Event Type").count().show(truncate=False)

print("\n========== PAYMENT METHODS ==========")
df.groupBy("Payment Method").count().show(truncate=False)

print("\n========== TOP CATEGORIES ==========")
df.groupBy("Category").count().orderBy(
    col("count").desc()
).show(15, truncate=False)

spark.stop()
