
from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col, abs, round, when, count, sum
)

spark = (
    SparkSession.builder
    .appName("RetailFinancialValidation")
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

df = (
    spark.read
    .option("header", True)
    .option("inferSchema", False)
    .csv(path)
)

numeric_cols = [
    "Qty", "Unit Price", "Gross Sales",
    "Discounts", "Net Sales", "Tax",
    "Total Collected", "Unit Cost", "Gross Profit"
]

for c in numeric_cols:
    df = df.withColumn(c, col(c).cast("double"))

checks = [
    (
        "Gross Sales",
        col("Qty") * col("Unit Price"),
        col("Gross Sales")
    ),
    (
        "Net Sales",
        col("Gross Sales") + col("Discounts"),
        col("Net Sales")
    ),
    (
        "Total Collected",
        col("Net Sales") + col("Tax"),
        col("Total Collected")
    ),
    (
        "Gross Profit",
        col("Net Sales") - (col("Unit Cost") * col("Qty")),
        col("Gross Profit")
    )
]

print("\n========== FINANCIAL VALIDATION ==========")

for name, expected, actual in checks:

    invalid = df.filter(
        expected.isNotNull()
        & actual.isNotNull()
        & (abs(round(expected - actual, 2)) > 0.01)
    )

    print(name, "mismatch count:", invalid.count())

print("\n========== EVENT TYPE SALES ==========")

df.groupBy("Event Type").agg(
    count("*").alias("rows"),
    round(sum("Net Sales"), 2).alias("net_sales")
).show(truncate=False)

spark.stop()
