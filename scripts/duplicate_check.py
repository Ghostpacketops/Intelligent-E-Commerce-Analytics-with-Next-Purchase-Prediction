
from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col, count, countDistinct, desc
)

spark = (
    SparkSession.builder
    .appName("RetailDuplicateAnalysis")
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

total_rows = df.count()
unique_transactions = df.select(
    countDistinct("Transaction ID")
).first()[0]

unique_rows = df.dropDuplicates().count()

print("\n========== DUPLICATE ANALYSIS ==========")
print("Total rows:", total_rows)
print("Exact duplicate rows:", total_rows - unique_rows)
print("Unique transaction IDs:", unique_transactions)

print("\n========== MULTIPLE ITEMS PER TRANSACTION ==========")

df.groupBy("Transaction ID").count() \
    .filter(col("count") > 1) \
    .orderBy(desc("count")) \
    .show(10, truncate=False)

spark.stop()
