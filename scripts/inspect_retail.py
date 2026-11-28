
from pyspark.sql import SparkSession

spark = (
    SparkSession.builder
    .appName("RetailPOSInspection")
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
    .option("inferSchema", True)
    .csv(path)
)

print("\n========== SCHEMA ==========")
df.printSchema()

print("\n========== SAMPLE RECORDS ==========")
df.show(5, truncate=False)

print("\n========== TOTAL ROWS ==========")
print(df.count())

spark.stop()
