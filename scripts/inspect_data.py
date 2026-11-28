from pyspark.sql import SparkSession

spark = (
    SparkSession.builder
    .appName("EcommerceDataInspection")
    .master("local[2]")
    .config("spark.driver.memory", "4g")
    .config("spark.sql.shuffle.partitions", "8")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

file_path = "data/raw/extracted/product_buy.parquet"

df = spark.read.parquet(file_path)

print("\n========== DATA SCHEMA ==========")
df.printSchema()

print("\n========== FIRST 5 RECORDS ==========")
df.show(5, truncate=False)

print("\n========== COLUMN NAMES ==========")
print(df.columns)

spark.stop()