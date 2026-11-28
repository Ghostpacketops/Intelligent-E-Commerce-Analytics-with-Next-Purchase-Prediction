
from pyspark.sql import SparkSession
from pyspark.sql.functions import count, min, max

spark = (
    SparkSession.builder
    .appName("VerifyCleanedRetailData")
    .master("local[2]")
    .config("spark.driver.memory", "4g")
    .config("spark.sql.shuffle.partitions", "8")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

path = "data/processed/retail_clean"

print("Reading saved Parquet dataset...")

df = spark.read.parquet(path)

print("\nTotal cleaned records:")
print(df.count())

print("\nDate range:")
df.agg(
    min("Date").alias("Start_Date"),
    max("Date").alias("End_Date")
).show()

print("\nSchema:")
df.printSchema()

print("\nCategory-wise records:")
df.groupBy("Category").count().orderBy("Category").show()

print("\nPARQUET VERIFICATION SUCCESSFUL!")

spark.stop()
