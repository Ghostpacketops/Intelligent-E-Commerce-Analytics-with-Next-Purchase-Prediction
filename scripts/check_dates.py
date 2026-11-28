
from pyspark.sql import SparkSession
from pyspark.sql.functions import min, max

spark = (
    SparkSession.builder
    .appName("DatasetDateValidation")
    .master("local[2]")
    .config("spark.driver.memory", "4g")
    .config("spark.sql.shuffle.partitions", "8")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

base_path = "data/raw/extracted/"

files = [
    "add_to_cart.parquet",
    "page_visit.parquet",
    "product_buy.parquet",
    "remove_from_cart.parquet",
    "search_query.parquet"
]

for file in files:
    print(f"\n========== {file} ==========")

    df = spark.read.parquet(base_path + file)

    if "timestamp" in df.columns:
        result = df.select(
            min("timestamp").alias("start_date"),
            max("timestamp").alias("end_date")
        )

        result.show(truncate=False)
    else:
        print("No timestamp column found")

spark.stop()
