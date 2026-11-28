
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, min, max, avg, count

spark = (
    SparkSession.builder
    .appName("RefundFeatureAudit")
    .master("local[2]")
    .config("spark.driver.memory", "4g")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

df = spark.read.parquet("data/processed/refund_prediction")

print("\n===== REFUND FEATURE AUDIT =====")

print("\n1. Target distribution:")
df.groupBy("Refund_Label").count().show()

print("\n2. Numeric feature comparison:")
df.groupBy("Refund_Label").agg(
    count("*").alias("Records"),
    min("Qty").alias("Min_Qty"),
    max("Qty").alias("Max_Qty"),
    avg("Qty").alias("Avg_Qty"),
    min("Unit Price").alias("Min_Price"),
    max("Unit Price").alias("Max_Price"),
    avg("Unit Price").alias("Avg_Price")
).show(truncate=False)

categorical_features = [
    "Category",
    "Price Point Name",
    "Payment Method",
    "Device Name"
]

for feature in categorical_features:
    print(f"\n3. {feature} distribution by target:")
    df.groupBy(feature, "Refund_Label") \
      .count() \
      .orderBy(feature, "Refund_Label") \
      .show(30, truncate=False)

print("\nAUDIT COMPLETED!")

spark.stop()
