
from pyspark.sql import SparkSession
from pyspark.sql.functions import col

spark = (
    SparkSession.builder
    .appName("RefundTransactionLinkAudit")
    .master("local[2]")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

df = spark.read.parquet("data/processed/retail_clean")

payments = (
    df.filter(col("Event Type") == "Payment")
    .select("Transaction ID")
    .distinct()
)

refunds = (
    df.filter(col("Event Type") == "Refund")
    .select("Transaction ID")
    .distinct()
)

print("\n===== TRANSACTION LINK AUDIT =====")

print("Unique payment transaction IDs:", payments.count())
print("Unique refund transaction IDs:", refunds.count())

matched = payments.join(
    refunds,
    on="Transaction ID",
    how="inner"
)

print("IDs present in BOTH Payment and Refund:", matched.count())

print("\nSample matched transaction IDs:")
matched.show(10, truncate=False)

print("\nREFUND LINK AUDIT COMPLETED!")

spark.stop()
