from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.ml.feature import VectorAssembler, StandardScaler

# 1. Load data (adjust path if uploaded as a table vs. Volume)
df = spark.read.csv("/Volumes/workspace/default/fraud_data/creditcard.csv", header=True, inferSchema=True)
# Alternatively, if uploaded as a table:
# df = spark.table("workspace.default.creditcard")

print(f"Total rows: {df.count():,}")
df.printSchema()

# 2. Clean data: check nulls, drop duplicates
null_counts = df.select([F.count(F.when(F.col(c).isNull(), c)).alias(c) for c in df.columns])
null_counts.show()

df_clean = df.dropDuplicates().dropna()
print(f"Rows after dedup/dropna: {df_clean.count():,}")

# Class distribution
df_clean.groupBy("Class").count().withColumn(
    "pct", F.round(F.col("count") / df_clean.count() * 100, 4)
).show()

# 3. Feature Engineering
# Time is seconds elapsed since first transaction -> derive Hour of day & log-transformed Amount
df_feat = (
    df_clean
    .withColumn("Hour", (F.col("Time") / 3600) % 24)
    .withColumn("Log_Amount", F.log1p(F.col("Amount")))
    .withColumn("Is_High_Amount", F.when(F.col("Amount") > 200, 1).otherwise(0))
)

# Feature columns: V1..V28 + engineered features
feature_cols = [f"V{i}" for i in range(1, 29)] + ["Hour", "Log_Amount", "Is_High_Amount"]

# Assemble and scale
assembler = VectorAssembler(inputCols=feature_cols, outputCol="raw_features")
scaler = StandardScaler(inputCol="raw_features", outputCol="features", withStd=True, withMean=True)

df_assembled = assembler.transform(df_feat)
scaler_model = scaler.fit(df_assembled)
df_ready = scaler_model.transform(df_assembled).select("features", "Class", "Time", "Amount", "Hour", "Log_Amount")