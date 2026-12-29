from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import BinaryClassificationEvaluator, MulticlassClassificationEvaluator

# 1. Stratified-like train/test split (80/20)
train_df, test_df = df_ready.randomSplit([0.8, 0.2], seed=42)

# 2. Compute class weights to handle ~0.17% fraud imbalance
total_train = train_df.count()
fraud_train = train_df.filter(F.col("Class") == 1).count()
legit_train = total_train - fraud_train

weight_fraud = total_train / (2.0 * fraud_train)
weight_legit = total_train / (2.0 * legit_train)

train_weighted = train_df.withColumn(
    "classWeight",
    F.when(F.col("Class") == 1, weight_fraud).otherwise(weight_legit)
)

# 3. Train Logistic Regression
lr = LogisticRegression(
    featuresCol="features",
    labelCol="Class",
    weightCol="classWeight",
    maxIter=50,
    regParam=0.01
)
lr_model = lr.fit(train_weighted)

# 4. Predict & Evaluate
predictions = lr_model.transform(test_df)

roc_eval = BinaryClassificationEvaluator(labelCol="Class", metricName="areaUnderROC")
pr_auc_eval = BinaryClassificationEvaluator(labelCol="Class", metricName="areaUnderPR")

# Precision & Recall for positive class (Class = 1)
tp = predictions.filter("Class = 1 AND prediction = 1").count()
fp = predictions.filter("Class = 0 AND prediction = 1").count()
fn = predictions.filter("Class = 1 AND prediction = 0").count()

precision_lr = tp / (tp + fp) if (tp + fp) > 0 else 0.0
recall_lr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
roc_auc_lr = roc_eval.evaluate(predictions)
pr_auc_lr = pr_auc_eval.evaluate(predictions)

print("=== Logistic Regression (Class-Weighted) ===")
print(f"Precision: {precision_lr:.4f}")
print(f"Recall:    {recall_lr:.4f}")
print(f"ROC-AUC:   {roc_auc_lr:.4f}")
print(f"PR-AUC:    {pr_auc_lr:.4f}")

# Save scored test set as a Delta table for the Databricks Dashboard
predictions.select("Time", "Amount", "Hour", "Class", "prediction").write.mode("overwrite").saveAsTable("workspace.default.fraud_predictions")