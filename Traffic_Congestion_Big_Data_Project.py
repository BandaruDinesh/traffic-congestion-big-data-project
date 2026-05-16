# Databricks notebook source
# MAGIC %md
# MAGIC # Real-Time Traffic Congestion Prediction Using Big Data Analytics
# MAGIC
# MAGIC This project implements an end-to-end big data pipeline using Apache Spark in Databricks 
# MAGIC to analyze traffic patterns and predict congestion using NYC Taxi data.
# MAGIC
# MAGIC The pipeline follows a Lakehouse architecture with Bronze, Silver, and Gold layers, 
# MAGIC and includes data processing, analytics, visualization, and machine learning.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Data Ingestion
# MAGIC
# MAGIC In this step, the NYC Taxi dataset is loaded from the Unity Catalog volume into a Spark DataFrame. 
# MAGIC This represents the data ingestion phase of the pipeline.

# COMMAND ----------

df = spark.read.parquet("/Volumes/workspace/default/traffic_data/yellow_tripdata_2024-01.parquet")

display(df)
df.printSchema()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Bronze Layer (Raw Data)
# MAGIC
# MAGIC In this step, we ingest the NYC Taxi dataset and store it in Delta format 
# MAGIC without any transformation. This represents the raw data layer in the 
# MAGIC lakehouse architecture.

# COMMAND ----------

df.write.format("delta") \
  .mode("overwrite") \
  .save("/Volumes/workspace/default/traffic_data/bronze")

# COMMAND ----------

df_bronze = spark.read.format("delta") \
  .load("/Volumes/workspace/default/traffic_data/bronze")

display(df_bronze)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Silver Layer (Cleaned Data + Feature Engineering)
# MAGIC
# MAGIC In this step, raw taxi trip data is cleaned by removing missing values and invalid records. 
# MAGIC New features such as pickup hour, pickup day, and trip duration are created for traffic 
# MAGIC congestion analysis and machine learning.

# COMMAND ----------

df_silver = df_bronze.select(
    "tpep_pickup_datetime",
    "tpep_dropoff_datetime",
    "PULocationID",
    "DOLocationID",
    "trip_distance",
    "fare_amount",
    "total_amount"
).dropna()

df_silver = df_silver.filter(
    (df_silver.trip_distance > 0) &
    (df_silver.fare_amount > 0)
)

# COMMAND ----------

from pyspark.sql.functions import hour, dayofweek, unix_timestamp, col

df_silver = df_silver.withColumn("pickup_hour", hour("tpep_pickup_datetime")) \
    .withColumn("pickup_day", dayofweek("tpep_pickup_datetime")) \
    .withColumn(
        "trip_duration_minutes",
        (unix_timestamp("tpep_dropoff_datetime") - unix_timestamp("tpep_pickup_datetime")) / 60
    )

df_silver = df_silver.filter(
    (col("trip_duration_minutes") > 0) &
    (col("trip_duration_minutes") < 180)
)

# COMMAND ----------

df_silver.write.format("delta") \
    .mode("overwrite") \
    .save("/Volumes/workspace/default/traffic_data/silver")

# COMMAND ----------

df_silver_read = spark.read.format("delta") \
    .load("/Volumes/workspace/default/traffic_data/silver")

display(df_silver_read)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Gold Layer (Aggregated Data for Analytics)
# MAGIC
# MAGIC In this step, cleaned data is aggregated to generate insights such as trip counts, 
# MAGIC average trip duration, and average trip distance by pickup hour and pickup location. 
# MAGIC This layer is used for analytics and reporting.

# COMMAND ----------

from pyspark.sql.functions import avg, count

df_gold = df_silver.groupBy("pickup_hour", "PULocationID") \
    .agg(
        count("*").alias("trip_count"),
        avg("trip_duration_minutes").alias("avg_trip_duration"),
        avg("trip_distance").alias("avg_trip_distance")
    )

# COMMAND ----------

df_gold.write.format("delta") \
    .mode("overwrite") \
    .save("/Volumes/workspace/default/traffic_data/gold")

# COMMAND ----------

df_gold_read = spark.read.format("delta") \
    .load("/Volumes/workspace/default/traffic_data/gold")

display(df_gold_read)

# COMMAND ----------

df_gold.createOrReplaceTempView("traffic_gold")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Spark SQL Query Layer
# MAGIC
# MAGIC In this step, Spark SQL is used to analyze the aggregated data and generate insights 
# MAGIC such as busiest hours, high congestion locations, and traffic patterns.

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT pickup_hour, SUM(trip_count) AS total_trips
# MAGIC FROM traffic_gold
# MAGIC GROUP BY pickup_hour
# MAGIC ORDER BY total_trips DESC

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT PULocationID, AVG(avg_trip_duration) AS avg_duration
# MAGIC FROM traffic_gold
# MAGIC GROUP BY PULocationID
# MAGIC ORDER BY avg_duration DESC
# MAGIC LIMIT 10

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT pickup_hour,
# MAGIC        AVG(avg_trip_distance) AS avg_distance,
# MAGIC        AVG(avg_trip_duration) AS avg_duration
# MAGIC FROM traffic_gold
# MAGIC GROUP BY pickup_hour
# MAGIC ORDER BY pickup_hour

# COMMAND ----------

# MAGIC %md
# MAGIC ## Data Visualization
# MAGIC
# MAGIC In this step, visualizations are created to better understand traffic patterns. 
# MAGIC Charts such as bar graphs and line charts are used to represent trip counts 
# MAGIC and congestion trends.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Machine Learning Model (Traffic Congestion Prediction)
# MAGIC
# MAGIC In this step, a machine learning model is built to predict trip duration, 
# MAGIC which represents traffic congestion. Random Forest Regression is used, 
# MAGIC and performance is evaluated using RMSE and MAE.

# COMMAND ----------

from pyspark.ml.feature import VectorAssembler

df_ml = df_silver.select(
    "pickup_hour",
    "pickup_day",
    "PULocationID",
    "DOLocationID",
    "trip_distance",
    "trip_duration_minutes"
).dropna()

assembler = VectorAssembler(
    inputCols=["pickup_hour", "pickup_day", "PULocationID", "DOLocationID", "trip_distance"],
    outputCol="features"
)

data = assembler.transform(df_ml).select("features", "trip_duration_minutes")

# COMMAND ----------

train, test = data.randomSplit([0.8, 0.2], seed=42)

# COMMAND ----------

from pyspark.ml.regression import RandomForestRegressor

rf = RandomForestRegressor(
    featuresCol="features",
    labelCol="trip_duration_minutes"
)

model = rf.fit(train)

# COMMAND ----------

predictions = model.transform(test)

display(predictions)

# COMMAND ----------

from pyspark.ml.evaluation import RegressionEvaluator

evaluator_rmse = RegressionEvaluator(
    labelCol="trip_duration_minutes",
    predictionCol="prediction",
    metricName="rmse"
)

evaluator_mae = RegressionEvaluator(
    labelCol="trip_duration_minutes",
    predictionCol="prediction",
    metricName="mae"
)

rmse = evaluator_rmse.evaluate(predictions)
mae = evaluator_mae.evaluate(predictions)

print("RMSE:", rmse)
print("MAE:", mae)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Conclusion
# MAGIC
# MAGIC This project successfully demonstrates an end-to-end big data pipeline using Apache Spark. 
# MAGIC The implementation of a Lakehouse architecture with Bronze, Silver, and Gold layers 
# MAGIC ensures scalable and efficient data processing.
# MAGIC
# MAGIC The integration of SQL analytics, visualization, and machine learning provides 
# MAGIC meaningful insights into traffic congestion patterns. The project meets all 
# MAGIC course requirements and reflects real-world big data applications.