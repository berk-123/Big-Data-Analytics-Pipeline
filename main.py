from pyspark.sql import SparkSession

spark = SparkSession.builder \
    .appName("BigData_AlgorithmicTrading") \
    .config("spark.sql.warehouse.dir", "target/spark-warehouse") \
    .enableHiveSupport() \
    .getOrCreate()


print("Loading data into the system (Data Ingestion)...")

try:

    df = spark.read.csv("*.csv", header=True, inferSchema=True)


    df.createOrReplaceTempView("stock_market_data")

    print("\n--- INGESTION AND HIVE SETUP SUCCESSFUL ---")
    print(f"Total Number of Rows Processed Across All Companies: {df.count()}")

    print("\n--- HIVE TABLE SCHEMA (Schema Definition) ---")
    df.printSchema()

    print("\n--- FIRST 10 ROWS OF THE DATASET ---")
    df.show(10)

except Exception as e:
    print(f"An error occurred during execution: {e}")

spark.stop()


from pyspark.sql import SparkSession
from pyspark.sql.functions import col, round, to_date


spark = SparkSession.builder \
    .appName("Task3_DataWrangling") \
    .getOrCreate()

print("--- 1. READING RAW DATA (Ingestion) ---")
raw_df = spark.read.csv("*.csv", header=True, inferSchema=True)
print(f"Row count BEFORE cleaning: {raw_df.count()}")

print("\n--- 2. DATA WRANGLING & TRANSFORMATIONS ---")


df_date = raw_df.withColumn("Actual_Date", to_date(col("Date"), "dd-MM-yyyy"))


cleaned_df = df_date.dropna(subset=["Actual_Date", "Open", "Close", "Volume"])
cleaned_df = cleaned_df.filter((col("Open") > 0.0) & (col("Volume") > 0))


transformed_df = cleaned_df.withColumn(
    "Volatility_Pct",
    round(((col("High") - col("Low")) / col("Open")) * 100, 2)
)

print(f"Row count AFTER cleaning (Valid rows): {transformed_df.count()}")

print("\n--- FIRST 5 ROWS AND NEW SCHEMA OF TRANSFORMED DATA ---")
transformed_df.select("Actual_Date", "Open", "High", "Low", "Volatility_Pct").show(5)
transformed_df.printSchema()

spark.stop()

from pyspark.sql import SparkSession
from pyspark.sql.functions import col, round, to_date


spark = SparkSession.builder \
    .appName("Task3_HiveQL_Analysis") \
    .config("spark.sql.warehouse.dir", "target/spark-warehouse") \
    .enableHiveSupport() \
    .getOrCreate()

print("--- 1. PREPARING CLEAN DATA ---")
raw_df = spark.read.csv("*.csv", header=True, inferSchema=True)
df_date = raw_df.withColumn("Actual_Date", to_date(col("Date"), "dd-MM-yyyy"))
cleaned_df = df_date.dropna(subset=["Actual_Date", "Open", "Close", "Volume"])
cleaned_df = cleaned_df.filter((col("Open") > 0.0) & (col("Volume") > 0))
transformed_df = cleaned_df.withColumn("Volatility_Pct", round(((col("High") - col("Low")) / col("Open")) * 100, 2))

print("\n--- 2. REGISTERING HIVE TEMPORARY VIEW ---")

transformed_df.createOrReplaceTempView("market_data_hive")
print("Table 'market_data_hive' created successfully.")

print("\n--- 3. HIVEQL QUERY 1: Exploratory Analysis (Top 5 Most Volatile Days) ---")

query_volatility = """
                   SELECT Actual_Date, Open, High, Low, Volatility_Pct, Volume
                   FROM market_data_hive
                   ORDER BY Volatility_Pct DESC
                       LIMIT 5 \
                   """
spark.sql(query_volatility).show()

print("\n--- 4. HIVEQL QUERY 2: Summary Statistics (Yearly Averages) ---")

query_summary = """
                SELECT
                    YEAR(Actual_Date) as Trading_Year,
                    COUNT(*) as Total_Trading_Days,
                    ROUND(AVG(Volume), 0) as Avg_Daily_Volume,
                    ROUND(AVG(Volatility_Pct), 2) as Avg_Volatility
                FROM market_data_hive
                GROUP BY YEAR(Actual_Date)
                ORDER BY Avg_Daily_Volume DESC
                    LIMIT 5 \
                """
spark.sql(query_summary).show()

spark.stop()


from pyspark.sql import SparkSession
from pyspark.sql.functions import col, when
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split


spark = SparkSession.builder.appName("Task4_ML_Algorithm").getOrCreate()
print("--- 1. READING DATA WITH SPARK ---")
df = spark.read.csv("*.csv", header=True, inferSchema=True)
df = df.filter((col("Open") > 0.0) & (col("Volume") > 0))


df = df.withColumn("Target", when(col("Close") > col("Open"), 1).otherwise(0))


print("--- 2. PREPARING DATA FOR PYTHON SCIKIT-LEARN ---")
pdf = df.select("Open", "High", "Low", "Volume", "Target").toPandas()

# Features (X) and Target to predict (y)
X = pdf[["Open", "High", "Low", "Volume"]]
y = pdf["Target"]

# Splitting data into 80% Training and 20% Testing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"Training Data: {len(X_train)} rows | Test Data: {len(X_test)} rows")


print("--- 3. TRAINING RANDOM FOREST ALGORITHM ---")
# Building a forest with 100 trees (n_estimators=100)
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)

print("\n✓ MODEL SUCCESSFULLY SELECTED AND TRAINED! (Random Forest Classifier)")

spark.stop()


from pyspark.sql import SparkSession
from pyspark.sql.functions import col, when
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score


spark = SparkSession.builder.appName("Task4_ML_Evaluation").getOrCreate()
print("--- 1. READING DATA WITH SPARK ---")
df = spark.read.csv("*.csv", header=True, inferSchema=True)
df = df.filter((col("Open") > 0.0) & (col("Volume") > 0))


df = df.withColumn("Target", when(col("Close") > col("Open"), 1).otherwise(0))


print("--- 2. PREPARING DATA & SPLITTING ---")
pdf = df.select("Open", "High", "Low", "Volume", "Target").toPandas()
X = pdf[["Open", "High", "Low", "Volume"]]
y = pdf["Target"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


print("--- 3. TRAINING RANDOM FOREST ALGORITHM ---")
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)


print("\n--- 4. EVALUATING MODEL PERFORMANCE ON TEST DATA ---")
y_pred = rf_model.predict(X_test)
y_prob = rf_model.predict_proba(X_test)[:, 1] # Probability for ROC AUC


accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_prob)

print("=========================================")
print("      CLASSIFICATION METRICS REPORT      ")
print("=========================================")
print(f"Accuracy             : {accuracy:.4f}")
print(f"Precision            : {precision:.4f}")
print(f"Recall               : {recall:.4f}")
print(f"F1-Score             : {f1:.4f}")
print(f"ROC AUC Score        : {roc_auc:.4f}")
print("=========================================")

spark.stop()


from pyspark.sql import SparkSession
from pyspark.sql.functions import col, when
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix


spark = SparkSession.builder.appName("Task4_Visualizations").getOrCreate()
print("--- 1. READING AND PREPARING DATA ---")
df = spark.read.csv("*.csv", header=True, inferSchema=True)
df = df.filter((col("Open") > 0.0) & (col("Volume") > 0))
df = df.withColumn("Target", when(col("Close") > col("Open"), 1).otherwise(0))


pdf = df.select("Open", "High", "Low", "Volume", "Target").toPandas()
X = pdf[["Open", "High", "Low", "Volume"]]
y = pdf["Target"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


print("--- 2. TRAINING RANDOM FOREST ---")
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)


print("--- 3. GENERATING VISUALIZATIONS ---")
y_pred = rf_model.predict(X_test)

# ---------------------------------------------------------
# VISUALIZATION 1: CONFUSION MATRIX
# ---------------------------------------------------------
plt.figure(figsize=(8, 6))
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Predicted DOWN (0)', 'Predicted UP (1)'],
            yticklabels=['Actual DOWN (0)', 'Actual UP (1)'])
plt.title('Confusion Matrix - Random Forest Classifier')
plt.ylabel('True Label (Actual Direction)')
plt.xlabel('Predicted Label (Model Direction)')
plt.tight_layout()
print("Showing Confusion Matrix... (Close the window to see the next plot)")
plt.show()

# ---------------------------------------------------------
# VISUALIZATION 2: FEATURE IMPORTANCE PLOT
# ---------------------------------------------------------
plt.figure(figsize=(8, 6))
feature_importances = pd.Series(rf_model.feature_importances_, index=X.columns)
feature_importances.sort_values(ascending=False).plot(kind='bar', color='teal', edgecolor='black')
plt.title('Feature Importance in Predicting Stock Direction')
plt.ylabel('Importance Score')
plt.xlabel('Financial Features')
plt.xticks(rotation=0)
plt.tight_layout()
print("Showing Feature Importance Plot... (Close the window to end the script)")
plt.show()

spark.stop()

























