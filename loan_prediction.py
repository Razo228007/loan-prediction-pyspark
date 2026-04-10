"""
------------------------------------------------------------
 Script Name:        Loan_Prediction_PySpark.py

 Description:        This script builds a machine learning
                     pipeline for predicting loan approval
                     status using PySpark MLlib. It loads
                     training and test datasets, performs
                     data cleaning, encodes categorical
                     variables, assembles features, and
                     trains a Logistic Regression model.
                     The model is evaluated using AUC
                     (Area Under ROC Curve), and predictions
                     are generated for both validation and
                     test datasets.

 Author:             Razmik Bazeyan
 Created On:         10.04.2026
 Last Modified:      10.04.2026

 Version:            1.0
 Python Version:     3.x

 Usage:
     python Loan_Prediction_PySpark.py

 Dependencies:
     - pyspark

 Notes:
     - train_loan.csv and test_loan.csv must be in the same directory as the script
     - Missing values are filled with predefined default values
     - Loan_ID column is removed before model training
     - Target variable is Loan_Status
     - Model uses Logistic Regression with a Spark ML Pipeline
------------------------------------------------------------
"""
from pyspark.sql import SparkSession
from pyspark.ml.feature import VectorAssembler, StringIndexer, OneHotEncoder
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml import Pipeline

spark = SparkSession.builder \
    .appName("Loan Prediction") \
    .getOrCreate()


train_df = spark.read.csv("train_loan.csv", header=True, inferSchema=True)
test_df = spark.read.csv("test_loan.csv", header=True, inferSchema=True)

train_df = train_df.drop("Loan_ID")
test_df = test_df.drop("Loan_ID")


fill_values = {
    "Gender": "Unknown",
    "Married": "No",
    "Dependents": "0",
    "Self_Employed": "No",
    "LoanAmount": 0,
    "Loan_Amount_Term": 360,
    "Credit_History": 0}

train_df = train_df.fillna(fill_values)
test_df = test_df.fillna(fill_values)

label_indexer = StringIndexer(
    inputCol="Loan_Status",
    outputCol="label")

train_df = label_indexer.fit(train_df).transform(train_df)


train_data, val_data = train_df.randomSplit([0.8, 0.2], seed=42)

categorical_cols = [
    "Gender", "Married", "Dependents",
    "Education", "Self_Employed", "Property_Area"]

indexers = [
    StringIndexer(inputCol=c, outputCol=c + "_index", handleInvalid="keep")
    for c in categorical_cols]

encoders = [
    OneHotEncoder(inputCol=c + "_index", outputCol=c + "_vec")
    for c in categorical_cols]


numerical_cols = [
    "ApplicantIncome",
    "CoapplicantIncome",
    "LoanAmount",
    "Loan_Amount_Term",
    "Credit_History"
]


feature_cols = [c + "_vec" for c in categorical_cols] + numerical_cols

assembler = VectorAssembler(
    inputCols=feature_cols,
    outputCol="features"
)


lr = LogisticRegression(featuresCol="features", labelCol="label")

pipeline = Pipeline(stages=[
    *indexers,
    *encoders,
    assembler,
    lr])


model = pipeline.fit(train_data)


val_predictions = model.transform(val_data)

val_predictions.select("label", "prediction", "probability").show(10)

evaluator = BinaryClassificationEvaluator(
    labelCol="label",
    metricName="areaUnderROC")

auc = evaluator.evaluate(val_predictions)
print("AUC =", auc)
test_predictions = model.transform(test_df)
test_predictions.select("prediction", "probability").show(10)