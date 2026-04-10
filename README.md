# Loan Approval Prediction using PySpark

##  Project Overview

This project builds a machine learning pipeline using PySpark to predict loan approval status based on applicant data. The model is trained on structured CSV data and uses Logistic Regression to classify whether a loan will be approved or not.

The pipeline includes data preprocessing, handling missing values, feature encoding, model training, and evaluation.

---

##  Dataset Information

The project uses two CSV files:

###  train_loan.csv
Contains training data with the target variable `Loan_Status`.

###  test_loan.csv
Contains unseen data used for final predictions.

---

##  Key Features in Dataset

The model is trained using the following features:

###  Applicant Information
- `Gender` – Male / Female / Unknown
- `Married` – Yes / No
- `Dependents` – Number of dependents
- `Education` – Graduate / Not Graduate
- `Self_Employed` – Yes / No

###  Financial Information
- `ApplicantIncome`
- `CoapplicantIncome`
- `LoanAmount`
- `Loan_Amount_Term`
- `Credit_History`

###  Property Information
- `Property_Area` – Urban / Semiurban / Rural

###  Target Variable
- `Loan_Status` – Approved (Y) / Not Approved (N)

---

##  Data Preprocessing

- Removed `Loan_ID` column (not useful for prediction)
- Filled missing values:
  - Gender → "Unknown"
  - Married → "No"
  - Dependents → "0"
  - Self_Employed → "No"
  - LoanAmount → 0
  - Loan_Amount_Term → 360
  - Credit_History → 0
- Converted categorical variables using:
  - StringIndexer
  - OneHotEncoder

---

##  Machine Learning Pipeline

The project uses a Spark ML Pipeline consisting of:

1. String Indexing (categorical encoding)
2. One-Hot Encoding
3. Feature Assembly using VectorAssembler
4. Logistic Regression Model

---

## Model Evaluation

- Metric Used: **Area Under ROC Curve (AUC)**
- Evaluator: `BinaryClassificationEvaluator`

The model performance is measured on validation data split from training set.

---

## How to Run

```bash
python Loan_Prediction_PySpark.py