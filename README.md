# Credit Card Approval Analysis

A machine learning case study that predicts whether a credit/loan application is likely to be a **good credit decision** or a **bad credit risk** using the German Credit Risk dataset.

The project walks through the full classification workflow: data loading, exploratory data analysis, feature selection, preprocessing, model training, model comparison, final model selection, model serialization, and a basic deployment/API concept.

---

## Author

**Anas Mohammed**

---

## Project Overview

Financial institutions process many credit applications every day. Manual review can be time-consuming, inconsistent, and difficult to scale. This project demonstrates how a supervised machine learning model can assist credit teams by predicting whether a loan applicant is likely to repay successfully or become a credit risk.

The notebook uses historical credit application data to train classification models and compare their performance. The final selected model is prepared for deployment using a serialized model file and prediction function.

---

## Business Problem

The goal is to build a predictive model that can answer the following question:

> Should a loan/credit application be approved based on the applicant's financial and personal profile?

The target variable is:

| Column | Meaning |
|---|---|
| `GoodCredit` | Whether the issued loan was a good or bad decision |

Target interpretation used in the project:

| Value | Meaning |
|---|---|
| `1` | Good credit decision |
| `0` | Bad credit decision / risky credit |

---

## Repository Contents

```text
.
├── Credit Card Case Study.ipynb
├── creditRiskData.csv
└── README.md
```

| File | Description |
|---|---|
| `Credit Card Case Study.ipynb` | Main Jupyter Notebook containing the full machine learning workflow |
| `creditRiskData.csv` | Dataset used for credit risk classification |
| `README.md` | Project documentation |

---

## Dataset Summary

The dataset contains historical credit application records.

| Property | Value |
|---|---:|
| Rows | 1,000 |
| Columns | 21 |
| Target column | `GoodCredit` |
| Missing values | 0 |
| Problem type | Binary classification |

### Target Distribution

| GoodCredit Value | Count | Meaning |
|---:|---:|---|
| `0` | 700 | Bad credit / risky decision |
| `1` | 300 | Good credit decision |

The target distribution is somewhat imbalanced, but both classes have enough records to proceed with supervised classification.

---

## Dataset Columns

| Column | Description |
|---|---|
| `GoodCredit` | Target variable showing whether the credit decision was good or bad |
| `checkingstatus` | Status of existing checking account |
| `duration` | Loan duration in months |
| `history` | Credit history of the applicant |
| `purpose` | Purpose of the credit |
| `amount` | Credit amount |
| `savings` | Savings account/bonds category |
| `employ` | Present employment duration |
| `installment` | Installment rate as percentage of disposable income |
| `status` | Personal status and sex |
| `others` | Other debtors or guarantors |
| `residence` | Present residence duration |
| `property` | Property owned by applicant |
| `age` | Applicant age |
| `otherplans` | Other installment plans |
| `housing` | Housing status |
| `cards` | Number of existing credits at this bank |
| `job` | Job category |
| `liable` | Number of people liable for maintenance |
| `tele` | Telephone availability |
| `foreign` | Foreign worker status |

---

## Machine Learning Workflow

The project follows a structured machine learning process.

### 1. Data Loading

The dataset is loaded using `pandas`.

```python
import pandas as pd

creditRiskData = pd.read_csv("creditRiskData.csv", encoding="latin")
```

Duplicate records are checked and removed if present.

---

### 2. Exploratory Data Analysis

The notebook performs initial data exploration using:

- Shape of the dataset
- Sample rows
- Data types
- Missing value checks
- Descriptive statistics
- Unique value counts
- Target variable distribution
- Categorical variable analysis
- Continuous variable analysis

The analysis helps identify which variables are useful for machine learning and which variables may not contribute strongly to prediction.

---

### 3. Feature Type Identification

The dataset contains both categorical and numerical variables.

Numerical variables include:

```text
duration, amount, installment, residence, age, cards, liable
```

Categorical variables include:

```text
checkingstatus, history, purpose, savings, employ, status, others,
property, otherplans, housing, job, tele, foreign
```

---

### 4. Feature Selection

The project applies statistical and visual methods to evaluate predictor relevance.

#### Continuous Variables

Analysis of variance is used for continuous predictors against the target variable.

Examples:

```text
duration
amount
age
```

#### Categorical Variables

Chi-square testing is used to identify categorical predictors that are statistically related to the target variable.

The project evaluates variables such as:

```text
checkingstatus
history
purpose
savings
employ
status
others
property
otherplans
housing
job
tele
foreign
```

---

### 5. Data Preprocessing

The notebook prepares the data for machine learning using:

- Ordinal variable mapping
- Binary variable conversion
- One-hot encoding with `pd.get_dummies()`
- Predictor and target separation
- Train/test split
- Feature scaling

The project uses `MinMaxScaler`, which performed better than standardization for this dataset in the notebook.

```python
from sklearn.preprocessing import MinMaxScaler

PredictorScaler = MinMaxScaler()
X = PredictorScaler.fit_transform(X)
```

---

### 6. Train/Test Split

The data is split into training and testing samples.

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.3,
    random_state=428
)
```

---

## Models Trained

The notebook trains and evaluates multiple supervised classification algorithms.

| Model | Purpose |
|---|---|
| Logistic Regression | Linear baseline classifier |
| Decision Tree | Tree-based interpretable model |
| Random Forest | Ensemble of decision trees using bagging |
| AdaBoost | Boosting-based ensemble model |
| XGBoost | Gradient boosting model used for final deployment |
| K-Nearest Neighbors | Distance-based classifier |
| Support Vector Machine | Margin-based classifier using RBF kernel |
| Naive Bayes | Probabilistic baseline classifier |

---

## Model Performance Summary

The notebook evaluates models using:

- Classification report
- Confusion matrix
- Weighted F1-score
- 10-fold cross-validation

Approximate results from the notebook:

| Model | Test Weighted F1 | 10-Fold CV Average |
|---|---:|---:|
| Logistic Regression | 0.75 | 0.74 |
| Decision Tree | 0.71 | 0.70 |
| Random Forest | 0.71 | 0.74 |
| AdaBoost | 0.70 | 0.74 |
| XGBoost | 0.75 | 0.76 |
| KNN | 0.60 | 0.70 |
| SVM | 0.61 | 0.74 |
| Naive Bayes | 0.73 | 0.70 |

Based on cross-validation performance and overall consistency, **XGBoost** is selected as the final model.

---

## Final Model

The final model uses XGBoost with selected predictors.

```python
from xgboost import XGBClassifier

clf = XGBClassifier(
    max_depth=5,
    learning_rate=0.1,
    n_estimators=200,
    objective="binary:logistic",
    booster="gbtree"
)

Final_XGB_Model = clf.fit(X, y)
```

The final model is trained on 100% of the available data after model selection.

---

## Model Serialization

The trained model is saved as a pickle file.

```python
import pickle

with open("Final_XGB_Model.pkl", "wb") as fileWriteStream:
    pickle.dump(Final_XGB_Model, fileWriteStream)
```

This allows the model to be reused later without retraining.

---

## Prediction Function

The project includes a reusable prediction function that accepts new loan applicant details and returns the predicted credit status.

Example input fields include:

```text
employ
age
amount
duration
checkingstatus
history
purpose
savings
status
```

Example function call:

```python
FunctionLoanPrediction(
    inp_employ="A73",
    inp_age=22,
    inp_amount=5951,
    inp_duration=48,
    inp_checkingstatus="A12",
    inp_history="A32",
    inp_purpose="A43",
    inp_savings="A61",
    inp_status="A92"
)
```

---

## Deployment Concept

The notebook includes an initial concept for exposing the prediction function through a Flask API.

A production-ready deployment would typically include:

- Clean Python script/module structure
- Saved preprocessing pipeline
- Saved trained model
- API endpoint using Flask or FastAPI
- Input validation
- Error handling
- Logging
- Model monitoring
- Version control for model artifacts

---

## Technologies Used

| Category | Tools/Libraries |
|---|---|
| Programming Language | Python |
| Notebook Environment | Jupyter Notebook |
| Data Processing | pandas, NumPy |
| Visualization | Matplotlib |
| Machine Learning | scikit-learn, XGBoost |
| Statistics | SciPy |
| Model Serialization | pickle |
| API Concept | Flask |

---

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/your-username/credit-card-approval-analysis.git
cd credit-card-approval-analysis
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment.

On Windows:

```bash
venv\Scripts\activate
```

On macOS/Linux:

```bash
source venv/bin/activate
```

### 3. Install Required Packages

```bash
pip install pandas numpy matplotlib scikit-learn scipy xgboost flask jupyter
```

Optional packages for decision tree visualization:

```bash
pip install pydotplus graphviz
```

Graphviz may also need to be installed separately on your operating system.

---

## How to Run the Project

### Option 1: Run the Notebook

```bash
jupyter notebook
```

Then open:

```text
Credit Card Case Study.ipynb
```

Run the notebook cells from top to bottom.

### Option 2: Use JupyterLab

```bash
jupyter lab
```

Then open the notebook and execute the workflow.

---

## Important Note About Dataset Path

The notebook may contain an absolute local path in the data loading cell. For GitHub usage, update the dataset loading line to use the local repository file:

```python
creditRiskData = pd.read_csv("creditRiskData.csv", encoding="latin")
```

Avoid using machine-specific paths such as:

```python
C:/Users/...
```

This makes the project portable and easier for others to run after cloning the repository.

---

## Recommended Project Improvements

To make this project more production-ready, the following improvements can be added:

1. Move preprocessing logic into a reusable pipeline.
2. Save the scaler/preprocessing steps along with the model.
3. Replace notebook-only code with modular Python scripts.
4. Add a `requirements.txt` file.
5. Add model versioning.
6. Add API input validation.
7. Add unit tests for preprocessing and prediction functions.
8. Add explainability using SHAP or feature importance charts.
9. Add confusion matrix and ROC-AUC visualizations.
10. Add a FastAPI-based deployment option.

---

## Suggested Future Repository Structure

```text
credit-card-approval-analysis/
├── data/
│   └── creditRiskData.csv
├── notebooks/
│   └── Credit Card Case Study.ipynb
├── models/
│   └── Final_XGB_Model.pkl
├── src/
│   ├── preprocessing.py
│   ├── train_model.py
│   └── predict.py
├── app/
│   └── api.py
├── requirements.txt
└── README.md
```

---

## Key Learning Outcomes

This project demonstrates:

- How to define a supervised classification problem
- How to explore and understand a credit risk dataset
- How to select useful predictors using statistical methods
- How to preprocess categorical and numerical data
- How to train and compare multiple classification algorithms
- How to evaluate models using weighted F1-score and cross-validation
- How to select a final model for deployment
- How to serialize a trained model
- How a prediction function can be exposed through an API

---

## Disclaimer

This project is for educational and portfolio purposes. A real credit approval system should include additional validation, fairness testing, regulatory compliance review, explainability, security controls, and human oversight before use in any production financial decision-making process.
