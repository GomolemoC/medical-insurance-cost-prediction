
# ==========================================
# OVERFITTING ANALYSIS
# Medical Insurance Cost Prediction
# ==========================================

# 1. Import libraries

import pandas as pd
import numpy as np

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.preprocessing import PolynomialFeatures

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import r2_score


# 2. Set up file paths

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / 'data' / 'insurance.csv'
RESULTS_DIR = BASE_DIR / 'results'
RESULTS_DIR.mkdir(exist_ok=True)


# 3. Load dataset

dataset = pd.read_csv(DATA_PATH)

X = dataset[
    ['age', 'sex', 'bmi', 'children', 'smoker', 'region']
]

y = dataset['charges']


# 4. Split dataset

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=0
)


# 5. Preprocess data

categorical_columns = ['sex', 'smoker', 'region']
numerical_columns = ['age', 'bmi', 'children']

ct = ColumnTransformer(
    transformers=[
        ('encoder', OneHotEncoder(handle_unknown='ignore'),
         categorical_columns),
        ('scaler', StandardScaler(), numerical_columns)
    ]
)

X_train_processed = ct.fit_transform(X_train)
X_test_processed = ct.transform(X_test)


# 6. Define models

models = {
    'Multiple Linear Regression': LinearRegression(),

    'Polynomial Regression (Degree 4)': LinearRegression(),

    'Decision Tree Regression': DecisionTreeRegressor(
        random_state=0
    ),

    'Random Forest Regression': RandomForestRegressor(
        n_estimators=100,
        random_state=0
    )
}


# 7. Train and evaluate

results = []

for name, model in models.items():

    if name == 'Polynomial Regression (Degree 4)':

        poly = PolynomialFeatures(degree=4)

        X_train_model = poly.fit_transform(X_train_processed)
        X_test_model = poly.transform(X_test_processed)

    else:

        X_train_model = X_train_processed
        X_test_model = X_test_processed


    model.fit(X_train_model, y_train)

    train_predictions = model.predict(X_train_model)
    test_predictions = model.predict(X_test_model)

    train_r2 = r2_score(y_train, train_predictions)
    test_r2 = r2_score(y_test, test_predictions)

    results.append({
        'Model': name,
        'Training R2': train_r2,
        'Testing R2': test_r2,
        'R2 Difference': train_r2 - test_r2
    })


# 8. Display results

comparison = pd.DataFrame(results)

print("\nOVERFITTING ANALYSIS")
print("--------------------------------")

print(comparison.to_string(index=False))


# 9. Save results

comparison.to_csv(
    RESULTS_DIR / 'overfitting_analysis.csv',
    index=False
)

print("\nOverfitting analysis saved successfully!")
