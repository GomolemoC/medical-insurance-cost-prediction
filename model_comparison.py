
# ==========================================
# MODEL COMPARISON
# Medical Insurance Cost Prediction
# ==========================================

# 1. Import libraries

import pandas as pd
import numpy as np

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import PolynomialFeatures

from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error
)


# 2. Set up file paths

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / 'data' / 'insurance.csv'

RESULTS_DIR = BASE_DIR / 'results'
RESULTS_DIR.mkdir(exist_ok=True)


# 3. Import the dataset

dataset = pd.read_csv(DATA_PATH)

print("Dataset successfully loaded!")


# 4. Separate independent and dependent variables

X = dataset[
    ['age', 'sex', 'bmi', 'children', 'smoker', 'region']
]

y = dataset['charges']


# 5. Split the dataset

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=0
)


# 6. Preprocess the data

categorical_columns = ['sex', 'smoker', 'region']
numerical_columns = ['age', 'bmi', 'children']

ct = ColumnTransformer(
    transformers=[
        ('encoder', OneHotEncoder(handle_unknown='ignore'), categorical_columns),
        ('scaler', StandardScaler(), numerical_columns)
    ]
)

X_train_processed = ct.fit_transform(X_train)
X_test_processed = ct.transform(X_test)


# 7. Define the regression models

models = {
    'Multiple Linear Regression': LinearRegression(),

    'Polynomial Regression (Degree 4)': None,

    'Decision Tree Regression': DecisionTreeRegressor(
        random_state=0
    ),

    'Random Forest Regression': RandomForestRegressor(
        n_estimators=100,
        random_state=0
    )
}


# 8. Train and evaluate models

results = []

for model_name, model in models.items():

    if model_name == 'Polynomial Regression (Degree 4)':

        poly = PolynomialFeatures(degree=4)

        X_train_poly = poly.fit_transform(X_train_processed)
        X_test_poly = poly.transform(X_test_processed)

        regressor = LinearRegression()

        regressor.fit(X_train_poly, y_train)

        y_pred = regressor.predict(X_test_poly)

    else:

        model.fit(X_train_processed, y_train)

        y_pred = model.predict(X_test_processed)


    # Calculate evaluation metrics

    r2 = r2_score(y_test, y_pred)

    mae = mean_absolute_error(y_test, y_pred)

    mse = mean_squared_error(y_test, y_pred)

    rmse = np.sqrt(mse)


    # Store results

    results.append({
        'Model': model_name,
        'R-squared': r2,
        'MAE': mae,
        'MSE': mse,
        'RMSE': rmse
    })


# 9. Create comparison table

comparison_df = pd.DataFrame(results)

comparison_df = comparison_df.sort_values(
    by='R-squared',
    ascending=False
)

print("\nMODEL PERFORMANCE COMPARISON")
print("--------------------------------")

print(comparison_df.to_string(index=False))


# 10. Identify the best-performing model

best_model = comparison_df.iloc[0]

print("\nBEST PERFORMING MODEL")
print("--------------------------------")

print(f"Model: {best_model['Model']}")
print(f"R-squared: {best_model['R-squared']:.4f}")
print(f"MAE: {best_model['MAE']:.2f}")
print(f"RMSE: {best_model['RMSE']:.2f}")


# 11. Save comparison results

comparison_df.to_csv(
    RESULTS_DIR / 'model_comparison.csv',
    index=False
)

print("\nModel comparison saved successfully!")
