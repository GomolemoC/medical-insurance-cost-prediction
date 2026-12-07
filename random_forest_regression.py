
# ==========================================
# RANDOM FOREST REGRESSION
# Medical Insurance Cost Prediction
# ==========================================

# 1. Import libraries

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestRegressor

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
print(dataset.head())


# 4. Separate independent and dependent variables

X = dataset[
    ['age', 'sex', 'bmi', 'children', 'smoker', 'region']
]

y = dataset['charges']


# 5. Split the dataset into training and testing sets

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

# Fit preprocessing on training data
X_train = ct.fit_transform(X_train)

# Apply the same preprocessing to testing data
X_test = ct.transform(X_test)


# 7. Train the Random Forest Regression model

regressor = RandomForestRegressor(
    n_estimators=100,
    random_state=0
)

regressor.fit(X_train, y_train)


# 8. Predict the test set results

y_pred = regressor.predict(X_test)

np.set_printoptions(precision=2)

comparison = np.concatenate((
    y_pred.reshape(-1, 1),
    y_test.to_numpy().reshape(-1, 1)
), axis=1)

print("\nPredicted Charges | Actual Charges")
print(comparison)


# 9. Evaluate model performance

r2 = r2_score(y_test, y_pred)

mae = mean_absolute_error(y_test, y_pred)

mse = mean_squared_error(y_test, y_pred)

rmse = np.sqrt(mse)

print("\nRANDOM FOREST REGRESSION RESULTS")
print("--------------------------------")

print(f"R-squared: {r2:.4f}")
print(f"Mean Absolute Error (MAE): {mae:.2f}")
print(f"Mean Squared Error (MSE): {mse:.2f}")
print(f"Root Mean Squared Error (RMSE): {rmse:.2f}")


# 10. Actual vs Predicted graph

plt.figure(figsize=(8, 6))

plt.scatter(y_test, y_pred, alpha=0.6)

plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    linewidth=2
)

plt.xlabel('Actual Insurance Charges')
plt.ylabel('Predicted Insurance Charges')

plt.title('Random Forest Regression: Actual vs Predicted')

plt.savefig(
    RESULTS_DIR / 'random_forest_actual_vs_predicted.png',
    dpi=300,
    bbox_inches='tight'
)

plt.show()


# 11. Residual analysis

residuals = y_test.to_numpy() - y_pred

plt.figure(figsize=(8, 6))

plt.hist(residuals, bins=30, edgecolor='black')

plt.axvline(
    x=0,
    linestyle='--',
    linewidth=2
)

plt.xlabel('Prediction Error (Actual - Predicted)')
plt.ylabel('Frequency')

plt.title('Random Forest Regression: Residual Distribution')

plt.savefig(
    RESULTS_DIR / 'random_forest_residuals.png',
    dpi=300,
    bbox_inches='tight'
)

plt.show()


print("\nRandom Forest graphs saved successfully in the results folder!")
