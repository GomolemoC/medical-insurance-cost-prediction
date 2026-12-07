import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

#dataset = pd.read_csv('data/insurance.csv')

from pathlib import Path
import pandas as pd

# Find the folder containing this Python file
BASE_DIR = Path(__file__).resolve().parent

# Locate the dataset
DATA_PATH = BASE_DIR / 'data' / 'insurance.csv'

# Import dataset
dataset = pd.read_csv(DATA_PATH)

#print(dataset.head())

#Indepentent variables (Features)
X= dataset.drop(columns=['charges'])
#Dependent variables(target)
y = dataset['charges']
#print(dataset.head())

from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=0
)
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler


categorical_columns = ['sex', 'smoker', 'region']
numerical_columns = ['age', 'bmi', 'children']

ct = ColumnTransformer(
    transformers=[

        ('encoder', OneHotEncoder(handle_unknown='ignore'),
         categorical_columns),

        ('scaler', StandardScaler(),
         numerical_columns)
    ]
)
X_train = ct.fit_transform(X_train)
X_test = ct.transform(X_test)

from sklearn.linear_model import LinearRegression
lin_reg = LinearRegression()
lin_reg.fit(X_train, y_train)
y_pred = lin_reg.predict(X_test)

from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression

# Create polynomial features
poly_reg = PolynomialFeatures(degree=4)

# Transform training data
X_train_poly = poly_reg.fit_transform(X_train)

# Transform testing data using the same polynomial transformation
X_test_poly = poly_reg.transform(X_test)

# Train polynomial regression model
lin_reg_2 = LinearRegression()
lin_reg_2.fit(X_train_poly, y_train)

# Make predictions
y_pred = lin_reg_2.predict(X_test_poly)



import matplotlib.pyplot as plt

# Visualise actual vs predicted insurance charges
plt.figure(figsize=(8, 6))

plt.scatter(y_test, y_pred, color='red', alpha=0.6)

# Perfect prediction reference line
plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    color='blue',
    linewidth=2
)

plt.title('Actual vs Predicted Insurance Charges')
plt.xlabel('Actual Insurance Charges')
plt.ylabel('Predicted Insurance Charges')
plt.savefig(BASE_DIR / 'results' / 'polynomial_actual_vs_predicted.png',
            dpi=300, bbox_inches='tight')
plt.show()

# Calculate residuals
residuals = y_test - y_pred

# Visualise residual distribution
plt.figure(figsize=(8, 6))
plt.hist(residuals, bins=30, edgecolor='black')

plt.title('Distribution of Prediction Errors')
plt.xlabel('Prediction Error (Actual - Predicted)')
plt.ylabel('Frequency')
plt.axvline(x=0, color='red', linestyle='--')
plt.savefig(BASE_DIR / 'results' / 'polynomial_residuals.png',
            dpi=300, bbox_inches='tight')
plt.show()

from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

print("R-squared:", r2_score(y_test, y_pred))
print("MAE:", mean_absolute_error(y_test, y_pred))
print("MSE:", mean_squared_error(y_test, y_pred))
print('DONE!')