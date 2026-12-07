

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd


# ==========================================
# 2. IMPORTING THE DATASET
# ==========================================

# Read the CSV file containing medical insurance information
dataset = pd.read_csv('data/insurance.csv')

# X = Independent variables (features)
# These are the columns we use to predict insurance charges.
# We remove the 'charges' column because that is what we want to predict.
X = dataset.drop(columns=['charges'])

# y = Dependent variable (target)
# This is the value we want our machine learning model to predict.
y = dataset['charges']

# Display the first five rows to inspect the dataset
#print(dataset.head())


# ==========================================
# 3. TAKING CARE OF MISSING DATA
# ==========================================

# SimpleImputer replaces missing values (NaN) with another value.
# For example, strategy='mean' replaces missing numerical values
# with the average of the column.

# Our insurance dataset does not normally contain missing values,
# so we don't need to apply imputation here.


# ==========================================
# 4. SPLITTING THE DATASET
# INTO TRAINING AND TEST SETS
# ==========================================

from sklearn.model_selection import train_test_split

# 80% of the data will train the model.
# 20% will test how well the model performs.
#
# X_train = Training features
# X_test  = Testing features
# y_train = Actual charges for training data
# y_test  = Actual charges for testing data

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=0
)


# ==========================================
# 5. ENCODING CATEGORICAL DATA
# AND FEATURE SCALING
# ==========================================

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Identify the categorical columns.
# These columns contain TEXT rather than numerical values.
categorical_columns = ['sex', 'smoker', 'region']

# Identify the numerical columns.
# These columns contain numbers.
numerical_columns = ['age', 'bmi', 'children']


# Create a ColumnTransformer.
# It allows us to apply different preprocessing techniques
# to different columns in the same dataset.

ct = ColumnTransformer(
    transformers=[

        # OneHotEncoder converts categorical text into numbers.
        # Example: smoker = yes/no becomes separate numerical columns.
        ('encoder', OneHotEncoder(handle_unknown='ignore'),
         categorical_columns),

        # StandardScaler standardises numerical features.
        # It transforms values so they have approximately:
        # Mean = 0
        # Standard deviation = 1
        ('scaler', StandardScaler(),
         numerical_columns)
    ]
)


# ==========================================
# 6. APPLYING THE PREPROCESSING
# ==========================================

# FIT_TRANSFORM:
# Learns the encoding categories and scaling statistics
# from the TRAINING data, then transforms the training data.
#
# We only FIT using training data to prevent data leakage.

X_train = ct.fit_transform(X_train)


# TRANSFORM:
# Applies the SAME encoding and scaling information
# learned from X_train to the testing data.
#
# We do not fit again on the testing data.

X_test = ct.transform(X_test)


# ==========================================
# 7. CHECKING THE RESULTS
# ==========================================

#print("Training data after preprocessing:")
#print(X_train)

#print("\nTesting data after preprocessing:")
#print(X_test)

##print("\nTraining data shape:", X_train.shape)
#print("Testing data shape:", X_test.shape)

#print("\nTraining target shape:", y_train.shape)
#print("Testing target shape:", y_test.shape)

from sklearn.linear_model import LinearRegression
regressor = LinearRegression()
regressor.fit(X_train, y_train)
y_pred = regressor.predict(X_test)
np.set_printoptions(precision=2)

print(np.concatenate((
    y_pred.reshape(len(y_pred), 1),
   y_test.to_numpy().reshape(len(y_test), 1)
), axis=1))
plt.figure(figsize=(8, 6))

plt.scatter(y_test, y_pred)

plt.xlabel('Actual Insurance Charges')
plt.ylabel('Predicted Insurance Charges')
plt.title('Actual vs Predicted Insurance Charges')

# Add a reference line for perfect predictions
plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()]
)

#plt.show()

from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error
)

# Calculate R-squared
r2 = r2_score(y_test, y_pred)

# Calculate Mean Absolute Error
mae = mean_absolute_error(y_test, y_pred)

# Calculate Root Mean Squared Error
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

print("R-squared:", r2)
print("MAE:", mae)
print("RMSE:", rmse)

plt.show()

print ("DONE")