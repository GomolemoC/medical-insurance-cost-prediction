
# ==========================================
# HYPERPARAMETER TUNING
# Medical Insurance Cost Prediction
# ==========================================

import pandas as pd

from pathlib import Path

from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error


# File paths
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / 'data' / 'insurance.csv'
RESULTS_DIR = BASE_DIR / 'results'
RESULTS_DIR.mkdir(exist_ok=True)


# Load dataset
dataset = pd.read_csv(DATA_PATH)

X = dataset[['age', 'sex', 'bmi', 'children', 'smoker', 'region']]
y = dataset['charges']


# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=0
)


# Preprocessing
categorical_columns = ['sex', 'smoker', 'region']
numerical_columns = ['age', 'bmi', 'children']

preprocessor = ColumnTransformer(transformers=[
    ('encoder', OneHotEncoder(handle_unknown='ignore'), categorical_columns),
    ('scaler', StandardScaler(), numerical_columns)
])


# Define models and hyperparameter search spaces
searches = {
    'Decision Tree Regression': {
        'model': DecisionTreeRegressor(random_state=0),
        'parameters': {
            'model__max_depth': [3, 5, 7, 10, None],
            'model__min_samples_split': [2, 5, 10, 20],
            'model__min_samples_leaf': [1, 2, 4, 8],
            'model__max_features': [None, 'sqrt', 0.8]
        }
    },

    'Random Forest Regression': {
        'model': RandomForestRegressor(random_state=0),
        'parameters': {
            'model__n_estimators': [100, 200, 300, 500],
            'model__max_depth': [None, 5, 10, 15, 20],
            'model__min_samples_split': [2, 5, 10],
            'model__min_samples_leaf': [1, 2, 4],
            'model__max_features': [1.0, 'sqrt', 0.8]
        }
    }
}


results = []

for name, configuration in searches.items():

    print(f'\nTUNING {name}')
    print('-' * 40)

    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('model', configuration['model'])
    ])

    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=configuration['parameters'],
        n_iter=30,
        cv=5,
        scoring='r2',
        random_state=0,
        n_jobs=-1
    )

    search.fit(X_train, y_train)

    best_model = search.best_estimator_

    # Predictions
    train_predictions = best_model.predict(X_train)
    test_predictions = best_model.predict(X_test)

    # Evaluation
    train_r2 = r2_score(y_train, train_predictions)
    test_r2 = r2_score(y_test, test_predictions)

    mae = mean_absolute_error(y_test, test_predictions)
    mse = mean_squared_error(y_test, test_predictions)
    rmse = mse ** 0.5

    print('Best parameters:')
    print(search.best_params_)

    print(f'\nBest Cross-Validation R2: {search.best_score_:.4f}')
    print(f'Training R2: {train_r2:.4f}')
    print(f'Testing R2: {test_r2:.4f}')
    print(f'MAE: {mae:.2f}')
    print(f'RMSE: {rmse:.2f}')

    results.append({
        'Model': name,
        'Best CV R2': search.best_score_,
        'Training R2': train_r2,
        'Testing R2': test_r2,
        'R2 Difference': train_r2 - test_r2,
        'MAE': mae,
        'MSE': mse,
        'RMSE': rmse,
        'Best Parameters': str(search.best_params_)
    })


# Save results
results_df = pd.DataFrame(results)

results_df.to_csv(
    RESULTS_DIR / 'hyperparameter_tuning.csv',
    index=False
)

print('\nHYPERPARAMETER TUNING SUMMARY')
print('-' * 40)
print(results_df.to_string(index=False))

print('\nHyperparameter tuning results saved successfully!')

