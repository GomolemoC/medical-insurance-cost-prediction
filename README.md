# Medical Insurance Cost Prediction

## Project Overview
This project uses machine learning to predict individual medical insurance costs based on personal and demographic information.

The objective is to build and evaluate regression models that can estimate insurance charges using features such as age, sex, BMI, number of children, smoking status, and residential region.

## Dataset
The dataset contains the following features:

- `age`: Age of the individual
- `sex`: Gender
- `bmi`: Body mass index
- `children`: Number of dependants
- `smoker`: Smoking status
- `region`: Residential region
- `charges`: Medical insurance charges (target variable)

## Machine Learning Approach

This project explores regression algorithms, beginning with:

- Multiple Linear Regression
- Polynomial Regression
- Decision Tree Regression
- Random Forest Regression

Models will be evaluated and compared using:

- R-squared (R²)
- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)

## Current Results: Multiple Linear Regression

The first model was trained using an 80/20 train-test split.

| Evaluation Metric | Result |
|---|---:|
| R-squared (R²) | 0.8000 |
| Mean Absolute Error (MAE) | 3,933.27 |
| Root Mean Squared Error (RMSE) | 5,641.63 |

### Initial Interpretation

The model explains approximately 80% of the variation in medical insurance charges in the test dataset.

Its predictions have an average absolute error of approximately 3,933.27 charge units. The RMSE is higher than the MAE, indicating that some larger prediction errors have a stronger influence on the overall error.

These results provide a baseline for comparison with the other regression algorithms.

## Tools and Technologies

- Python
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- VS Code
- Git and GitHub

## Project Status

**In Progress**

The Multiple Linear Regression model has been implemented and evaluated. Additional regression models and model comparison will be added as development continues.

## Project Structure

```text
medical-insurance-cost-prediction/
├── data/
│   └── insurance.csv
├── notebooks/
├── results/
├── multiple_linear_regression.py
├── polynomial_regression.py
├── decision_tree_regression.py
├── random_forest_regression.py
├── model_comparison.py
├── README.md
└── .gitignore
```

## Future Improvements

- Implement and evaluate additional regression algorithms.
- Compare model performance.
- Improve model accuracy through feature engineering and hyperparameter tuning.
- Explore model deployment.