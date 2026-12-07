# Medical Insurance Cost Prediction

## Project Overview

This project uses machine learning regression algorithms to predict individual medical insurance costs based on personal and demographic information.

The objective is to explore different regression techniques, evaluate their predictive performance, compare their results and investigate how well each model generalises to unseen data.

Four regression algorithms were implemented:

1. Multiple Linear Regression
2. Polynomial Regression (Degree 4)
3. Decision Tree Regression
4. Random Forest Regression

The project also includes model comparison and overfitting analysis to evaluate the strengths and limitations of each algorithm.

## Dataset

The project uses a medical insurance dataset containing information about individuals and their medical insurance charges.

| Feature | Description |
|---|---|
| age | Age of the individual |
| sex | Gender of the individual |
| bmi | Body Mass Index |
| children | Number of dependent children |
| smoker | Whether the individual is a smoker |
| region | Residential region |
| charges | Individual medical insurance cost (target variable) |

**Target variable:** `charges`

The objective is to predict insurance charges using the remaining six features.

## Technologies and Libraries

- **Python:** Programming language.
- **Pandas:** Data loading and manipulation.
- **NumPy:** Numerical computations.
- **Matplotlib:** Data visualisation.
- **Scikit-learn:** Data preprocessing, model training and evaluation.
- **Pathlib:** File and directory management.
- **Git and GitHub:** Version control and project hosting.

## Data Preprocessing

Before training the models, the dataset was prepared using the following steps:

1. Imported the dataset using Pandas.
2. Separated the independent variables (features) from the dependent variable (insurance charges).
3. Identified categorical and numerical features.
4. Applied One-Hot Encoding to categorical variables (`sex`, `smoker` and `region`).
5. Applied Standard Scaling to numerical variables (`age`, `bmi` and `children`).
6. Split the dataset into training and testing sets using an 80:20 ratio.

The train-test split used `random_state=0` to ensure reproducibility.

A `ColumnTransformer` was used to apply the appropriate preprocessing techniques to each group of features. The transformer was fitted on the training data and then used to transform the testing data to prevent data leakage.

## Regression Models

### 1. Multiple Linear Regression

Multiple Linear Regression was implemented to model the relationship between multiple independent variables and medical insurance charges.

**Test results:**

| Evaluation Metric | Result |
|---|---:|
| R² | 0.8000 |
| MAE | 3,933.27 |
| MSE | 31,827,950.23 |
| RMSE | 5,641.63 |

The model achieved an R² score of approximately 0.80, indicating that it explained around 80% of the variation in insurance charges on the test dataset.

### 2. Polynomial Regression (Degree 4)

Polynomial Regression was implemented to investigate whether nonlinear relationships between the features and insurance charges could improve predictive performance.

Polynomial features of degree 4 were generated before fitting a Linear Regression model.

**Test results:**

| Evaluation Metric | Result |
|---|---:|
| R² | 0.8508 |
| MAE | 3,167.01 |
| MSE | 23,745,453.52 |
| RMSE | 4,872.93 |

Polynomial Regression improved predictive performance compared with Multiple Linear Regression across all four evaluation metrics.

This suggests that modelling more complex relationships between the features can improve predictions for this dataset.

### 3. Decision Tree Regression

Decision Tree Regression was implemented to capture nonlinear relationships and patterns in the dataset by splitting observations into decision-based regions.

**Test results:**

| Evaluation Metric | Result |
|---|---:|
| R² | 0.7139 |
| MAE | 3,137.43 |
| MSE | 45,530,654.98 |
| RMSE | 6,747.64 |

The Decision Tree model achieved a lower R² score than the linear and polynomial regression models.

Although it produced a relatively low MAE, its higher RMSE indicates that some predictions had considerably larger errors.

Further analysis was conducted to investigate possible overfitting.

### 4. Random Forest Regression

Random Forest Regression was implemented as an ensemble learning method. It combines predictions from multiple decision trees to improve predictive performance and reduce the limitations of relying on a single decision tree.

The model was configured with 100 estimators and `random_state=0`.

**Test results:**

| Evaluation Metric | Result |
|---|---:|
| R² | 0.8770 |
| MAE | 2,661.99 |
| MSE | 19,574,257.20 |
| RMSE | 4,424.28 |

Random Forest achieved the highest R² score and the lowest MAE, MSE and RMSE among the four models.

This indicates that it provided the strongest overall predictive performance on the test dataset.

## Model Comparison

The four regression models were evaluated using the same training and testing split.

The following metrics were used:

- **R² (Coefficient of Determination):** Measures how much variation in the target variable is explained by the model. Higher values generally indicate better performance.
- **MAE (Mean Absolute Error):** Measures the average absolute difference between actual and predicted values. Lower values indicate better performance.
- **MSE (Mean Squared Error):** Measures the average squared prediction error. Lower values indicate better performance.
- **RMSE (Root Mean Squared Error):** Measures prediction error in the same units as the target variable. Lower values indicate better performance.

### Model Performance Results

| Model | R² | MAE | MSE | RMSE |
|---|---:|---:|---:|---:|
| Multiple Linear Regression | 0.8000 | 3,933.27 | 31,827,950.23 | 5,641.63 |
| Polynomial Regression (Degree 4) | 0.8508 | 3,167.01 | 23,745,453.52 | 4,872.93 |
| Decision Tree Regression | 0.7139 | 3,137.43 | 45,530,654.98 | 6,747.64 |
| Random Forest Regression | **0.8770** | **2,661.99** | **19,574,257.20** | **4,424.28** |

### Model Comparison Findings

Random Forest Regression achieved the best overall results, with the highest R² score and lowest MAE, MSE and RMSE.

Polynomial Regression also performed well, improving on Multiple Linear Regression across all evaluation metrics.

Decision Tree Regression had the lowest R² and highest RMSE, suggesting that it struggled to predict some insurance charges accurately.

Based on the test results, Random Forest Regression was identified as the strongest-performing model in this initial comparison.

## Model Visualisations

Actual versus predicted plots and residual distribution plots were generated to examine model performance visually.

### Multiple Linear Regression

![Multiple Linear Regression: Actual vs Predicted](results/multiple_linear_actual_vs_predicted.png)

![Multiple Linear Regression: Residual Distribution](results/multiple_linear_residuals.png)

### Polynomial Regression

![Polynomial Regression: Actual vs Predicted](results/polynomial_actual_vs_predicted.png)

![Polynomial Regression: Residual Distribution](results/polynomial_residuals.png)

### Decision Tree Regression

![Decision Tree Regression: Actual vs Predicted](results/decision_tree_actual_vs_predicted.png)

![Decision Tree Regression: Residual Distribution](results/decision_tree_residuals.png)

### Random Forest Regression

![Random Forest Regression: Actual vs Predicted](results/random_forest_actual_vs_predicted.png)

![Random Forest Regression: Residual Distribution](results/random_forest_residuals.png)

## Overfitting Analysis

An additional analysis was conducted by comparing the training and testing R² scores of each model to investigate how well the models generalise to unseen data.

### Training vs Testing Performance

| Model | Training R² | Testing R² | R² Difference |
|---|---:|---:|---:|
| Multiple Linear Regression | 0.7370 | 0.8000 | -0.0630 |
| Polynomial Regression (Degree 4) | 0.8673 | 0.8508 | 0.0165 |
| Decision Tree Regression | 0.9983 | 0.7139 | 0.2844 |
| Random Forest Regression | 0.9734 | 0.8770 | 0.0964 |

### Findings

**Multiple Linear Regression**

The testing R² score was higher than the training R² score. This does not indicate overfitting and can occur when the training and testing subsets differ in their characteristics.

**Polynomial Regression**

The training and testing scores were relatively close, suggesting that the model generalised consistently to unseen observations.

**Decision Tree Regression**

The model achieved a training R² of 0.9983 but a testing R² of 0.7139. This substantial performance gap indicates strong overfitting. The model fitted the training data extremely closely but did not maintain the same performance on unseen data.

**Random Forest Regression**

The model achieved a training R² of 0.9734 and a testing R² of 0.8770. The difference suggests some overfitting, although the model maintained the strongest testing performance among the four algorithms.

### Overfitting Analysis Conclusion

Polynomial Regression demonstrated the smallest positive difference between training and testing R² scores, indicating consistent performance across the two datasets.

Decision Tree Regression showed the strongest indication of overfitting.

Random Forest Regression achieved the highest testing R² score despite some difference between training and testing performance.

Further hyperparameter tuning and validation will be explored to investigate whether model performance and generalisation can be improved.

## Project Structure

```text
medical-insurance-cost-prediction/
│
├── data/
│   └── insurance.csv
│
├── results/
│   ├── multiple_linear_actual_vs_predicted.png
│   ├── multiple_linear_residuals.png
│   ├── polynomial_actual_vs_predicted.png
│   ├── polynomial_residuals.png
│   ├── decision_tree_actual_vs_predicted.png
│   ├── decision_tree_residuals.png
│   ├── random_forest_actual_vs_predicted.png
│   ├── random_forest_residuals.png
│   ├── model_comparison.csv
│   └── overfitting_analysis.csv
│
├── multiple_linear_regression.py
├── polynomial_regression.py
├── decision_tree_regression.py
├── random_forest_regression.py
├── model_comparison.py
├── overfitting_analysis.py
│
├── README.md
└── .gitignore
```

## How to Run the Project

### 1. Clone the repository

```bash
git clone https://github.com/GomolemoC/medical-insurance-cost-prediction.git
```

### 2. Navigate into the project directory

```bash
cd medical-insurance-cost-prediction
```

### 3. Install the required libraries

```bash
pip install pandas numpy matplotlib scikit-learn
```

### 4. Run an individual model

For example:

```bash
python multiple_linear_regression.py
```

Other available scripts include:

```bash
python polynomial_regression.py
python decision_tree_regression.py
python random_forest_regression.py
python model_comparison.py
python overfitting_analysis.py
```

## Future Improvements

- Hyperparameter tuning for Decision Tree and Random Forest Regression.
- Feature importance analysis to identify the most influential variables.
- Cross-validation to evaluate model consistency across different data splits.
- Further investigation of model generalisation and overfitting.
- Development of a reusable machine learning pipeline.
- Deployment of the selected model through a simple prediction interface.

## Project Status

**In Progress**

The initial regression models, model comparison, visualisations and overfitting analysis have been completed. Further optimisation and model evaluation will be explored.