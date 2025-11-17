## Task 3 – Linear Regression

This mini-project follows the internship brief: implement and understand simple and multiple linear regression using scikit-learn, pandas, and matplotlib. The project uses the publicly available **California Housing** dataset that ships with scikit-learn, so there is no extra download required.

### Project structure
- `task3_linear_regression.py` – standalone script that:
  - loads and pre-processes the dataset,
  - trains both a simple (single feature) and multiple (all features) linear regression model,
  - evaluates the models with MAE, MSE, RMSE, and R²,
  - visualizes regression lines / predictions,
  - prints coefficient interpretations.
- `artifacts/` – generated plots and metric summaries.

### Running the project
1. (Optional but recommended) Create and activate a virtual environment.
2. Install dependencies:
   ```
   pip install -r requirements.txt
   ```
3. Execute the script:
   ```
   python task3_linear_regression.py
   ```
4. Review console output for metrics and coefficient insights, and check the `artifacts/` folder for plots.

### What you’ll learn
- How train/test splitting impacts evaluation.
- How linear regression behaves with one feature vs. multiple features.
- How to interpret coefficients and compare MAE, MSE, RMSE, and R² across models.

Feel free to extend the notebook/script with additional preprocessing, feature engineering, or different datasets to explore further.

