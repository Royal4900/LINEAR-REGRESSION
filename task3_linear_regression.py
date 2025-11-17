"""
Task 3: Linear Regression
-------------------------
This script implements both simple and multiple linear regression using the
California Housing dataset that ships with scikit-learn. It follows the brief
from the internship task sheet:
    1. Import and preprocess the dataset.
    2. Split data into train/test sets.
    3. Fit linear regression models via sklearn.linear_model.LinearRegression.
    4. Evaluate the models with MAE, MSE, RMSE, and R^2.
    5. Plot regression lines / predictions and interpret coefficients.
All generated plots and summaries are saved under the artifacts/ directory.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import train_test_split

ARTIFACT_DIR = Path("artifacts")
ARTIFACT_DIR.mkdir(exist_ok=True)


@dataclass
class RegressionResult:
    model_name: str
    mae: float
    mse: float
    rmse: float
    r2: float
    coefficients: Dict[str, float]


def load_dataset() -> pd.DataFrame:
    """Fetch the California Housing dataset and return it as a DataFrame."""
    dataset = fetch_california_housing(as_frame=True)
    df = dataset.frame.rename(columns={"MedHouseVal": "MedHouseValue"})
    return df


def evaluate_model(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Return MAE, MSE, RMSE, and R^2 for predictions."""
    mse = mean_squared_error(y_true, y_pred)
    metrics = {
        "MAE": mean_absolute_error(y_true, y_pred),
        "MSE": mse,
        "RMSE": np.sqrt(mse),
        "R2": r2_score(y_true, y_pred),
    }
    return metrics


def plot_simple_regression(
    feature_name: str,
    X_test: pd.Series,
    y_test: pd.Series,
    y_pred: np.ndarray,
) -> None:
    """Create a scatter plot with the regression line for the simple model."""
    plot_path = ARTIFACT_DIR / "simple_regression_plot.png"
    order = np.argsort(X_test.values, axis=0)
    sorted_feature = X_test.values[order]
    sorted_preds = y_pred[order]

    plt.figure(figsize=(8, 6))
    plt.scatter(X_test, y_test, alpha=0.6, label="Actual values")
    plt.plot(sorted_feature, sorted_preds, color="red", label="Regression line")
    plt.xlabel(feature_name)
    plt.ylabel("Median House Value ($100k)")
    plt.title("Simple Linear Regression: Income vs. House Value")
    plt.legend()
    plt.tight_layout()
    plt.savefig(plot_path, dpi=150)
    plt.close()
    print(f"[Artifact] Saved simple regression plot to {plot_path}")


def plot_pred_vs_actual(
    y_test: pd.Series,
    y_pred: np.ndarray,
    model_name: str,
    filename: str,
) -> None:
    """Plot predicted vs actual values."""
    plot_path = ARTIFACT_DIR / filename
    plt.figure(figsize=(6, 6))
    plt.scatter(y_test, y_pred, alpha=0.6)
    max_val = max(y_test.max(), y_pred.max())
    min_val = min(y_test.min(), y_pred.min())
    plt.plot([min_val, max_val], [min_val, max_val], "r--")
    plt.xlabel("Actual Median House Value ($100k)")
    plt.ylabel("Predicted Median House Value ($100k)")
    plt.title(f"Predicted vs Actual: {model_name}")
    plt.tight_layout()
    plt.savefig(plot_path, dpi=150)
    plt.close()
    print(f"[Artifact] Saved actual vs predicted plot to {plot_path}")


def run_simple_regression(df: pd.DataFrame) -> RegressionResult:
    """Train and evaluate a simple linear regression using one feature."""
    feature = "MedInc"
    target = "MedHouseValue"

    X = df[[feature]]
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    model = LinearRegression()
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    metrics = evaluate_model(y_test, predictions)
    plot_simple_regression(feature, X_test[feature], y_test, predictions)
    plot_pred_vs_actual(y_test, predictions, "Simple Linear Regression", "simple_pred_vs_actual.png")

    print("\n=== Simple Linear Regression (MedInc -> House Value) ===")
    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")
    print(f"Coefficient for {feature}: {model.coef_[0]:.4f}")
    print(f"Intercept: {model.intercept_:.4f}\n")

    return RegressionResult(
        model_name="Simple (MedInc)",
        mae=metrics["MAE"],
        mse=metrics["MSE"],
        rmse=metrics["RMSE"],
        r2=metrics["R2"],
        coefficients={feature: model.coef_[0], "intercept": model.intercept_},
    )


def run_multiple_regression(df: pd.DataFrame) -> RegressionResult:
    """Train and evaluate a multiple linear regression using all features."""
    target = "MedHouseValue"
    feature_cols = [col for col in df.columns if col != target]

    X = df[feature_cols]
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    model = LinearRegression()
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    metrics = evaluate_model(y_test, predictions)
    plot_pred_vs_actual(y_test, predictions, "Multiple Linear Regression", "multiple_pred_vs_actual.png")

    print("\n=== Multiple Linear Regression (All Features) ===")
    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")

    coeffs = dict(zip(feature_cols, model.coef_))
    sorted_coeffs = sorted(coeffs.items(), key=lambda item: abs(item[1]), reverse=True)
    print("\nTop coefficients by absolute magnitude:")
    for feature, value in sorted_coeffs[:5]:
        print(f"{feature}: {value:.4f}")
    print(f"\nIntercept: {model.intercept_:.4f}\n")

    return RegressionResult(
        model_name="Multiple (All features)",
        mae=metrics["MAE"],
        mse=metrics["MSE"],
        rmse=metrics["RMSE"],
        r2=metrics["R2"],
        coefficients={**coeffs, "intercept": model.intercept_},
    )


def save_summary(results: List[RegressionResult]) -> None:
    """Persist a JSON summary of all model metrics."""
    summary = [
        {
            "model": result.model_name,
            "MAE": result.mae,
            "MSE": result.mse,
            "RMSE": result.rmse,
            "R2": result.r2,
        }
        for result in results
    ]
    summary_path = ARTIFACT_DIR / "metrics_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    print(f"[Artifact] Saved metric summary to {summary_path}")


def main() -> None:
    df = load_dataset()
    print("Dataset sample:")
    print(df.head())

    simple_result = run_simple_regression(df)
    multiple_result = run_multiple_regression(df)

    save_summary([simple_result, multiple_result])


if __name__ == "__main__":
    main()

