from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
import numpy as np
import matplotlib.pyplot as plt


def run_gradient_boost(x, y, x_test, y_test):

    model = GradientBoostingRegressor(
        loss='squared_error',
        random_state=42
    )

    param_grid = {
        'n_estimators': [200],
        'learning_rate': [0.1],
        'max_depth': [4],
        'min_samples_split': [5],
        'min_samples_leaf': [5, 10],
        'subsample': [0.8, 1.0],
        'max_features': [0.7, 1.0]
    }

    grid_search = GridSearchCV(
        estimator=model,
        param_grid=param_grid,
        cv=5,
        scoring='r2',
        n_jobs=-1,
        verbose=1
    )

    # Find the best hyperparameter combination
    grid_search.fit(x, y)

    print("run_gradient_boost Best Parameters:", grid_search.best_params_)
    print("run_gradient_boost Best CV R2:", grid_search.best_score_)

    # Get the best trained model
    best_model = grid_search.best_estimator_

    # Predictions
    y_pred = best_model.predict(x_test)

    actual = np.array(y_test).flatten()
    predicted = np.array(y_pred).flatten()

    # Model evaluation
    print("Gradient Boosting Training R2:", best_model.score(x, y))
    print("Gradient Boosting Testing R2:", best_model.score(x_test, y_test))

    print("Gradient Boosting Number of trees:", best_model.n_estimators)

    print("Gradient Boosting Average tree depth:",
          sum(tree.get_depth() for tree in best_model.estimators_.flatten()) /
          len(best_model.estimators_.flatten()))

    print("Gradient Boosting Total leaves:",
          sum(tree.get_n_leaves() for tree in best_model.estimators_.flatten()))

    # Actual vs Predicted plots
    # plot_curves(actual, predicted)

    # Return evaluation metrics
    return (
        mean_absolute_error(y_test, y_pred),
        mean_squared_error(y_test, y_pred),
        mean_squared_error(y_test, y_pred) ** 0.5,
        r2_score(y_test, y_pred)
    )


def plot_curves(actual, predicted):

    # 1. Actual vs Predicted Scatter Plot
    plt.figure(figsize=(9, 6))

    plt.scatter(actual, predicted, alpha=0.5)

    min_value = min(actual.min(), predicted.min())
    max_value = max(actual.max(), predicted.max())

    plt.plot(
        [min_value, max_value],
        [min_value, max_value],
        linestyle='--',
        label='Perfect Prediction'
    )

    plt.xlabel("Actual House Price")
    plt.ylabel("Predicted House Price")
    plt.title("Gradient Boosting: Actual vs Predicted")
    plt.legend()
    plt.grid(True)
    plt.show()

    # 2. Actual vs Predicted Curve
    sorted_indices = np.argsort(actual)

    actual_sorted = actual[sorted_indices]
    predicted_sorted = predicted[sorted_indices]

    plt.figure(figsize=(12, 6))

    plt.plot(actual_sorted, label='Actual Price')
    plt.plot(predicted_sorted, label='Predicted Price')

    plt.xlabel("Test Samples (Sorted by Actual Price)")
    plt.ylabel("House Price")
    plt.title("Gradient Boosting: Actual vs Predicted Curve")
    plt.legend()
    plt.grid(True)
    plt.show()

    # 3. Residual Plot
    residuals = actual - predicted

    plt.figure(figsize=(9, 6))

    plt.scatter(predicted, residuals, alpha=0.5)

    plt.axhline(y=0, linestyle='--')

    plt.xlabel("Predicted House Price")
    plt.ylabel("Residual (Actual - Predicted)")
    plt.title("Gradient Boosting: Residual Plot")
    plt.grid(True)
    plt.show()