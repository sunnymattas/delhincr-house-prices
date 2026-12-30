from sklearn.model_selection import GridSearchCV
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def run_decision_tree_grid_search(x, y, x_test, y_test):

    model = DecisionTreeRegressor(
        criterion='squared_error',
        random_state=42
    )

    param_grid = {
        'max_depth': [4, 6, 8, 10, 12, 15, None],
        'min_samples_split': [5, 10, 20, 30, 50],
        'min_samples_leaf': [5, 10, 20, 30, 50]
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

    print("Best Parameters:", grid_search.best_params_)
    print("Best CV R2:", grid_search.best_score_)

    # Get the best trained model
    best_model = grid_search.best_estimator_

    # Evaluate against untouched test data
    y_pred = best_model.predict(x_test)

    print("Training R2:", best_model.score(x, y))
    print("Testing R2:", best_model.score(x_test, y_test))
    print("Actual tree depth:", best_model.get_depth())
    print("Number of leaves:", best_model.get_n_leaves())

    return (
        mean_absolute_error(y_test, y_pred),
        mean_squared_error(y_test, y_pred),
        mean_squared_error(y_test, y_pred) ** 0.5,
        r2_score(y_test, y_pred)
    )