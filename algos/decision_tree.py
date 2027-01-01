from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

def run_decision_tree(x, y, x_test, y_test):
    model = DecisionTreeRegressor(
        criterion='squared_error',
        max_depth=12,
        min_samples_split=10,
        min_samples_leaf=5,
        random_state=42
    )

    model.fit(x, y)

    y_pred = model.predict(x_test)
    print("Training R2:", model.score(x, y))
    print("Testing R2:", model.score(x_test, y_test))
    print("Actual tree depth:", model.get_depth())
    print("Number of leaves:", model.get_n_leaves())
    return mean_absolute_error(y_test, y_pred), mean_squared_error(y_test, y_pred), mean_squared_error(y_test, y_pred) ** 0.5, r2_score(y_test, y_pred)