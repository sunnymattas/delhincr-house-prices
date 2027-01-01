from sklearn.model_selection import KFold, cross_val_score
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def run_decision_tree_with_k_fold(x, y, x_test, y_test):

    model = DecisionTreeRegressor(
        criterion='squared_error',
        max_depth=12,
        min_samples_split=10,
        min_samples_leaf=5,
        random_state=42
    )

    # 1. Configure K-Fold
    kf = KFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    # 2. Perform 5-Fold Cross-Validation
    cv_scores = cross_val_score(
        model,
        x,
        y,
        cv=kf,
        scoring='r2'
    )

    print("Individual Fold R2 Scores:", cv_scores)
    print("Average CV R2:", cv_scores.mean())
    print("CV R2 Standard Deviation:", cv_scores.std())

    # 3. Train model using complete training dataset
    model.fit(x, y)

    # 4. Evaluate against untouched test dataset
    y_pred = model.predict(x_test)

    print("\nTraining R2:", model.score(x, y))
    print("Testing R2:", model.score(x_test, y_test))
    print("Actual tree depth:", model.get_depth())
    print("Number of leaves:", model.get_n_leaves())

    # 5. Calculate evaluation metrics
    return (
        mean_absolute_error(y_test, y_pred),
        mean_squared_error(y_test, y_pred),
        mean_squared_error(y_test, y_pred) ** 0.5,
        r2_score(y_test, y_pred)
    )