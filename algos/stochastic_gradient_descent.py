from sklearn.linear_model import SGDRegressor

from evaluate_model import evaluate_model


def stochastic_gradient_descent(x, y, x_test, y_test):
    model = SGDRegressor(
        max_iter=10000,
        learning_rate='adaptive',
        eta0=0.01,
        tol=1e-6,
        random_state=42
    )


    model.fit(x, y)

    return evaluate_model(y_test=y_test, y_pred=model.predict(x_test))
