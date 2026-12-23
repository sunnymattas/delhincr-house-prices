from sklearn.linear_model import LinearRegression

from evaluate_model import evaluate_model


def linear_regression(x, y, x_test, y_test):
    model = LinearRegression()
    model.fit(x, y)
    return evaluate_model(y_test=y_test, y_pred=model.predict(x_test))
