import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np
import matplotlib.pyplot as plt

def find_accuracy(y_test, x, w, b, hypothesis):
    y_pred = hypothesis(x, w, b)

    comparison = pd.DataFrame({
        "Actual Price": y_test,
        "Predicted Price": y_pred,
        "Difference": y_test - y_pred
    })
    pd.options.display.float_format = '{:,.2f}'.format

    #print(comparison.head(20))

    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)


    plt.figure(figsize=(8, 6))

    plt.scatter(y_test, y_pred, alpha=0.6)

    # Perfect prediction reference line
    min_price = min(y_test.min(), y_pred.min())
    max_price = max(y_test.max(), y_pred.max())

    plt.plot(
        [min_price, max_price],
        [min_price, max_price],
        linestyle="--"
    )

    plt.xlabel("Actual House Price")
    plt.ylabel("Predicted House Price")
    plt.title("Actual vs Predicted House Prices")
    plt.grid(True)

    return mae, mse, rmse, r2