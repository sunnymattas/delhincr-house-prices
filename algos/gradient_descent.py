from  cost_function  import compute_cost
import numpy as np

def run_gradient_descent(X, y, hypothesis , b =0.0, alpha =.01, iterations=2000):
    w = np.zeros(X.shape[1])
    cost_history = []

    for i in range(iterations):

        # Calculate gradients
        dw, db = compute_gradients(X, y, w, b, hypothesis)

        # Update weights and bias
        w = w - alpha * dw

        b = b - alpha * db

        # Calculate cost after updating parameters
        cost = compute_cost(X, y, w, b, hypothesis)

        cost_history.append(cost)

        # Print progress
        # if i % 100 == 0:
        #     print(f"Iteration {i}: Cost = {cost:.4f}")

    # print("\n---------- TRAINING RESULTS STARTS ----------")
    # print("Final Weights (w):", w)
    # print("Final Bias (b):", b)
    # print("Final Cost:", cost_history[-1])
    # print("\n---------- TRAINING RESULTS ENDS----------")

    return w, b, cost_history


def compute_gradients(X, y, w, b, hypothesis):

    m = X.shape[0]

    predictions = hypothesis(X, w, b)

    errors = predictions - y

    dj_dw = (1 / m) * np.dot(X.T, errors)  # Gradient with respect to weights
    dj_db = (1 / m) * np.sum(errors)        # Gradient with respect to bias

    return dj_dw, dj_db