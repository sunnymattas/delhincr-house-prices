import numpy as np

def compute_cost(X, y, w, b, hypothesis):

    m = X.shape[0]

    predictions = hypothesis(X, w, b)

    errors = predictions - y

    cost = np.sum(errors ** 2) / (2 * m)

    return cost