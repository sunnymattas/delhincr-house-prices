from sklearn.preprocessing import StandardScaler
import numpy as np


def scale(x_train, x_test):
    # Create scaler
    scaler = StandardScaler()

    # Calculate mean and standard deviation from training data
    # and transform training data
    x_train_scaled = scaler.fit_transform(x_train)

    # Transform testing data using the same parameters(mean and standard deviation)
    x_test_scaled = scaler.transform(x_test)

    # print("Before scaling:")
    # print(x_train[:5])
    #
    # print("\nAfter scaling:")
    # print(x_train_scaled[:5])
    return x_train_scaled, x_test_scaled

def with_numpy(X):
    # Calculate mean, maximum and minimum for each feature
    mean = np.mean(X, axis=0)
    max_value = np.max(X, axis=0)
    min_value = np.min(X, axis=0)

    # Apply mean normalization
    X_SCALED = (X - mean) / (max_value - min_value)

    # Display results
    print("Mean:", mean)
    print("Maximum:", max_value)
    print("Minimum:", min_value)

    print("\nScaled Features:\n", X_SCALED[:5])
#%% md
