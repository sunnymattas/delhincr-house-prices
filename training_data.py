import pandas as pd
from sklearn.model_selection import train_test_split


# Read CSV file
def load_data(path,
              features,
              result,
              test_size=0.10,
              random_state=42,
              shuffle=True):
    df = pd.read_csv(path)
    print("All the columns in data -->", df.columns.tolist())

    df["Balcony"] = df["Balcony"].fillna(0)
    df["parking"] = df["parking"].fillna(0)
    df["Bathrooms"] = df["Bathrooms"].fillna(0)
    df["Lift"] = df["Lift"].fillna(0)

    y = df[result].to_numpy()
    df = df[features].copy()
    # print("Number of NAN", df.isna().sum())

    categorical_columns = df.select_dtypes(include=['object', 'category']).columns
    for column in categorical_columns:
        # print(f"\nColumn: {column}")
        df[column] = df[column].fillna('Unknown')
        # print(df[column].unique())
    df = pd.get_dummies(
        df,
        columns=categorical_columns,
        dtype=int
    )
    pd.set_option('display.max_columns', None)
    pd.set_option('display.width', None)

    # print(df.head())
    # Display data
    # print(df.iloc[0])
    # Extract features (X)
    X = df.to_numpy()
    # Extract target (y)

    # Split: 90% training, 10% testing
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        shuffle=shuffle
    )
    print("---------------------Training Data Starts---------------------")
    print("Features in training data -->", df.columns.tolist())
    print("Data shape", X.shape)
    print("Training features shape:", X_train.shape)
    print("Testing features shape:", X_test.shape)

    # # Number of training examples
    # np.set_printoptions(suppress=True)
    #
    # print("Features:\n", X_train[:5])
    # #
    # # # Display first 5 target values
    # print("Target:\n", y_train[:5])

    print("---------------------Training Data Ends---------------------")

    return X_train, X_test, y_train, y_test


# load_data("data/Delhi_house_prices.csv",
#           ["area", "Bedrooms", "latitude", "longitude", "Balcony", "parking",
#            "Bathrooms", "Lift", "price", "Status", "neworold", "type_of_building", "Furnished_status"])
