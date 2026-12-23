from sklearn.cluster import KMeans
import pandas as pd

# Select geographical features
df = pd.read_csv("data/Delhi_house_prices.csv")
X_location = df[['latitude', 'longitude']]

# Create 5 geographical clusters
kmeans = KMeans(
    n_clusters=5,
    random_state=42,
    n_init=10
)

# Fit the algorithm and assign clusters
df['location_cluster'] = kmeans.fit_predict(X_location)
print(df.head())