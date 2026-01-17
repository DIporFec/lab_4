from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import pandas as pd


def cluster_time_series(series, n_clusters=3):
    series = pd.Series(series).dropna()

    x_data = series.values.reshape(-1, 1)

    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x_data)

    model = KMeans(n_clusters=n_clusters, random_state=42)
    labels = model.fit_predict(x_scaled)

    return labels, model
