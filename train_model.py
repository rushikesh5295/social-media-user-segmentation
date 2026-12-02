"""Trains the user-segmentation model (K-Means) and saves it to model.pkl.
Run once:  python train_model.py
(Same steps as the project notebook.)
"""
import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

FEATURES = ["Daily_Minutes_Spent", "Posts_Per_Day", "Likes_Per_Day", "Follows_Per_Day"]


def name_clusters(means):
    """Give each cluster a name from its average behaviour (does not depend on cluster numbers)."""
    names = {}
    names[means["Daily_Minutes_Spent"].idxmin()] = "Low Engagement Users"       # least time spent
    names[means["Daily_Minutes_Spent"].idxmax()] = "Heavy Content Consumers"    # most time spent
    rest = means.drop(index=list(names))
    names[rest["Posts_Per_Day"].idxmax()] = "Active Content Creators"           # posts the most
    names[rest["Posts_Per_Day"].idxmin()] = "Networking Content Creators"       # follows the most
    return {int(k): v for k, v in names.items()}


def train(csv_path="social_media_usage.csv", model_path="model.pkl"):
    df = pd.read_csv(csv_path)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df[FEATURES])

    kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
    df["Cluster"] = kmeans.fit_predict(X_scaled)

    cluster_names = name_clusters(df.groupby("Cluster")[FEATURES].mean())
    score = silhouette_score(X_scaled, df["Cluster"])

    joblib.dump({
        "scaler": scaler,
        "kmeans": kmeans,
        "pca": PCA(n_components=2).fit(X_scaled),   # only used to draw the chart in the app
        "cluster_names": cluster_names,
        "silhouette": score,
    }, model_path)

    print("Silhouette score:", round(score, 4))
    print("Cluster names:", cluster_names)


if __name__ == "__main__":
    train()
