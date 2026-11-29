# rootscope/discovery/clustering.py
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest

class RootDiscoveryEngine:
    @staticmethod
    def analyze_unsupervised(df, feature_cols, n_clusters=2):
        """
        Performs unsupervised cohort clustering and multi-dimensional anomaly profiling:
        1. Normalizes features with StandardScaler.
        2. Dimensionality reduction via Principal Component Analysis (PCA).
        3. Cohort categorization via KMeans.
        4. Outlier/Anomaly detection using IsolationForest.
        """
        if df.empty or len(df) < n_clusters:
            res = df.copy()
            res["cluster"] = 0
            res["anomaly"] = 1
            res["pca_1"] = 0.0
            res["pca_2"] = 0.0
            return res, [1.0], np.zeros((1, len(feature_cols)))

        X = df[feature_cols].fillna(0).values
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        pca = PCA(n_components=min(2, X_scaled.shape[1]))
        X_pca = pca.fit_transform(X_scaled)

        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        clusters = kmeans.fit_predict(X_scaled)

        iso = IsolationForest(contamination=0.1, random_state=42)
        anomalies = iso.fit_predict(X_scaled)

        df_res = df.copy()
        df_res["cluster"] = clusters
        df_res["anomaly"] = anomalies
        df_res["pca_1"] = X_pca[:, 0]
        df_res["pca_2"] = X_pca[:, 1] if X_pca.shape[1] > 1 else 0.0

        return df_res, pca.explained_variance_ratio_.tolist(), kmeans.cluster_centers_
