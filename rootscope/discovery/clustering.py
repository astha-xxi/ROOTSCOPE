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
        if not feature_cols or len(set(feature_cols)) != len(feature_cols):
            raise ValueError("feature_cols must contain distinct feature column names.")
        if isinstance(n_clusters, bool) or not isinstance(n_clusters, int) or n_clusters < 1:
            raise ValueError("n_clusters must be a positive integer.")
        missing_columns = set(feature_cols) - set(df.columns)
        if missing_columns:
            raise ValueError(
                "Missing clustering columns: " + ", ".join(sorted(missing_columns))
            )
        if df.empty or len(df) < n_clusters:
            raise ValueError(
                "The number of observations must be at least n_clusters."
            )

        try:
            feature_frame = df[feature_cols].apply(pd.to_numeric, errors="raise")
        except (TypeError, ValueError) as exc:
            raise ValueError("Clustering features must be numeric.") from exc
        if feature_frame.isna().any().any() or not np.isfinite(
            feature_frame.to_numpy(dtype=float)
        ).all():
            raise ValueError(
                "Clustering features must not contain missing or non-finite values."
            )

        X = feature_frame.to_numpy(dtype=float)
        if np.unique(X, axis=0).shape[0] < n_clusters:
            raise ValueError(
                "The number of distinct feature rows must be at least n_clusters."
            )
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        pca = PCA(n_components=min(2, X_scaled.shape[1], X_scaled.shape[0]))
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
