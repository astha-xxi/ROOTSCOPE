# rootscope/forecast/predictive.py
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold

class RootForecastEngine:
    @staticmethod
    def train_and_cross_validate(df, features, target, group_col="rhizobox_id", n_splits=3):
        """
        Performs leakage-resistant chronological forecasting using GroupKFold cross-validation.
        Prevents spatial data leakage by ensuring that standard scaling preprocessors are fit strictly
        within each training fold, and observations from the same biological replicate (rhizobox)
        never overlap across the training and validation splits.
        Also provides a rigorous historical training mean baseline comparison.
        """
        if df.empty or len(df[group_col].unique()) < n_splits:
            return None, {"error": "Insufficient unique groups for the requested number of splits."}

        X = df[features].fillna(0).values
        y = df[target].values
        groups = df[group_col].values

        gkf = GroupKFold(n_splits=n_splits)
        y_preds = np.zeros_like(y)
        y_baseline = np.zeros_like(y)

        fold_metrics = []

        for fold, (train_idx, val_idx) in enumerate(gkf.split(X, y, groups)):
            # Calculate historical mean baseline from training split
            baseline_val = np.mean(y[train_idx])
            y_baseline[val_idx] = baseline_val

            # Fit standardizer strictly on the training fold
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X[train_idx])
            X_val_scaled = scaler.transform(X[val_idx])

            # Fit Random Forest Regressor
            reg = RandomForestRegressor(n_estimators=50, random_state=42)
            reg.fit(X_train_scaled, y[train_idx])
            preds = reg.predict(X_val_scaled)
            y_preds[val_idx] = preds

            # Per-fold validation metrics
            fold_mae = mean_absolute_error(y[val_idx], preds)
            fold_rmse = np.sqrt(mean_squared_error(y[val_idx], preds))
            fold_r2 = r2_score(y[val_idx], preds) if len(val_idx) > 1 else 0.0

            fold_metrics.append({
                "fold": fold + 1,
                "MAE": float(fold_mae),
                "RMSE": float(fold_rmse),
                "R2": float(fold_r2)
            })

        # Overall metrics evaluation
        overall_mae = mean_absolute_error(y, y_preds)
        overall_rmse = np.sqrt(mean_squared_error(y, y_preds))
        overall_r2 = r2_score(y, y_preds)

        overall_mae_base = mean_absolute_error(y, y_baseline)
        overall_rmse_base = np.sqrt(mean_squared_error(y, y_baseline))
        overall_r2_base = r2_score(y, y_baseline)

        metrics = {
            "overall_model_mae": float(overall_mae),
            "overall_model_rmse": float(overall_rmse),
            "overall_model_r2": float(overall_r2),
            "overall_baseline_mae": float(overall_mae_base),
            "overall_baseline_rmse": float(overall_rmse_base),
            "overall_baseline_r2": float(overall_r2_base),
            "independent_groups_count": int(len(np.unique(groups))),
            "folds": fold_metrics
        }

        return y_preds, metrics
