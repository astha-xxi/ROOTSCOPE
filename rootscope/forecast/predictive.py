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
        Evaluate row-level regression on held-out groups using GroupKFold.

        This method does not create chronological or future forecasts. Features
        and target are read from the same dataframe rows, so callers must not
        interpret its scores as forecasting unless the input rows explicitly
        encode predictors from before the target time.
        """
        if not features or len(set(features)) != len(features):
            raise ValueError("features must contain distinct feature column names.")
        if target in features:
            raise ValueError("The target column cannot also be used as a feature.")
        if isinstance(n_splits, bool) or not isinstance(n_splits, int) or n_splits < 2:
            raise ValueError("n_splits must be an integer of at least 2.")

        required_columns = set(features) | {target, group_col}
        missing_columns = required_columns - set(df.columns)
        if missing_columns:
            raise ValueError(
                "Missing regression columns: " + ", ".join(sorted(missing_columns))
            )
        if df.empty:
            return None, {"error": "No observations are available for validation."}
        if df[group_col].isna().any():
            raise ValueError(f"Group column '{group_col}' contains missing values.")

        try:
            feature_frame = df[features].apply(pd.to_numeric, errors="raise")
            target_values = pd.to_numeric(df[target], errors="raise").to_numpy(
                dtype=float
            )
        except (TypeError, ValueError) as exc:
            raise ValueError("Features and target must be numeric.") from exc
        if feature_frame.isna().any().any() or not np.isfinite(
            feature_frame.to_numpy(dtype=float)
        ).all():
            raise ValueError("Features must not contain missing or non-finite values.")
        if not np.isfinite(target_values).all():
            raise ValueError("Target must not contain missing or non-finite values.")

        groups = df[group_col].to_numpy()
        independent_groups = np.unique(groups)
        if len(independent_groups) < n_splits:
            return None, {"error": "Insufficient unique groups for the requested number of splits."}

        X = feature_frame.to_numpy(dtype=float)
        y = target_values

        gkf = GroupKFold(n_splits=n_splits)
        y_preds = np.full(len(y), np.nan, dtype=float)
        y_baseline = np.full(len(y), np.nan, dtype=float)

        fold_metrics = []

        for fold, (train_idx, val_idx) in enumerate(gkf.split(X, y, groups)):
            train_groups = np.unique(groups[train_idx])
            validation_groups = np.unique(groups[val_idx])
            if np.intersect1d(train_groups, validation_groups).size:
                raise RuntimeError("GroupKFold split contains a group in both partitions.")

            # Calculate the mean baseline from this training split.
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
                "training_groups": train_groups.tolist(),
                "validation_groups": validation_groups.tolist(),
                "training_rows": int(len(train_idx)),
                "validation_rows": int(len(val_idx)),
                "MAE": float(fold_mae),
                "RMSE": float(fold_rmse),
                "R2": float(fold_r2) if np.ptp(y[val_idx]) > 0 else None,
            })

        if np.isnan(y_preds).any() or np.isnan(y_baseline).any():
            raise RuntimeError("Cross-validation did not produce one prediction per row.")

        # Overall metrics evaluation
        overall_mae = mean_absolute_error(y, y_preds)
        overall_rmse = np.sqrt(mean_squared_error(y, y_preds))
        overall_r2 = r2_score(y, y_preds) if len(y) > 1 and np.ptp(y) > 0 else None

        overall_mae_base = mean_absolute_error(y, y_baseline)
        overall_rmse_base = np.sqrt(mean_squared_error(y, y_baseline))
        overall_r2_base = (
            r2_score(y, y_baseline) if len(y) > 1 and np.ptp(y) > 0 else None
        )

        metrics = {
            "overall_model_mae": float(overall_mae),
            "overall_model_rmse": float(overall_rmse),
            "overall_model_r2": (
                float(overall_r2) if overall_r2 is not None else None
            ),
            "overall_baseline_mae": float(overall_mae_base),
            "overall_baseline_rmse": float(overall_rmse_base),
            "overall_baseline_r2": (
                float(overall_r2_base) if overall_r2_base is not None else None
            ),
            "independent_groups_count": int(len(independent_groups)),
            "observation_count": int(len(y)),
            "folds": fold_metrics
        }

        return y_preds, metrics
