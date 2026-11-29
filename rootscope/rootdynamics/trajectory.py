# rootscope/rootdynamics/trajectory.py
import numpy as np
import pandas as pd

class RootTrajectoryEngine:
    @staticmethod
    def calculate_derivatives(df, id_col='rhizobox_id', time_col='time_days', feature_cols=None):
        if feature_cols is None:
            feature_cols = []
        if df.empty:
            return pd.DataFrame()

        required_columns = set(feature_cols) | {id_col, time_col}
        missing_columns = required_columns - set(df.columns)
        if missing_columns:
            raise ValueError(
                "Missing trajectory columns: " + ", ".join(sorted(missing_columns))
            )
        if df[id_col].isna().any():
            raise ValueError(f"Trajectory group column '{id_col}' contains missing values.")

        numeric_columns = [time_col, *feature_cols]
        try:
            df_sorted = df.copy()
            df_sorted[numeric_columns] = df_sorted[numeric_columns].apply(
                pd.to_numeric, errors="raise"
            )
        except (TypeError, ValueError) as exc:
            raise ValueError("Trajectory times and features must be numeric.") from exc
        if not np.isfinite(df_sorted[numeric_columns].to_numpy(dtype=float)).all():
            raise ValueError("Trajectory times and features must be finite.")

        df_sorted = df_sorted.sort_values(by=[id_col, time_col]).copy()
        derivatives_list = []

        for sample_id, group in df_sorted.groupby(id_col):
            t = group[time_col].values
            dt = np.diff(t)
            if len(dt) > 0 and (dt <= 0).any():
                raise ValueError("Duplicate or non-increasing timestamps detected.")

            sample_derivs = {id_col: sample_id}
            for col in feature_cols:
                vals = group[col].values
                if len(vals) < 2:
                    sample_derivs[f"{col}_velocity"] = np.nan
                    sample_derivs[f"{col}_acceleration"] = np.nan
                    sample_derivs[f"{col}_relative_growth"] = np.nan
                    continue

                vel = np.diff(vals) / dt
                sample_derivs[f"{col}_velocity"] = float(vel[-1])

                if len(vel) >= 2:
                    acc = 2 * (vel[1:] - vel[:-1]) / (dt[:-1] + dt[1:])
                    sample_derivs[f"{col}_acceleration"] = float(acc[-1])
                else:
                    sample_derivs[f"{col}_acceleration"] = np.nan

                prev_val = vals[-2]
                if prev_val <= 0:
                    sample_derivs[f"{col}_relative_growth"] = np.nan
                else:
                    sample_derivs[f"{col}_relative_growth"] = float(vel[-1] / prev_val)
            derivatives_list.append(sample_derivs)
        return pd.DataFrame(derivatives_list)

class ConstrainedDTW:
    @staticmethod
    def dtw_distance(s1, s2, window=None):
        s1 = np.asarray(s1, dtype=float)
        s2 = np.asarray(s2, dtype=float)
        if s1.ndim != 1 or s2.ndim != 1 or s1.size == 0 or s2.size == 0:
            raise ValueError("DTW inputs must be non-empty one-dimensional sequences.")
        if not np.isfinite(s1).all() or not np.isfinite(s2).all():
            raise ValueError("DTW inputs must contain only finite values.")
        if window is not None and (
            isinstance(window, bool) or not isinstance(window, int) or window < 0
        ):
            raise ValueError("DTW window must be a non-negative integer.")

        n, m = len(s1), len(s2)
        dtw_matrix = np.full((n + 1, m + 1), np.inf)
        dtw_matrix[0, 0] = 0.0

        for i in range(1, n + 1):
            for j in range(1, m + 1):
                if window is not None:
                    if abs(i - j) > window:
                        continue
                cost = abs(s1[i - 1] - s2[j - 1])
                dtw_matrix[i, j] = cost + min(
                    dtw_matrix[i - 1, j],
                    dtw_matrix[i, j - 1],
                    dtw_matrix[i - 1, j - 1]
                )
        return dtw_matrix[n, m]
