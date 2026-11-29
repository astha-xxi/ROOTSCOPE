"""Small helpers for transparent ROOTSCOPE research views."""

from collections.abc import Sequence

import numpy as np
import pandas as pd


EXPERIMENT_COMPARISON = (
    {
        "model": "Historical mean baseline",
        "mse": 1634.4776,
        "r2": -0.0000,
    },
    {
        "model": "Static endpoint",
        "mse": 1.0824,
        "r2": 0.9993,
    },
    {
        "model": "Temporal",
        "mse": 3.0905,
        "r2": 0.9981,
    },
)


def classify_provenance(
    observations: pd.DataFrame, provenance_col: str = "provenance"
) -> str:
    """Return a cautious summary based only on the supplied provenance labels."""
    if provenance_col not in observations.columns or observations.empty:
        return "Provenance not stated"

    raw_labels = observations[provenance_col]
    labels = raw_labels.dropna().astype(str).str.strip()
    if labels.empty or labels.eq("").all():
        return "Provenance not stated"

    synthetic = labels.str.contains("synthetic|simulat", case=False, regex=True)
    if synthetic.all() and not raw_labels.isna().any():
        return "Synthetic validation data"
    if synthetic.any():
        return "Mixed provenance (includes synthetic data)"
    return "Provenance recorded; biological status unverified"


def validate_master_observations(observations: pd.DataFrame) -> pd.DataFrame:
    """Validate the bundled ROOTSCOPE phenotype table without changing its values."""
    required = {
        "species",
        "rhizobox_id",
        "time_days",
        "length_px",
        "mean_diameter_px",
        "candidate_junctions_count",
        "provenance",
    }
    missing = required - set(observations.columns)
    if missing:
        raise ValueError(
            "Master phenotype table is missing required columns: "
            + ", ".join(sorted(missing))
        )
    if observations.empty:
        raise ValueError("Master phenotype table contains no observations.")

    result = observations.copy()
    text_columns = ("species", "rhizobox_id", "provenance")
    for column in text_columns:
        if result[column].isna().any() or result[column].astype(str).str.strip().eq("").any():
            raise ValueError(f"Master phenotype column '{column}' contains empty values.")
        if result[column].astype(str).ne(result[column].astype(str).str.strip()).any():
            raise ValueError(
                f"Master phenotype column '{column}' contains leading or trailing whitespace."
            )

    numeric_columns = (
        "time_days",
        "length_px",
        "mean_diameter_px",
        "candidate_junctions_count",
    )
    for column in numeric_columns:
        result[column] = pd.to_numeric(result[column], errors="coerce")
        values = result[column].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(
                f"Master phenotype column '{column}' must contain finite numeric values."
            )

    if (result["time_days"] < 0).any():
        raise ValueError("Observation times must be non-negative.")
    if (result[["length_px", "mean_diameter_px"]] < 0).any().any():
        raise ValueError("Length and diameter measurements must be non-negative.")
    junctions = result["candidate_junctions_count"].to_numpy(dtype=float)
    if (junctions < 0).any() or not np.equal(junctions, np.floor(junctions)).all():
        raise ValueError("Candidate junction counts must be non-negative integers.")
    if result.duplicated(["rhizobox_id", "time_days"]).any():
        raise ValueError("Each rhizobox must have at most one row per time point.")
    return result


def build_temporal_forecast_cases(
    observations: pd.DataFrame,
    group_col: str = "rhizobox_id",
    time_col: str = "time_days",
    target_col: str = "length_px",
    lookback: int = 3,
) -> pd.DataFrame:
    """Describe future target cases using only strictly earlier measurements.

    This constructs and audits candidate forecast rows; it does not fit a model
    or claim that the available sample supports a reliable forecast evaluation.
    """
    if isinstance(lookback, bool) or not isinstance(lookback, int) or lookback < 1:
        raise ValueError("lookback must be a positive integer.")
    required = {group_col, time_col, target_col}
    missing = required - set(observations.columns)
    if missing:
        raise ValueError("Missing forecast columns: " + ", ".join(sorted(missing)))
    if observations.empty:
        return pd.DataFrame()
    if observations[group_col].isna().any():
        raise ValueError(f"Forecast group column '{group_col}' contains missing values.")

    numeric = observations[[time_col, target_col]].apply(
        pd.to_numeric, errors="coerce"
    )
    if not np.isfinite(numeric.to_numpy(dtype=float)).all():
        raise ValueError("Forecast times and targets must be finite numeric values.")
    if observations.assign(**{time_col: numeric[time_col]}).duplicated(
        [group_col, time_col]
    ).any():
        raise ValueError("Forecast data contains duplicate group/time observations.")

    ordered = observations.copy()
    ordered[time_col] = numeric[time_col]
    ordered[target_col] = numeric[target_col]
    cases = []
    for group_id, group in ordered.groupby(group_col, sort=True):
        group = group.sort_values(time_col)
        if len(group) < lookback + 1:
            continue

        history = group.iloc[-lookback - 1 : -1]
        target = group.iloc[-1]
        case = {
            group_col: group_id,
            "forecast_origin_time": float(history[time_col].iloc[-1]),
            "target_time": float(target[time_col]),
            "target_value": float(target[target_col]),
        }
        for lag, (_, row) in enumerate(history.iloc[::-1].iterrows(), start=1):
            case[f"{target_col}_lag_{lag}"] = float(row[target_col])
            case[f"time_lag_{lag}"] = float(row[time_col])
        if "provenance" in group.columns:
            case["provenance"] = target["provenance"]
        if not case["forecast_origin_time"] < case["target_time"]:
            raise ValueError("Forecast targets must occur after all predictor times.")
        cases.append(case)

    return pd.DataFrame(cases)


def repeated_observation_groups(
    observations: pd.DataFrame,
    group_col: str = "rhizobox_id",
    time_col: str = "time_days",
) -> list[str]:
    """List groups with more than one distinct, non-null observation time."""
    if group_col not in observations.columns or time_col not in observations.columns:
        return []

    time_counts = observations.groupby(group_col, dropna=True)[time_col].nunique()
    return sorted(str(group) for group in time_counts[time_counts > 1].index)


def build_prediction_error_table(
    observations: pd.DataFrame,
    predictions: Sequence[float],
    target_col: str,
) -> pd.DataFrame:
    """Pair row-aligned out-of-fold predictions with observed values and errors."""
    if target_col not in observations.columns:
        raise KeyError(f"Target column not found: {target_col}")

    prediction_values = np.asarray(predictions)
    if prediction_values.ndim != 1 or len(prediction_values) != len(observations):
        raise ValueError("Predictions must be one-dimensional and row-aligned.")
    try:
        prediction_values = prediction_values.astype(float)
        observed_values = pd.to_numeric(
            observations[target_col], errors="raise"
        ).to_numpy(dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("Observed values and predictions must be numeric.") from exc
    if not np.isfinite(prediction_values).all() or not np.isfinite(observed_values).all():
        raise ValueError("Observed values and predictions must be finite.")

    result = observations.copy()
    result["observed_value"] = observed_values
    result["predicted_value"] = prediction_values
    result["prediction_error"] = prediction_values - result["observed_value"]
    result["absolute_error"] = result["prediction_error"].abs()
    return result
