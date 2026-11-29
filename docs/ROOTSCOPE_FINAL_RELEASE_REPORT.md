# ROOTSCOPE: Technical Architecture and Evidence Status

## Components

- **RootVision**: Conventional image processing of uploaded grayscale masks using Otsu thresholding, scikit-image skeletonization, Euclidean distance transform, and candidate-junction component labeling.
- **RootDynamics**: Non-uniform finite-difference derivatives and constrained Dynamic Time Warping.
- **RootForecast**: Random Forest regression with grouped row-level cross-validation and fold-local scaling. With the bundled table, features and target are contemporaneous, so this is not chronological forecasting.
- **RootDiscovery**: PCA, K-Means, and Isolation Forest exploratory outputs; clusters and anomaly flags have no biological validation labels.
- **RootSpectra**: A parametric synthetic reflectance curve and an arithmetic spectral-index proxy; no measured spectra are included.

## Current bundled-data estimate

Using the 16 synthetic rows and four rhizobox groups, features `mean_diameter_px` and `candidate_junctions_count`, target `length_px`, and two GroupKFold splits, the row-level same-time regression yields:

| Evaluation | MAE (px) | RMSE (px) | R² |
|---|---:|---:|---:|
| Random Forest | 94.7043 | 117.7464 | 0.6663 |
| Training-fold mean baseline | 183.1015 | 215.5938 | -0.1188 |

These are descriptive row-level metrics over only four independent synthetic groups. They do not measure future-time prediction, biological performance, or external generalization. No uncertainty interval is estimated.

The separate historical Experiment 1 metrics remain in [RootDynamics/RootDynamics_Experiment_1_Report.md](../RootDynamics/RootDynamics_Experiment_1_Report.md). Its original training artifacts are not included, so those results cannot be regenerated from the bundled table.

## Operational status

Automated tests and a local Streamlit startup check are run during development. Passing software tests validate selected code behavior, not scientific validity. See [limitations](LIMITATIONS.md) and [the research audit](WAICY_2026_RESEARCH_AUDIT.md) before interpreting results.
