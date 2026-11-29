# ROOTSCOPE 4.0: Scientific Methodology & Mathematical Foundations

## 1. RootVision Space: Advanced Topological Skeletonization
- **Otsu's Thresholding**: Binarizes grayscale input masks using automated, global thresholding to separate root pixels from soil backgrounds based on bimodal intensity variance.
- **Zhang-Suen Skeletonization**:PROGRAMMATIC 8-connected thinning algorithm reducing binary root outlines into 1-pixel-wide central topological skeletons.
- **Geodesic Neighbor Weighting**: Computes total skeletal length while correcting Manhattan bias. Programmatic checks apply a weight of $1.0$ for orthogonal neighbor steps and $\sqrt{2} \approx 1.414$ for diagonal transitions.
- **Euclidean Distance Transform (EDT)**: Models local root thickness at each coordinate by calculating the exact minimum Euclidean distance to the nearest background pixel. Local diameter is computed as $2 \times \text{EDT radius}$.
- **Clustered Junctions**: Identifies topological intersections using connected component labeling on raw candidate pixels with a high degree of connectivity ($Degree \ge 3$).

### Synthetic validation and uploaded-image workflow

The RootVision Validation Lab constructs binary root-like line networks with known ideal segment lengths, an approximate raster brush diameter, branch count and pixel coordinates, orientation, and resolution. A fixed seed controls degradation noise. It applies clean, low-contrast, Gaussian-noise, uneven-illumination, small-gap, and low-resolution conditions, then executes Otsu thresholding and the existing topology estimator. Dice, IoU, precision, recall, length and diameter errors, junction-count error, and observed pipeline runtime are calculated from each actual run. Empty-mask overlap conventions are defined and tested.

This is a software benchmark on synthetic geometric shapes, not a biological dataset, expert-mask assessment, or proof of field performance. Length compares a pixel skeleton against ideal Euclidean segment lengths; diameter compares a distance-transform estimate against the approximate raster width. Segmentation overlap and measurement errors are displayed separately.

The upload workflow accepts grayscale/RGB/RGBA images, exposes Otsu/manual thresholding and bright/dark foreground polarity, optional median/Gaussian denoising and morphology, and warns about small images, low contrast, empty masks, boundary contact, cleanup, and small components. Measurements remain in px unless the user supplies an explicit positive mm/px calibration. The app does not infer a physical scale.

## 2. RootDynamics: Spatiotemporal Trajectory Analysis
- **Non-Uniform Finite Differences**: Computes growth rate trajectory derivatives (velocity and acceleration) under irregular time steps $\Delta t$:
  - **Velocity**: $v(t) = \frac{\Delta y}{\Delta t}$
  - **Acceleration**: Central finite difference over irregular time intervals:
    $$a(t) = 2 \times \frac{\frac{y_2 - y_1}{\Delta t_2} - \frac{y_1 - y_0}{\Delta t_1}}{\Delta t_1 + \Delta t_2}$$
  - **Relative Growth**: Safeguarded ratio defined as $RGR(t) = \frac{v(t)}{y_{predecessor}}$, mapping non-positive denominators strictly to NaN to prevent computational zero-divisions.
- **Constrained Dynamic Time Warping (DTW)**: Measures structural developmental distance between growth sequences with a Sakoe-Chiba constraint window ($w$) limiting search coordinates to prevent alignment distortions under high temporal noise.

## 3. RootForecast: Group-Held-Out Contemporaneous Estimation
- **Current task**: A Random Forest estimates recorded root length from same-observation mean diameter and candidate junction count. Despite the historical module name, this is not a forecast of a future time point.
- **Evaluation**: GroupKFold holds out complete rhizoboxes; the scaler is fitted separately within each training fold. The fold-training mean is the simple baseline. Direct inclusion of the target as a feature, missing/non-finite values, and invalid group splits are rejected.
- **Interpretation**: The bundled cohort contains 16 synthetic rows from four rhizoboxes. Row-level metrics are descriptive and not evidence of chronological or biological generalization. No confidence interval is estimated, and the four-group sample is too small for a reliable independent forecast benchmark.
- **Separate future-forecast readiness**: `build_temporal_forecast_cases` constructs cases using strictly earlier observations as lagged inputs and a later recorded measurement as the target. It does not fit a model or claim forecast performance.

## 4. RootDiscovery: Unsupervised Cohort Exploration
- **Method**: StandardScaler, PCA, and KMeans are applied to the selected measured features to expose exploratory similarities.
- **Interpretation**: The current small synthetic cohort is not a validated biological taxonomy. Clusters are data-dependent and have no inferred biological meaning unless independently tested. Invalid, non-finite, undersized, or duplicate-only inputs are rejected rather than assigned placeholder labels.

## 5. RootSpectra: Synthetic Method Demonstration
- **Method**: Generates a parameterized reflectance-like curve for demonstrating spectral-index calculations.
- **Interpretation**: The curve is simulated, not measured plant or sensor data, and cannot support claims about plant stress, species, or field conditions.

## 6. Data and Reproducibility Boundaries
- The bundled master table is explicitly labeled `Synthetic_Validation_Cohort`; it contains no biological observations.
- Pixel measurements have no physical calibration in millimeters. Image-analysis outputs depend on thresholding, mask quality, and acquisition conditions.
- The historical experiment's reported MSE and R² values are retained as reported, but its source model, split definitions, and per-observation predictions are not included; independent reproduction is therefore not possible from this repository alone.
- Dependency versions are pinned in `requirements.txt`; this is not a complete lockfile for transitive packages or a guarantee of remote deployment compatibility.
- Validation Lab values are generated and evaluated at runtime; raw condition/replicate results can be exported to CSV. The downloadable Markdown/ZIP report records provenance, configuration, limitations, code-computed results, and image visualizations.
