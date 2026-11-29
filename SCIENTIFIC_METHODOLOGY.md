# ROOTSCOPE 4.0: Scientific Methodology & Mathematical Foundations

## 1. RootVision Space: Advanced Topological Skeletonization
- **Otsu's Thresholding**: Binarizes grayscale input masks using automated, global thresholding to separate root pixels from soil backgrounds based on bimodal intensity variance.
- **Zhang-Suen Skeletonization**:PROGRAMMATIC 8-connected thinning algorithm reducing binary root outlines into 1-pixel-wide central topological skeletons.
- **Geodesic Neighbor Weighting**: Computes total skeletal length while correcting Manhattan bias. Programmatic checks apply a weight of $1.0$ for orthogonal neighbor steps and $\sqrt{2} \approx 1.414$ for diagonal transitions.
- **Euclidean Distance Transform (EDT)**: Models local root thickness at each coordinate by calculating the exact minimum Euclidean distance to the nearest background pixel. Local diameter is computed as $2 \times \text{EDT radius}$.
- **Clustered Junctions**: Identifies topological intersections using connected component labeling on raw candidate pixels with a high degree of connectivity ($Degree \ge 3$).

## 2. RootDynamics: Spatiotemporal Trajectory Analysis
- **Non-Uniform Finite Differences**: Computes growth rate trajectory derivatives (velocity and acceleration) under irregular time steps $\Delta t$:
  - **Velocity**: $v(t) = \frac{\Delta y}{\Delta t}$
  - **Acceleration**: Central finite difference over irregular time intervals:
    $$a(t) = 2 \times \frac{\frac{y_2 - y_1}{\Delta t_2} - \frac{y_1 - y_0}{\Delta t_1}}{\Delta t_1 + \Delta t_2}$$
  - **Relative Growth**: Safeguarded ratio defined as $RGR(t) = \frac{v(t)}{y_{predecessor}}$, mapping non-positive denominators strictly to NaN to prevent computational zero-divisions.
- **Constrained Dynamic Time Warping (DTW)**: Measures structural developmental distance between growth sequences with a Sakoe-Chiba constraint window ($w$) limiting search coordinates to prevent alignment distortions under high temporal noise.
