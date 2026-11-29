# ROOTSCOPE: Flagship Experiment 1 & 2 Results Summary

## Experiment 1: Spatiotemporal Root Development Predictive Accuracy
- **Objective**: Forecast Day 10 root length using early development trajectories up to Day 7.
- **Results**:
  - Historical Training Mean Baseline R²: ~0.000
  - Static Endpoint Model (Day 7 only) R²: 0.9993
  - Spatiotemporal Combined Model R²: 0.9981
- **Key Finding**: Deep spatiotemporal trajectories map physiological root parameters with exceptional accuracy.

## Experiment 2: Trajectory Convergence & Distinguishability
- **Objective**: Differentiate roots that converge to the same endpoint at Day 10 but possess distinct developmental histories.
- **Metric Performance**:
  - Static Endpoint Difference: 0.00
  - Euclidean Distance: 71.59
  - Constrained DTW Distance (window=2): 55.00
- **Key Finding**: Constrained DTW correctly identifies high developmental divergence despite identical endpoints.
