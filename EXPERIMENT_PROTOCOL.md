# ROOTSCOPE 4.0: Reproducible Scientific Protocols

## 1. Experiment 1: Chronological Spatiotemporal Forecasting
- **Objective**: Predict Day 10 root length using developmental history strictly from Day 7 or earlier.
- **Protocol**:
  1. Isolate target values from Day 10.
  2. Compute trajectory derivatives (velocity, acceleration, relative growth rate) on predictors spanning Day 1, 3, and 7.
  3. Train a standard scaling pipeline and Random Forest Regressor using GroupKFold cross-validation mapped strictly by independent rhizobox IDs.

## 2. Experiment 2: Trajectory Convergence and Path Divergence
- **Objective**: Differentiate distinct developmental profiles converging to identical endpoints.
- **Protocol**:
  1. Load Scenario 1 (Rapid early plateau) and Scenario 2 (Slow exponential growth).
  2. Compare final static endpoint differences (expect 0.00).
  3. Align sequences using Euclidean, Unconstrained DTW, and Sakoe-Chiba Constrained DTW ($w=2$) distance metrics to measure historical divergence.
