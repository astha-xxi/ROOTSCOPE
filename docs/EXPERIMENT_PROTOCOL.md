# ROOTSCOPE: Historical Experiment Protocol Notes

The steps below are the protocol described in the original experiment notes. The repository does not include the experiment's training code, row-level predictions, or a separate raw dataset, so the reported Experiment 1 metrics are not reproducible from this protocol document and the bundled CSV alone.

## Experiment 1: Reported Day-10 Forecasting Setup
- **Objective**: Predict Day 10 root length using developmental history strictly from Day 7 or earlier.
- **Protocol**:
  1. Isolate target values from Day 10.
  2. Compute trajectory derivatives (velocity, acceleration, relative growth rate) on predictors spanning Day 1, 3, and 7.
  3. The protocol describes a standard-scaling pipeline and Random Forest Regressor evaluated with GroupKFold by rhizobox ID.

This historical description should not be conflated with the current application’s row-level regression: the current features (`mean_diameter_px`, `candidate_junctions_count`) and target (`length_px`) come from the same observation time. That analysis is contemporaneous estimation, not forecasting.

## Experiment 2: Reported Trajectory Convergence and Path Divergence
- **Objective**: Differentiate distinct developmental profiles converging to identical endpoints.
- **Protocol**:
  1. Load Scenario 1 (Rapid early plateau) and Scenario 2 (Slow exponential growth).
  2. Compare final static endpoint differences (expect 0.00).
  3. Align sequences using Euclidean, Unconstrained DTW, and Sakoe-Chiba Constrained DTW ($w=2$) distance metrics to measure historical divergence.
