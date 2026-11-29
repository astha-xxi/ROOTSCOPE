# ROOTSCOPE: Historical Synthetic Experiment Summaries

Both experiments below are synthetic demonstrations. Experiment 1's underlying model code, training data, and row-level predictions are not present in the repository; the summary values are preserved as reported rather than re-estimated.

## Experiment 1: Reported Static and Temporal Model Comparison

| Model | MSE | R² |
|---|---:|---:|
| Historical mean baseline | 1634.4776 | -0.0000 |
| Static endpoint | 1.0824 | 0.9993 |
| Temporal | 3.0905 | 0.9981 |

In this reported experiment, the static endpoint model performed better than the temporal model on both reported metrics. The result does not establish that either approach generalizes to real biological observations or that static models are generally superior.

## Experiment 2: Reported Trajectory Convergence Demonstration

- **Question**: Can sequence-distance calculations distinguish two synthetic trajectories with the same endpoint?
- **Reported metrics**: Static endpoint difference 0.00; Euclidean distance 71.5891; unconstrained DTW 55.0000; constrained DTW (window=2) 55.0000.
- **Interpretation boundary**: These are mathematical distances between demonstration sequences, not inferential statistics or evidence of biological developmental divergence.
