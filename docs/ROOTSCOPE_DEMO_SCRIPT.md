# ROOTSCOPE: Judge Walkthrough

Launch from the repository root with `streamlit run app.py`.

## 1. State the problem and evidence boundary

Start at **Overview & Data Provenance**. Explain that measuring architecture over time is a relevant plant-research task, but all bundled observations and masks are synthetic validation examples. Do not imply crop-yield or food-security impact.

## 2. Follow a selected observation

Open **RootVision Validation Lab** first. Keep the synthetic status visible; compare the constructed image, known mask, estimated mask, and overlay, then review Dice/IoU separately from length, diameter, and candidate-junction errors. Change the condition to **Small gaps** to show how the algorithm responds to a specific degradation. The displayed values are computed from the current generated images, not fixed accuracy claims.

Then open **RootVision Image Analysis**. Upload an image, choose thresholding and foreground polarity, optionally apply filtering, inspect the mask/skeleton and warnings, and enter a physical calibration only if a known mm-per-pixel scale is available. Explain that candidate junctions are not verified biological branching points.

Open **Research Explorer**, choose a rhizobox, select one or more time points, and inspect its pixel-based observations and matching bundled mask. Compare two selected series, inspect their derivatives and constrained-DTW distance, and export the selected observations and comparison report. All bundled observations remain synthetic, not ground-truth biological measurements.

## 3. Explain the representation

Review the length, diameter, and candidate-junction plots, then the velocity and acceleration values. Use the selectable trajectory comparison to demonstrate constrained DTW. Clarify that the current DTW compares ordered values and does not use irregular elapsed-time spacing.

## 4. Show exploratory analysis

Inspect the PCA/K-Means/Isolation Forest outputs as mathematical exploratory labels, not biological categories or validated anomalies.

## 5. Separate estimation from forecasting

Show the group-held-out contemporaneous regression and its training-fold mean baseline. Its same-row inputs estimate same-row length; they do not establish future growth prediction. The temporal-readiness panel shows that the available data have only four independent synthetic rhizobox cases and does not publish future-forecast performance metrics.

## 6. Preserve historical results accurately

Open **Experiment Comparison**. State that the report's static endpoint result is better than its temporal result on both reported metrics. Explain that the historical experiment artifacts are unavailable for independent reproduction.

## 7. Close with limitations

Use **AI Methods & Validation** to distinguish learned models from classical methods, then discuss synthetic-only evidence, four independent groups, no mask calibration/reference labels, and no demonstrated real-crop or food-security outcomes.
