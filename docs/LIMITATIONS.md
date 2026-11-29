# ROOTSCOPE: Scientific Limitations & Scope

## Measurement and calibration

Spatial measurements are reported in pixel units (`px`). There is no validated pixel-to-millimeter calibration in this application; physical scale conversion requires image-specific calibration and acquisition metadata. Otsu thresholding, mask quality, skeletonization, and pixel resolution can affect the measurements. The repository has no expert-annotated masks or reference measurements from which to estimate measurement error.

The upload workflow permits explicit mm-per-pixel calibration, but ROOTSCOPE cannot verify that user-entered scale. Threshold polarity, threshold selection, denoising, and morphology can alter the output mask; users must inspect the original, mask, skeleton, and quality warnings. The Validation Lab evaluates controlled synthetic images only. Excellent overlap against a synthetic mask does not establish accurate length, diameter, or branching measurements on biological material.

Clustered intersections are candidate junctions, not biologically verified branching nodes. The current pipeline does not report confidence intervals or per-pixel uncertainty.

## Data and validation

All bundled phenotype rows and masks are synthetic. Grouped regression metrics describe a small synthetic cohort only; four rhizobox IDs are the independent groups, despite there being 16 repeated rows. The model uses measurements from the same observation row to estimate same-row root length. GroupKFold prevents a rhizobox ID from crossing a train/validation fold, but it does not simulate predicting a later time point, a new biological population, or a different site.

The current four-group synthetic sample is too small to support stable biological generalization claims or uncertainty intervals. No independent biological cohort, external test site, or model calibration study is included.

The historical Experiment 1 report preserves its reported metrics, but model code and row-level experiment predictions are absent. Those metrics cannot be independently reproduced from the current application.

## Interpretation, use, and social impact

Root traits such as branching and depth are relevant to studying how plants explore soil for water and nutrients. This makes root phenotyping a useful research topic in agriculture and a plausible part of broader food-security research. ROOTSCOPE itself provides only a prototype for exploring measurements; it has not been shown to increase yield, improve crop resilience, reduce resource use, or advance food security. Do not use its outputs for commercial crop selection, agronomic interventions, or policy decisions.

Synthetic examples must not be presented as real biological observations. Exploratory K-Means clusters and Isolation Forest flags are mathematical outputs, not validated biological categories or diagnoses. Spectral output is a fixed synthetic curve, not sensor data.
