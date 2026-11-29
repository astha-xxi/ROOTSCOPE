# ROOTSCOPE: Data Provenance

## Bundled observations

`data/ROOTSCOPE_Master_Root_Phenotypes.csv` contains 16 rows from four rhizobox IDs, with observations at days 1, 3, 7, and 10. Every row is labeled `Synthetic_Validation_Cohort`. These rows are synthetic validation observations, not measurements from plants grown in a biological experiment.

The 16 bundled PNG mask images use filenames keyed by species, rhizobox ID, and time point. They are synthetic demonstration masks. RootVision outputs computed from them are algorithmic image measurements, not labels validated against expert annotations or physical measurements.

Each bundled phenotype row has a matching mask. The automated test suite recomputes RootVision measurements from all 16 masks and checks agreement with the synthetic table values. This verifies consistency between the bundled software examples only; it is not biological or measurement validation.

The `trajectory_convergence_analysis.png` figure and the two RootDynamics experiment reports document synthetic demonstrations. The original observation-level predictions and model-training artifacts for Experiment 1 are not included in this repository; its reported summary metrics cannot be independently regenerated from the bundled master table.

## RootVision Validation Lab

The Validation Lab generates additional synthetic masks at runtime. Each retains the construction seed, requested brush diameter, ideal centerline segment lengths, branch count and pixel coordinates, orientation, resolution, and applied image condition. Conditions include low contrast, Gaussian noise, uneven illumination, small artificial gaps, and downsample/upsample degradation. Estimated segmentation and RootVision measurements are computed on each generated image; results are not precomputed or hardcoded.

The currently selected dashboard settings default to 256 × 256 pixels, a 9 px approximate brush diameter, two branches, 0° orientation, seed 42, and three replicates per condition. In one executed run with those settings, mean Dice / IoU across the three replicates were 1.0000 / 1.0000 for clean, low-contrast, and uneven-illumination images; 0.9994 / 0.9989 for Gaussian noise; 0.8973 / 0.8138 for small gaps; and 0.9585 / 0.9202 for low resolution. The corresponding mean absolute length errors were 4.9726 px, 4.9726 px, 4.9726 px, 4.9726 px, 2.3750 px, and 4.2152 px. These are condition-specific synthetic code checks only. The diameter errors and false candidate junctions despite strong overlap illustrate why segmentation overlap must not be used as a proxy for measurement accuracy.

The lab's geometric truth is intentionally described as ideal or approximate: raster line drawing and skeletonization create discretization error, and the synthetic branch construction is not a biological root model.

The application validates the expected columns, finite numeric values, non-negative measurements, non-empty IDs/provenance, and unique rhizobox/time pairs before using the master table. It fails visibly if the table is missing or invalid rather than substituting a hidden fallback dataset.

## Provenance policy

- **Synthetic validation data**: software demonstrations and pipeline checks only.
- **Provenance not stated**: source status is unknown; do not infer that it is real biological data.
- **Biological observations**: none are included in this repository.

Any future biological dataset should record source, collection protocol, species/cultivar, growth conditions, image acquisition and calibration metadata, annotation method, permissions, and a stable identifier before being used for biological claims.
