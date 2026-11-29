# ROOTSCOPE v4.0

ROOTSCOPE is an interactive research prototype for inspecting root architecture and developmental measurements. It combines configurable conventional image processing, a synthetic ground-truth validation lab, mathematical trajectory analysis, exploratory machine-learning components, and downloadable experiment reports.

**Evidence boundary:** the bundled phenotype table and mask images are synthetic validation data. They are not real crop observations, and model metrics from them do not demonstrate biological or future-site generalization. See [data provenance](docs/DATA_PROVENANCE.md), [limitations](docs/LIMITATIONS.md), and the [research and validation audit](docs/WAICY_2026_RESEARCH_AUDIT.md).

## Research workflows

- **RootVision Validation Lab:** generate synthetic roots with configured diameter, branching, orientation, resolution, and reproducible random seed. Compare known geometry and masks with actual Otsu/RootVision output across clean, low-contrast, noisy, unevenly illuminated, gapped, and low-resolution conditions. Download per-run CSV, Markdown report, or a ZIP with report visuals.
- **RootVision Image Analysis:** upload a grayscale, RGB, or RGBA image; choose Otsu or manual thresholding, foreground polarity, optional denoising and morphological cleanup; inspect mask and skeleton; add an explicit mm-per-pixel calibration or retain pixel units; download measurements and a report bundle.
- **Research Explorer:** select a rhizobox and time points, compare trajectories and group-level measurements, inspect constrained DTW, and export selected data.
- **Model evaluation:** review same-observation grouped estimates against a training-fold mean baseline. This is not a future forecast. The bundled 16 rows represent only four synthetic independent groups.

## Installation & Deployment
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Project Structure
- `rootscope/`: Python package containing image analysis and synthetic validation (`rootvision`), trajectory analysis (`rootdynamics`), discovery, forecasting, and report helpers.
- `app.py`: Streamlit-based interactive multi-page dashboard.
- `tests/`: Automated unittest suite; run it with `python -m unittest discover -s tests`.
- `docs/`: Scientific methodology, protocol, provenance, limitations, and release documentation.
- `data/`: Sample root metrics, synthetic mask images, and analysis figures.
- `RootDynamics/`: RootDynamics experiment reports.

## Scientific Limitations
- **Pixel Scale**: Measurements stay in pixel units (px) unless an explicit calibration is entered. Calibration correctness is the user's responsibility.
- **Synthetic Data**: All bundled phenotype observations, masks, and spectral signatures are synthetic validation examples. No biological conclusions should be drawn from them.
- **Forecasting**: The current grouped regression uses same-observation diameter and junction measurements to estimate same-observation length. GroupKFold holds out rhizobox IDs but does not validate future-time forecasting.
- **Image validation**: Synthetic geometric tests check code behavior and robustness to controlled conditions; they do not measure performance on real biological images or against expert annotations.
- **Impact**: ROOTSCOPE demonstrates research software workflows. It does not estimate crop yield, improve food security, or provide agronomic recommendations.
