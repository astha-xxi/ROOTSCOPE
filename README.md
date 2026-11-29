# ROOTSCOPE v4.0

ROOTSCOPE is a dataset-agnostic plant root spatiotemporal phenotyping and predictive analysis platform. It features connectivity-aware geodesic skeletonization, EDT-diameter estimation, clustered candidate-junction analysis, non-uniform finite-difference trajectory velocity, and constrained Dynamic Time Warping alignment.

## Installation & Deployment
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Project Structure
- `rootscope/`: Python package containing all algorithmic engines (core, rootvision, rootdynamics, discovery, forecast, spectra).
- `app.py`: Streamlit-based interactive multi-page dashboard.
- `tests/`: Automated unittest suite; run it with `python -m unittest discover -s tests`.
- `docs/`: Scientific methodology, protocol, provenance, limitations, and release documentation.
- `data/`: Sample root metrics, synthetic mask images, and analysis figures.
- `RootDynamics/`: RootDynamics experiment reports.

## Scientific Limitations
- **Pixel Scale**: Measurements are natively computed in pixel units (px). Real physical conversion (e.g., mm) is uncalibrated without specific magnification metadata.
- **Synthetic Data**: Simulated models are designed for pipeline and stress testing. Biological conclusions must rely on verified raw input datasets.
