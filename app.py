import streamlit as st
import os
import sys
import numpy as np
import pandas as pd
import cv2
import matplotlib.pyplot as plt
from pathlib import Path

# Configure local imports
sys.path.append(os.path.abspath(os.path.dirname(__file__)))
from rootscope.rootvision.topology import RootTopologyEngine
from rootscope.rootdynamics.trajectory import RootTrajectoryEngine, ConstrainedDTW
from rootscope.discovery.clustering import RootDiscoveryEngine
from rootscope.forecast.predictive import RootForecastEngine
from rootscope.spectra.spectral_analysis import RootSpectralEngine

st.set_page_config(page_title="ROOTSCOPE Scientific Platform v4.0", layout="wide")
st.title("ROOTSCOPE 4.0: Integrated Plant Root Phenotyping & Discovery Dashboard")

# Sidebar Navigation
st.sidebar.title("Navigation Desk")
workspace = st.sidebar.radio("Select Module:", [
    "Overview & Data Provenance",
    "RootVision AI Segmenter",
    "RootDynamics Trajectory Analysis",
    "RootDiscovery Cohort Clustering",
    "RootForecast Predictive Engine",
    "RootSpectra Analysis"
])

# Consistent Transparently-Labeled Master Dataset
master_csv_path = Path("data/ROOTSCOPE_Master_Root_Phenotypes.csv")
if master_csv_path.exists():
    df_master = pd.read_csv(master_csv_path)
else:
    df_master = pd.DataFrame({
        "species": ["sweet_corn", "sweet_corn", "sweet_corn", "peanut", "peanut", "peanut"],
        "rhizobox_id": ["box_00", "box_00", "box_00", "box_01", "box_01", "box_01"],
        "time_days": [1, 3, 7, 1, 3, 7],
        "length_px": [12.0, 35.0, 84.0, 8.0, 19.0, 48.0],
        "mean_diameter_px": [2.1, 2.4, 2.8, 1.5, 1.8, 2.0],
        "candidate_junctions_count": [4, 8, 15, 2, 5, 9],
        "provenance": ["SYNTHETIC DEMONSTRATION DATA"] * 6
    })

if workspace == "Overview & Data Provenance":
    st.subheader("1. Platform Overview & Master Ingested Phenotypes")
    st.markdown("**ROOTSCOPE** is a dataset-agnostic plant root spatiotemporal phenotyping and predictive platform. This release unifies advanced computer vision modeling, skeletal topology analysis, non-uniform longitudinal trajectories, unsupervised category discovery, and leakage-resistant group cross-validated forecast modeling.")
    st.dataframe(df_master, use_container_width=True)
    st.metric("Active Records Count", len(df_master))

elif workspace == "RootVision AI Segmenter":
    st.subheader("2. Spatial Morphological & Topological Skeletonization")
    st.markdown("Upload a root grayscale mask image to evaluate connectivity-aware geodesic active lengths, EDT-based local diameter profiles, and clustered junction centers.")
    
    uploaded_file = st.file_uploader("Upload Root Grayscale Mask Image", type=["png", "jpg"])
    if uploaded_file is not None:
        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        img = cv2.imdecode(file_bytes, cv2.IMREAD_GRAYSCALE)
        st.image(img, caption="Uploaded Image", width=300)

        # Process the uploaded image mask
        binary = RootTopologyEngine.binarize_image(img)
        topo = RootTopologyEngine.analyze_skeleton(binary)

        col1, col2, col3 = st.columns(3)
        col1.metric("Geodesic Length (px)", f"{topo['geodesic_length_px']:.2f}")
        col2.metric("Mean EDT Diameter (px)", f"{topo['mean_diameter_px']:.3f}")
        col3.metric("Clustered Junctions", topo["clustered_junctions_count"])
    else:
        st.info("Please upload an image mask to view real-time skeleton properties.")

elif workspace == "RootDynamics Trajectory Analysis":
    st.subheader("3. Spatiotemporal Trajectory Analysis")
    st.markdown("Computes irregular time-interval derivatives (velocity and acceleration) and calculates trajectory divergence alignments using Sakoe-Chiba constraints.")
    
    # Display velocity derivatives
    derivs = RootTrajectoryEngine.calculate_derivatives(df_master, feature_cols=["length_px", "mean_diameter_px"])
    st.write("### Calculated Trajectory Derivatives (Velocity & Acceleration)")
    st.dataframe(derivs, use_container_width=True)

    st.write("### Constrained Dynamic Time Warping (DTW) Demonstration")
    s1 = [10.0, 30.0, 80.0, 150.0]
    s2 = [12.0, 25.0, 75.0, 148.0]
    dist = ConstrainedDTW.dtw_distance(s1, s2, window=2)
    
    col1, col2 = st.columns(2)
    col1.write(f"**Series A (Scenario 1):** {s1}")
    col1.write(f"**Series B (Scenario 2):** {s2}")
    col2.metric("Constrained DTW Distance (w=2)", f"{dist:.4f}")

elif workspace == "RootDiscovery Cohort Clustering":
    st.subheader("4. Unsupervised Phenotype Discovery")
    st.markdown("Uses Standard Scaling, PCA dimensional reduction, K-Means clustering, and Isolation Forest anomaly profiling to group phenotyping records.")
    
    feature_cols = ["length_px", "mean_diameter_px", "candidate_junctions_count"]
    feature_cols = [c for c in feature_cols if c in df_master.columns]
    
    if len(df_master) >= 2:
        df_clustered, var_ratio, centers = RootDiscoveryEngine.analyze_unsupervised(df_master, feature_cols, n_clusters=2)
        st.dataframe(df_clustered, use_container_width=True)
        st.write("**PCA Explained Variance Ratio:**", var_ratio)
        st.info("⚠️ Scientific Note: These cohorts represent speculative mathematical clusters and do not define true biological classifications.")
    else:
        st.warning("Insufficient dataset size to cluster phenotypes.")

elif workspace == "RootForecast Predictive Engine":
    st.subheader("5. Grouped Chronological Predictive Modeling Engine")
    st.markdown("Applies GroupKFold cross-validation grouped strictly by biological rhizobox replicates to guarantee leakage-free forecast evaluations.")
    
    features = ["mean_diameter_px", "candidate_junctions_count"]
    features = [f for f in features if f in df_master.columns]
    target = "length_px"
    
    if len(df_master["rhizobox_id"].unique()) >= 2:
        preds, metrics = RootForecastEngine.train_and_cross_validate(df_master, features, target, n_splits=2)
        if preds is not None:
            st.write("### Cross-Validated Performance Evaluation Metrics")
            st.write(metrics)
        else:
            st.warning(metrics)
    else:
        st.warning("Insufficient distinct rhizobox groups to run cross-validation.")

elif workspace == "RootSpectra Analysis":
    st.subheader("6. Multi-Modal Hyperspectral Signature Module")
    st.markdown("**SYNTHETIC DEMONSTRATION DATA**: The curve below models the organic vegetative chlorophyll 'red-edge' profile typical of real root tissues.")

    wavelengths, reflectance = RootSpectralEngine.generate_synthetic_signature()
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(wavelengths, reflectance, label="Simulated Root Reflectance", color="crimson", linewidth=2.5)
    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel("Reflectance")
    ax.set_title("Synthetic Reflectance Signature Curve")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend()
    st.pyplot(fig)
