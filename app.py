import streamlit as st
import os
import sys
import numpy as np
import pandas as pd
import cv2
import matplotlib.pyplot as plt
from pathlib import Path
import platform
from io import BytesIO

# Configure local imports
sys.path.append(os.path.abspath(os.path.dirname(__file__)))
from rootscope.rootvision.topology import RootTopologyEngine
from rootscope.rootvision.validation import (
    VALIDATION_CONDITIONS,
    evaluate_synthetic_sample,
    generate_synthetic_root_sample,
    run_validation_benchmark,
)
from rootscope.rootvision.workflow import (
    analyze_root_image,
    calibrate_measurements,
)
from rootscope.rootdynamics.trajectory import RootTrajectoryEngine, ConstrainedDTW
from rootscope.discovery.clustering import RootDiscoveryEngine
from rootscope.forecast.predictive import RootForecastEngine
from rootscope.research import (
    EXPERIMENT_COMPARISON,
    build_temporal_forecast_cases,
    build_prediction_error_table,
    classify_provenance,
    repeated_observation_groups,
    validate_master_observations,
)
from rootscope.spectra.spectral_analysis import RootSpectralEngine
from rootscope.reports import (
    build_markdown_report,
    build_report_archive,
    dataframe_csv_bytes,
)

APP_ROOT = Path(__file__).resolve().parent


def encode_png(image):
    if image.ndim == 3 and image.shape[2] == 3:
        image_to_encode = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    elif image.ndim == 3 and image.shape[2] == 4:
        image_to_encode = cv2.cvtColor(image, cv2.COLOR_RGBA2BGRA)
    else:
        image_to_encode = image
    success, encoded = cv2.imencode(".png", image_to_encode)
    if not success:
        raise RuntimeError("Could not encode an image for the research report.")
    return encoded.tobytes()

st.set_page_config(page_title="ROOTSCOPE Scientific Platform v4.0", layout="wide")
st.markdown(
    """
    <style>
    :root {
        --forest: #183C32;
        --evergreen: #102B25;
        --ivory: #F5F2E9;
        --sage: #A8B99A;
        --terracotta: #B87558;
        --charcoal: #28332E;
        --muted: #64736B;
        --line: #DCE2D7;
        --surface: #FFFEFA;
    }

    .stApp {
        background:
            radial-gradient(ellipse at 92% 3%, rgba(168, 185, 154, 0.13), transparent 28rem),
            var(--ivory);
        color: var(--charcoal);
    }
    [data-testid="stHeader"] { background: rgba(245, 242, 233, 0.84); }
    [data-testid="stMain"] > div { padding-top: 2rem; }
    [data-testid="stMainBlockContainer"] {
        max-width: 1440px;
        padding: 2.2rem clamp(1.1rem, 4vw, 3.5rem) 4rem;
    }
    h1, h2, h3, p, label, [data-testid="stMarkdownContainer"] {
        color: var(--charcoal);
    }
    h1, h2, h3 {
        font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
        letter-spacing: -0.035em;
    }
    [data-testid="stSidebar"] {
        background: var(--evergreen);
        border-right: 1px solid rgba(168, 185, 154, 0.24);
    }
    [data-testid="stSidebar"] > div:first-child {
        background:
            radial-gradient(ellipse at 0% 0%, rgba(168, 185, 154, 0.14), transparent 19rem),
            var(--evergreen);
    }
    [data-testid="stSidebar"] * { color: #F5F2E9; }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
        color: rgba(245, 242, 233, 0.68);
    }
    .sidebar-brand {
        padding: 1.15rem 0.8rem 1.25rem;
        margin: 0.35rem 0 1.3rem;
        border-bottom: 1px solid rgba(168, 185, 154, 0.25);
    }
    .sidebar-brand__name {
        color: #F5F2E9;
        font-size: 1.27rem;
        line-height: 1;
        font-weight: 750;
        letter-spacing: 0.12em;
    }
    .sidebar-brand__caption {
        margin-top: 0.55rem;
        color: #A8B99A;
        font-size: 0.68rem;
        letter-spacing: 0.16em;
        text-transform: uppercase;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] > label {
        color: #A8B99A;
        font-size: 0.7rem;
        font-weight: 700;
        letter-spacing: 0.13em;
        text-transform: uppercase;
        padding: 0 0.65rem 0.45rem;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] {
        gap: 0.35rem;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] label {
        min-height: 2.75rem;
        padding: 0.55rem 0.75rem;
        border: 1px solid transparent;
        border-radius: 0.65rem;
        transition: background 160ms ease, border-color 160ms ease, transform 160ms ease;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] label:hover {
        background: rgba(245, 242, 233, 0.08);
        border-color: rgba(168, 185, 154, 0.2);
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] label:has(input:checked) {
        background: rgba(168, 185, 154, 0.15);
        border-color: rgba(168, 185, 154, 0.38);
        box-shadow: inset 3px 0 0 var(--sage);
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] label:has(input:checked) p {
        color: #FFFFFF;
        font-weight: 650;
    }
    .brand-header {
        position: relative;
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 1.5rem;
        overflow: hidden;
        padding: clamp(1.4rem, 3vw, 2.4rem);
        margin-bottom: 2rem;
        border: 1px solid rgba(168, 185, 154, 0.24);
        border-radius: 1.1rem;
        background: linear-gradient(118deg, var(--evergreen), var(--forest) 72%, #25483B);
        box-shadow: 0 16px 38px rgba(16, 43, 37, 0.13);
    }
    .brand-header:after {
        content: "";
        position: absolute;
        width: 19rem;
        height: 19rem;
        right: -5rem;
        top: -11rem;
        border: 1px solid rgba(168, 185, 154, 0.23);
        border-radius: 50%;
        box-shadow: 0 0 0 1.6rem rgba(168, 185, 154, 0.035), 0 0 0 3.2rem rgba(168, 185, 154, 0.025);
        pointer-events: none;
    }
    .brand-header__identity {
        display: flex;
        align-items: center;
        gap: 1rem;
        min-width: 0;
    }
    .brand-header__mark {
        display: grid;
        flex: 0 0 3.5rem;
        width: 3.5rem;
        height: 3.5rem;
        place-items: center;
        border: 1px solid rgba(168, 185, 154, 0.5);
        border-radius: 1rem;
        background: rgba(245, 242, 233, 0.07);
    }
    .brand-header__mark svg { width: 2.15rem; height: 2.15rem; }
    .brand-header__wordmark {
        color: var(--ivory);
        font-size: clamp(1.65rem, 3vw, 2.35rem);
        font-weight: 760;
        letter-spacing: 0.12em;
        line-height: 1.05;
    }
    .brand-header__title {
        margin-top: 0.48rem;
        color: rgba(245, 242, 233, 0.82);
        font-size: clamp(0.82rem, 1.35vw, 1rem);
    }
    .brand-header__tag {
        z-index: 1;
        padding: 0.5rem 0.78rem;
        border: 1px solid rgba(168, 185, 154, 0.37);
        border-radius: 99px;
        color: #DCE7D6;
        background: rgba(16, 43, 37, 0.38);
        font-size: 0.67rem;
        font-weight: 700;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        white-space: nowrap;
    }
    .section-heading {
        margin: 0 0 1.2rem;
        padding: 0.15rem 0 1.15rem;
        border-bottom: 1px solid var(--line);
    }
    .section-heading__eyebrow {
        margin-bottom: 0.45rem;
        color: #71826F;
        font-size: 0.67rem;
        font-weight: 750;
        letter-spacing: 0.16em;
        text-transform: uppercase;
    }
    .section-heading__title {
        color: var(--forest);
        font-size: clamp(1.4rem, 2.5vw, 1.9rem);
        font-weight: 720;
        letter-spacing: -0.045em;
        line-height: 1.18;
    }
    .section-heading__subtitle {
        max-width: 58rem;
        margin-top: 0.55rem;
        color: var(--muted);
        font-size: 0.94rem;
        line-height: 1.65;
    }
    [data-testid="stMetric"] {
        min-height: 7.3rem;
        padding: 1.05rem 1.2rem;
        border: 1px solid var(--line);
        border-top: 3px solid var(--sage);
        border-radius: 0.85rem;
        background: var(--surface);
        box-shadow: 0 5px 16px rgba(24, 60, 50, 0.045);
    }
    [data-testid="stMetricLabel"] p {
        color: var(--muted);
        font-size: 0.75rem;
        font-weight: 650;
        letter-spacing: 0.025em;
    }
    [data-testid="stMetricValue"] {
        color: var(--forest);
        font-weight: 740;
        letter-spacing: -0.04em;
    }
    [data-testid="stDataFrame"], [data-testid="stTable"] {
        overflow: hidden;
        border: 1px solid var(--line);
        border-radius: 0.85rem;
        background: var(--surface);
    }
    [data-testid="stFileUploader"] section {
        border: 1px dashed #9AAD96;
        border-radius: 0.9rem;
        background: rgba(255, 254, 250, 0.74);
    }
    [data-testid="stAlert"] {
        border-radius: 0.75rem;
    }
    .stButton > button {
        border-radius: 0.65rem;
        border-color: var(--forest);
        color: var(--forest);
    }
    .stButton > button:hover {
        border-color: var(--forest);
        color: #FFFFFF;
        background: var(--forest);
    }
    [data-testid="stCaptionContainer"] {
        color: var(--muted);
    }
    @media (max-width: 760px) {
        [data-testid="stMainBlockContainer"] { padding: 1.15rem 1rem 2.5rem; }
        .brand-header { align-items: flex-start; margin-bottom: 1.4rem; }
        .brand-header__tag { display: none; }
        .brand-header__mark { flex-basis: 2.9rem; width: 2.9rem; height: 2.9rem; }
        [data-testid="stMetric"] { min-height: 6.4rem; padding: 0.85rem; }
    }
    @media (prefers-reduced-motion: reduce) {
        *, *:before, *:after { scroll-behavior: auto !important; transition-duration: 0.01ms !important; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <header class="brand-header">
      <div class="brand-header__identity">
        <div class="brand-header__mark" aria-hidden="true">
          <svg viewBox="0 0 48 48" fill="none" xmlns="http://www.w3.org/2000/svg">
            <path d="M24 7v18m0-7c-7 0-11-4-12-10 7 0 11 3 12 10Zm0 4c7 0 11-4 12-10-7 0-11 3-12 10ZM24 25c-1 6-7 8-7 16m7-16c2 6 8 8 8 16m-8-16v20m-7-11-5 5m20-5 5 5"
              stroke="#A8B99A" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>
          </svg>
        </div>
        <div>
          <div class="brand-header__wordmark">ROOTSCOPE</div>
          <div class="brand-header__title">Plant root phenotyping · research analytics</div>
        </div>
      </div>
      <div class="brand-header__tag">Scientific platform&nbsp; / &nbsp;v4.0</div>
    </header>
    """,
    unsafe_allow_html=True,
)


def render_section(title, subtitle, number):
    st.markdown(
        f"""
        <section class="section-heading">
          <div class="section-heading__eyebrow">Research module {number:02d}</div>
          <div class="section-heading__title">{title}</div>
          <div class="section-heading__subtitle">{subtitle}</div>
        </section>
        """,
        unsafe_allow_html=True,
    )

# Sidebar Navigation
st.sidebar.markdown(
    """
    <div class="sidebar-brand">
      <div class="sidebar-brand__name">ROOTSCOPE</div>
      <div class="sidebar-brand__caption">Research workspace</div>
    </div>
    """,
    unsafe_allow_html=True,
)
workspace = st.sidebar.radio("Select Module:", [
    "Overview & Data Provenance",
    "Research Explorer",
    "RootVision Validation Lab",
    "RootVision Image Analysis",
    "RootDynamics Trajectory Analysis",
    "RootDiscovery Cohort Clustering",
    "RootForecast Predictive Engine",
    "RootSpectra Analysis",
    "Experiment Comparison",
    "AI Methods & Validation",
])

# Consistent Transparently-Labeled Master Dataset
master_csv_path = APP_ROOT / "data" / "ROOTSCOPE_Master_Root_Phenotypes.csv"
if not master_csv_path.is_file():
    st.error(f"Required master phenotype dataset is missing: {master_csv_path.name}")
    st.stop()
try:
    df_master = validate_master_observations(pd.read_csv(master_csv_path))
except ValueError as exc:
    st.error(f"Master phenotype dataset failed validation: {exc}")
    st.stop()

if workspace == "Overview & Data Provenance":
    render_section(
        "Platform overview & master phenotypes",
        "A research prototype for inspecting root architecture and development. Start with the bundled observations, then trace measurements through image analysis and exploratory modeling.",
        1,
    )
    overview_cols = st.columns(3)
    overview_cols[0].metric("Observations", len(df_master))
    overview_cols[1].metric("Rhizobox groups", df_master["rhizobox_id"].nunique())
    overview_cols[2].metric("Recorded provenance", classify_provenance(df_master))
    st.info(
        "All bundled phenotype rows are synthetic validation observations, not biological "
        "crop data. This platform demonstrates analysis workflows; it does not establish "
        "crop-yield or food-security outcomes."
    )
    st.caption(
        "Root phenotyping is relevant to agricultural research because root traits "
        "reflect how plants explore soil for water and nutrients. This is the research "
        "motivation, not evidence that ROOTSCOPE improves those outcomes."
    )
    st.markdown(
        """
        **Judge walkthrough:** (1) inspect provenance and a rhizobox series in Research
        Explorer; (2) use RootVision Validation Lab to compare synthetic ground truth
        against measured output; (3) upload and analyze an image with explicit threshold
        and calibration controls; (4) review trajectories and grouped comparisons; (5)
        inspect same-time model diagnostics and the preserved historical experiment;
        (6) finish with AI Methods & Validation and the evidence boundary.
        """
    )
    st.dataframe(df_master, width="stretch")

elif workspace == "Research Explorer":
    render_section(
        "Research Explorer",
        "Follow selected observations from the master phenotype table through architecture review, trajectory visualization, and group-held-out prediction diagnostics.",
        2,
    )
    st.caption(
        f"Observation provenance: **{classify_provenance(df_master)}**. "
        "Values and predictions shown here are tied to the selected rows and their recorded source."
    )

    required_columns = {
        "rhizobox_id",
        "time_days",
        "length_px",
        "mean_diameter_px",
        "candidate_junctions_count",
    }
    if not required_columns.issubset(df_master.columns):
        st.warning(
            "The current dataset is missing columns required for the research explorer: "
            + ", ".join(sorted(required_columns - set(df_master.columns)))
        )
        st.dataframe(df_master, width="stretch")
    else:
        group_options = sorted(df_master["rhizobox_id"].dropna().astype(str).unique())
        if not group_options:
            st.info("No rhizobox observations are available to explore.")
        else:
            selected_group = st.selectbox(
                "Select a rhizobox observation series",
                group_options,
                key="research_group",
            )
            group_observations = df_master[
                df_master["rhizobox_id"].astype(str) == selected_group
            ].sort_values("time_days")
            available_times = group_observations["time_days"].tolist()
            selected_times = st.multiselect(
                "Select time points for trajectory comparison",
                available_times,
                default=available_times,
                key="research_selected_times",
            )
            if not selected_times:
                st.warning("Select at least one time point; using the full series.")
                selected_times = available_times
            group_observations = group_observations[
                group_observations["time_days"].isin(selected_times)
            ]
            latest = group_observations.iloc[-1]
            st.subheader("Selected phenotype observations")
            st.dataframe(group_observations, width="stretch")

            metric_cols = st.columns(3)
            metric_cols[0].metric(
                "Recorded time points", int(group_observations["time_days"].nunique())
            )
            metric_cols[1].metric(
                "Latest root length", f"{latest['length_px']:.2f} px"
            )
            metric_cols[2].metric(
                "Latest mean diameter", f"{latest['mean_diameter_px']:.2f} px"
            )

            st.subheader("Observed architecture over time")
            st.caption(
                "These measurements are read directly from the selected master-dataset rows. "
                "Length and diameter are in pixels; candidate junctions are counts."
            )
            if group_observations["time_days"].nunique() > 1:
                fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
                fig.patch.set_facecolor("#FFFEFA")
                architecture_features = [
                    ("length_px", "Root length", "Length (px)", "#183C32"),
                    ("mean_diameter_px", "Mean diameter", "Diameter (px)", "#B87558"),
                    (
                        "candidate_junctions_count",
                        "Candidate junctions",
                        "Count",
                        "#71826F",
                    ),
                ]
                for axis, (column, title, y_label, color) in zip(
                    axes, architecture_features
                ):
                    axis.set_facecolor("#FFFEFA")
                    axis.plot(
                        group_observations["time_days"],
                        group_observations[column],
                        marker="o",
                        linewidth=2.3,
                        markersize=5,
                        color=color,
                        label=title,
                    )
                    axis.set_title(title, loc="left", color="#183C32", fontsize=11)
                    axis.set_xlabel("Time (days)", color="#28332E")
                    axis.set_ylabel(y_label, color="#28332E")
                    axis.grid(True, linestyle=(0, (3, 4)), color="#DCE2D7")
                    axis.tick_params(colors="#64736B", labelsize=8)
                    axis.legend(frameon=False, labelcolor="#28332E", fontsize=8)
                    axis.spines["top"].set_visible(False)
                    axis.spines["right"].set_visible(False)
                    axis.spines["left"].set_color("#C8D2C6")
                    axis.spines["bottom"].set_color("#C8D2C6")
                fig.tight_layout(pad=1.5)
                st.pyplot(fig, width="stretch")

                st.subheader("Derived growth rates")
                st.caption(
                    "RootDynamics computes finite-difference derivatives from the selected "
                    "group's recorded time points; velocity is px/day, acceleration is "
                    "px/day², and relative growth is day⁻¹."
                )
                group_derivatives = RootTrajectoryEngine.calculate_derivatives(
                    group_observations,
                    feature_cols=["length_px", "mean_diameter_px"],
                )
                st.dataframe(group_derivatives, width="stretch")
            else:
                st.info(
                    "Only one distinct observation time is available for this rhizobox; "
                    "a developmental trajectory cannot be visualized."
                )

            repeated_groups = repeated_observation_groups(df_master)
            other_groups = [
                group
                for group in repeated_groups
                if group != selected_group
            ]
            if other_groups:
                dtw_col, distance_col = st.columns([2, 1])
                comparison_group = dtw_col.selectbox(
                    "Compare trajectory with",
                    other_groups,
                    key="research_dtw_group",
                )
                comparison_observations = df_master[
                    df_master["rhizobox_id"].astype(str) == comparison_group
                ].sort_values("time_days")
                comparison_observations = comparison_observations[
                    comparison_observations["time_days"].isin(selected_times)
                ]
                dtw_distance = ConstrainedDTW.dtw_distance(
                    group_observations["length_px"].to_numpy(),
                    comparison_observations["length_px"].to_numpy(),
                    window=2,
                )
                distance_col.metric(
                    "Constrained DTW distance",
                    f"{dtw_distance:.2f} px",
                )
                st.caption(
                    "DTW compares the ordered length-value sequences with window=2. "
                    "It does not use elapsed-time spacing and is not a biological "
                    "similarity score."
                )
            else:
                st.info("A second repeated series is required for trajectory comparison.")

            if other_groups:
                st.subheader("Root-system comparison")
                st.caption(
                    "Group-level differences are descriptive comparisons within this "
                    f"{classify_provenance(df_master).lower()} dataset, not biological findings."
                )
                comparison_derivatives = RootTrajectoryEngine.calculate_derivatives(
                    comparison_observations,
                    feature_cols=["length_px", "mean_diameter_px"],
                ).iloc[0]
                selected_derivatives = RootTrajectoryEngine.calculate_derivatives(
                    group_observations,
                    feature_cols=["length_px", "mean_diameter_px"],
                ).iloc[0]
                comparison_latest = comparison_observations.iloc[-1]
                selected_metrics = {
                    "Latest total root length (px)": float(latest["length_px"]),
                    "Latest mean diameter (px)": float(latest["mean_diameter_px"]),
                    "Latest candidate junction count": int(
                        latest["candidate_junctions_count"]
                    ),
                    "Latest length velocity (px/day)": float(
                        selected_derivatives["length_px_velocity"]
                    ),
                    "Latest length acceleration (px/day²)": float(
                        selected_derivatives["length_px_acceleration"]
                    ),
                    "Constrained DTW length distance (px)": float(dtw_distance),
                }
                comparison_metrics = {
                    "Latest total root length (px)": float(
                        comparison_latest["length_px"]
                    ),
                    "Latest mean diameter (px)": float(
                        comparison_latest["mean_diameter_px"]
                    ),
                    "Latest candidate junction count": int(
                        comparison_latest["candidate_junctions_count"]
                    ),
                    "Latest length velocity (px/day)": float(
                        comparison_derivatives["length_px_velocity"]
                    ),
                    "Latest length acceleration (px/day²)": float(
                        comparison_derivatives["length_px_acceleration"]
                    ),
                    "Constrained DTW length distance (px)": float(dtw_distance),
                }
                comparison_frame = pd.DataFrame(
                    {
                        "measure": list(selected_metrics),
                        selected_group: list(selected_metrics.values()),
                        comparison_group: list(comparison_metrics.values()),
                    }
                )
                st.dataframe(comparison_frame, width="stretch")
                selected_comparison_rows = pd.concat(
                    [
                        group_observations.assign(comparison_group=selected_group),
                        comparison_observations.assign(
                            comparison_group=comparison_group
                        ),
                    ],
                    ignore_index=True,
                )
                st.download_button(
                    "Download selected group observations (CSV)",
                    dataframe_csv_bytes(selected_comparison_rows),
                    file_name="rootscope_selected_group_comparison.csv",
                    mime="text/csv",
                    key="download_group_comparison",
                )
                st.download_button(
                    "Download calculated group comparison (CSV)",
                    dataframe_csv_bytes(comparison_frame),
                    file_name="rootscope_group_comparison_metrics.csv",
                    mime="text/csv",
                    key="download_group_comparison_metrics",
                )
                explorer_report = build_markdown_report(
                    title="ROOTSCOPE Research Explorer comparison",
                    provenance=classify_provenance(selected_comparison_rows),
                    observation_count=len(selected_comparison_rows),
                    independent_group_count=selected_comparison_rows[
                        "rhizobox_id"
                    ].nunique(),
                    methods=[
                        "Observed phenotype rows were compared by rhizobox.",
                        "Velocity and acceleration use finite differences over recorded time points.",
                        "Constrained DTW uses the ordered length sequences with window=2 and does not model elapsed-time spacing.",
                    ],
                    configuration={
                        "Groups": f"{selected_group} vs {comparison_group}",
                        "Data source": "Bundled master phenotype CSV",
                    },
                    results={
                        "Constrained DTW length distance (px)": f"{dtw_distance:.4f}",
                        "Group comparison metrics": comparison_frame.to_dict(
                            orient="records"
                        ),
                    },
                    limitations=[
                        "Bundled observations are synthetic validation data.",
                        "Group differences and sequence distances are mathematical descriptions, not biological conclusions.",
                        "Four synthetic rhizobox groups do not establish generalizable biological findings.",
                    ],
                    reproducibility={
                        "Python": platform.python_version(),
                        "NumPy": np.__version__,
                        "Pandas": pd.__version__,
                    },
                )
                st.download_button(
                    "Download comparison report (Markdown)",
                    explorer_report,
                    file_name="rootscope_research_comparison.md",
                    mime="text/markdown",
                    key="download_explorer_report",
                )

            st.subheader("Exploratory cohort context")
            discovery_features = [
                column
                for column in (
                    "length_px",
                    "mean_diameter_px",
                    "candidate_junctions_count",
                )
                if column in df_master.columns
            ]
            if len(df_master) >= 2 and discovery_features:
                discovered, variance_ratio, _ = RootDiscoveryEngine.analyze_unsupervised(
                    df_master,
                    discovery_features,
                    n_clusters=2,
                )
                selected_discoveries = discovered[
                    discovered["rhizobox_id"].astype(str) == selected_group
                ].sort_values("time_days")
                st.caption(
                    "Unsupervised mathematical groupings only; cluster IDs and anomaly "
                    "flags are not validated biological categories."
                )
                st.write(
                    "PCA explained variance ratio:",
                    [round(float(value), 4) for value in variance_ratio],
                )
                st.dataframe(
                    selected_discoveries[
                        [
                            column
                            for column in (
                                "species",
                                "rhizobox_id",
                                "time_days",
                                "cluster",
                                "anomaly",
                            )
                            if column in selected_discoveries.columns
                        ]
                    ],
                    width="stretch",
                )
            else:
                st.info("At least two observations are required for cohort exploration.")

            st.subheader("Future-forecast readiness audit")
            temporal_cases = build_temporal_forecast_cases(
                df_master,
                lookback=3,
            )
            st.caption(
                "Each candidate uses the three most recent measurements strictly before "
                "its target time. This audits temporal separation; it does not train a "
                "forecast model or validate future performance."
            )
            if temporal_cases.empty:
                st.warning(
                    "No rhizobox has three prior measurements plus a later target; "
                    "a one-step forecast cohort cannot be constructed."
                )
            else:
                st.dataframe(
                    temporal_cases[
                        [
                            "rhizobox_id",
                            "forecast_origin_time",
                            "target_time",
                            "length_px_lag_1",
                            "length_px_lag_2",
                            "length_px_lag_3",
                            "target_value",
                            "provenance",
                        ]
                    ],
                    width="stretch",
                )
                st.warning(
                    f"Only {len(temporal_cases)} independent rhizobox forecast cases are "
                    f"available ({classify_provenance(temporal_cases)}). No future-forecast performance metrics are "
                    "reported from this sample."
                )

            st.subheader("Source mask and RootVision measurements")
            selected_time = st.selectbox(
                "Select an observed time point",
                group_observations["time_days"].tolist(),
                key="research_time",
            )
            selected_row = group_observations[
                group_observations["time_days"] == selected_time
            ].iloc[0]
            species = str(selected_row["species"]) if "species" in selected_row else ""
            time_token = str(int(float(selected_time)))
            mask_path = (
                APP_ROOT
                / "data"
                / f"{species}_{selected_group}_t{time_token}.png"
            )
            if mask_path.is_file():
                source_mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
                if source_mask is None:
                    st.error(f"The source mask could not be decoded: {mask_path.name}")
                else:
                    mask_col, result_col = st.columns([1, 2])
                    mask_col.image(
                        source_mask,
                        caption=f"Source mask · {mask_path.name}",
                        width="stretch",
                    )
                    topology = RootTopologyEngine.analyze_skeleton(
                        RootTopologyEngine.binarize_image(source_mask)
                    )
                    result_metrics = result_col.columns(3)
                    result_metrics[0].metric(
                        "Geodesic length", f"{topology['geodesic_length_px']:.2f} px"
                    )
                    result_metrics[1].metric(
                        "Mean EDT diameter",
                        f"{topology['mean_diameter_px']:.3f} px",
                    )
                    result_metrics[2].metric(
                        "Clustered junctions",
                        topology["clustered_junctions_count"],
                    )
                    result_col.caption(
                        "Computed from this mask by RootVision using Otsu thresholding, "
                        "skeletonization, Euclidean distance transform, and connected-component "
                        "labeling. These are image-derived estimates, not ground-truth labels."
                    )
            else:
                st.info(
                    "No bundled mask file matches this selected group and time point. "
                    "The tabular observations remain available above."
                )

            st.subheader("Group-held-out prediction review")
            st.caption(
                "Fresh cross-validated predictions on the current master dataset; these are "
                "not the historical static-versus-temporal experiment results below. "
                "The split holds out rhizobox groups, not future time periods."
            )
            forecast_features = [
                column
                for column in ("mean_diameter_px", "candidate_junctions_count")
                if column in df_master.columns
            ]
            group_count = df_master["rhizobox_id"].nunique()
            if not forecast_features or group_count < 2:
                st.info(
                    "At least two rhizobox groups and available model features are required "
                    "for group-held-out predictions."
                )
            else:
                predictions, validation = RootForecastEngine.train_and_cross_validate(
                    df_master,
                    forecast_features,
                    "length_px",
                    n_splits=2,
                )
                if predictions is None:
                    st.warning(validation.get("error", "Cross-validation was not available."))
                else:
                    prediction_errors = build_prediction_error_table(
                        df_master, predictions, "length_px"
                    )
                    validation_columns = st.columns(4)
                    validation_columns[0].metric(
                        "Model MAE", f"{validation['overall_model_mae']:.2f} px"
                    )
                    validation_columns[1].metric(
                        "Model RMSE", f"{validation['overall_model_rmse']:.2f} px"
                    )
                    validation_columns[2].metric(
                        "Model R²",
                        (
                            f"{validation['overall_model_r2']:.4f}"
                            if validation["overall_model_r2"] is not None
                            else "Not reported"
                        ),
                    )
                    validation_columns[3].metric(
                        "Held-out groups",
                        validation["independent_groups_count"],
                    )
                    validation_summary = pd.DataFrame(
                        [
                            {
                                "comparison": "Random forest",
                                "MAE (px)": validation["overall_model_mae"],
                                "RMSE (px)": validation["overall_model_rmse"],
                                "R²": validation["overall_model_r2"],
                            },
                            {
                                "comparison": "Training-fold mean baseline",
                                "MAE (px)": validation["overall_baseline_mae"],
                                "RMSE (px)": validation["overall_baseline_rmse"],
                                "R²": validation["overall_baseline_r2"],
                            },
                        ]
                    )
                    st.dataframe(validation_summary, width="stretch")
                    st.caption(
                        "Features: "
                        + ", ".join(forecast_features)
                        + ". Scaling is fit inside each training fold. GroupKFold does not "
                        "establish chronological generalization or external biological validity. "
                        "Rows are repeated within only four independent synthetic groups, so "
                        "the row-level R² is descriptive and no confidence interval is estimated."
                    )
                    st.warning(
                        f"Only {validation['independent_groups_count']} independent "
                        "synthetic groups are available. Treat these metrics as a small "
                        "software demonstration, not a meaningful biological model "
                        "evaluation or generalization estimate."
                    )

                    selected_errors = prediction_errors[
                        prediction_errors["rhizobox_id"].astype(str) == selected_group
                    ].sort_values("time_days")
                    st.write(f"Observation-level errors · {selected_group}")
                    error_display_columns = [
                        column
                        for column in (
                            "species",
                            "rhizobox_id",
                            "time_days",
                            "provenance",
                            "observed_value",
                            "predicted_value",
                            "prediction_error",
                            "absolute_error",
                        )
                        if column in selected_errors.columns
                    ]
                    st.dataframe(
                        selected_errors[error_display_columns],
                        width="stretch",
                    )
                    error_fig, error_ax = plt.subplots(figsize=(8, 3.8))
                    error_fig.patch.set_facecolor("#FFFEFA")
                    error_ax.set_facecolor("#FFFEFA")
                    error_ax.plot(
                        selected_errors["time_days"],
                        selected_errors["observed_value"],
                        marker="o",
                        linewidth=2.2,
                        color="#183C32",
                        label="Observed length",
                    )
                    error_ax.plot(
                        selected_errors["time_days"],
                        selected_errors["predicted_value"],
                        marker="s",
                        linewidth=2.0,
                        linestyle="--",
                        color="#B87558",
                        label="Out-of-fold prediction",
                    )
                    error_ax.set_xlabel("Time (days)")
                    error_ax.set_ylabel("Root length (px)")
                    error_ax.set_title(
                        "Observed and predicted values", loc="left", color="#183C32"
                    )
                    error_ax.grid(True, linestyle=(0, (3, 4)), color="#DCE2D7")
                    error_ax.legend(frameon=False)
                    error_fig.tight_layout()
                    st.pyplot(error_fig, width="stretch")
                    st.write("Fold-level validation metrics")
                    st.dataframe(
                        pd.DataFrame(validation["folds"]), width="stretch"
                    )

elif workspace == "RootVision Validation Lab":
    render_section(
        "RootVision Validation Lab",
        "Benchmark classical thresholding and morphology on controlled synthetic masks with known construction geometry.",
        3,
    )
    st.warning(
        "Every image and measurement in this lab is synthetic software-validation "
        "material, not biological evidence. Segmentation overlap and measurement "
        "accuracy are separate outcomes."
    )

    config_cols = st.columns(3)
    resolution = config_cols[0].select_slider(
        "Image resolution (px)",
        options=[96, 128, 192, 256, 384, 512],
        value=256,
        key="validation_resolution",
    )
    diameter = config_cols[1].slider(
        "Known approximate diameter (px)",
        min_value=3,
        max_value=21,
        value=9,
        step=2,
        key="validation_diameter",
    )
    branches = config_cols[2].slider(
        "Known branch locations",
        min_value=0,
        max_value=5,
        value=2,
        key="validation_branches",
    )
    setting_cols = st.columns(3)
    orientation = setting_cols[0].slider(
        "Root orientation (degrees)",
        min_value=-90,
        max_value=90,
        value=0,
        step=15,
        key="validation_orientation",
    )
    seed = setting_cols[1].number_input(
        "Reproducible random seed",
        min_value=0,
        max_value=2_147_483_647,
        value=42,
        step=1,
        key="validation_seed",
    )
    replicates = setting_cols[2].slider(
        "Replicates per condition",
        min_value=1,
        max_value=10,
        value=3,
        key="validation_replicates",
    )
    severity_cols = st.columns(5)
    contrast_delta = severity_cols[0].slider(
        "Low-contrast intensity difference",
        min_value=1,
        max_value=120,
        value=30,
        key="validation_contrast_delta",
    )
    noise_sigma = severity_cols[1].slider(
        "Gaussian noise sigma",
        min_value=0,
        max_value=100,
        value=24,
        key="validation_noise_sigma",
    )
    gap_radius_factor = severity_cols[2].select_slider(
        "Gap radius × diameter",
        options=[0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0],
        value=1.0,
        key="validation_gap_factor",
    )
    low_resolution_factor = severity_cols[3].select_slider(
        "Downsample factor",
        options=[2, 3, 4, 6, 8, 12, 16],
        value=4,
        key="validation_resolution_factor",
    )
    illumination_variation = severity_cols[4].slider(
        "Illumination variation",
        min_value=0.0,
        max_value=0.8,
        value=0.42,
        step=0.05,
        key="validation_illumination_variation",
    )
    chosen_condition = st.selectbox(
        "Inspect image condition",
        VALIDATION_CONDITIONS,
        key="validation_condition",
    )

    sample = generate_synthetic_root_sample(
        resolution=resolution,
        diameter_px=diameter,
        branch_count=branches,
        orientation_degrees=orientation,
        contrast_delta=contrast_delta,
        noise_sigma=noise_sigma,
        gap_radius_factor=gap_radius_factor,
        low_resolution_factor=low_resolution_factor,
        illumination_variation=illumination_variation,
        condition=chosen_condition,
        seed=int(seed),
    )
    current_metrics = evaluate_synthetic_sample(sample)
    estimated_mask = RootTopologyEngine.binarize_image(sample.image)
    overlay = np.zeros((*sample.ground_truth_mask.shape, 3), dtype=np.uint8)
    truth = sample.ground_truth_mask > 0
    predicted = estimated_mask > 0
    overlay[truth] = (65, 145, 85)
    overlay[predicted] = (190, 75, 65)
    overlay[truth & predicted] = (235, 190, 65)

    st.subheader("Single-image ground truth and estimate")
    image_cols = st.columns(4)
    image_cols[0].image(
        sample.image, caption=f"Synthetic input · {chosen_condition}", clamp=True
    )
    image_cols[1].image(
        sample.ground_truth_mask, caption="Known construction mask", clamp=True
    )
    image_cols[2].image(
        estimated_mask, caption="Otsu-estimated mask", clamp=True
    )
    image_cols[3].image(
        overlay,
        caption="Overlay · green truth / red estimate / gold overlap",
        clamp=True,
    )
    st.caption(
        "Known length is the analytic sum of ideal Euclidean centerline segments; "
        "diameter is the requested raster brush width and is approximate after "
        "rasterization; junction truth is the number of constructed branch points."
    )
    measurement_table = pd.DataFrame(
        [
            {
                "Measurement": "Segmentation Dice",
                "Ground truth": "Binary mask",
                "RootVision estimate": f"{current_metrics['dice']:.4f}",
                "Error": "Overlap metric",
            },
            {
                "Measurement": "Segmentation IoU",
                "Ground truth": "Binary mask",
                "RootVision estimate": f"{current_metrics['iou']:.4f}",
                "Error": "Overlap metric",
            },
            {
                "Measurement": "Root length (px)",
                "Ground truth": f"{current_metrics['ground_truth_length_px']:.3f}",
                "RootVision estimate": f"{current_metrics['estimated_length_px']:.3f}",
                "Error": f"{current_metrics['length_absolute_error_px']:.3f} px absolute",
            },
            {
                "Measurement": "Approx. diameter (px)",
                "Ground truth": f"{current_metrics['ground_truth_diameter_px']:.3f}",
                "RootVision estimate": f"{current_metrics['estimated_diameter_px']:.3f}",
                "Error": f"{current_metrics['diameter_absolute_error_px']:.3f} px absolute",
            },
            {
                "Measurement": "Candidate junctions",
                "Ground truth": str(current_metrics["ground_truth_junctions"]),
                "RootVision estimate": str(current_metrics["estimated_junctions"]),
                "Error": str(current_metrics["junction_count_error"]),
            },
        ]
    )
    st.dataframe(measurement_table, width="stretch")
    st.caption(
        f"Precision {current_metrics['precision']:.3f} · recall "
        f"{current_metrics['recall']:.3f} · length relative error "
        f"{current_metrics['length_relative_error']:.3f} · diameter relative error "
        f"{current_metrics['diameter_relative_error']:.3f} · pipeline runtime "
        f"{current_metrics['runtime_ms']:.2f} ms on this environment."
    )

    st.subheader("Robustness across image conditions")
    benchmark = run_validation_benchmark(
        resolution=resolution,
        diameter_px=diameter,
        branch_count=branches,
        orientation_degrees=orientation,
        contrast_delta=contrast_delta,
        noise_sigma=noise_sigma,
        gap_radius_factor=gap_radius_factor,
        low_resolution_factor=low_resolution_factor,
        illumination_variation=illumination_variation,
        seed=int(seed),
        replicates=replicates,
    )
    summary = benchmark.groupby("condition", sort=False).agg(
        dice_mean=("dice", "mean"),
        dice_sd=("dice", "std"),
        iou_mean=("iou", "mean"),
        length_abs_error_px_mean=("length_absolute_error_px", "mean"),
        diameter_abs_error_px_mean=("diameter_absolute_error_px", "mean"),
        junction_count_error_mean=("junction_count_error", "mean"),
        runtime_ms_mean=("runtime_ms", "mean"),
    ).reset_index()
    st.dataframe(summary, width="stretch")
    figure, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    figure.patch.set_facecolor("#FFFEFA")
    for axis in axes:
        axis.set_facecolor("#FFFEFA")
        axis.tick_params(colors="#64736B")
        axis.grid(axis="y", linestyle=(0, (3, 4)), color="#DCE2D7")
        axis.set_axisbelow(True)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
    axes[0].bar(summary["condition"], summary["dice_mean"], color="#55745F")
    axes[0].set_ylabel("Dice coefficient")
    axes[0].set_ylim(0, 1)
    axes[0].tick_params(axis="x", rotation=35)
    axes[0].set_title("Segmentation overlap", loc="left", color="#183C32")
    axes[1].bar(
        summary["condition"],
        summary["length_abs_error_px_mean"],
        color="#B87558",
    )
    axes[1].set_ylabel("Mean absolute length error (px)")
    axes[1].tick_params(axis="x", rotation=35)
    axes[1].set_title("Measurement error", loc="left", color="#183C32")
    figure.tight_layout()
    summary_figure_buffer = BytesIO()
    figure.savefig(summary_figure_buffer, format="png", dpi=140, bbox_inches="tight")
    plt.close(figure)
    validation_visuals = {
        "synthetic_input.png": encode_png(sample.image),
        "known_ground_truth_mask.png": encode_png(sample.ground_truth_mask),
        "estimated_mask.png": encode_png(estimated_mask),
        "mask_overlay.png": encode_png(overlay),
        "condition_summary.png": summary_figure_buffer.getvalue(),
    }
    st.caption(
        "Error and overlap are calculated from each executed run. Replicate standard "
        "deviation is descriptive; repeated images share the same construction "
        "parameters and are not independent biological samples."
    )
    st.download_button(
        "Download raw benchmark results (CSV)",
        dataframe_csv_bytes(benchmark),
        file_name="rootscope_synthetic_validation_results.csv",
        mime="text/csv",
        key="download_validation_csv",
    )
    validation_report = build_markdown_report(
        title="ROOTSCOPE RootVision synthetic validation",
        provenance="Synthetic validation images with analytic construction geometry",
        observation_count=len(benchmark),
        independent_group_count=0,
        methods=[
            "Synthetic root-like binary geometry was rendered with the requested centerline, diameter, branch count, orientation, and resolution.",
            "Condition-specific contrast, noise, illumination, gaps, or downsample-upsample degradation was applied.",
            "Otsu thresholding and the existing RootVision topology measurements were run on every image.",
            "Dice, IoU, precision, recall, absolute and relative measurement errors, and runtime were calculated from the executed masks and outputs.",
        ],
        configuration={
            "Resolution": f"{resolution} x {resolution} px",
            "Approximate diameter": f"{diameter} px",
            "Known branches": branches,
            "Orientation": f"{orientation} degrees",
            "Low-contrast intensity difference": contrast_delta,
            "Gaussian noise sigma": noise_sigma,
            "Gap radius factor": gap_radius_factor,
            "Low-resolution downsample factor": low_resolution_factor,
            "Illumination variation": illumination_variation,
            "Seed": int(seed),
            "Replicates per condition": replicates,
        },
        results={
            "Selected condition": chosen_condition,
            "Selected run results": current_metrics,
            "Condition summary": summary.to_dict(orient="records"),
            "CSV data": "Download rootscope_synthetic_validation_results.csv from the app for all per-run measurements.",
        },
        limitations=[
            "All benchmark images are synthetic and do not establish performance on biological root images.",
            "Analytic centerline geometry and raster brush width are simplified ground truth; rasterization and skeletonization add discretization error.",
            "High mask overlap does not guarantee accurate length, diameter, or candidate-junction measurements.",
            "Candidate junctions are algorithmic candidates, not verified biological branch events.",
            "Runtime is a local single-run measurement and is not a hardware-independent performance benchmark.",
        ],
        visualizations=[
            f"visualizations/{name}" for name in validation_visuals
        ],
        reproducibility={
            "Random seed": int(seed),
            "Python": platform.python_version(),
            "NumPy": np.__version__,
            "OpenCV": cv2.__version__,
        },
    )
    st.download_button(
        "Download validation report (Markdown)",
        validation_report,
        file_name="rootscope_synthetic_validation_report.md",
        mime="text/markdown",
        key="download_validation_report",
    )
    st.download_button(
        "Download complete report bundle (Markdown, CSV, images)",
        build_report_archive(
            validation_report,
            dataframe_csv_bytes(benchmark),
            validation_visuals,
        ),
        file_name="rootscope_synthetic_validation_bundle.zip",
        mime="application/zip",
        key="download_validation_bundle",
    )

elif workspace == "RootVision Image Analysis":
    render_section(
        "Spatial morphology & topology",
        "Upload a grayscale root mask for conventional image processing: geodesic length, local diameter profiles, and candidate junction counts.",
        4,
    )

    st.info(
        "This is deterministic image processing, not a trained AI segmentation model. "
        "Results depend on mask quality, image resolution, and thresholding; there is "
        "no physical-scale calibration or expert reference measurement."
    )

    uploaded_file = st.file_uploader(
        "Upload a root image or grayscale mask",
        type=["png", "jpg", "jpeg", "tif", "tiff"],
        key="rootvision_upload",
    )
    if uploaded_file is not None:
        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        decoded = cv2.imdecode(file_bytes, cv2.IMREAD_UNCHANGED)
        if decoded is None:
            st.error("The uploaded file could not be decoded as an image.")
        else:
            if decoded.ndim == 3 and decoded.shape[2] == 3:
                uploaded_image = cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)
            elif decoded.ndim == 3 and decoded.shape[2] == 4:
                uploaded_image = cv2.cvtColor(decoded, cv2.COLOR_BGRA2RGBA)
            else:
                uploaded_image = decoded

            control_cols = st.columns(5)
            threshold_mode = control_cols[0].selectbox(
                "Threshold method", ["Otsu", "Manual"], key="rootvision_threshold_mode"
            )
            manual_threshold = control_cols[1].slider(
                "Manual threshold",
                min_value=0,
                max_value=255,
                value=127,
                disabled=threshold_mode == "Otsu",
                key="rootvision_threshold",
            )
            foreground_polarity = control_cols[2].selectbox(
                "Root intensity",
                ["Brighter than background", "Darker than background"],
                key="rootvision_polarity",
            )
            denoise = control_cols[3].selectbox(
                "Noise reduction",
                ["None", "Median", "Gaussian"],
                key="rootvision_denoise",
            )
            morphology = control_cols[4].selectbox(
                "Morphological cleanup",
                ["None", "Open", "Close", "Open then close"],
                key="rootvision_morphology",
            )
            kernel_cols = st.columns([1, 3])
            kernel_size = kernel_cols[0].select_slider(
                "Filter / morphology kernel",
                options=[1, 3, 5, 7],
                value=3,
                key="rootvision_kernel",
            )
            calibrated = kernel_cols[1].checkbox(
                "Provide explicit physical calibration (mm per pixel)",
                key="rootvision_calibrated",
            )
            mm_per_pixel = None
            if calibrated:
                mm_per_pixel = st.number_input(
                    "Known millimeters per pixel",
                    min_value=0.000001,
                    max_value=1000.0,
                    value=0.1,
                    step=0.01,
                    format="%.6f",
                    key="rootvision_mm_per_pixel",
                )

            try:
                image_result = analyze_root_image(
                    uploaded_image,
                    threshold_mode=threshold_mode,
                    threshold=manual_threshold,
                    foreground_polarity=foreground_polarity,
                    denoise=denoise,
                    morphology=morphology,
                    kernel_size=kernel_size,
                )
            except ValueError as exc:
                st.error(f"Image analysis could not be completed: {exc}")
            else:
                measurement = calibrate_measurements(
                    image_result.measurements, mm_per_pixel
                )
                if image_result.warnings:
                    for warning in image_result.warnings:
                        st.warning(warning)

                st.subheader("Image, mask, and skeleton review")
                image_cols = st.columns(4)
                image_cols[0].image(
                    uploaded_image,
                    caption="Original uploaded image",
                    clamp=True,
                )
                image_cols[1].image(
                    image_result.grayscale,
                    caption="Grayscale conversion",
                    clamp=True,
                )
                image_cols[2].image(
                    image_result.mask,
                    caption="Processed segmentation mask",
                    clamp=True,
                )
                image_cols[3].image(
                    image_result.skeleton,
                    caption="Skeleton used for topology estimates",
                    clamp=True,
                )
                metric_cols = st.columns(3)
                metric_cols[0].metric(
                    f"Geodesic length ({measurement['unit']})",
                    f"{measurement['length']:.3f}",
                )
                metric_cols[1].metric(
                    f"Mean EDT diameter ({measurement['unit']})",
                    f"{measurement['mean_diameter']:.3f}",
                )
                metric_cols[2].metric(
                    "Candidate junctions",
                    image_result.measurements["clustered_junctions_count"],
                )
                st.caption(
                    "Candidate junctions are computed from the skeleton topology; "
                    "they are not confirmed biological branching events. Diameter is "
                    "estimated from the Euclidean distance transform."
                )
                st.caption(
                    f"Calibration: {measurement['millimeters_per_pixel']} mm/px. "
                    "Without an explicit calibration, values remain in pixels."
                )

                image_report_rows = pd.DataFrame(
                    [
                        {
                            "file_name": uploaded_file.name,
                            "image_width_px": image_result.grayscale.shape[1],
                            "image_height_px": image_result.grayscale.shape[0],
                            "threshold_method": threshold_mode,
                            "foreground_polarity": foreground_polarity,
                            "manual_threshold": (
                                manual_threshold if threshold_mode == "Manual" else None
                            ),
                            "denoise": denoise,
                            "morphology": morphology,
                            "kernel_size": kernel_size,
                            "geodesic_length_px": image_result.measurements[
                                "geodesic_length_px"
                            ],
                            "mean_diameter_px": image_result.measurements[
                                "mean_diameter_px"
                            ],
                            "candidate_junctions_count": image_result.measurements[
                                "clustered_junctions_count"
                            ],
                            "millimeters_per_pixel": mm_per_pixel,
                            f"geodesic_length_{measurement['unit']}": measurement[
                                "length"
                            ],
                            f"mean_diameter_{measurement['unit']}": measurement[
                                "mean_diameter"
                            ],
                            "data_provenance": "User-supplied; not independently verified",
                            "quality_warnings": " | ".join(image_result.warnings),
                        }
                    ]
                )
                encoded_mask = encode_png(image_result.mask)
                downloads = st.columns(2)
                downloads[0].download_button(
                    "Download processed mask (PNG)",
                    encoded_mask,
                    file_name="rootscope_processed_mask.png",
                    mime="image/png",
                    key="download_processed_mask",
                )
                downloads[1].download_button(
                    "Download measurement report (CSV)",
                    dataframe_csv_bytes(image_report_rows),
                    file_name="rootscope_image_measurements.csv",
                    mime="text/csv",
                    key="download_image_csv",
                )

                image_markdown = build_markdown_report(
                    title="ROOTSCOPE uploaded image analysis",
                    provenance="User-supplied image; biological status not verified",
                    observation_count=1,
                    independent_group_count=None,
                    methods=[
                        "Image converted to grayscale.",
                        f"{threshold_mode} thresholding produced a binary mask.",
                        f"Noise reduction: {denoise}; morphological cleanup: {morphology}.",
                        "Skeletonization, 8-neighbor length, Euclidean distance transform, and candidate-junction labeling were computed.",
                    ],
                    configuration={
                        "Uploaded file": uploaded_file.name,
                        "Image shape": f"{image_result.grayscale.shape[1]} x {image_result.grayscale.shape[0]} px",
                        "Manual threshold (if selected)": (
                            manual_threshold if threshold_mode == "Manual" else "Not used"
                        ),
                        "Root intensity": foreground_polarity,
                        "Filter / morphology kernel": kernel_size,
                        "Calibration": (
                            f"{mm_per_pixel} mm/px"
                            if mm_per_pixel is not None
                            else "Not provided; results remain in px"
                        ),
                    },
                    results=image_report_rows.iloc[0].to_dict(),
                    limitations=[
                        "Input provenance and biological status were not independently verified.",
                        "No expert-annotated reference mask or physical measurement is supplied for this upload.",
                        "Candidate junctions are not validated biological branching points.",
                        *image_result.warnings,
                    ],
                    visualizations=[
                        "visualizations/original_upload.png",
                        "visualizations/grayscale_input.png",
                        "visualizations/processed_mask.png",
                        "visualizations/skeleton.png",
                    ],
                    reproducibility={
                        "Python": platform.python_version(),
                        "NumPy": np.__version__,
                        "OpenCV": cv2.__version__,
                    },
                )
                st.download_button(
                    "Download image analysis report (Markdown)",
                    image_markdown,
                    file_name="rootscope_image_analysis_report.md",
                    mime="text/markdown",
                    key="download_image_markdown",
                )
                st.download_button(
                    "Download complete image report bundle (Markdown, CSV, images)",
                    build_report_archive(
                        image_markdown,
                        dataframe_csv_bytes(image_report_rows),
                        {
                            "original_upload.png": encode_png(uploaded_image),
                            "grayscale_input.png": encode_png(image_result.grayscale),
                            "processed_mask.png": encoded_mask,
                            "skeleton.png": encode_png(image_result.skeleton),
                        },
                    ),
                    file_name="rootscope_image_analysis_bundle.zip",
                    mime="application/zip",
                    key="download_image_bundle",
                )
    else:
        st.info(
            "Upload a root image or mask to adjust segmentation, inspect the "
            "skeleton, and download measurements. No physical scale is assumed."
        )

elif workspace == "RootDynamics Trajectory Analysis":
    render_section(
        "Spatiotemporal trajectory analysis",
        "Explore irregular-interval growth derivatives and compare trajectories with constrained Dynamic Time Warping.",
        5,
    )

    st.caption(
        "The bundled observations used for these derivatives are synthetic validation "
        "data; they demonstrate calculations, not measured plant development."
    )

    # Display velocity derivatives
    derivs = RootTrajectoryEngine.calculate_derivatives(df_master, feature_cols=["length_px", "mean_diameter_px"])
    st.write("### Calculated Trajectory Derivatives (Velocity & Acceleration)")
    st.dataframe(derivs, width="stretch")

    st.write("### Constrained Dynamic Time Warping (DTW) Demonstration")
    st.caption(
        "The two sequences below are synthetic examples with no biological "
        "interpretation."
    )
    s1 = [10.0, 30.0, 80.0, 150.0]
    s2 = [12.0, 25.0, 75.0, 148.0]
    dist = ConstrainedDTW.dtw_distance(s1, s2, window=2)
    
    col1, col2 = st.columns(2)
    col1.write(f"**Series A (Scenario 1):** {s1}")
    col1.write(f"**Series B (Scenario 2):** {s2}")
    col2.metric("Constrained DTW Distance (w=2)", f"{dist:.4f}")

elif workspace == "RootDiscovery Cohort Clustering":
    render_section(
        "Unsupervised phenotype discovery",
        "Standardized features, PCA, K-Means, and Isolation Forest surface exploratory cohort structure and potential anomalies.",
        6,
    )

    st.caption(
        "This exploration uses the synthetic bundled phenotype table. Cluster IDs and "
        "anomaly flags are mathematical outputs, not biological classes or diagnoses."
    )

    feature_cols = ["length_px", "mean_diameter_px", "candidate_junctions_count"]
    feature_cols = [c for c in feature_cols if c in df_master.columns]
    
    if len(feature_cols) < 1:
        st.warning("No numeric architecture features are available for discovery.")
    elif len(df_master) >= 2:
        df_clustered, var_ratio, centers = RootDiscoveryEngine.analyze_unsupervised(df_master, feature_cols, n_clusters=2)
        st.dataframe(df_clustered, width="stretch")
        st.write("**PCA Explained Variance Ratio:**", var_ratio)
        st.info("⚠️ Scientific Note: These cohorts represent speculative mathematical clusters and do not define true biological classifications.")
    else:
        st.warning("Insufficient dataset size to cluster phenotypes.")

elif workspace == "RootForecast Predictive Engine":
    render_section(
        "Group-held-out contemporaneous estimation",
        "Estimate measured root length from diameter and junction measurements recorded on the same row. This is not a future forecast.",
        7,
    )
    st.warning(
        "The current model uses same-time features and target. GroupKFold tests held-out "
        "rhizobox groups, but it does not test prediction of future time points. Results "
        "below describe only synthetic, contemporaneous estimation."
    )

    features = ["mean_diameter_px", "candidate_junctions_count"]
    features = [f for f in features if f in df_master.columns]
    target = "length_px"
    
    if features and len(df_master["rhizobox_id"].unique()) >= 2:
        preds, metrics = RootForecastEngine.train_and_cross_validate(df_master, features, target, n_splits=2)
        if preds is not None:
            st.caption(
                f"Rows: {metrics['observation_count']} · independent rhizobox groups: "
                f"{metrics['independent_groups_count']} · features: {', '.join(features)} · "
                "target: same-row length_px (px)."
            )
            score_cols = st.columns(3)
            score_cols[0].metric(
                "Random forest MAE", f"{metrics['overall_model_mae']:.2f} px"
            )
            score_cols[1].metric(
                "Random forest RMSE", f"{metrics['overall_model_rmse']:.2f} px"
            )
            score_cols[2].metric(
                "Random forest R²",
                (
                    f"{metrics['overall_model_r2']:.4f}"
                    if metrics["overall_model_r2"] is not None
                    else "Not reported"
                ),
            )
            st.write("Grouped out-of-fold comparison")
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Model": "Random forest",
                            "MAE (px)": metrics["overall_model_mae"],
                            "RMSE (px)": metrics["overall_model_rmse"],
                            "R²": metrics["overall_model_r2"],
                        },
                        {
                            "Model": "Training-fold mean baseline",
                            "MAE (px)": metrics["overall_baseline_mae"],
                            "RMSE (px)": metrics["overall_baseline_rmse"],
                            "R²": metrics["overall_baseline_r2"],
                        },
                    ]
                ),
                width="stretch",
            )
            st.write("Fold assignment and metrics")
            st.dataframe(pd.DataFrame(metrics["folds"]), width="stretch")
            st.info(
                f"No confidence interval is estimated: only "
                f"{metrics['independent_groups_count']} synthetic independent groups "
                "are available. These are descriptive software-demonstration metrics, "
                "not a meaningful biological generalization evaluation."
            )
            st.subheader("Export model evaluation")
            model_summary = pd.DataFrame(
                [
                    {
                        "evaluation": "Grouped out-of-fold estimate",
                        "MAE_px": metrics["overall_model_mae"],
                        "RMSE_px": metrics["overall_model_rmse"],
                        "R2": metrics["overall_model_r2"],
                    },
                    {
                        "evaluation": "Training-fold mean baseline",
                        "MAE_px": metrics["overall_baseline_mae"],
                        "RMSE_px": metrics["overall_baseline_rmse"],
                        "R2": metrics["overall_baseline_r2"],
                    },
                ]
            )
            model_predictions = build_prediction_error_table(
                df_master, preds, target
            )
            model_figure, model_axes = plt.subplots(1, 2, figsize=(8, 3.5))
            for axis, metric, ylabel in zip(
                model_axes,
                ("MAE_px", "RMSE_px"),
                ("MAE (px)", "RMSE (px)"),
            ):
                axis.bar(
                    model_summary["evaluation"],
                    model_summary[metric],
                    color=["#183C32", "#A8B99A"],
                )
                axis.set_ylabel(ylabel)
                axis.tick_params(axis="x", rotation=18)
                axis.grid(axis="y", color="#DCE2D7", linestyle="--")
                axis.set_axisbelow(True)
                axis.spines["top"].set_visible(False)
                axis.spines["right"].set_visible(False)
            model_figure.tight_layout()
            model_figure_buffer = BytesIO()
            model_figure.savefig(
                model_figure_buffer, format="png", dpi=140, bbox_inches="tight"
            )
            plt.close(model_figure)
            model_visualizations = {
                "model_vs_baseline_metrics.png": model_figure_buffer.getvalue()
            }
            model_report = build_markdown_report(
                title="ROOTSCOPE grouped same-observation estimation",
                provenance=classify_provenance(df_master),
                observation_count=metrics["observation_count"],
                independent_group_count=metrics["independent_groups_count"],
                methods=[
                    "RandomForestRegressor with random_state=42.",
                    "GroupKFold held out all rows from each validation rhizobox.",
                    "StandardScaler was fitted only on the training partition within each fold.",
                    "The baseline predicts the corresponding training-fold target mean.",
                ],
                configuration={
                    "Features": ", ".join(features),
                    "Target": f"{target} (same observation row; px)",
                    "Split": "Two-fold GroupKFold by rhizobox_id",
                    "Source rows": len(df_master),
                    "Provenance": classify_provenance(df_master),
                },
                results={
                    "Out-of-fold model": {
                        "MAE_px": metrics["overall_model_mae"],
                        "RMSE_px": metrics["overall_model_rmse"],
                        "R2": metrics["overall_model_r2"],
                    },
                    "Training-fold mean baseline": {
                        "MAE_px": metrics["overall_baseline_mae"],
                        "RMSE_px": metrics["overall_baseline_rmse"],
                        "R2": metrics["overall_baseline_r2"],
                    },
                    "Fold metrics and group assignments": metrics["folds"],
                },
                limitations=[
                    "This is same-observation estimation, not future-time forecasting.",
                    "The bundled dataset is synthetic and has only four independent rhizobox groups.",
                    "Repeated rows and small group count make these descriptive scores unsuitable as biological generalization evidence.",
                    "No confidence interval or external validation cohort is available.",
                ],
                visualizations=["visualizations/model_vs_baseline_metrics.png"],
                reproducibility={
                    "Python": platform.python_version(),
                    "NumPy": np.__version__,
                    "Pandas": pd.__version__,
                    "Random forest seed": 42,
                },
            )
            st.download_button(
                "Download model evaluation report (Markdown)",
                model_report,
                file_name="rootscope_model_evaluation.md",
                mime="text/markdown",
                key="download_model_report",
            )
            st.download_button(
                "Download model report bundle (Markdown, predictions, chart)",
                build_report_archive(
                    model_report,
                    dataframe_csv_bytes(model_predictions),
                    model_visualizations,
                ),
                file_name="rootscope_model_evaluation_bundle.zip",
                mime="application/zip",
                key="download_model_bundle",
            )
        else:
            st.warning(metrics.get("error", "Cross-validation was not available."))
    else:
        st.warning(
            "At least two rhizobox groups and both model features are required for "
            "group-held-out estimation."
        )

elif workspace == "RootSpectra Analysis":
    render_section(
        "Spectral signature analysis",
        "Synthetic demonstration profile illustrating a chlorophyll-like red-edge transition; this visualization is not measured sample data.",
        8,
    )

    wavelengths, reflectance = RootSpectralEngine.generate_synthetic_signature()
    fig, ax = plt.subplots(figsize=(10, 4.5))
    fig.patch.set_facecolor("#FFFEFA")
    ax.set_facecolor("#FFFEFA")
    ax.plot(
        wavelengths,
        reflectance,
        label="Simulated root reflectance",
        color="#B87558",
        linewidth=2.8,
    )
    ax.set_xlabel("Wavelength (nm)", color="#28332E", labelpad=10)
    ax.set_ylabel("Reflectance", color="#28332E", labelpad=10)
    ax.set_title(
        "Synthetic reflectance signature",
        color="#183C32",
        fontsize=14,
        fontweight="bold",
        loc="left",
        pad=16,
    )
    ax.grid(True, linestyle=(0, (3, 4)), color="#DCE2D7", linewidth=0.8)
    ax.tick_params(colors="#64736B", labelsize=9)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color("#C8D2C6")
    ax.legend(frameon=False, labelcolor="#28332E", loc="upper left")
    fig.tight_layout(pad=1.7)
    st.pyplot(fig, width="stretch")

elif workspace == "Experiment Comparison":
    render_section(
        "Experiment 1 · static and temporal comparison",
        "Compare the historical mean baseline, static endpoint model, and temporal model using the reported validation metrics.",
        9,
    )
    st.caption(
        "Source: RootDynamics Experiment 1 report. The reported experiment is synthetic; "
        "its row-level predictions are not included in the report."
    )
    comparison = pd.DataFrame(EXPERIMENT_COMPARISON)
    metric_name = st.selectbox(
        "Select reported metric",
        ["MSE", "R²"],
        key="experiment_metric",
    )
    metric_column = "mse" if metric_name == "MSE" else "r2"
    metric_unit = "px²" if metric_name == "MSE" else "unitless"

    comparison_fig, comparison_ax = plt.subplots(figsize=(9, 4.2))
    comparison_fig.patch.set_facecolor("#FFFEFA")
    comparison_ax.set_facecolor("#FFFEFA")
    bars = comparison_ax.bar(
        comparison["model"],
        comparison[metric_column],
        color=["#9AA69B", "#183C32", "#B87558"],
        width=0.58,
    )
    comparison_ax.set_ylabel(f"{metric_name} ({metric_unit})")
    comparison_ax.set_title(
        f"Reported {metric_name} by model", loc="left", color="#183C32"
    )
    if metric_name == "MSE":
        comparison_ax.set_yscale("log")
        comparison_ax.set_ylabel("MSE (px², logarithmic scale)")
    else:
        comparison_ax.set_ylim(0, 1)
    comparison_ax.grid(axis="y", linestyle=(0, (3, 4)), color="#DCE2D7")
    comparison_ax.set_axisbelow(True)
    comparison_ax.tick_params(axis="x", rotation=12, colors="#28332E")
    comparison_ax.tick_params(axis="y", colors="#64736B")
    comparison_ax.spines["top"].set_visible(False)
    comparison_ax.spines["right"].set_visible(False)
    for bar, value in zip(bars, comparison[metric_column]):
        comparison_ax.annotate(
            f"{value:.4f}",
            (bar.get_x() + bar.get_width() / 2, bar.get_height()),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            color="#28332E",
            fontsize=9,
        )
    comparison_fig.tight_layout()
    st.pyplot(comparison_fig, width="stretch")
    st.dataframe(
        comparison.rename(
            columns={"model": "Model", "mse": "MSE (px²)", "r2": "R²"}
        ),
        width="stretch",
    )
    st.success(
        "In this reported experiment, the static endpoint model performed better than "
        "the temporal model on both metrics: lower MSE (1.0824 vs 3.0905) and higher "
        "R² (0.9993 vs 0.9981). This result does not establish that static models "
        "will generally outperform temporal methods."
    )

elif workspace == "AI Methods & Validation":
    render_section(
        "AI methods & validation",
        "A method-by-method account of what ROOTSCOPE computes, which components learn from data, and what the current evidence can support.",
        10,
    )
    method_table = pd.DataFrame(
        [
            {
                "Component": "RootVision",
                "Method class": "Conventional image processing",
                "Methods and outputs": (
                    "Otsu thresholding, skeletonization, 8-neighbor geodesic length, "
                    "Euclidean distance transform diameter, and connected-component "
                    "candidate junction counts."
                ),
                "Learning from data": "No",
            },
            {
                "Component": "RootDynamics",
                "Method class": "Numerical / mathematical",
                "Methods and outputs": (
                    "Irregular-time finite-difference derivatives and constrained "
                    "Dynamic Time Warping distance."
                ),
                "Learning from data": "No",
            },
            {
                "Component": "RootForecast",
                "Method class": "Supervised machine learning",
                "Methods and outputs": (
                    "RandomForestRegressor with StandardScaler; current interface uses "
                    "diameter and candidate junction count to predict length."
                ),
                "Learning from data": "Yes",
            },
            {
                "Component": "RootDiscovery",
                "Method class": "Unsupervised machine learning",
                "Methods and outputs": (
                    "StandardScaler, PCA, K-Means clusters, and Isolation Forest "
                    "anomaly scores."
                ),
                "Learning from data": "Yes",
            },
            {
                "Component": "RootSpectra",
                "Method class": "Parametric simulation / arithmetic",
                "Methods and outputs": (
                    "Synthetic reflectance curve and a wavelength-based NDVI proxy."
                ),
                "Learning from data": "No",
            },
        ]
    )
    st.dataframe(method_table, width="stretch")

    st.subheader("Five Big Ideas of AI")
    big_ideas = pd.DataFrame(
        [
            {
                "Idea": "Perception",
                "ROOTSCOPE example": (
                    "RootVision thresholds a supplied grayscale mask and derives "
                    "skeleton measurements."
                ),
                "What it does not establish": (
                    "No learned visual recognition or segmentation; outputs are not "
                    "ground-truth root annotations."
                ),
            },
            {
                "Idea": "Representation and Reasoning",
                "ROOTSCOPE example": (
                    "Pixels become length, diameter, candidate-junction, and trajectory "
                    "features; PCA and DTW summarize mathematical structure."
                ),
                "What it does not establish": (
                    "These are engineered numerical representations, not a biological "
                    "knowledge model or causal reasoning."
                ),
            },
            {
                "Idea": "Learning",
                "ROOTSCOPE example": (
                    "Random Forest regression, K-Means, and Isolation Forest fit "
                    "patterns to supplied tabular rows."
                ),
                "What it does not establish": (
                    "The bundled observations are synthetic; future-time and biological "
                    "generalization have not been validated."
                ),
            },
            {
                "Idea": "Natural Interaction",
                "ROOTSCOPE example": (
                    "Streamlit provides menus, selectors, upload controls, plots, and "
                    "tables for human exploration."
                ),
                "What it does not establish": (
                    "This is a conventional graphical interface, not natural-language "
                    "understanding or conversational AI."
                ),
            },
            {
                "Idea": "Social Impact",
                "ROOTSCOPE example": (
                    "Root architecture is a relevant subject in plant and agricultural "
                    "research."
                ),
                "What it does not establish": (
                    "No crop yield, resilience, resource-efficiency, or food-security "
                    "impact has been measured."
                ),
            },
        ]
    )
    st.dataframe(big_ideas, width="stretch")

    st.subheader("Training and validation")
    st.markdown(
        """
        - **Forecast model:** `RandomForestRegressor` is evaluated with `GroupKFold`; all
          observations from a rhizobox are held in the same fold. `StandardScaler` is fit
          only on each training fold. The current Explorer reports out-of-fold predictions
          and compares them with a training-fold mean baseline.
        - **Validation boundary:** GroupKFold holds out groups, not future time periods.
          It therefore does not demonstrate chronological forecasting, external-site
          generalization, or biological validity.
        - **Discovery:** K-Means and Isolation Forest produce exploratory mathematical
          groupings and anomaly flags. There are no ground-truth biological classes or
          independent validation labels in the supplied dataset.
        - **Historical static/temporal comparison:** displayed metrics are preserved from
          the Experiment 1 report. Its per-observation predictions are not supplied, so
          they cannot be independently reconstructed or plotted as residuals here.
        """
    )

    st.subheader("Data status and limitations")
    st.info(
        f"The bundled master table is classified as **{classify_provenance(df_master)}**. "
        "Its repeated time points support software-level trajectory demonstrations, "
        "but they are not real biological observations."
    )
    st.markdown(
        """
        - Bundled phenotype rows and root-mask images are labeled as synthetic validation
          material. RootVision measurements on those images remain algorithmic estimates,
          not verified ground truth.
        - The spectral curve is generated by a fixed mathematical function and is not
          measured hyperspectral data.
        - Pixel measurements have no physical-scale conversion without calibration.
        - The reported Experiment 1 metrics describe that experiment only; the Explorer's
          newly computed group-held-out metrics are a separate analysis of the current
          master table.
        """
    )
