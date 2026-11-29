# ROOTSCOPE: WAICY 2026 Research and Technical Audit

## Scope and score interpretation

WAICY describes its AI Showcase as a project that showcases an AI solution for a real-world problem. This review uses the seven categories and point weights supplied for this project: AI (25), Technical Skills (25), Problem Statement (10), Design (10), AI Ethics (10), Presentation and Communication (10), and Originality and Creativity (10). The WAICY 2026 guidebook is linked below; these scores are conservative project-team estimates, not official judge scores or a guarantee of placement.

## Current-state rubric gap matrix

This assessment describes the repository before the focused audit fixes in this pass.

| Category | Existing evidence | Missing evidence / unsupported claims | Estimate | Evidence-backed improvement |
|---|---|---|---:|---|
| Artificial Intelligence (25) | Random Forest regression, K-Means, PCA, and Isolation Forest are implemented with scikit-learn; the interface identifies model inputs and validation approach. | RootVision is classical image processing, not learned perception. The 16 bundled rows are synthetic and come from four groups. The current same-row inputs do not establish future forecasting; discovery has no biological labels. | 8/25 | Distinguish algorithms from AI, expose input/target/split/baseline/provenance, and make no future or biological performance claim. |
| Technical Skills (25) | Modular analysis packages, deterministic seeds, fold-local scaling, grouped splits, input checks, Streamlit interface, and automated tests. | No transitive dependency lock or deployment workflow; navigation has not yet been smoke-tested. Baseline suite has one failure: a missing `RootDiscoveryEngine` test import. | 13/25 | Fix that failure; add a focused train-only preprocessing invariant; run all pages and deployment-style startup; disclose reproducibility boundaries. |
| Problem Statement (10) | Root architecture and development measurement is relevant to plant and agricultural research. | No stakeholder study or evidence that these outputs change research practice; no measured crop outcome. | 5/10 | Bound the question and intended users; present food-security relevance as motivation, not an outcome. |
| Design (10) | Branded Streamlit interface, navigation, selectors, plots, and a Research Explorer linking observations, image processing, trajectories, and model diagnostics. | “AI Segmenter” risks misrepresenting conventional image processing; “forecast” wording can imply future prediction. Accessibility and usability have not been evaluated. | 7/10 | Correct misleading labels, make the evidence sequence and source status visible, and guide a judge from input to limitations. |
| AI Ethics (10) | Synthetic provenance, pixel units, calibration limits, and biological validity cautions appear in the docs and interface. | Measurement uncertainty is not quantified; interpretation risks and potential misuse are not consistently surfaced at the point of use. | 7/10 | State limitations alongside outputs, including calibration, synthetic status, and no agronomic or impact claims. |
| Presentation and Communication (10) | Methodology, limitations, provenance, experiment reports, demo script, visual outputs, and a prior-art comparison are present. | Historical experiment artifacts are unavailable; no systematic benchmark of ROOTSCOPE against established tools exists. | 6/10 | Reconcile language with executable behavior, preserve historical figures as reported, and explain what the comparison does not establish. |
| Originality and Creativity (10) | The integrated review of masks, architecture, development, and exploratory analysis may reduce context switching. | Integration alone is not demonstrated novelty; established root tools already perform image analysis and measurement. There is no comparative usability or performance evidence. | 3/10 | Claim only a provenance-aware integrated research/teaching workflow; do not claim novelty or superiority. |

**Current-state estimated total: 49/100.** This estimate is not an official score or prediction. The score reflects evidence in this repository, not the ambition or number of features.

## Five Big Ideas of AI

- **Perception:** RootVision receives grayscale masks and computes Otsu thresholding, skeletonization, distance-transform diameters, and candidate junctions. These are conventional computer-vision/image-processing operations; no learned visual model is present.
- **Representation and Reasoning:** Pixels are summarized as lengths, diameters, candidate junction counts, derivatives, and trajectory distances. PCA is a dimensionality-reduction representation. These representations are calculated, not biological ontologies.
- **Learning:** RootForecast uses a Random Forest regressor. RootDiscovery uses PCA, K-Means, and Isolation Forest. The bundled data is synthetic, and the unsupervised outputs lack biological validation labels.
- **Natural Interaction:** Streamlit provides navigation, file upload, and observation selection. It is an ordinary human-computer interface, not natural-language understanding or conversational AI.
- **Social Impact:** Root architecture is relevant to agricultural research. ROOTSCOPE has not measured improved crops, yields, resource efficiency, or food security; these remain possible motivations, not demonstrated impact.

## Forecasting and discovery audit

### Current grouped regression

- **Target:** `length_px`.
- **Features:** `mean_diameter_px` and `candidate_junctions_count` from the same observation row as the target.
- **Split:** GroupKFold by `rhizobox_id`, with two folds in the bundled-data view. All rows for a rhizobox remain in one validation fold; the fold assignments are shown in the interface.
- **Preprocessing/model:** `StandardScaler` is fit separately on each training fold; `RandomForestRegressor` uses `random_state=42`. The training-fold mean is the baseline.
- **Leakage conclusion:** the target column is not directly in the feature matrix, and groups do not cross folds. However, the same-time inputs make this a contemporaneous estimator, not a future forecast. A group split does not provide chronological validation.
- **Data/evidence:** 16 rows, four IDs (`box_00`–`box_03`), four time points per group, all `Synthetic_Validation_Cohort`. The four groups are the independent units; the 16 rows are repeated measures.
- **Current descriptive scores:** Random Forest MAE 94.7043 px, RMSE 117.7464 px, R² 0.6663; training-fold mean MAE 183.1015 px, RMSE 215.5938 px, R² -0.1188. These scores describe this synthetic grouped same-time estimation task only. No confidence interval is estimated.
- **Future task readiness:** the table can form four candidate day-10 cases using day-1/day-3/day-7 history, but four synthetic groups do not provide credible evidence of future generalization. The application audits those temporal boundaries and does not publish future-forecast metrics.

### Historical static/temporal experiment

The project report records baseline MSE 1634.4776; static endpoint MSE 1.0824 and R² 0.9993; temporal MSE 3.0905 and R² 0.9981. The static endpoint model performed better on both reported metrics. These values are preserved as reported, but the training code, source sample, and per-observation predictions are absent; ROOTSCOPE cannot independently reproduce them from the bundled master table.

### Discovery

Discovery receives `length_px`, `mean_diameter_px`, and `candidate_junctions_count` (when available), standardizes them, and fits PCA, K-Means, and Isolation Forest on the supplied rows. The outputs are exploratory. There is no held-out biological validation, class ground truth, uncertainty estimate, or interpretation of cluster IDs as categories. Repeated rows mean the analysis is not an independent-rhizobox cluster validation.

## Technical quality audit

| Area | Evidence in the repository | Remaining gap |
|---|---|---|
| Architecture and modularity | Image topology, trajectory math, discovery, forecasting, and research-data helpers are separated into `rootscope/` modules; the Streamlit app composes them. | `app.py` remains a large UI-and-analysis orchestration script. There is no separate service/API layer or deployment architecture. |
| Error handling | The master dataset fails visibly on missing/invalid schema; analysis functions reject non-finite or invalid inputs; uploaded image decode failures are shown in the UI. | No dedicated browser-level error-state or accessibility testing has been done. |
| Dependencies | Direct dependencies are pinned and `pip check` passes in the active environment. | There is no complete transitive lock, clean-room install, or cross-platform deployment verification. |
| Reproducibility | Model seeds are fixed; group assignments and fold metrics are surfaced; all 16 synthetic mask outputs are tested against the table. | No CI workflow or environment lock is included. Historical Experiment 1 training artifacts and row predictions are unavailable. |
| Automated testing | The suite covers core algorithms, input failures, group separation, train-only scaling, mask/table consistency, and reported historical-value preservation. | Tests verify software behavior on small synthetic fixtures, not biological measurement validity or external model performance. |
| Documentation and provenance | Provenance, methodology, limitations, protocol, demo, and historical reports are available. | The historical experiment cannot be independently regenerated; readers must keep its reported values distinct from freshly computed grouped metrics. |
| Data validation | Required columns, numeric finiteness, non-negative measures, non-empty identifiers/provenance, duplicate group-times, and matching mask paths are checked or tested. | No calibrated physical units, expert-annotated masks, acquisition metadata, or real cohort is provided. |
| Performance and usability | Bundled data is small and the complete nine-section app runs in the current environment. | No performance benchmark, assistive-technology audit, or user/judge study is available. |

## Original contribution and prior-art context

The defensible contribution is an integrated, provenance-aware demonstration workflow connecting mask-derived pixel measurements, trajectory summaries, grouped regression diagnostics, exploratory clustering, and explicit evidence limits in one application. Root traits are relevant to research because they reflect how plants explore soil for resources; ROOTSCOPE has not demonstrated improved resource use, crop performance, or food security. The workflow has not been benchmarked for accuracy, speed, or usability against existing software, and this description is not a claim of technical novelty.

| Established work | Reported contribution | ROOTSCOPE comparison |
|---|---|---|
| Yasrab et al., *RootNav 2.0: Deep learning for automatic navigation of complex plant root architectures*, GigaScience (2019), [doi:10.1093/gigascience/giz123](https://doi.org/10.1093/gigascience/giz123). | Deep-learning image analysis and root architecture extraction, including adaptation across plant species/assays. | ROOTSCOPE's bundled RootVision is classical image processing on masks; it does not train a CNN or automatically navigate raw images. |
| Seethepalli et al., *RhizoVision Explorer: open-source software for root image analysis and measurement standardization*, AoB PLANTS (2021), [doi:10.1093/aobpla/plab056](https://doi.org/10.1093/aobpla/plab056). | Open-source root image analysis and measurement standardization. | ROOTSCOPE links a smaller set of image-derived metrics to developmental and exploratory views, but has not shown superior measurement validity or standardization. |

These examples demonstrate that root image analysis and architecture measurement are established areas. The integration workflow may be useful for teaching and exploration, but novelty and scientific advantage remain unproven.

## Technical and ethical limitations

- The master table is schema-validated; analysis modules reject invalid dimensions, missing/non-numeric values, non-finite features, duplicate times, target-as-feature regression, and insufficient cluster rows rather than returning fabricated output.
- Direct dependency versions are pinned in `requirements.txt`; the lock is not a complete transitive-environment lock, and cross-platform deployment has not been tested.
- Tests cover core calculations, split-group separation, train-fold-only preprocessing, prediction alignment, invalid-data failures, and consistency of all 16 synthetic masks with their table measurements. They do not establish biological validity or image-measurement accuracy against an independent reference.
- Image length and diameter are pixels, with no calibrated physical scale or expert ground truth. Segmentation uncertainty is not quantified.
- Synthetic data are visibly identified. Do not present synthetic rows as biological observations, unsupervised labels as biological classes, or any result as a crop-yield prediction.
- Root research can inform questions about plant development and soil resource acquisition, but ROOTSCOPE has not demonstrated improved yield, resilience, resource use, or food security.

## Audit changes and verification

The audit pass corrected the RootVision navigation label so it no longer calls conventional image processing an AI segmenter, added a visible Five Big Ideas explanation, labeled the bundled synthetic trajectory and discovery outputs at their point of use, clarified uploaded-mask calibration and reference-measurement limits, repaired a missing test import, and added checks for train-only scaling and bundled mask/table consistency. It preserved all historical experiment metrics.

Verification in the current environment:

- `python -m unittest discover -s tests`: **19 tests passed**.
- Streamlit `AppTest`: all **9 navigation sections** ran without application exceptions.
- `pip check`: no broken requirements in the active environment.
- Headless Streamlit startup via the configured Python interpreter returned **HTTP 200**. A clean install on a separate deployment host was not performed.
- All 16 synthetic mask outputs matched their corresponding table measurements at the tested numerical precision. This is an internal synthetic consistency check, not external scientific validation.
- `git diff --check` passed.

The conservative rubric estimate remains **49/100**: the changes improve clarity and reproducibility, but do not add biological data, learned perception, validated future forecasting, stakeholder evidence, or comparative novelty evidence. The strongest current evidence is in ethics/transparency and the functioning, tested workflow. The largest score constraints remain AI performance evidence, a validated real-world problem outcome, and demonstrated originality.

## References

- WAICY, [WAICY 2026](https://www.waicy.org/waicy-2026/) and [2026 Guidebook](https://waicy-cdn.wholeren.cn/wp-content/uploads/2026/10/WAICY-2026-Guidebook-2.pdf).
- Yasrab, R. et al. (2019). [RootNav 2.0](https://doi.org/10.1093/gigascience/giz123). *GigaScience*.
- Seethepalli, A. et al. (2021). [RhizoVision Explorer](https://doi.org/10.1093/aobpla/plab056). *AoB PLANTS*.
