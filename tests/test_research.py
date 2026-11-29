import unittest
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from rootscope.research import (
    EXPERIMENT_COMPARISON,
    build_temporal_forecast_cases,
    build_prediction_error_table,
    classify_provenance,
    repeated_observation_groups,
    validate_master_observations,
)
from rootscope.rootvision.topology import RootTopologyEngine


class TestResearchViews(unittest.TestCase):
    def test_synthetic_provenance_is_not_called_biological(self):
        observations = pd.DataFrame(
            {"provenance": ["Synthetic_Validation_Cohort"] * 2}
        )
        self.assertEqual(classify_provenance(observations), "Synthetic validation data")
        self.assertEqual(classify_provenance(pd.DataFrame()), "Provenance not stated")
        incomplete = pd.DataFrame(
            {"provenance": ["Synthetic_Validation_Cohort", None]}
        )
        self.assertEqual(
            classify_provenance(incomplete), "Mixed provenance (includes synthetic data)"
        )

    def test_repeated_observations_require_distinct_times(self):
        observations = pd.DataFrame(
            {
                "rhizobox_id": ["A", "A", "B", "B", "C"],
                "time_days": [1, 3, 1, 1, 7],
            }
        )
        self.assertEqual(repeated_observation_groups(observations), ["A"])

    def test_forecast_cases_only_use_strictly_prior_history(self):
        observations = pd.DataFrame(
            {
                "rhizobox_id": ["A"] * 4,
                "time_days": [1, 3, 7, 10],
                "length_px": [10.0, 25.0, 60.0, 95.0],
                "provenance": ["Synthetic_Validation_Cohort"] * 4,
            }
        )
        cases = build_temporal_forecast_cases(observations, lookback=3)
        self.assertEqual(len(cases), 1)
        case = cases.iloc[0]
        self.assertEqual(case["forecast_origin_time"], 7.0)
        self.assertEqual(case["target_time"], 10.0)
        self.assertEqual(case["length_px_lag_1"], 60.0)
        self.assertEqual(case["length_px_lag_3"], 10.0)
        self.assertNotIn("length_px", cases.columns)
        self.assertLess(case["forecast_origin_time"], case["target_time"])

    def test_forecast_cases_reject_duplicate_timestamps(self):
        observations = pd.DataFrame(
            {
                "rhizobox_id": ["A", "A"],
                "time_days": [1, 1],
                "length_px": [10.0, 12.0],
            }
        )
        with self.assertRaisesRegex(ValueError, "duplicate"):
            build_temporal_forecast_cases(observations, lookback=1)

    def test_master_observation_validation_rejects_duplicate_and_invalid_values(self):
        rows = pd.DataFrame(
            {
                "species": ["corn", "corn"],
                "rhizobox_id": ["A", "A"],
                "time_days": [1, 1],
                "length_px": [10.0, 12.0],
                "mean_diameter_px": [2.0, 2.1],
                "candidate_junctions_count": [1, 2],
                "provenance": ["Synthetic_Validation_Cohort"] * 2,
            }
        )
        with self.assertRaisesRegex(ValueError, "at most one row"):
            validate_master_observations(rows)
        with self.assertRaisesRegex(ValueError, "finite numeric"):
            validate_master_observations(
                rows.drop_duplicates(["rhizobox_id", "time_days"]).assign(
                    length_px=[np.inf]
                )
            )

    def test_bundled_masks_reproduce_synthetic_master_measurements(self):
        repository_root = Path(__file__).resolve().parents[1]
        observations = validate_master_observations(
            pd.read_csv(repository_root / "data" / "ROOTSCOPE_Master_Root_Phenotypes.csv")
        )

        for row in observations.itertuples(index=False):
            mask_path = (
                repository_root
                / "data"
                / f"{row.species}_{row.rhizobox_id}_t{int(row.time_days)}.png"
            )
            image = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            self.assertIsNotNone(image, f"Could not decode bundled mask: {mask_path.name}")
            measurements = RootTopologyEngine.analyze_skeleton(
                RootTopologyEngine.binarize_image(image)
            )
            self.assertAlmostEqual(
                measurements["geodesic_length_px"], row.length_px, places=8
            )
            self.assertAlmostEqual(
                measurements["mean_diameter_px"], row.mean_diameter_px, places=8
            )
            self.assertEqual(
                measurements["clustered_junctions_count"],
                row.candidate_junctions_count,
            )

    def test_prediction_errors_preserve_rows_and_sign(self):
        observations = pd.DataFrame(
            {"rhizobox_id": ["A", "B"], "length_px": [10.0, 20.0]}
        )
        result = build_prediction_error_table(
            observations, np.array([12.0, 17.0]), "length_px"
        )
        self.assertEqual(result["prediction_error"].tolist(), [2.0, -3.0])
        self.assertEqual(result["absolute_error"].tolist(), [2.0, 3.0])
        self.assertEqual(result["rhizobox_id"].tolist(), ["A", "B"])
        with self.assertRaisesRegex(ValueError, "finite"):
            build_prediction_error_table(
                observations, np.array([12.0, np.inf]), "length_px"
            )

    def test_reported_experiment_metrics_are_preserved(self):
        results = {item["model"]: item for item in EXPERIMENT_COMPARISON}
        self.assertEqual(results["Historical mean baseline"]["mse"], 1634.4776)
        self.assertEqual(results["Static endpoint"]["mse"], 1.0824)
        self.assertEqual(results["Temporal"]["mse"], 3.0905)
        self.assertEqual(results["Static endpoint"]["r2"], 0.9993)
        self.assertEqual(results["Temporal"]["r2"], 0.9981)
        self.assertLess(
            results["Static endpoint"]["mse"], results["Temporal"]["mse"]
        )
        self.assertGreater(
            results["Static endpoint"]["r2"], results["Temporal"]["r2"]
        )


if __name__ == "__main__":
    unittest.main()
