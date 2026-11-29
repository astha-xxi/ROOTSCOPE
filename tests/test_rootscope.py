# ROOTSCOPE Rigorous Automated Unit Tests
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from rootscope.rootvision.topology import RootTopologyEngine
from rootscope.rootdynamics.trajectory import RootTrajectoryEngine, ConstrainedDTW
from rootscope.discovery.clustering import RootDiscoveryEngine
from rootscope.forecast.predictive import RootForecastEngine
from rootscope.spectra.spectral_analysis import RootSpectralEngine

class TestRootScopeUnified(unittest.TestCase):
    def test_classical_topology_on_empty(self):
        empty_mask = np.zeros((128, 128), dtype=np.uint8)
        topo = RootTopologyEngine.analyze_skeleton(empty_mask)
        self.assertEqual(topo["geodesic_length_px"], 0.0)

    def test_irregular_derivatives_calculation(self):
        df = pd.DataFrame({
            'rhizobox_id': ['B1', 'B1', 'B1'],
            'time_days': [1, 3, 7],
            'length_px': [10.0, 30.0, 70.0]
        })
        derivs = RootTrajectoryEngine.calculate_derivatives(df, feature_cols=['length_px'])
        self.assertFalse(derivs.empty)
        self.assertIn('length_px_velocity', derivs.columns)
        self.assertAlmostEqual(derivs.loc[0, 'length_px_velocity'], 10.0)
        self.assertAlmostEqual(derivs.loc[0, 'length_px_acceleration'], 0.0)

    def test_derivatives_reject_duplicate_and_nonfinite_observation_times(self):
        duplicate_times = pd.DataFrame({
            'rhizobox_id': ['B1', 'B1'],
            'time_days': [1, 1],
            'length_px': [10.0, 20.0]
        })
        with self.assertRaisesRegex(ValueError, "non-increasing"):
            RootTrajectoryEngine.calculate_derivatives(
                duplicate_times, feature_cols=['length_px']
            )

        nonfinite_time = duplicate_times.assign(time_days=[1.0, np.nan])
        with self.assertRaisesRegex(ValueError, "finite"):
            RootTrajectoryEngine.calculate_derivatives(
                nonfinite_time, feature_cols=['length_px']
            )

    def test_rootvision_rejects_invalid_image_shapes(self):
        with self.assertRaisesRegex(ValueError, "two-dimensional"):
            RootTopologyEngine.binarize_image(np.zeros((8, 8, 3), dtype=np.uint8))
        with self.assertRaisesRegex(ValueError, "empty"):
            RootTopologyEngine.analyze_skeleton(np.zeros((0, 0), dtype=np.uint8))

    def test_constrained_dtw(self):
        s1 = [1, 2, 3]
        s2 = [1, 2, 3]
        dist = ConstrainedDTW.dtw_distance(s1, s2, window=1)
        self.assertEqual(dist, 0.0)
        with self.assertRaisesRegex(ValueError, "non-empty"):
            ConstrainedDTW.dtw_distance([], [1.0], window=1)
        with self.assertRaisesRegex(ValueError, "non-negative integer"):
            ConstrainedDTW.dtw_distance(s1, s2, window=-1)

    def test_leakage_resistant_group_kfold(self):
        df = pd.DataFrame({
            'rhizobox_id': ['B1', 'B1', 'B2', 'B2', 'B3', 'B3'],
            'feature_a': [1.0, 2.0, 1.5, 2.5, 1.1, 2.1],
            'target': [10.0, 20.0, 15.0, 25.0, 11.0, 21.0]
        })
        preds, metrics = RootForecastEngine.train_and_cross_validate(
            df, ['feature_a'], 'target', group_col='rhizobox_id', n_splits=3
        )
        self.assertIsNotNone(preds)
        self.assertIn("overall_model_rmse", metrics)
        self.assertTrue(np.issubdtype(preds.dtype, np.floating))
        self.assertTrue(np.isfinite(preds).all())
        self.assertEqual(metrics["independent_groups_count"], 3)
        self.assertEqual(metrics["observation_count"], len(df))
        for fold in metrics["folds"]:
            self.assertFalse(
                set(fold["training_groups"]) & set(fold["validation_groups"])
            )

    def test_scaler_is_fitted_only_on_each_training_fold(self):
        df = pd.DataFrame({
            'rhizobox_id': ['B1', 'B1', 'B2', 'B2', 'B3', 'B3'],
            'feature_a': [1.0, 2.0, 10.0, 11.0, 1000.0, 1001.0],
            'target': [10.0, 20.0, 15.0, 25.0, 11.0, 21.0]
        })
        fitted_values = []

        class RecordingScaler(StandardScaler):
            def fit(self, X, y=None, **fit_params):
                fitted_values.append(np.asarray(X).copy())
                return super().fit(X, y, **fit_params)

        with patch(
            "rootscope.forecast.predictive.StandardScaler", RecordingScaler
        ):
            _, metrics = RootForecastEngine.train_and_cross_validate(
                df, ['feature_a'], 'target', group_col='rhizobox_id', n_splits=2
            )

        self.assertEqual(len(fitted_values), len(metrics["folds"]))
        for fitted, fold in zip(fitted_values, metrics["folds"]):
            expected_training_values = df.loc[
                df["rhizobox_id"].isin(fold["training_groups"]), ["feature_a"]
            ].to_numpy()
            np.testing.assert_array_equal(
                np.sort(fitted[:, 0]), np.sort(expected_training_values[:, 0])
            )

    def test_forecast_validation_rejects_direct_target_leakage_and_missing_data(self):
        df = pd.DataFrame({
            'rhizobox_id': ['B1', 'B1', 'B2', 'B2'],
            'feature_a': [1.0, 2.0, 1.5, 2.5],
            'target': [10.0, 20.0, 15.0, 25.0]
        })
        with self.assertRaisesRegex(ValueError, "target column"):
            RootForecastEngine.train_and_cross_validate(
                df, ['feature_a', 'target'], 'target',
                group_col='rhizobox_id', n_splits=2
            )
        with self.assertRaisesRegex(ValueError, "missing or non-finite"):
            RootForecastEngine.train_and_cross_validate(
                df.assign(feature_a=[1.0, np.nan, 1.5, 2.5]),
                ['feature_a'], 'target',
                group_col='rhizobox_id', n_splits=2
            )

    def test_forecast_does_not_report_r2_for_constant_targets(self):
        df = pd.DataFrame({
            'rhizobox_id': ['B1', 'B1', 'B2', 'B2', 'B3', 'B3'],
            'feature_a': [1.0, 2.0, 1.5, 2.5, 1.1, 2.1],
            'target': [5.0] * 6
        })
        _, metrics = RootForecastEngine.train_and_cross_validate(
            df, ['feature_a'], 'target', group_col='rhizobox_id', n_splits=3
        )
        self.assertIsNone(metrics["overall_model_r2"])
        self.assertIsNone(metrics["overall_baseline_r2"])
        self.assertTrue(all(fold["R2"] is None for fold in metrics["folds"]))

    def test_discovery_rejects_insufficient_and_nonfinite_data(self):
        df = pd.DataFrame({'feature_a': [1.0]})
        with self.assertRaisesRegex(ValueError, "at least n_clusters"):
            RootDiscoveryEngine.analyze_unsupervised(
                df, ['feature_a'], n_clusters=2
            )
        with self.assertRaisesRegex(ValueError, "missing or non-finite"):
            RootDiscoveryEngine.analyze_unsupervised(
                pd.DataFrame({'feature_a': [1.0, np.nan]}),
                ['feature_a'],
                n_clusters=2,
            )
        with self.assertRaisesRegex(ValueError, "distinct feature rows"):
            RootDiscoveryEngine.analyze_unsupervised(
                pd.DataFrame({'feature_a': [1.0, 1.0]}),
                ['feature_a'],
                n_clusters=2,
            )

    def test_spectral_simulation(self):
        w, r = RootSpectralEngine.generate_synthetic_signature()
        self.assertEqual(len(w), len(r))
        self.assertGreater(r[0], 0.0)
        with self.assertRaisesRegex(ValueError, "equal in length"):
            RootSpectralEngine.calculate_spectral_index(
                np.array([670.0, 800.0]), np.array([0.2])
            )

if __name__ == '__main__':
    unittest.main()
