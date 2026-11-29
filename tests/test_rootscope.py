# ROOTSCOPE Rigorous Automated Unit Tests
import unittest
import numpy as np
import pandas as pd
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from rootscope.rootvision.topology import RootTopologyEngine
from rootscope.rootdynamics.trajectory import RootTrajectoryEngine, ConstrainedDTW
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

    def test_constrained_dtw(self):
        s1 = [1, 2, 3]
        s2 = [1, 2, 3]
        dist = ConstrainedDTW.dtw_distance(s1, s2, window=1)
        self.assertEqual(dist, 0.0)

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

    def test_spectral_simulation(self):
        w, r = RootSpectralEngine.generate_synthetic_signature()
        self.assertEqual(len(w), len(r))
        self.assertGreater(r[0], 0.0)

if __name__ == '__main__':
    unittest.main()
