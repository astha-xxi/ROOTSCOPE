import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest


class TestStreamlitNavigation(unittest.TestCase):
    def test_each_navigation_page_runs_without_exceptions(self):
        pages = [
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
        ]
        app_path = Path(__file__).resolve().parents[1] / "app.py"
        app = AppTest.from_file(str(app_path), default_timeout=60).run()
        for page in pages:
            with self.subTest(page=page):
                app.sidebar.radio[0].set_value(page)
                app.run()
                self.assertEqual(
                    len(app.exception),
                    0,
                    msg=f"{page}: {[error.value for error in app.exception]}",
                )


if __name__ == "__main__":
    unittest.main()
