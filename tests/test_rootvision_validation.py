import unittest
from io import BytesIO
from zipfile import ZipFile

import numpy as np
import pandas as pd

from rootscope.reports import (
    build_markdown_report,
    build_report_archive,
    dataframe_csv_bytes,
)
from rootscope.rootvision.validation import (
    VALIDATION_CONDITIONS,
    evaluate_synthetic_sample,
    generate_synthetic_root_sample,
    run_validation_benchmark,
    segmentation_metrics,
)
from rootscope.rootvision.workflow import (
    analyze_root_image,
    calibrate_measurements,
    to_grayscale,
)


class TestSyntheticRootValidation(unittest.TestCase):
    def test_ground_truth_geometry_and_orientation_are_reproducible(self):
        for orientation in (-90.0, -30.0, 0.0, 45.0, 90.0):
            sample = generate_synthetic_root_sample(
                resolution=160,
                diameter_px=7,
                branch_count=3,
                orientation_degrees=orientation,
                seed=19,
            )
            repeated = generate_synthetic_root_sample(
                resolution=160,
                diameter_px=7,
                branch_count=3,
                orientation_degrees=orientation,
                seed=19,
            )
            self.assertEqual(sample.ground_truth_junctions, 3)
            self.assertEqual(len(sample.ground_truth_branch_points_px), 3)
            self.assertTrue(
                all(
                    0 <= x < 160 and 0 <= y < 160
                    for x, y in sample.ground_truth_branch_points_px
                )
            )
            self.assertAlmostEqual(sample.ground_truth_length_px, 160 * (0.42 + 3 * 0.16))
            self.assertEqual(sample.ground_truth_diameter_px, 7.0)
            self.assertEqual(sample.image.shape, (160, 160))
            self.assertEqual(sample.ground_truth_mask.shape, (160, 160))
            self.assertEqual(set(np.unique(sample.ground_truth_mask)), {0, 255})
            np.testing.assert_array_equal(sample.image, repeated.image)
            np.testing.assert_array_equal(
                sample.ground_truth_mask, repeated.ground_truth_mask
            )

    def test_overlap_metrics_define_empty_masks_and_reject_shape_mismatch(self):
        empty = np.zeros((8, 8), dtype=np.uint8)
        self.assertEqual(
            segmentation_metrics(empty, empty),
            {"dice": 1.0, "iou": 1.0, "precision": 1.0, "recall": 1.0},
        )
        truth = empty.copy()
        truth[2:4, 2:4] = 1
        scores = segmentation_metrics(truth, empty)
        self.assertEqual(scores["dice"], 0.0)
        self.assertEqual(scores["iou"], 0.0)
        self.assertEqual(scores["precision"], 0.0)
        self.assertEqual(scores["recall"], 0.0)
        with self.assertRaisesRegex(ValueError, "equal shapes"):
            segmentation_metrics(np.zeros((2, 2)), np.zeros((3, 3)))

    def test_condition_benchmark_is_reproducible_and_reports_computed_results(self):
        first = run_validation_benchmark(
            resolution=128,
            diameter_px=7,
            branch_count=2,
            seed=31,
            replicates=2,
            conditions=("Clean", "Gaussian noise", "Small gaps"),
        )
        second = run_validation_benchmark(
            resolution=128,
            diameter_px=7,
            branch_count=2,
            seed=31,
            replicates=2,
            conditions=("Clean", "Gaussian noise", "Small gaps"),
        )
        self.assertEqual(len(first), 6)
        compare_columns = [column for column in first.columns if column != "runtime_ms"]
        pd.testing.assert_frame_equal(first[compare_columns], second[compare_columns])
        clean_dice = first.loc[first["condition"] == "Clean", "dice"].mean()
        gap_dice = first.loc[first["condition"] == "Small gaps", "dice"].mean()
        self.assertLess(gap_dice, clean_dice)
        self.assertTrue(np.isfinite(first["runtime_ms"]).all())
        self.assertTrue(first["runtime_ms"].gt(0).all())

    def test_every_requested_image_condition_runs(self):
        result = run_validation_benchmark(
            resolution=128,
            diameter_px=7,
            branch_count=1,
            seed=7,
            replicates=1,
        )
        self.assertEqual(result["condition"].tolist(), list(VALIDATION_CONDITIONS))
        for column in ("dice", "iou", "precision", "recall"):
            self.assertTrue(result[column].between(0.0, 1.0).all())

    def test_degradation_severity_controls_change_the_generated_images(self):
        baseline = generate_synthetic_root_sample(
            condition="Gaussian noise", noise_sigma=0.0, seed=5
        )
        noisy = generate_synthetic_root_sample(
            condition="Gaussian noise", noise_sigma=60.0, seed=5
        )
        self.assertFalse(np.array_equal(baseline.image, noisy.image))

        small_gap = generate_synthetic_root_sample(
            condition="Small gaps", gap_radius_factor=0.25, seed=5
        )
        large_gap = generate_synthetic_root_sample(
            condition="Small gaps", gap_radius_factor=3.0, seed=5
        )
        small_gap_metrics = evaluate_synthetic_sample(small_gap)
        large_gap_metrics = evaluate_synthetic_sample(large_gap)
        self.assertLess(large_gap_metrics["dice"], small_gap_metrics["dice"])


class TestUserImageWorkflow(unittest.TestCase):
    def test_rgb_conversion_and_manual_threshold(self):
        rgb = np.zeros((80, 80, 3), dtype=np.uint8)
        rgb[30:50, 5:75, 0] = 200
        gray = to_grayscale(rgb)
        self.assertEqual(gray.shape, (80, 80))
        result = analyze_root_image(
            rgb,
            threshold_mode="Manual",
            threshold=50,
            denoise="None",
            morphology="None",
        )
        self.assertEqual(result.mask.shape, (80, 80))
        self.assertTrue(result.mask.any())

    def test_dark_root_foreground_polarity(self):
        image = np.full((80, 80), 220, dtype=np.uint8)
        image[30:50, 5:75] = 20
        result = analyze_root_image(
            image,
            threshold_mode="Otsu",
            foreground_polarity="Darker than background",
        )
        self.assertGreater(int((result.mask > 0).sum()), 0)
        self.assertEqual(int(result.measurements["clustered_junctions_count"]), 0)

    def test_artifact_warning_and_16_bit_grayscale_scaling(self):
        image = np.zeros((80, 80), dtype=np.uint8)
        image[35:45, 5:75] = 220
        image[10, 10] = 220
        image[15, 15] = 220
        image[20, 20] = 220
        image[25, 25] = 220
        image[30, 30] = 220
        result = analyze_root_image(image)
        self.assertTrue(any("artifacts may inflate" in warning for warning in result.warnings))

        high_bit_depth = np.array([[0, 2048], [4095, 1024]], dtype=np.uint16)
        gray = to_grayscale(high_bit_depth)
        self.assertEqual(gray.dtype, np.uint8)
        self.assertEqual(int(gray.min()), 0)
        self.assertEqual(int(gray.max()), 255)

    def test_quality_warnings_and_calibration(self):
        low_contrast = np.zeros((32, 32), dtype=np.uint8)
        result = analyze_root_image(low_contrast)
        self.assertTrue(any("small" in warning for warning in result.warnings))
        self.assertTrue(any("empty" in warning for warning in result.warnings))
        self.assertTrue(any("contrast" in warning for warning in result.warnings))
        pixels = calibrate_measurements(
            {"geodesic_length_px": 20.0, "mean_diameter_px": 4.0}
        )
        self.assertEqual(pixels["unit"], "px")
        self.assertEqual(pixels["millimeters_per_pixel"], "Not provided")
        calibrated = calibrate_measurements(
            {"geodesic_length_px": 20.0, "mean_diameter_px": 4.0},
            millimeters_per_pixel=0.25,
        )
        self.assertEqual(calibrated["unit"], "mm")
        self.assertEqual(calibrated["length"], 5.0)
        self.assertEqual(calibrated["mean_diameter"], 1.0)
        with self.assertRaisesRegex(ValueError, "finite positive"):
            calibrate_measurements(
                {"geodesic_length_px": 20.0, "mean_diameter_px": 4.0},
                millimeters_per_pixel=0.0,
            )

    def test_boundary_and_invalid_controls_are_reported(self):
        image = np.zeros((80, 80), dtype=np.uint8)
        image[:, 0:8] = 255
        result = analyze_root_image(image)
        self.assertTrue(any("boundary" in warning for warning in result.warnings))
        with self.assertRaisesRegex(ValueError, "positive odd"):
            analyze_root_image(image, kernel_size=4)


class TestReportExports(unittest.TestCase):
    def test_report_and_csv_exports_keep_provenance_and_columns(self):
        frame = pd.DataFrame({"value": [1.0], "provenance": ["Synthetic validation"]})
        csv_text = dataframe_csv_bytes(frame).decode("utf-8")
        self.assertTrue(csv_text.startswith("value,provenance"))
        self.assertNotIn("Unnamed", csv_text)
        markdown = build_markdown_report(
            title="Validation",
            provenance="Synthetic validation images",
            observation_count=1,
            independent_group_count=0,
            methods=["Otsu thresholding"],
            configuration={"seed": 42},
            results={"Dice": 1.0},
            limitations=["Synthetic results are not biological evidence."],
        )
        self.assertIn("Synthetic validation images", markdown)
        self.assertIn("not biological evidence", markdown)
        self.assertIn("Otsu thresholding", markdown)
        unknown = build_markdown_report(
            title="User image",
            provenance="User-supplied; provenance unknown",
            observation_count=1,
            independent_group_count=None,
            methods=["Image processing"],
            configuration={},
            results={},
            limitations=["Reference labels are unavailable."],
        )
        self.assertIn("provenance has not been independently verified", unknown)
        self.assertIn("Not applicable", unknown)

    def test_report_archive_contains_report_csv_and_visuals(self):
        contents = build_report_archive(
            "# Report",
            b"value\n1\n",
            {"plot.png": b"png bytes"},
        )
        with ZipFile(BytesIO(contents)) as archive:
            self.assertEqual(
                set(archive.namelist()),
                {"report.md", "results.csv", "visualizations/plot.png"},
            )
            self.assertEqual(archive.read("report.md"), b"# Report")
            self.assertEqual(archive.read("visualizations/plot.png"), b"png bytes")
        with self.assertRaisesRegex(ValueError, "filenames"):
            build_report_archive("# Report", b"", {"../outside.png": b"x"})


if __name__ == "__main__":
    unittest.main()
