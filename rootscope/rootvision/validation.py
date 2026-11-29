"""Reproducible synthetic validation for ROOTSCOPE's classical RootVision pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import cv2
import numpy as np
import pandas as pd

from rootscope.rootvision.topology import RootTopologyEngine


VALIDATION_CONDITIONS = (
    "Clean",
    "Low contrast",
    "Gaussian noise",
    "Uneven illumination",
    "Small gaps",
    "Low resolution",
)


@dataclass(frozen=True)
class SyntheticRootSample:
    """A synthetic image and its analytic construction labels."""

    image: np.ndarray
    ground_truth_mask: np.ndarray
    ground_truth_length_px: float
    ground_truth_diameter_px: float
    ground_truth_junctions: int
    ground_truth_branch_points_px: tuple[tuple[int, int], ...]
    condition: str
    seed: int


def _rotate(vector: np.ndarray, degrees: float) -> np.ndarray:
    radians = np.deg2rad(degrees)
    rotation = np.array(
        [[np.cos(radians), -np.sin(radians)], [np.sin(radians), np.cos(radians)]]
    )
    return rotation @ vector


def generate_synthetic_root_sample(
    *,
    resolution: int = 256,
    diameter_px: int = 9,
    branch_count: int = 2,
    orientation_degrees: float = -90.0,
    contrast_delta: float = 30.0,
    noise_sigma: float = 24.0,
    gap_radius_factor: float = 1.0,
    low_resolution_factor: int = 4,
    illumination_variation: float = 0.42,
    condition: str = "Clean",
    seed: int = 42,
) -> SyntheticRootSample:
    """Generate a root-like mask with known geometric centerline properties.

    These are synthetic software-validation images, not biological observations.
    Centerline length is the sum of ideal Euclidean segment lengths; rasterization
    and skeletonization can therefore introduce measurable discretization error.
    """
    if isinstance(resolution, bool) or not isinstance(resolution, int) or resolution < 64:
        raise ValueError("resolution must be an integer of at least 64 pixels.")
    if isinstance(diameter_px, bool) or not isinstance(diameter_px, int) or diameter_px < 1:
        raise ValueError("diameter_px must be a positive integer.")
    if isinstance(branch_count, bool) or not isinstance(branch_count, int) or not 0 <= branch_count <= 5:
        raise ValueError("branch_count must be an integer between 0 and 5.")
    if not np.isfinite(orientation_degrees):
        raise ValueError("orientation_degrees must be finite.")
    if not np.isfinite(contrast_delta) or not 1.0 <= contrast_delta <= 120.0:
        raise ValueError("contrast_delta must be finite and between 1 and 120.")
    if not np.isfinite(noise_sigma) or not 0.0 <= noise_sigma <= 100.0:
        raise ValueError("noise_sigma must be finite and between 0 and 100.")
    if not np.isfinite(gap_radius_factor) or not 0.25 <= gap_radius_factor <= 3.0:
        raise ValueError("gap_radius_factor must be finite and between 0.25 and 3.")
    if (
        isinstance(low_resolution_factor, bool)
        or not isinstance(low_resolution_factor, int)
        or not 2 <= low_resolution_factor <= 16
    ):
        raise ValueError("low_resolution_factor must be an integer between 2 and 16.")
    if not np.isfinite(illumination_variation) or not 0.0 <= illumination_variation <= 0.8:
        raise ValueError("illumination_variation must be finite and between 0 and 0.8.")
    if condition not in VALIDATION_CONDITIONS:
        raise ValueError(f"condition must be one of {VALIDATION_CONDITIONS}.")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer.")

    rng = np.random.default_rng(seed)
    center = np.array([resolution / 2.0, resolution / 2.0])
    axis = _rotate(np.array([0.0, -1.0]), orientation_degrees + 90.0)
    trunk_length = resolution * 0.42
    trunk_start = center - axis * trunk_length / 2.0
    trunk_end = center + axis * trunk_length / 2.0
    mask = np.zeros((resolution, resolution), dtype=np.uint8)
    cv2.line(
        mask,
        tuple(np.rint(trunk_start).astype(int)),
        tuple(np.rint(trunk_end).astype(int)),
        255,
        diameter_px,
        lineType=cv2.LINE_8,
    )

    total_length = float(trunk_length)
    branch_points = []
    if branch_count:
        fractions = np.linspace(-0.3, 0.3, branch_count)
        side_signs = np.where(np.arange(branch_count) % 2 == 0, 1.0, -1.0)
        branch_length = resolution * 0.16
        for index, (fraction, side) in enumerate(zip(fractions, side_signs)):
            junction = center + axis * (fraction * trunk_length)
            branch_points.append(tuple(np.rint(junction).astype(int).tolist()))
            branch_direction = _rotate(axis, side * (38.0 + 5.0 * (index % 2)))
            endpoint = junction + branch_direction * branch_length
            cv2.line(
                mask,
                tuple(np.rint(junction).astype(int)),
                tuple(np.rint(endpoint).astype(int)),
                255,
                diameter_px,
                lineType=cv2.LINE_8,
            )
            total_length += branch_length

    image = np.full((resolution, resolution), 24, dtype=np.uint8)
    image[mask > 0] = 224

    if condition == "Low contrast":
        image = np.where(mask > 0, 112.0 + contrast_delta, 112.0).astype(np.uint8)
        image = np.clip(image.astype(float) + rng.normal(0.0, 1.5, image.shape), 0, 255).astype(np.uint8)
    elif condition == "Gaussian noise":
        image = np.clip(image.astype(float) + rng.normal(0.0, noise_sigma, image.shape), 0, 255).astype(np.uint8)
    elif condition == "Uneven illumination":
        yy, xx = np.mgrid[0:resolution, 0:resolution]
        illumination = (1.0 - illumination_variation) + illumination_variation * (
            xx / max(resolution - 1, 1)
        )
        illumination *= 0.82 + 0.18 * np.sin(
            2.0 * np.pi * yy / max(resolution, 1)
        )
        image = np.clip(image.astype(float) * illumination, 0, 255).astype(np.uint8)
    elif condition == "Small gaps":
        centers = [
            tuple(np.rint(center + axis * trunk_length * fraction).astype(int))
            for fraction in (-0.12, 0.12)
        ]
        gap_radius = max(1, round(diameter_px * gap_radius_factor))
        for point in centers:
            cv2.circle(image, point, gap_radius, 24, -1)
    elif condition == "Low resolution":
        reduced_size = max(16, resolution // low_resolution_factor)
        image = cv2.resize(
            cv2.resize(image, (reduced_size, reduced_size), interpolation=cv2.INTER_AREA),
            (resolution, resolution),
            interpolation=cv2.INTER_LINEAR,
        )

    return SyntheticRootSample(
        image=image,
        ground_truth_mask=mask,
        ground_truth_length_px=total_length,
        ground_truth_diameter_px=float(diameter_px),
        ground_truth_junctions=branch_count,
        ground_truth_branch_points_px=tuple(branch_points),
        condition=condition,
        seed=seed,
    )


def _safe_ratio(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator else 0.0


def _relative_error(estimate: float, truth: float) -> float | None:
    if truth == 0:
        return None
    return float(abs(estimate - truth) / abs(truth))


def segmentation_metrics(
    ground_truth_mask: np.ndarray, predicted_mask: np.ndarray
) -> dict[str, float]:
    """Calculate overlap metrics with defined behavior for empty masks."""
    truth = np.asarray(ground_truth_mask, dtype=bool)
    predicted = np.asarray(predicted_mask, dtype=bool)
    if truth.ndim != 2 or predicted.ndim != 2 or truth.shape != predicted.shape:
        raise ValueError("Segmentation masks must be two-dimensional and have equal shapes.")
    if truth.size == 0:
        raise ValueError("Segmentation masks must not be empty.")

    intersection = int(np.logical_and(truth, predicted).sum())
    predicted_count = int(predicted.sum())
    truth_count = int(truth.sum())
    union = predicted_count + truth_count - intersection
    if predicted_count + truth_count == 0:
        dice = 1.0
    else:
        dice = _safe_ratio(2.0 * intersection, predicted_count + truth_count)
    iou = 1.0 if union == 0 else _safe_ratio(intersection, union)
    precision = (
        1.0 if truth_count == 0 else 0.0
    ) if predicted_count == 0 else _safe_ratio(intersection, predicted_count)
    recall = (
        1.0 if predicted_count == 0 else 0.0
    ) if truth_count == 0 else _safe_ratio(intersection, truth_count)
    return {
        "dice": float(dice),
        "iou": float(iou),
        "precision": float(precision),
        "recall": float(recall),
    }


def evaluate_synthetic_sample(sample: SyntheticRootSample) -> dict[str, float | int | str | None]:
    """Run Otsu + RootVision and measure segmentation, morphology, and runtime."""
    start = perf_counter()
    predicted_mask = RootTopologyEngine.binarize_image(sample.image) > 0
    measurements = RootTopologyEngine.analyze_skeleton(
        predicted_mask.astype(np.uint8) * 255
    )
    elapsed = perf_counter() - start

    overlap = segmentation_metrics(sample.ground_truth_mask, predicted_mask)

    length = float(measurements["geodesic_length_px"])
    diameter = float(measurements["mean_diameter_px"])
    junctions = int(measurements["clustered_junctions_count"])
    return {
        "condition": sample.condition,
        "seed": sample.seed,
        **overlap,
        "ground_truth_length_px": sample.ground_truth_length_px,
        "estimated_length_px": length,
        "length_absolute_error_px": abs(length - sample.ground_truth_length_px),
        "length_relative_error": _relative_error(length, sample.ground_truth_length_px),
        "ground_truth_diameter_px": sample.ground_truth_diameter_px,
        "estimated_diameter_px": diameter,
        "diameter_absolute_error_px": abs(diameter - sample.ground_truth_diameter_px),
        "diameter_relative_error": _relative_error(diameter, sample.ground_truth_diameter_px),
        "ground_truth_junctions": sample.ground_truth_junctions,
        "ground_truth_branch_points_px": sample.ground_truth_branch_points_px,
        "estimated_junctions": junctions,
        "junction_count_error": junctions - sample.ground_truth_junctions,
        "runtime_ms": elapsed * 1000.0,
    }


def run_validation_benchmark(
    *,
    resolution: int = 256,
    diameter_px: int = 9,
    branch_count: int = 2,
    orientation_degrees: float = -90.0,
    contrast_delta: float = 30.0,
    noise_sigma: float = 24.0,
    gap_radius_factor: float = 1.0,
    low_resolution_factor: int = 4,
    illumination_variation: float = 0.42,
    seed: int = 42,
    replicates: int = 3,
    conditions: tuple[str, ...] = VALIDATION_CONDITIONS,
) -> pd.DataFrame:
    """Run reproducible condition-by-condition experiments and return raw results."""
    if isinstance(replicates, bool) or not isinstance(replicates, int) or not 1 <= replicates <= 100:
        raise ValueError("replicates must be an integer between 1 and 100.")
    if not conditions or any(condition not in VALIDATION_CONDITIONS for condition in conditions):
        raise ValueError("conditions must contain valid synthetic image conditions.")

    results = []
    for condition in conditions:
        for replicate in range(replicates):
            sample = generate_synthetic_root_sample(
                resolution=resolution,
                diameter_px=diameter_px,
                branch_count=branch_count,
                orientation_degrees=orientation_degrees,
                contrast_delta=contrast_delta,
                noise_sigma=noise_sigma,
                gap_radius_factor=gap_radius_factor,
                low_resolution_factor=low_resolution_factor,
                illumination_variation=illumination_variation,
                condition=condition,
                seed=seed + replicate,
            )
            results.append(evaluate_synthetic_sample(sample))
    return pd.DataFrame(results)
