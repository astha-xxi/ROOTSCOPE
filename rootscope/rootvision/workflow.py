"""Configurable, conventional image-processing workflow for user-supplied masks."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from skimage.morphology import skeletonize

from rootscope.rootvision.topology import RootTopologyEngine


@dataclass(frozen=True)
class ImageAnalysisResult:
    grayscale: np.ndarray
    processed_image: np.ndarray
    mask: np.ndarray
    skeleton: np.ndarray
    measurements: dict[str, float | int]
    warnings: tuple[str, ...]


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert 2-D gray, RGB, or RGBA arrays to uint8 grayscale."""
    if not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("Image must be a non-empty NumPy array.")
    if image.ndim == 2:
        grayscale = image
    elif image.ndim == 3 and image.shape[2] == 3:
        grayscale = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    elif image.ndim == 3 and image.shape[2] == 4:
        grayscale = cv2.cvtColor(image, cv2.COLOR_RGBA2GRAY)
    else:
        raise ValueError("Image must be grayscale, RGB, or RGBA.")
    if grayscale.dtype != np.uint8:
        if not np.issubdtype(grayscale.dtype, np.number) or not np.isfinite(grayscale).all():
            raise ValueError("Image values must be finite numeric values.")
        minimum = float(np.min(grayscale))
        maximum = float(np.max(grayscale))
        if maximum > minimum:
            grayscale = np.rint(
                (grayscale.astype(float) - minimum) * (255.0 / (maximum - minimum))
            ).astype(np.uint8)
        else:
            grayscale = np.zeros(grayscale.shape, dtype=np.uint8)
    return np.ascontiguousarray(grayscale)


def analyze_root_image(
    image: np.ndarray,
    *,
    threshold_mode: str = "Otsu",
    threshold: int = 127,
    foreground_polarity: str = "Brighter than background",
    denoise: str = "None",
    morphology: str = "None",
    kernel_size: int = 3,
) -> ImageAnalysisResult:
    """Threshold an image, optionally clean it, then report conventional metrics."""
    grayscale = to_grayscale(image)
    if threshold_mode not in {"Otsu", "Manual"}:
        raise ValueError("threshold_mode must be 'Otsu' or 'Manual'.")
    if foreground_polarity not in {
        "Brighter than background",
        "Darker than background",
    }:
        raise ValueError("Unsupported foreground polarity.")
    if isinstance(threshold, bool) or not isinstance(threshold, int) or not 0 <= threshold <= 255:
        raise ValueError("threshold must be an integer between 0 and 255.")
    if denoise not in {"None", "Median", "Gaussian"}:
        raise ValueError("denoise must be None, Median, or Gaussian.")
    if morphology not in {"None", "Open", "Close", "Open then close"}:
        raise ValueError("Unsupported morphology operation.")
    if isinstance(kernel_size, bool) or not isinstance(kernel_size, int) or kernel_size < 1 or kernel_size % 2 == 0:
        raise ValueError("kernel_size must be a positive odd integer.")

    processed = grayscale.copy()
    if denoise == "Median":
        processed = cv2.medianBlur(processed, kernel_size)
    elif denoise == "Gaussian":
        processed = cv2.GaussianBlur(
            processed, (kernel_size, kernel_size), sigmaX=0
        )

    if threshold_mode == "Otsu":
        if foreground_polarity == "Brighter than background":
            mask = RootTopologyEngine.binarize_image(processed)
        else:
            _, mask = cv2.threshold(
                processed,
                0,
                255,
                cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU,
            )
    else:
        _, mask = cv2.threshold(
            processed,
            threshold,
            255,
            (
                cv2.THRESH_BINARY
                if foreground_polarity == "Brighter than background"
                else cv2.THRESH_BINARY_INV
            ),
        )

    if morphology != "None":
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (kernel_size, kernel_size)
        )
        if morphology in {"Open", "Open then close"}:
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        if morphology in {"Close", "Open then close"}:
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    foreground = mask > 0
    skeleton = skeletonize(foreground)
    measurements = RootTopologyEngine.analyze_skeleton(mask)
    warnings = []
    height, width = grayscale.shape
    if min(height, width) < 64:
        warnings.append("Image is small (<64 px on at least one axis); measurements may be resolution-sensitive.")
    if not foreground.any():
        warnings.append("Segmentation is empty; no root structures were measured.")
    if foreground.any() and (
        foreground[0, :].any()
        or foreground[-1, :].any()
        or foreground[:, 0].any()
        or foreground[:, -1].any()
    ):
        warnings.append("The segmented mask touches the image boundary and may be truncated.")
    if float(np.std(grayscale)) < 8.0:
        warnings.append("Image contrast is low; thresholding may not separate roots from background reliably.")
    if morphology != "None" or denoise != "None":
        warnings.append("Filtering or morphological cleanup changes the mask; review it against the original image.")
    component_count, _, component_stats, _ = cv2.connectedComponentsWithStats(
        mask, connectivity=8
    )
    foreground_pixels = int(foreground.sum())
    small_components = sum(
        1
        for component_id in range(1, component_count)
        if component_stats[component_id, cv2.CC_STAT_AREA] <= 3
    )
    if small_components >= max(5, int(foreground_pixels * 0.002)):
        warnings.append(
            "Many tiny disconnected components were detected; image artifacts may inflate skeleton length or candidate junction counts."
        )

    return ImageAnalysisResult(
        grayscale=grayscale,
        processed_image=processed,
        mask=mask,
        skeleton=skeleton.astype(np.uint8) * 255,
        measurements=measurements,
        warnings=tuple(warnings),
    )


def calibrate_measurements(
    measurements: dict[str, float | int], millimeters_per_pixel: float | None = None
) -> dict[str, float | int | str]:
    """Return px values or explicitly calibrated mm values; never infer a scale."""
    length = float(measurements["geodesic_length_px"])
    diameter = float(measurements["mean_diameter_px"])
    if millimeters_per_pixel is None:
        return {
            "length": length,
            "mean_diameter": diameter,
            "unit": "px",
            "millimeters_per_pixel": "Not provided",
        }
    if not np.isfinite(millimeters_per_pixel) or millimeters_per_pixel <= 0:
        raise ValueError("millimeters_per_pixel must be a finite positive value.")
    return {
        "length": length * millimeters_per_pixel,
        "mean_diameter": diameter * millimeters_per_pixel,
        "unit": "mm",
        "millimeters_per_pixel": float(millimeters_per_pixel),
    }
