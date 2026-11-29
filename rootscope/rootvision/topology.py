# rootscope/rootvision/topology.py
import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt, label
from skimage.morphology import skeletonize

class RootTopologyEngine:
    @staticmethod
    def binarize_image(img_gray):
        """
        Binarizes grayscale images using Otsu thresholding.
        Outputs are guaranteed to be normalized to absolute [0, 255] intervals.
        """
        if not isinstance(img_gray, np.ndarray) or img_gray.ndim != 2:
            raise ValueError("Expected a two-dimensional grayscale image array.")
        if img_gray.size == 0:
            raise ValueError("Cannot process an empty grayscale image.")
        if img_gray.dtype != np.uint8:
            raise ValueError("Grayscale image must use 8-bit unsigned pixel values.")
        _, thresh = cv2.threshold(img_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return thresh

    @staticmethod
    def analyze_skeleton(binary_mask):
        """
        Performs comprehensive classical topological skeleton profiling:
        1. Connectivity-Aware Geodesic Length: distorts Manhattan bias using 8-neighborhood checks.
        2. Euclidean Distance Transform (EDT) Local Diameters.
        3. Connected Component Clustered Junctions.
        """
        if not isinstance(binary_mask, np.ndarray) or binary_mask.ndim != 2:
            raise ValueError("Expected a two-dimensional binary mask array.")
        if binary_mask.size == 0:
            raise ValueError("Cannot analyze an empty binary mask.")
        if binary_mask.dtype != np.uint8:
            raise ValueError("Binary mask must use 8-bit unsigned pixel values.")

        if np.sum(binary_mask) == 0:
            return {
                "geodesic_length_px": 0.0,
                "mean_diameter_px": 0.0,
                "clustered_junctions_count": 0
            }

        _, thresh = cv2.threshold(binary_mask, 1, 1, cv2.THRESH_BINARY)
        skeleton = skeletonize(thresh).astype(np.uint8)

        ys, xs = np.where(skeleton > 0)
        pts_set = set(zip(ys, xs))
        visited = set()
        geodesic_length = 0.0

        for (y, x) in pts_set:
            visited.add((y, x))
            for dy in [-1, 0, 1]:
                for dx in [-1, 0, 1]:
                    if dy == 0 and dx == 0:
                        continue
                    ny, nx = y + dy, x + dx
                    if (ny, nx) in pts_set and (ny, nx) not in visited:
                        geodesic_length += 1.4142 if (dy != 0 and dx != 0) else 1.0

        edt = distance_transform_edt(thresh)
        skeleton_widths = edt[skeleton > 0] * 2.0
        mean_diameter = np.mean(skeleton_widths) if len(skeleton_widths) > 0 else 0.0

        # Local neighbors configuration check
        kernel = np.array([[1, 1, 1], [1, 10, 1], [1, 1, 1]], dtype=np.uint8)
        neighbor_count = cv2.filter2D(skeleton, -1, kernel, borderType=cv2.BORDER_CONSTANT)

        # Candidate Junctions: neighbors count >= 3 (kernel value >= 13)
        raw_junction_mask = (skeleton > 0) & (neighbor_count >= 13)
        _, num_clustered = label(raw_junction_mask)

        return {
            "geodesic_length_px": float(geodesic_length),
            "mean_diameter_px": float(mean_diameter),
            "clustered_junctions_count": int(num_clustered)
        }
