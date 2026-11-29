# rootscope/spectra/spectral_analysis.py
import numpy as np

class RootSpectralEngine:
    @staticmethod
    def generate_synthetic_signature(wavelengths=None):
        """
        Generates an organic vegetative spectral reflectance curve signature,
        demonstrating the typical chlorophyll 'red-edge' transition behavior.
        """
        if wavelengths is None:
            wavelengths = np.linspace(400, 1000, 100)
        else:
            wavelengths = np.asarray(wavelengths, dtype=float)
            if wavelengths.ndim != 1 or wavelengths.size == 0:
                raise ValueError("Wavelengths must be a non-empty one-dimensional array.")
            if not np.isfinite(wavelengths).all():
                raise ValueError("Wavelengths must contain only finite values.")
        # Vegetative curve matching real biological chlorophyll profile with red-edge at ~700-730nm
        reflectance = 0.08 + 0.35 * (1.0 / (1.0 + np.exp(-(wavelengths - 710) / 18.0)))
        return wavelengths, reflectance

    @staticmethod
    def calculate_spectral_index(wavelengths, reflectance, red_wave=670.0, nir_wave=800.0):
        """
        Computes a Normalized Difference Vegetation Index (NDVI) proxy
        using specific red and near-infrared (NIR) wavelengths.
        """
        wavelengths = np.asarray(wavelengths, dtype=float)
        reflectance = np.asarray(reflectance, dtype=float)
        if (
            wavelengths.ndim != 1
            or reflectance.ndim != 1
            or wavelengths.size == 0
            or wavelengths.size != reflectance.size
        ):
            raise ValueError(
                "Wavelength and reflectance inputs must be non-empty, "
                "one-dimensional, and equal in length."
            )
        if not np.isfinite(wavelengths).all() or not np.isfinite(reflectance).all():
            raise ValueError("Spectral inputs must contain only finite values.")

        red_idx = np.argmin(np.abs(wavelengths - red_wave))
        nir_idx = np.argmin(np.abs(wavelengths - nir_wave))

        r_red = reflectance[red_idx]
        r_nir = reflectance[nir_idx]

        denominator = r_nir + r_red
        if denominator == 0:
            return 0.0

        ndvi = (r_nir - r_red) / denominator
        return float(ndvi)
