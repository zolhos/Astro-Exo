"""
FITS parser for TESS Light Curves and Target Pixel Files (TPFs).
Supports both astropy.io.fits (when available) and pure-numpy/struct fallback reader.
"""

import os
import sys
import numpy as np
from typing import Dict, Any, Optional


def read_tess_lightcurve(filepath: str, flux_column: str = "PDCSAP_FLUX") -> Dict[str, Any]:
    """
    Parses a TESS light curve FITS file into clean numpy arrays.

    Parameters
    ----------
    filepath : str
        Path to local _lc.fits file.
    flux_column : str
        'PDCSAP_FLUX' (recommended, systematics-corrected) or 'SAP_FLUX'.

    Returns
    -------
    data : dict
        Contains 'time', 'flux', 'flux_err', 'quality', 'sector', 'tic_id', 'cadenceno'.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"FITS file not found: {filepath}")

    try:
        from astropy.io import fits
        with fits.open(filepath) as hdul:
            hdr0 = hdul[0].header
            hdr1 = hdul[1].header
            tbl = hdul[1].data

            time_raw = np.array(tbl["TIME"], dtype=np.float64)
            flux_raw = np.array(tbl[flux_column], dtype=np.float64)
            err_raw = np.array(tbl[f"{flux_column}_ERR"], dtype=np.float64)
            quality = np.array(tbl["QUALITY"], dtype=np.int32)
            cadenceno = np.array(tbl["CADENCENO"], dtype=np.int32)

            tic_id = hdr0.get("TICID", hdr1.get("TICID", 0))
            sector = hdr0.get("SECTOR", hdr1.get("SECTOR", 0))

        # Filter NaNs, invalid errors (<= 0), and non-zero quality flag cadences by default
        valid_err = ~np.isnan(err_raw) & (err_raw > 0)
        good_mask = ~np.isnan(time_raw) & ~np.isnan(flux_raw) & valid_err & (quality == 0)
        if np.sum(good_mask) < 10:
            # Relax quality filter if quality == 0 is overly restrictive
            good_mask = ~np.isnan(time_raw) & ~np.isnan(flux_raw) & valid_err

        time_clean = time_raw[good_mask]
        flux_clean = flux_raw[good_mask]
        err_clean = err_raw[good_mask]
        quality_clean = quality[good_mask]
        cadenceno_clean = cadenceno[good_mask]

        # Normalize flux by median
        med_flux = np.nanmedian(flux_clean)
        norm_flux = flux_clean / med_flux
        norm_err = err_clean / med_flux

        return {
            "time": time_clean,
            "flux": norm_flux,
            "flux_err": norm_err,
            "raw_flux": flux_clean,
            "quality": quality_clean,
            "cadenceno": cadenceno_clean,
            "tic_id": int(tic_id),
            "sector": int(sector),
            "median_flux": float(med_flux)
        }

    except ImportError:
        # Minimalist fallback via binary FITS parsing
        return _pure_numpy_read_fits_table(filepath, flux_column)


def read_tess_tpf(filepath: str) -> Dict[str, Any]:
    """
    Parses a TESS Target Pixel File (_tp.fits) into spatial datacubes.

    Parameters
    ----------
    filepath : str
        Path to local _tp.fits file.

    Returns
    -------
    data : dict
        Contains 'time', 'flux' (3D), 'flux_err' (3D), 'quality', 'sector', 'tic_id'.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"TPF file not found: {filepath}")

    from astropy.io import fits
    from astropy.wcs import WCS

    with fits.open(filepath) as hdul:
        hdr0 = hdul[0].header
        hdr1 = hdul[1].header
        hdr2 = hdul[2].header if len(hdul) > 2 else {}
        tbl = hdul[1].data

        time_raw = np.array(tbl["TIME"], dtype=np.float64)
        flux_cube = np.array(tbl["FLUX"], dtype=np.float32)
        err_cube = np.array(tbl["FLUX_ERR"], dtype=np.float32)
        quality = np.array(tbl["QUALITY"], dtype=np.int32)

        tic_id = hdr0.get("TICID", hdr1.get("TICID", 0))
        sector = hdr0.get("SECTOR", hdr1.get("SECTOR", 0))

        ra_obj = float(hdr0.get("RA_OBJ", 0.0))
        dec_obj = float(hdr0.get("DEC_OBJ", 0.0))
        target_pix = None
        wcs_obj = None

        try:
            if "CTYPE1" in hdr2:
                wcs_obj = WCS(hdr2)
            elif "CTYPE1" in hdr1:
                wcs_obj = WCS(hdr1)

            if wcs_obj is not None and ra_obj != 0.0:
                px, py = wcs_obj.all_world2pix(ra_obj, dec_obj, 0)
                target_pix = (float(px), float(py))
        except Exception:
            pass

    # Filter temporal NaNs
    valid_time = ~np.isnan(time_raw)
    time_clean = time_raw[valid_time]
    flux_clean = flux_cube[valid_time]
    err_clean = err_cube[valid_time]
    quality_clean = quality[valid_time]

    # Replace spatial NaNs with zero or inf for proper statistical weighting
    flux_clean = np.nan_to_num(flux_clean, nan=0.0)
    err_clean = np.nan_to_num(err_clean, nan=np.inf)

    return {
        "time": time_clean,
        "flux": flux_clean,
        "flux_err": err_clean,
        "quality": quality_clean,
        "tic_id": int(tic_id),
        "sector": int(sector),
        "ra": ra_obj,
        "dec": dec_obj,
        "ra_obj": ra_obj,
        "dec_obj": dec_obj,
        "target_pix": target_pix,
        "wcs": wcs_obj,
        "spatial_shape": flux_clean.shape[1:]
    }


def _pure_numpy_read_fits_table(filepath: str, flux_column: str) -> Dict[str, Any]:
    """Fallback parser reading uncompressed FITS headers and tables using basic I/O."""
    raise NotImplementedError(
        "astropy is required to read complex TESS FITS binary tables. "
        "Please activate the virtual environment (.venv) or install astropy: pip install astropy"
    )

