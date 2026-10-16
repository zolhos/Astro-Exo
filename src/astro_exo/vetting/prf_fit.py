"""
Pixel Response Function (PRF) sub-pixel fitting on TESS difference images.
"""

from typing import Tuple, Dict, Any
import numpy as np


def gaussian_2d_prf(
    xy: Tuple[np.ndarray, np.ndarray],
    x0: float,
    y0: float,
    amplitude: float,
    sigma_x: float = 1.0,
    sigma_y: float = 1.0,
    theta_rad: float = 0.0,
    background: float = 0.0
) -> np.ndarray:
    """
    2D elliptical Gaussian model serving as an analytical approximation to the TESS PRF.
    """
    x, y = xy
    a = (np.cos(theta_rad)**2) / (2 * sigma_x**2) + (np.sin(theta_rad)**2) / (2 * sigma_y**2)
    b = -(np.sin(2 * theta_rad)) / (4 * sigma_x**2) + (np.sin(2 * theta_rad)) / (4 * sigma_y**2)
    c = (np.sin(theta_rad)**2) / (2 * sigma_x**2) + (np.cos(theta_rad)**2) / (2 * sigma_y**2)

    g = amplitude * np.exp(-(a * ((x - x0)**2) + 2 * b * (x - x0) * (y - y0) + c * ((y - y0)**2))) + background
    return g


def _fit_single_prf_and_hessian(
    image: np.ndarray,
    sigma_img: np.ndarray,
    xy_init: Tuple[float, float]
) -> Dict[str, Any]:
    """
    Fits a 2D Gaussian PRF to a single image and computes the exact 2D numerical
    Hessian and Fisher covariance matrix for (x0, y0).
    """
    from scipy.optimize import minimize

    ny, nx = image.shape
    y_coords, x_coords = np.mgrid[0:ny, 0:nx]
    xy_grid = (x_coords, y_coords)

    x_init, y_init = xy_init
    amp_init = float(np.nanmax(image))
    p0 = np.array([x_init, y_init, max(amp_init, 1e-3), 1.2, 1.2, 0.0], dtype=np.float64)

    def loss(p):
        x0, y0, amp, sx, sy, bg = p
        if amp < 0 or sx < 0.2 or sy < 0.2:
            return 1e10
        model = gaussian_2d_prf(xy_grid, x0, y0, amp, sx, sy, 0.0, bg)
        chi2 = np.nansum(((image - model) / (sigma_img + 1e-12)) ** 2)
        return float(chi2)

    res = minimize(loss, p0, method="Nelder-Mead")
    x_fit, y_fit, amp_fit, sx_fit, sy_fit, bg_fit = res.x

    # Compute exact 2D numerical Hessian matrix for position parameters (x0, y0)
    eps = 1e-4
    f0 = loss(res.x)

    p_xp = res.x.copy(); p_xp[0] += eps
    p_xm = res.x.copy(); p_xm[0] -= eps
    p_yp = res.x.copy(); p_yp[1] += eps
    p_ym = res.x.copy(); p_ym[1] -= eps

    p_xp_yp = res.x.copy(); p_xp_yp[0] += eps; p_xp_yp[1] += eps
    p_xp_ym = res.x.copy(); p_xp_ym[0] += eps; p_xp_ym[1] -= eps
    p_xm_yp = res.x.copy(); p_xm_yp[0] -= eps; p_xm_yp[1] += eps
    p_xm_ym = res.x.copy(); p_xm_ym[0] -= eps; p_xm_ym[1] -= eps

    h_xx = (loss(p_xp) - 2.0 * f0 + loss(p_xm)) / (eps ** 2)
    h_yy = (loss(p_yp) - 2.0 * f0 + loss(p_ym)) / (eps ** 2)
    h_xy = (loss(p_xp_yp) - loss(p_xp_ym) - loss(p_xm_yp) + loss(p_xm_ym)) / (4.0 * (eps ** 2))
    h_yx = (loss(p_xp_yp) - loss(p_xm_yp) - loss(p_xp_ym) + loss(p_xm_ym)) / (4.0 * (eps ** 2))

    # Invert 2D Fisher Information Matrix: F = 0.5 * H => Cov = 2.0 * H^{-1}
    det_h = h_xx * h_yy - (h_xy * h_yx)
    min_curv = 1e-6
    sigma_min_pix = 1e-4  # Safeguard: uncertainty cannot be zero or negative (~0.002 arcsec floor)
    sigma_max_pix = 5.0   # Safeguard: bounded upper limit to prevent numerical divergence

    try:
        if h_xx > min_curv and h_yy > min_curv and det_h > (min_curv ** 2):
            cov_xx = 2.0 * h_yy / det_h
            cov_yy = 2.0 * h_xx / det_h
            cov_xy = -2.0 * h_xy / det_h
            sigma_x_pix = float(np.sqrt(max(cov_xx, sigma_min_pix ** 2)))
            sigma_y_pix = float(np.sqrt(max(cov_yy, sigma_min_pix ** 2)))
        else:
            # Fallback to decoupled diagonal elements with safe positivity
            cov_xx = 2.0 / max(h_xx, min_curv)
            cov_yy = 2.0 / max(h_yy, min_curv)
            cov_xy = 0.0
            sigma_x_pix = float(np.sqrt(cov_xx))
            sigma_y_pix = float(np.sqrt(cov_yy))
    except Exception:
        cov_xx, cov_yy, cov_xy = 0.01, 0.01, 0.0
        sigma_x_pix = 0.10
        sigma_y_pix = 0.10

    sigma_x_pix = float(np.clip(sigma_x_pix if np.isfinite(sigma_x_pix) else 0.10, sigma_min_pix, sigma_max_pix))
    sigma_y_pix = float(np.clip(sigma_y_pix if np.isfinite(sigma_y_pix) else 0.10, sigma_min_pix, sigma_max_pix))

    return {
        "x": float(x_fit),
        "y": float(y_fit),
        "amp": float(amp_fit),
        "sigma_x_pix": sigma_x_pix,
        "sigma_y_pix": sigma_y_pix,
        "hessian_2d": np.array([[h_xx, h_xy], [h_yx, h_yy]], dtype=np.float64),
        "cov_2d": np.array([[cov_xx, cov_xy], [cov_xy, cov_yy]], dtype=np.float64),
        "success": bool(res.success)
    }


def fit_tess_prf_subpixel(
    i_diff: np.ndarray,
    sigma_diff: np.ndarray,
    target_catalog_xy: Tuple[float, float],
    tess_pixel_scale_arcsec: float = 21.0,
    i_out: np.ndarray = None,
    sigma_out: np.ndarray = None
) -> Dict[str, Any]:
    """
    Fits the 2D Gaussian PRF to the difference image (and optionally simultaneously to the
    out-of-transit baseline image i_out) using non-linear least squares to obtain the
    sub-pixel (x0, y0) centroid offset of the transit deficit source.
    """
    diff_fit = _fit_single_prf_and_hessian(i_diff, sigma_diff, target_catalog_xy)
    x_fit = diff_fit["x"]
    y_fit = diff_fit["y"]
    sigma_x_pix = diff_fit["sigma_x_pix"]
    sigma_y_pix = diff_fit["sigma_y_pix"]

    if i_out is not None:
        s_out = sigma_out if sigma_out is not None else sigma_diff
        out_fit = _fit_single_prf_and_hessian(i_out, s_out, target_catalog_xy)
        x_ref = out_fit["x"]
        y_ref = out_fit["y"]
        tot_sigma_x_pix = float(np.hypot(sigma_x_pix, out_fit["sigma_x_pix"]))
        tot_sigma_y_pix = float(np.hypot(sigma_y_pix, out_fit["sigma_y_pix"]))
        fit_success = bool(diff_fit["success"] and out_fit["success"])
    else:
        x_ref, y_ref = target_catalog_xy
        tot_sigma_x_pix = sigma_x_pix
        tot_sigma_y_pix = sigma_y_pix
        fit_success = bool(diff_fit["success"])

    offset_pix = float(np.hypot(x_fit - x_ref, y_fit - y_ref))
    offset_arcsec = float(offset_pix * tess_pixel_scale_arcsec)
    sigma_offset_arcsec = float(max(np.hypot(tot_sigma_x_pix, tot_sigma_y_pix) * tess_pixel_scale_arcsec, 1e-3))
    significance = float(offset_arcsec / sigma_offset_arcsec)

    out_dict = {
        "prf_x": float(x_fit),
        "prf_y": float(y_fit),
        "ref_x": float(x_ref),
        "ref_y": float(y_ref),
        "sigma_prf_x_arcsec": float(tot_sigma_x_pix * tess_pixel_scale_arcsec),
        "sigma_prf_y_arcsec": float(tot_sigma_y_pix * tess_pixel_scale_arcsec),
        "prf_amplitude": float(diff_fit["amp"]),
        "offset_arcsec": offset_arcsec,
        "sigma_offset_arcsec": sigma_offset_arcsec,
        "offset_significance_sigma": significance,
        "hessian_2d": diff_fit["hessian_2d"],
        "cov_2d": diff_fit["cov_2d"],
        "simultaneous_out_fit": i_out is not None,
        "fit_success": fit_success
    }
    return out_dict


