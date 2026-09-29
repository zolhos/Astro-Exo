"""
Stellar variability filtering and iterative transit-masked detrending.
"""

from typing import Tuple, Optional
import numpy as np


def flatten_lightcurve(
    time: np.ndarray,
    flux: np.ndarray,
    method: str = "biweight",
    window_length: float = 0.75,
    transit_mask: Optional[np.ndarray] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Robust time-window filtering using wotan to flatten stellar rotation
    and instrumental drifts without attenuating transit depth.

    Parameters
    ----------
    time : np.ndarray
        Timestamps in days.
    flux : np.ndarray
        Raw or normalized flux measurements.
    method : str
        Detrending algorithm ('biweight', 'hspline', 'cosine').
    window_length : float
        Filter window length in days (default: 0.75 days ~ 18 hours).
    transit_mask : np.ndarray, optional
        Boolean mask where True indicates in-transit cadences to exclude
        during trend calculation.

    Returns
    -------
    flatten_flux : np.ndarray
        Detrended normalized flux.
    trend : np.ndarray
        Inferred continuum trend.
    """
    try:
        from wotan import flatten

        flatten_flux, trend = flatten(
            time,
            flux,
            method=method,
            window_length=window_length,
            edge_cutoff=0.5,
            break_tolerance=0.5,
            mask=transit_mask,
            return_trend=True
        )
        return flatten_flux, trend
    except ImportError:
        # Segmenta a série temporal em blocos contínuos para evitar Gibbs ringing em gaps orbitais (> 0.5 dias)
        break_tolerance = 0.5
        time_diffs = np.diff(time)
        split_indices = np.where(time_diffs > break_tolerance)[0] + 1
        segments_time = np.split(time, split_indices)
        segments_flux = np.split(flux, split_indices)
        segments_mask = np.split(transit_mask, split_indices) if transit_mask is not None else [None] * len(segments_time)

        trend_segments = []
        for t_seg, f_seg, m_seg in zip(segments_time, segments_flux, segments_mask):
            if len(t_seg) < 4:
                trend_segments.append(np.full_like(f_seg, float(np.nanmedian(f_seg)) if len(f_seg) > 0 else 1.0))
                continue

            diffs = np.diff(t_seg)
            valid_diffs = diffs[~np.isnan(diffs) & (diffs > 0)]
            dt = float(np.nanmedian(valid_diffs)) if len(valid_diffs) > 0 else (1.0 / 48.0)
            win = max(int(window_length / dt), 7)
            if win % 2 == 0:
                win += 1
            if win >= len(f_seg):
                win = len(f_seg) - 1 if len(f_seg) % 2 == 0 else len(f_seg)
            win = max(win, 3)

            f_filt = np.copy(f_seg)
            if m_seg is not None and np.any(m_seg):
                out_m = ~m_seg & ~np.isnan(f_seg)
                if np.sum(out_m) >= 2:
                    f_filt[m_seg] = np.interp(t_seg[m_seg], t_seg[out_m], f_seg[out_m])

            try:
                from scipy.signal import savgol_filter
                polyorder = min(2, win - 1)
                seg_trend = savgol_filter(f_filt, window_length=win, polyorder=polyorder)
            except ImportError:
                k = win
                kernel = np.ones(k) / k
                seg_trend = np.convolve(f_filt, kernel, mode="same")
                half = k // 2
                if half > 0 and len(seg_trend) > 2 * half:
                    seg_trend[:half] = np.linspace(f_filt[0], seg_trend[half], half)
                    seg_trend[-half:] = np.linspace(seg_trend[-half - 1], f_filt[-1], half)

            trend_segments.append(seg_trend)

        trend = np.concatenate(trend_segments)
        flatten_flux = flux / (trend + 1e-12)
        return flatten_flux, trend


def iterative_flatten(
    time: np.ndarray,
    flux: np.ndarray,
    period: float,
    t0: float,
    duration_days: float,
    buffer_factor: float = 1.5,
    method: str = "biweight",
    window_length: float = 0.75
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Two-stage iterative detrending:
    Stage 1: Generates transit mask based on detected candidate ephemerides.
    Stage 2: Re-computes smooth continuum while excluding in-transit cadences,
             preventing the classic transit-shallowing bias.

    Returns
    -------
    flatten_flux : np.ndarray
        Clean detrended flux.
    trend : np.ndarray
        Continuum baseline.
    transit_mask : np.ndarray
        Boolean array of masked cadences.
    """
    phase = (time - t0 + 0.5 * period) % period - 0.5 * period
    transit_mask = np.abs(phase) <= (0.5 * duration_days * buffer_factor)

    flatten_flux, trend = flatten_lightcurve(
        time=time,
        flux=flux,
        method=method,
        window_length=window_length,
        transit_mask=transit_mask
    )
    return flatten_flux, trend, transit_mask

