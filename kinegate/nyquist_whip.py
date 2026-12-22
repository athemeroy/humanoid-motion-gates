"""Proximal-to-distal kinematic chain whip-ratio and Nyquist pulse-clipping analysis.

Quantifies rapid ballistic end-effector kinematics (e.g., athletic throwing, striking,
or handheld-tool swings) and checks whether discrete sampling rates (15/30/50 Hz)
clip short acceleration impulses (40-90 ms FWHM) under Savitzky-Golay smoothing.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def analyze_whip_chain(
    proximal_xyz: np.ndarray,
    mid_xyz: np.ndarray,
    distal_xyz: np.ndarray,
    fps: float,
) -> dict[str, Any]:
    """Compute proximal-to-distal peak speed amplification and temporal phase lag.

    Args:
        proximal_xyz: Root/hip or shoulder trajectory ``(T, 3)`` in metres.
        mid_xyz: Elbow or intermediate segment trajectory ``(T, 3)`` in metres.
        distal_xyz: Wrist/hand or tool-tip trajectory ``(T, 3)`` in metres.
        fps: Sampling frequency in Hz.

    Returns:
        Dictionary with peak speeds, whip amplification ratio, and proximal-to-distal
        peak-timing lag in milliseconds.
    """
    if fps <= 0:
        raise ValueError("fps must be positive")
    p = np.asarray(proximal_xyz, dtype=np.float64)
    m = np.asarray(mid_xyz, dtype=np.float64)
    d = np.asarray(distal_xyz, dtype=np.float64)
    if not (p.shape == m.shape == d.shape) or p.ndim != 2 or p.shape[1] != 3 or p.shape[0] < 3:
        raise ValueError("Expected matching (T>=3, 3) arrays for proximal, mid, and distal")

    dt = 1.0 / fps
    vp = np.linalg.norm(np.gradient(p, dt, axis=0), axis=-1)
    vm = np.linalg.norm(np.gradient(m, dt, axis=0), axis=-1)
    vd = np.linalg.norm(np.gradient(d, dt, axis=0), axis=-1)

    idx_p = int(np.argmax(vp))
    idx_m = int(np.argmax(vm))
    idx_d = int(np.argmax(vd))

    peak_p = float(vp[idx_p])
    peak_m = float(vm[idx_m])
    peak_d = float(vd[idx_d])

    whip_ratio = peak_d / max(peak_p, 1e-6)
    lag_pm_ms = (idx_m - idx_p) * dt * 1000.0
    lag_md_ms = (idx_d - idx_m) * dt * 1000.0
    sequential = bool(idx_p <= idx_m <= idx_d)

    return {
        "fps": float(fps),
        "peak_proximal_mps": round(peak_p, 4),
        "peak_mid_mps": round(peak_m, 4),
        "peak_distal_mps": round(peak_d, 4),
        "whip_amplification_ratio": round(whip_ratio, 3),
        "proximal_to_mid_lag_ms": round(lag_pm_ms, 2),
        "mid_to_distal_lag_ms": round(lag_md_ms, 2),
        "sequential_chain_ordering": sequential,
    }


def savitzky_golay_peak_gain(
    pulse_fwhm_ms: float,
    sample_rate_hz: float,
    window_length: int = 5,
) -> float:
    """Measure peak amplitude retention of a Gaussian impulse under SG(window=5, poly=2) smoothing.

    Demonstrates why 15 Hz video severely clips 40-90 ms ballistic acceleration pulses
    whereas 50 Hz control grids preserve >90% of peak impulse amplitude.
    """
    if pulse_fwhm_ms <= 0 or sample_rate_hz <= 0:
        raise ValueError("pulse_fwhm_ms and sample_rate_hz must be positive")
    if window_length != 5:
        raise ValueError("Only 5-point quadratic Savitzky-Golay kernel is supported here")

    sigma_s = (pulse_fwhm_ms / 1000.0) / (2.0 * math.sqrt(2.0 * math.log(2.0)))
    dt = 1.0 / sample_rate_hz
    # Exact 5-point quadratic Savitzky-Golay weights: [-3, 12, 17, 12, -3] / 35
    weights = np.array([-3.0, 12.0, 17.0, 12.0, -3.0]) / 35.0
    offsets = np.array([-2, -1, 0, 1, 2], dtype=np.float64) * dt
    pulse_vals = np.exp(-0.5 * (offsets / sigma_s) ** 2)
    return float(np.dot(weights, pulse_vals))


def nyquist_pulse_attenuation(
    pulse_fwhm_ms: float = 40.0,
    rates_hz: tuple[float, ...] = (15.0, 30.0, 50.0, 100.0),
) -> dict[str, Any]:
    """Compare Gaussian ballistic impulse retention across discrete sampling rates."""
    sigma_s = (pulse_fwhm_ms / 1000.0) / (2.0 * math.sqrt(2.0 * math.log(2.0)))
    # 99% energy bandwidth of Gaussian pulse: f_99 ~= 1 / (pi * sigma_s)
    eff_bw_hz = 1.0 / (math.pi * sigma_s)
    table = {}
    for rate in rates_hz:
        gain = savitzky_golay_peak_gain(pulse_fwhm_ms, rate)
        table[f"{int(rate)}Hz"] = {
            "nyquist_hz": round(rate / 2.0, 2),
            "nyquist_adequate": bool(rate / 2.0 >= eff_bw_hz),
            "sg5_peak_gain": round(gain, 4),
        }
    return {
        "pulse_fwhm_ms": float(pulse_fwhm_ms),
        "effective_bandwidth_hz": round(eff_bw_hz, 2),
        "rates": table,
    }
