"""Zero-external-wrench MuJoCo humanoid rollout verifier & MJCF audit utilities.

Audits closed-loop 500 Hz humanoid tracking rollouts without relying on external root
stabilization forces, checking upright survival, actuator torque saturation, joint RMSE,
and numerical integrity. Works cleanly with pure NumPy trajectory logs (no MuJoCo install
required for offline auditing) and validates MJCF XML definitions for hidden cheat forces.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class RolloutAuditConfig:
    """Strict physics-grounded audit criteria for humanoid tracking rollouts."""

    min_upright_pelvis_z_m: float = 0.52
    max_torso_tilt_deg: float = 42.0
    full_pass_survival_pct: float = 100.0
    near_pass_survival_pct: float = 95.0
    max_saturation_warn_pct: float = 2.0
    require_zero_external_wrench: bool = True


def verify_mjcf_zero_external_wrench(mjcf_xml: str) -> dict[str, Any]:
    """Static XML audit confirming an MJCF humanoid scene contains no root cheat actuators.

    Flags suspicious root-attached general/motor/position actuators or disabled gravity.
    """
    root = ET.fromstring(mjcf_xml)
    issues: list[str] = []

    option = root.find("option")
    if option is not None:
        grav_attr = option.attrib.get("gravity", "0 0 -9.81")
        try:
            gvec = [float(x) for x in grav_attr.split()]
            if len(gvec) != 3 or gvec[2] > -9.0:
                issues.append(f"non_earth_gravity:{grav_attr}")
        except ValueError:
            issues.append(f"unparseable_gravity:{grav_attr}")

    actuator_block = root.find("actuator")
    actuator_count = 0
    if actuator_block is not None:
        for child in actuator_block:
            actuator_count += 1
            joint = child.attrib.get("joint", "").lower()
            body = child.attrib.get("body", "").lower()
            name = child.attrib.get("name", "").lower()
            if any(tok in (joint + " " + body + " " + name) for tok in ("freejoint", "root_wrench", "pelvis_assist", "virtual_root")):
                issues.append(f"suspicious_root_actuator:{child.attrib.get('name', child.tag)}")

    return {
        "pass": len(issues) == 0,
        "actuator_count": actuator_count,
        "issues": issues,
    }


def audit_mujoco_rollout(
    q_ref_rad: np.ndarray,
    q_sim_rad: np.ndarray,
    pelvis_z_m: np.ndarray,
    torso_tilt_deg: np.ndarray,
    torques_nm: np.ndarray,
    torque_limits_nm: np.ndarray,
    external_root_wrenches_applied: bool = False,
    upper_body_indices: tuple[int, ...] | None = None,
    config: RolloutAuditConfig | None = None,
) -> dict[str, Any]:
    """Audit a single closed-loop humanoid tracking rollout.

    Args:
        q_ref_rad: Reference joint angles ``(T, nu)`` in radians.
        q_sim_rad: Simulated joint angles ``(T, nu)`` in radians.
        pelvis_z_m: Pelvis world height ``(T,)`` in metres.
        torso_tilt_deg: Torso inclination from vertical ``(T,)`` in degrees.
        torques_nm: Applied actuator torques ``(T, nu)`` in N*m.
        torque_limits_nm: Exact per-actuator torque limits ``(nu,)`` in N*m.
        external_root_wrenches_applied: Must be ``False`` for valid zero-assist rollouts.
        upper_body_indices: Optional tuple of upper-body DoF indices (e.g. 14-DoF arms/waist).
        config: Optional :class:`RolloutAuditConfig`.
    """
    cfg = config or RolloutAuditConfig()
    q_ref = np.asarray(q_ref_rad, dtype=np.float64)
    q_sim = np.asarray(q_sim_rad, dtype=np.float64)
    pz = np.asarray(pelvis_z_m, dtype=np.float64)
    tilt = np.asarray(torso_tilt_deg, dtype=np.float64)
    tau = np.asarray(torques_nm, dtype=np.float64)
    tau_lim = np.asarray(torque_limits_nm, dtype=np.float64)

    if q_ref.shape != q_sim.shape or q_ref.ndim != 2:
        raise ValueError(f"Expected matching (T, nu) joint arrays, got {q_ref.shape} vs {q_sim.shape}")
    t_len, nu = q_ref.shape
    if tau.shape != (t_len, nu) or tau_lim.shape != (nu,):
        raise ValueError("Torque array or limit shape mismatch")

    finite_ok = bool(
        np.isfinite(q_ref).all()
        and np.isfinite(q_sim).all()
        and np.isfinite(pz).all()
        and np.isfinite(tilt).all()
        and np.isfinite(tau).all()
    )
    wrench_ok = (not external_root_wrenches_applied) or (not cfg.require_zero_external_wrench)

    if not finite_ok or not wrench_ok:
        return {
            "passed_100pct": False,
            "zero_nan_inf": finite_ok,
            "zero_external_wrench_ok": wrench_ok,
            "upright_survival_pct": 0.0,
        }

    upright = (pz >= cfg.min_upright_pelvis_z_m) & (tilt <= cfg.max_torso_tilt_deg)
    # Survival terminates at first fall frame
    fall_idx = np.flatnonzero(~upright)
    survived_frames = int(fall_idx[0]) if fall_idx.size > 0 else t_len
    survival_pct = 100.0 * survived_frames / max(t_len, 1)

    eval_slice = slice(0, max(survived_frames, 1))
    err_deg = np.degrees(q_sim[eval_slice] - q_ref[eval_slice])
    full_rmse_deg = float(np.sqrt(np.mean(err_deg ** 2)))

    if upper_body_indices:
        ub_err = err_deg[:, list(upper_body_indices)]
        upper_rmse_deg = float(np.sqrt(np.mean(ub_err ** 2)))
    else:
        upper_rmse_deg = full_rmse_deg

    util = np.abs(tau[eval_slice]) / np.maximum(tau_lim[None, :], 1e-6)
    sat_pct = float(100.0 * np.mean(util >= 0.999))
    p98_util_pct = float(100.0 * np.percentile(util, 98))

    return {
        "passed_100pct": bool(survival_pct >= cfg.full_pass_survival_pct),
        "passed_95pct_plus": bool(survival_pct >= cfg.near_pass_survival_pct),
        "zero_nan_inf": True,
        "zero_external_wrench_ok": True,
        "total_frames": int(t_len),
        "survived_frames": survived_frames,
        "upright_survival_pct": round(survival_pct, 2),
        "closed_loop_q_rmse_deg": round(full_rmse_deg, 3),
        "upper_body_q_rmse_deg": round(upper_rmse_deg, 3),
        "actuator_saturation_pct": round(sat_pct, 3),
        "p98_torque_utilization_pct": round(p98_util_pct, 2),
    }
