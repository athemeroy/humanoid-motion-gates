"""Tier-0 deterministic physical and anatomical veto gates for 3D human/humanoid trajectories.

Designed to prevent reward hacking and silent physical regressions across both
differentiable kinematic solvers and humanoid RL retargeting pipelines.

All gates operate on standard y-up metre joint arrays with shape ``(T, J, 3)``
and optional local unit quaternions ``(T, J, 4)`` in ``xyzw`` order.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np


# Minimal 15-joint canonical skeleton indices (compatible with SMPL-X subsets and URDF exports)
PELVIS = 0
SPINE = 1
CHEST = 2
NECK = 3
HEAD = 4
L_SHOULDER, R_SHOULDER = 5, 6
L_ELBOW, R_ELBOW = 7, 8
L_WRIST, R_WRIST = 9, 10
L_HIP, R_HIP = 11, 12
L_KNEE, R_KNEE = 13, 14
L_ANKLE, R_ANKLE = 15, 16


@dataclass(frozen=True)
class GateThresholds:
    """Immutable Tier-0 verification thresholds (changing any value bumps protocol version)."""

    elbow_flex_max_deg: float = 168.0
    elbow_hyperext_min_deg: float = 0.0
    arm_arm_clearance_m: float = 0.080
    wrist_torso_clearance_m: float = 0.140
    ground_penetration_min_m: float = -0.020
    contact_height_max_m: float = 0.050
    contact_slip_p95_mps: float = 0.200
    contact_slip_max_mps: float = 0.600
    root_speed_max_mps: float = 3.500
    max_airborne_run_frames: int = 30
    quat_norm_tol: float = 1e-3
    angular_snap_dps: float = 2400.0


def capsule_segment_distance(
    p0: np.ndarray,
    p1: np.ndarray,
    q0: np.ndarray,
    q1: np.ndarray,
) -> np.ndarray:
    """Vectorized exact shortest distance between 3D line segments ``[p0, p1]`` and ``[q0, q1]``.

    Args:
        p0, p1, q0, q1: Arrays of shape ``(T, 3)``.

    Returns:
        Array of shape ``(T,)`` containing Euclidean center-to-center segment distances in metres.
    """
    u = p1 - p0
    v = q1 - q0
    w = p0 - q0

    a = np.einsum("ij,ij->i", u, u)
    b = np.einsum("ij,ij->i", u, v)
    c = np.einsum("ij,ij->i", v, v)
    d = np.einsum("ij,ij->i", u, w)
    e = np.einsum("ij,ij->i", v, w)

    denom = a * c - b * b
    eps = 1e-10

    s_n = np.where(denom < eps, 0.0, b * e - c * d)
    s_d = np.where(denom < eps, 1.0, denom)
    t_n = np.where(denom < eps, e, a * e - b * d)
    t_d = np.where(denom < eps, c, denom)

    # Clamp s to [0, 1]
    s_lt = s_n < 0.0
    s_n = np.where(s_lt, 0.0, s_n)
    t_n = np.where(s_lt, e, t_n)
    t_d = np.where(s_lt, c, t_d)

    s_gt = s_n > s_d
    s_n = np.where(s_gt, s_d, s_n)
    t_n = np.where(s_gt, e + b, t_n)
    t_d = np.where(s_gt, c, t_d)

    # Clamp t to [0, 1] and recompute s accordingly
    t_lt = t_n < 0.0
    t_n = np.where(t_lt, 0.0, t_n)
    s_n = np.where(t_lt & (-d < 0.0), 0.0, np.where(t_lt & (-d > a), s_d, np.where(t_lt, -d, s_n)))
    s_d = np.where(t_lt & (-d >= 0.0) & (-d <= a), np.maximum(a, eps), s_d)

    t_gt = t_n > t_d
    t_n = np.where(t_gt, t_d, t_n)
    num = -d + b
    s_n = np.where(t_gt & (num < 0.0), 0.0, np.where(t_gt & (num > a), s_d, np.where(t_gt, num, s_n)))
    s_d = np.where(t_gt & (num >= 0.0) & (num <= a), np.maximum(a, eps), s_d)

    sc = np.where(np.abs(s_n) < eps, 0.0, s_n / np.maximum(s_d, eps))
    tc = np.where(np.abs(t_n) < eps, 0.0, t_n / np.maximum(t_d, eps))

    diff = w + sc[:, None] * u - tc[:, None] * v
    return np.linalg.norm(diff, axis=-1)


def _joint_bend_deg(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Compute exterior bend angle (0 deg = straight, 180 deg = folded back) at joint ``b``."""
    v1 = b - a
    v2 = c - b
    n1 = np.maximum(np.linalg.norm(v1, axis=-1, keepdims=True), 1e-9)
    n2 = np.maximum(np.linalg.norm(v2, axis=-1, keepdims=True), 1e-9)
    cos_ang = np.clip(np.einsum("ij,ij->i", v1 / n1, v2 / n2), -1.0, 1.0)
    return np.degrees(np.arccos(cos_ang))


def _longest_true_run(mask: np.ndarray) -> int:
    best = 0
    cur = 0
    for flag in mask:
        if flag:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 0
    return int(best)


def evaluate_tier0_gates(
    joints_xyz: np.ndarray,
    fps: float = 30.0,
    quats_xyzw: np.ndarray | None = None,
    thresholds: GateThresholds | None = None,
) -> dict[str, Any]:
    """Run all deterministic Tier-0 hard physical & anatomical veto gates.

    Args:
        joints_xyz: Array of shape ``(T, >=17, 3)`` in y-up metres following canonical indices.
        fps: Frame rate in Hz.
        quats_xyzw: Optional local joint quaternions ``(T, J, 4)`` for unit-norm & snap checks.
        thresholds: Optional override of :class:`GateThresholds`.

    Returns:
        Structured report dict with top-level ``passed`` boolean, ``failed_gates`` list,
        and per-gate measurements.
    """
    cfg = thresholds or GateThresholds()
    pts = np.asarray(joints_xyz, dtype=np.float64)
    if pts.ndim != 3 or pts.shape[1] < 17 or pts.shape[2] != 3:
        raise ValueError(f"Expected joints_xyz shape (T, >=17, 3), got {pts.shape}")
    if fps <= 0:
        raise ValueError(f"fps must be positive, got {fps}")

    gates: dict[str, Mapping[str, Any]] = {}

    # G01: Finite values (zero NaN / Inf)
    finite_ok = bool(np.isfinite(pts).all())
    if quats_xyzw is not None:
        q = np.asarray(quats_xyzw, dtype=np.float64)
        finite_ok = finite_ok and bool(np.isfinite(q).all())
    else:
        q = None
    gates["G01_finite_integrity"] = {"pass": finite_ok}
    if not finite_ok:
        return {
            "passed": False,
            "failed_gates": ["G01_finite_integrity"],
            "n_frames": int(pts.shape[0]),
            "fps": float(fps),
            "gates": gates,
        }

    # G02: Quaternion unit-norm and frame-to-frame angular snap check
    if q is not None:
        norms = np.linalg.norm(q, axis=-1)
        max_norm_err = float(np.max(np.abs(norms - 1.0)))
        if q.shape[0] > 1:
            qn = q / np.maximum(norms[..., None], 1e-12)
            dots = np.clip(np.abs(np.einsum("tjk,tjk->tj", qn[:-1], qn[1:])), 0.0, 1.0)
            step_deg = 2.0 * np.degrees(np.arccos(dots))
            max_dps = float(np.max(step_deg) * fps)
        else:
            max_dps = 0.0
        g02_pass = (max_norm_err <= cfg.quat_norm_tol) and (max_dps <= cfg.angular_snap_dps)
        gates["G02_quaternion_integrity"] = {
            "pass": g02_pass,
            "max_norm_err": round(max_norm_err, 6),
            "max_angular_speed_dps": round(max_dps, 2),
        }

    # G03: Anatomical elbow flexion limits (L & R)
    elbow_l = _joint_bend_deg(pts[:, L_SHOULDER], pts[:, L_ELBOW], pts[:, L_WRIST])
    elbow_r = _joint_bend_deg(pts[:, R_SHOULDER], pts[:, R_ELBOW], pts[:, R_WRIST])
    max_elbow = float(max(np.max(elbow_l), np.max(elbow_r)))
    gates["G03_elbow_rom"] = {
        "pass": max_elbow <= cfg.elbow_flex_max_deg,
        "max_elbow_bend_deg": round(max_elbow, 2),
        "limit_deg": cfg.elbow_flex_max_deg,
    }

    # G04: Capsule non-penetration (forearm-to-forearm & wrist-to-torso)
    arm_dist = capsule_segment_distance(
        pts[:, L_ELBOW], pts[:, L_WRIST], pts[:, R_ELBOW], pts[:, R_WRIST]
    )
    min_arm_m = float(np.min(arm_dist))

    torso_l = capsule_segment_distance(
        pts[:, L_WRIST], pts[:, L_WRIST], pts[:, PELVIS], pts[:, CHEST]
    )
    torso_r = capsule_segment_distance(
        pts[:, R_WRIST], pts[:, R_WRIST], pts[:, PELVIS], pts[:, CHEST]
    )
    min_torso_m = float(min(np.min(torso_l), np.min(torso_r)))
    gates["G04_capsule_clearance"] = {
        "pass": (min_arm_m >= cfg.arm_arm_clearance_m) and (min_torso_m >= cfg.wrist_torso_clearance_m),
        "min_forearm_clearance_m": round(min_arm_m, 4),
        "min_wrist_torso_clearance_m": round(min_torso_m, 4),
        "limits_m": [cfg.arm_arm_clearance_m, cfg.wrist_torso_clearance_m],
    }

    # G05: Ground penetration & foot-contact slip consistency
    foot_y = np.minimum(pts[:, L_ANKLE, 1], pts[:, R_ANKLE, 1])
    min_foot_y = float(np.min(foot_y))
    airborne_mask = foot_y > cfg.contact_height_max_m
    max_airborne_run = _longest_true_run(airborne_mask)

    slip_speeds = []
    for ankle_idx in (L_ANKLE, R_ANKLE):
        ay = pts[:, ankle_idx, 1]
        in_contact = ay <= cfg.contact_height_max_m
        if pts.shape[0] > 1:
            horiz_v = np.linalg.norm(np.diff(pts[:, ankle_idx, [0, 2]], axis=0), axis=-1) * fps
            both_contact = in_contact[:-1] & in_contact[1:]
            if np.any(both_contact):
                slip_speeds.append(horiz_v[both_contact])
    if slip_speeds:
        all_slips = np.concatenate(slip_speeds)
        slip_p95 = float(np.percentile(all_slips, 95))
        slip_max = float(np.max(all_slips))
    else:
        slip_p95 = 0.0
        slip_max = 0.0

    g05_pass = (
        min_foot_y >= cfg.ground_penetration_min_m
        and max_airborne_run <= cfg.max_airborne_run_frames
        and slip_p95 <= cfg.contact_slip_p95_mps
        and slip_max <= cfg.contact_slip_max_mps
    )
    gates["G05_ground_and_contact"] = {
        "pass": g05_pass,
        "min_foot_y_m": round(min_foot_y, 4),
        "max_airborne_run_frames": max_airborne_run,
        "contact_slip_p95_mps": round(slip_p95, 4),
        "contact_slip_max_mps": round(slip_max, 4),
    }

    # G06: Pelvis root translational speed cap
    if pts.shape[0] > 1:
        root_v = np.linalg.norm(np.diff(pts[:, PELVIS], axis=0), axis=-1) * fps
        max_root_v = float(np.max(root_v))
    else:
        max_root_v = 0.0
    gates["G06_root_speed"] = {
        "pass": max_root_v <= cfg.root_speed_max_mps,
        "max_root_speed_mps": round(max_root_v, 4),
        "limit_mps": cfg.root_speed_max_mps,
    }

    failed = [name for name, res in gates.items() if not res["pass"]]
    return {
        "passed": len(failed) == 0,
        "failed_gates": failed,
        "n_frames": int(pts.shape[0]),
        "fps": float(fps),
        "gates": gates,
    }
