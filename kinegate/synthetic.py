"""Purely synthetic procedural motion fixtures for deterministic verification testing.

All trajectories are mathematically generated (analytic sine/Gaussian kinematic profiles)
with zero external datasets, videos, or proprietary captures. Includes explicit defect
injectors to verify that every Tier-0 veto gate fires reliably.
"""

from __future__ import annotations

import math
from typing import Literal

import numpy as np

from .tier0_gates import (
    CHEST,
    HEAD,
    L_ANKLE,
    L_ELBOW,
    L_HIP,
    L_KNEE,
    L_SHOULDER,
    L_WRIST,
    NECK,
    PELVIS,
    R_ANKLE,
    R_ELBOW,
    R_HIP,
    R_KNEE,
    R_SHOULDER,
    R_WRIST,
    SPINE,
)

DefectKind = Literal["none", "arm_collision", "foot_float", "elbow_hyperflex", "nan_spike"]


def make_synthetic_whip_motion(
    n_frames: int = 120,
    fps: float = 50.0,
    defect: DefectKind = "none",
) -> np.ndarray:
    """Generate a physically valid synthetic 17-joint ballistic arm-swing trajectory.

    Uses a staged proximal-to-distal Gaussian velocity wave (shoulder -> elbow -> wrist)
    while keeping both feet planted cleanly at ``y = 0.02 m`` and all limb capsules clear.
    """
    t = np.arange(n_frames, dtype=np.float64) / fps
    joints = np.zeros((n_frames, 17, 3), dtype=np.float64)

    # Slight vertical squat breathing (pelvis height 0.90 .. 0.96 m)
    pelvis_y = 0.93 - 0.03 * np.sin(2.0 * math.pi * t / max(t[-1], 1.0))
    pelvis_z = 0.04 * np.sin(2.0 * math.pi * 0.5 * t)

    joints[:, PELVIS] = np.column_stack([np.zeros(n_frames), pelvis_y, pelvis_z])
    joints[:, SPINE] = joints[:, PELVIS] + np.array([0.0, 0.18, 0.0])
    joints[:, CHEST] = joints[:, PELVIS] + np.array([0.0, 0.36, 0.0])
    joints[:, NECK] = joints[:, PELVIS] + np.array([0.0, 0.48, 0.0])
    joints[:, HEAD] = joints[:, PELVIS] + np.array([0.0, 0.62, 0.0])

    # Planted legs (left x=-0.12, right x=+0.12)
    joints[:, L_HIP] = joints[:, PELVIS] + np.array([-0.11, -0.04, 0.0])
    joints[:, R_HIP] = joints[:, PELVIS] + np.array([+0.11, -0.04, 0.0])
    joints[:, L_KNEE] = np.column_stack([np.full(n_frames, -0.12), pelvis_y * 0.52, np.full(n_frames, 0.05)])
    joints[:, R_KNEE] = np.column_stack([np.full(n_frames, +0.12), pelvis_y * 0.52, np.full(n_frames, 0.05)])
    joints[:, L_ANKLE] = np.column_stack([np.full(n_frames, -0.12), np.full(n_frames, 0.02), np.zeros(n_frames)])
    joints[:, R_ANKLE] = np.column_stack([np.full(n_frames, +0.12), np.full(n_frames, 0.02), np.zeros(n_frames)])

    # Shoulders
    joints[:, L_SHOULDER] = joints[:, CHEST] + np.array([-0.20, 0.04, 0.0])
    joints[:, R_SHOULDER] = joints[:, CHEST] + np.array([+0.20, 0.04, 0.0])

    # Left guard arm held safely outside torso
    joints[:, L_ELBOW] = joints[:, L_SHOULDER] + np.array([-0.14, -0.22, 0.12])
    joints[:, L_WRIST] = joints[:, L_ELBOW] + np.array([-0.04, 0.05, 0.24])

    # Right ballistic whip arm: staged phase-lagged forward extension
    t0 = 0.45 * t[-1]
    sig_p = 0.12
    sig_m = 0.08
    sig_d = 0.045

    sh_surge = 0.08 * np.tanh((t - (t0 - 0.05)) / sig_p)
    el_swing = 0.24 * np.tanh((t - t0) / sig_m)
    wr_snap = 0.26 * np.tanh((t - (t0 + 0.04)) / sig_d)

    joints[:, R_SHOULDER, 2] += sh_surge
    # Upper arm length ~0.30 m, forearm ~0.27 m
    r_el_offset = np.column_stack([
        np.full(n_frames, 0.12),
        -0.14 + 0.10 * np.tanh((t - t0) / sig_m),
        0.16 + 0.12 * (el_swing / 0.24),
    ])
    # Normalize upper arm segment to 0.30 m
    r_el_offset = 0.30 * r_el_offset / np.linalg.norm(r_el_offset, axis=-1, keepdims=True)
    joints[:, R_ELBOW] = joints[:, R_SHOULDER] + r_el_offset

    r_wr_offset = np.column_stack([
        np.full(n_frames, 0.04),
        0.04 + 0.06 * np.tanh((t - (t0 + 0.04)) / sig_d),
        0.22 + 0.18 * (wr_snap / 0.26),
    ])
    r_wr_offset = 0.27 * r_wr_offset / np.linalg.norm(r_wr_offset, axis=-1, keepdims=True)
    joints[:, R_WRIST] = joints[:, R_ELBOW] + r_wr_offset

    # Optional defect injection for negative testing
    mid = n_frames // 2
    if defect == "arm_collision":
        # Force right forearm straight through left forearm
        joints[mid : mid + 5, R_ELBOW] = joints[mid : mid + 5, L_ELBOW] + np.array([0.01, 0.0, 0.0])
        joints[mid : mid + 5, R_WRIST] = joints[mid : mid + 5, L_WRIST] + np.array([0.01, 0.0, 0.0])
    elif defect == "foot_float":
        joints[mid : mid + 45, L_ANKLE, 1] = 0.35
        joints[mid : mid + 45, R_ANKLE, 1] = 0.35
    elif defect == "elbow_hyperflex":
        # Fold right wrist completely back onto right shoulder (178 deg bend)
        joints[mid : mid + 4, R_WRIST] = joints[mid : mid + 4, R_SHOULDER] + np.array([0.0, 0.005, 0.0])
    elif defect == "nan_spike":
        joints[mid, R_WRIST, 0] = np.nan

    return joints
