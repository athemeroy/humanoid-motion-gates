"""KineGate: Deterministic verification harnesses for whole-body humanoid motion."""

from .camera_iou import (
    FrozenCamera,
    camera_integrity_check,
    pooled_silhouette_metrics,
    project_points_frozen,
)
from .mujoco_audit import (
    RolloutAuditConfig,
    audit_mujoco_rollout,
    verify_mjcf_zero_external_wrench,
)
from .nyquist_whip import (
    analyze_whip_chain,
    nyquist_pulse_attenuation,
    savitzky_golay_peak_gain,
)
from .tier0_gates import (
    GateThresholds,
    capsule_segment_distance,
    evaluate_tier0_gates,
)

__version__ = "0.2.0"

__all__ = [
    "FrozenCamera",
    "GateThresholds",
    "RolloutAuditConfig",
    "analyze_whip_chain",
    "audit_mujoco_rollout",
    "camera_integrity_check",
    "capsule_segment_distance",
    "evaluate_tier0_gates",
    "nyquist_pulse_attenuation",
    "pooled_silhouette_metrics",
    "project_points_frozen",
    "savitzky_golay_peak_gain",
    "verify_mjcf_zero_external_wrench",
]
