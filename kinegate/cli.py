"""CLI entry point (`kinegate-bench`) for running the synthetic verification self-test."""

from __future__ import annotations

import argparse
import json

import numpy as np

from .camera_iou import FrozenCamera, camera_integrity_check, pooled_silhouette_metrics
from .mujoco_audit import audit_mujoco_rollout, verify_mjcf_zero_external_wrench
from .nyquist_whip import analyze_whip_chain, nyquist_pulse_attenuation
from .synthetic import make_synthetic_whip_motion
from .tier0_gates import R_ELBOW, R_SHOULDER, R_WRIST, evaluate_tier0_gates


SAMPLE_CLEAN_MJCF = """<mujoco model="humanoid_29dof_audit_sample">
  <option timestep="0.002" gravity="0 0 -9.81"/>
  <actuator>
    <motor name="left_hip_pitch" joint="left_hip_pitch_joint" ctrllimited="true" ctrlrange="-88 88"/>
    <motor name="right_hip_pitch" joint="right_hip_pitch_joint" ctrllimited="true" ctrlrange="-88 88"/>
  </actuator>
</mujoco>
"""


def run_benchmark_suite() -> dict:
    """Execute clean + adversarial verification checks across all 4 KineGate modules."""
    clean_xyz = make_synthetic_whip_motion(n_frames=120, fps=50.0, defect="none")
    tier0_clean = evaluate_tier0_gates(clean_xyz, fps=50.0)

    defects = {}
    for kind in ("arm_collision", "foot_float", "elbow_hyperflex", "nan_spike"):
        bad_xyz = make_synthetic_whip_motion(n_frames=120, fps=50.0, defect=kind)
        res = evaluate_tier0_gates(bad_xyz, fps=50.0)
        defects[kind] = {"caught": not res["passed"], "failed_gates": res["failed_gates"]}

    whip = analyze_whip_chain(
        clean_xyz[:, R_SHOULDER], clean_xyz[:, R_ELBOW], clean_xyz[:, R_WRIST], fps=50.0
    )
    nyquist = nyquist_pulse_attenuation(pulse_fwhm_ms=40.0)

    # Frozen camera integrity + synthetic silhouette IoU
    t_len = 20
    cam = FrozenCamera(
        centers_uv=np.tile([192.0, 144.0], (t_len, 1)),
        scales=np.full(t_len, 180.0),
        anchors_xyz=np.zeros((t_len, 3)),
    )
    tampered_cam = FrozenCamera(
        centers_uv=cam.centers_uv.copy(),
        scales=cam.scales * 1.05,
        anchors_xyz=cam.anchors_xyz.copy(),
    )
    cam_clean = camera_integrity_check(cam, cam)
    cam_tampered = camera_integrity_check(cam, tampered_cam)

    gt = np.zeros((t_len, 64, 64), dtype=bool)
    gt[:, 16:48, 20:44] = True
    pred = np.zeros((t_len, 64, 64), dtype=bool)
    pred[:, 18:48, 21:44] = True
    eval_mask = (np.arange(t_len) % 2) == 0  # even frames = true exposures
    sil = pooled_silhouette_metrics(pred, gt, eval_frame_mask=eval_mask)

    # Zero-external-wrench MuJoCo audit
    mjcf_ok = verify_mjcf_zero_external_wrench(SAMPLE_CLEAN_MJCF)
    rng = np.random.default_rng(42)
    q_ref = np.zeros((200, 29))
    q_sim = q_ref + rng.normal(0.0, np.radians(1.1), size=(200, 29))
    rollout_ok = audit_mujoco_rollout(
        q_ref_rad=q_ref,
        q_sim_rad=q_sim,
        pelvis_z_m=np.full(200, 0.78),
        torso_tilt_deg=np.full(200, 4.5),
        torques_nm=rng.uniform(-25.0, 25.0, size=(200, 29)),
        torque_limits_nm=np.full(29, 88.0),
        external_root_wrenches_applied=False,
        upper_body_indices=tuple(range(15, 29)),
    )

    return {
        "suite": "kinegate-bench-v0.2",
        "tier0_clean_passed": tier0_clean["passed"],
        "adversarial_defect_catches": defects,
        "whip_chain": whip,
        "nyquist_40ms_pulse": nyquist,
        "camera_integrity_clean": cam_clean["pass"],
        "camera_tamper_caught": not cam_tampered["pass"],
        "silhouette_metrics": sil,
        "mjcf_static_audit_pass": mjcf_ok["pass"],
        "mujoco_rollout_audit": rollout_ok,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run KineGate deterministic verification suite.")
    parser.add_argument("--compact", action="store_true", help="Print compact single-line JSON")
    args = parser.parse_args()
    result = run_benchmark_suite()
    print(json.dumps(result, indent=None if args.compact else 2))


if __name__ == "__main__":
    main()
