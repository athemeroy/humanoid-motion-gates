"""Unit and hygiene test suite for humanoid-motion-gates."""

from __future__ import annotations

import pathlib

import numpy as np
import pytest

from kinegate import (
    FrozenCamera,
    analyze_whip_chain,
    audit_mujoco_rollout,
    camera_integrity_check,
    capsule_segment_distance,
    evaluate_tier0_gates,
    nyquist_pulse_attenuation,
    pooled_silhouette_metrics,
    project_points_frozen,
    verify_mjcf_zero_external_wrench,
)
from kinegate.cli import run_benchmark_suite
from kinegate.synthetic import make_synthetic_whip_motion
from kinegate.tier0_gates import R_ELBOW, R_SHOULDER, R_WRIST


def test_capsule_segment_distance_orthogonal_and_parallel():
    # Two orthogonal segments crossing at z=0 and z=0.5
    p0 = np.array([[-1.0, 0.0, 0.0]])
    p1 = np.array([[1.0, 0.0, 0.0]])
    q0 = np.array([[0.0, -1.0, 0.5]])
    q1 = np.array([[0.0, 1.0, 0.5]])
    dist = capsule_segment_distance(p0, p1, q0, q1)
    assert np.isclose(dist[0], 0.5, atol=1e-6)

    # Touching segments -> zero distance
    q0_hit = np.array([[0.0, -1.0, 0.0]])
    q1_hit = np.array([[0.0, 1.0, 0.0]])
    assert np.isclose(capsule_segment_distance(p0, p1, q0_hit, q1_hit)[0], 0.0, atol=1e-6)


def test_tier0_clean_passes_and_defects_fail():
    clean = make_synthetic_whip_motion(n_frames=120, fps=50.0, defect="none")
    rep = evaluate_tier0_gates(clean, fps=50.0)
    assert rep["passed"] is True
    assert rep["failed_gates"] == []

    expected = {
        "arm_collision": "G04_capsule_clearance",
        "foot_float": "G05_ground_and_contact",
        "elbow_hyperflex": "G03_elbow_rom",
        "nan_spike": "G01_finite_integrity",
    }
    for defect_kind, expected_gate in expected.items():
        bad = make_synthetic_whip_motion(n_frames=120, fps=50.0, defect=defect_kind)
        bad_rep = evaluate_tier0_gates(bad, fps=50.0)
        assert bad_rep["passed"] is False
        assert expected_gate in bad_rep["failed_gates"]


def test_whip_chain_and_nyquist_clipping():
    xyz = make_synthetic_whip_motion(n_frames=120, fps=50.0, defect="none")
    whip = analyze_whip_chain(xyz[:, R_SHOULDER], xyz[:, R_ELBOW], xyz[:, R_WRIST], fps=50.0)
    assert whip["whip_amplification_ratio"] > 1.5
    assert whip["sequential_chain_ordering"] is True

    nyq = nyquist_pulse_attenuation(pulse_fwhm_ms=40.0)
    # 50 Hz preserves substantially more impulse amplitude than 15 Hz (0.818 vs 0.486 at 40 ms)
    assert nyq["rates"]["50Hz"]["sg5_peak_gain"] > 0.80
    assert nyq["rates"]["15Hz"]["sg5_peak_gain"] < 0.55
    assert nyquist_pulse_attenuation(pulse_fwhm_ms=60.0)["rates"]["50Hz"]["sg5_peak_gain"] > 0.92


def test_frozen_camera_and_silhouette_iou():
    cam = FrozenCamera(
        centers_uv=np.tile([192.0, 144.0], (6, 1)),
        scales=np.full(6, 150.0),
        anchors_xyz=np.zeros((6, 3)),
    )
    tampered = FrozenCamera(
        centers_uv=cam.centers_uv.copy(),
        scales=cam.scales * 1.02,
        anchors_xyz=cam.anchors_xyz.copy(),
    )
    assert camera_integrity_check(cam, cam)["pass"] is True
    assert camera_integrity_check(cam, tampered)["pass"] is False

    pts = np.zeros((6, 4, 3))
    uv = project_points_frozen(pts, cam)
    assert uv.shape == (6, 4, 2)
    assert np.allclose(uv[:, 0, :], [192.0, 144.0])

    gt = np.zeros((6, 32, 32), dtype=bool)
    gt[:, 8:24, 8:24] = True
    pred = gt.copy()
    # Corrupt odd synthetic frames; EVAL uses even frames only
    pred[1::2] = False
    eval_mask = np.array([True, False, True, False, True, False])
    metrics = pooled_silhouette_metrics(pred, gt, eval_frame_mask=eval_mask)
    assert metrics["n_eval_frames"] == 3
    assert metrics["pooled_iou"] == 1.0


def test_mujoco_rollout_and_mjcf_cheat_detection():
    cheat_xml = """<mujoco>
      <option gravity="0 0 -1.5"/>
      <actuator><general name="pelvis_assist_z" body="pelvis"/></actuator>
    </mujoco>"""
    audit = verify_mjcf_zero_external_wrench(cheat_xml)
    assert audit["pass"] is False
    assert len(audit["issues"]) == 2

    q = np.zeros((100, 29))
    pz = np.full(100, 0.78)
    pz[50:] = 0.30  # robot falls halfway through
    res = audit_mujoco_rollout(
        q_ref_rad=q,
        q_sim_rad=q,
        pelvis_z_m=pz,
        torso_tilt_deg=np.zeros(100),
        torques_nm=np.zeros((100, 29)),
        torque_limits_nm=np.full(29, 88.0),
        external_root_wrenches_applied=False,
    )
    assert res["passed_100pct"] is False
    assert res["upright_survival_pct"] == 50.0

    # External wrench flag must immediately fail audit
    cheated = audit_mujoco_rollout(
        q_ref_rad=q,
        q_sim_rad=q,
        pelvis_z_m=np.full(100, 0.78),
        torso_tilt_deg=np.zeros(100),
        torques_nm=np.zeros((100, 29)),
        torque_limits_nm=np.full(29, 88.0),
        external_root_wrenches_applied=True,
    )
    assert cheated["zero_external_wrench_ok"] is False
    assert cheated["passed_100pct"] is False


def test_cli_benchmark_suite_runs_cleanly():
    out = run_benchmark_suite()
    assert out["tier0_clean_passed"] is True
    assert all(v["caught"] for v in out["adversarial_defect_catches"].values())
    assert out["camera_integrity_clean"] is True
    assert out["camera_tamper_caught"] is True
    assert out["mjcf_static_audit_pass"] is True
    assert out["mujoco_rollout_audit"]["passed_100pct"] is True


def test_repo_hygiene_no_local_paths():
    """Ensure no accidental local machine paths or private URLs exist in repository files."""
    repo_root = pathlib.Path(__file__).resolve().parents[1]
    forbidden_substrings = ("/Users/", "/volume2/", "naszqun.com", "ddnsto.net")
    for p in repo_root.rglob("*"):
        if p.is_file() and ".git" not in p.parts and "__pycache__" not in p.parts:
            if p.name == "test_gates.py":
                continue
            text = p.read_text(errors="ignore")
            for bad in forbidden_substrings:
                assert bad not in text, f"Forbidden string {bad!r} found in {p}"
