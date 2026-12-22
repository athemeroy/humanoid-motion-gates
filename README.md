# humanoid-motion-gates

**Deterministic physical, anatomical, and anti-reward-hacking verification gates for high-dynamic 3D human motion reconstruction and zero-external-wrench humanoid RL control.**

Developed by **KineGate Labs** as the open-source verification kernel behind our internal high-dynamic **traditional martial arts** biomechanics benchmark (128 whole-body trajectories / 59,220 frames @ 50 Hz on a 29-DoF humanoid in MuJoCo 4.1.0, covering ballistic empty-hand whip mechanics, deep-stance transitions, rapid multi-axis pivots, and long-lever handheld apparatus dynamics).

> **Scope note:** This repository contains the standalone verification harness, anti-cheat evaluation contract, Nyquist whip-chain signal analyzer, and purely synthetic procedural test fixtures. Proprietary motion captures, training corpora, differentiable solver weights, and policy checkpoints remain private.

---

## Why This Exists

When applying autonomous coding and reasoning agents to multi-step 3D kinematic reconstruction and whole-body humanoid control, **silent reward hacking and proxy-metric regressions** are the primary failure mode:

- **Offline-vs-Renderer Divergence:** Solvers routinely pass 100% of offline geometric heuristics while introducing real visual/physical regressions (e.g., left/right role inversions, over-constrained shoulder manifolds clipping overhead arcs, opposite-sign camera conventions, or self-referential 2D overlay leakage).
- **Hidden Physics Cheats in Humanoid RL:** High-dynamic traditional martial arts kinematics—featuring proximal-to-distal ("whip-chain") 40–90 ms ballistic impulses, >9 m/s distal velocities, deep stances, and rapid turns—cause classical PD+WBC controllers to collapse (15.9% mean upright survival across our 128-trajectory internal suite). Policies must be audited strictly under `external_root_wrenches = false` and exact hardware actuator torque limits.
- **Temporal Aliasing at Low Frame Rates:** Standard 15 Hz motion capture + 5-point Savitzky-Golay smoothing clips >50% of a 40 ms ballistic acceleration pulse; 50 Hz control grids retain >81% of 40 ms pulses and >94% of 60 ms pulses.

`humanoid-motion-gates` packages the immutable deterministic checks that catch these failure modes in milliseconds.

---

## Modules

| Module | Purpose |
| --- | --- |
| `kinegate.tier0_gates` | Vectorized 3D capsule segment clearance (arm-arm, wrist-torso), anatomical elbow ROM, ground penetration & contact foot-slip, root speed cap, quaternion unit-norm & snap-rate checks. |
| `kinegate.camera_iou` | SHA-256 frozen evaluation camera contract (`FrozenCamera`), pooled z-buffered silhouette IoU / precision (`3D_in_Seg`) / recall (`Seg_Cov`) / pixel spill on true-exposure frames only. |
| `kinegate.nyquist_whip` | Proximal-to-distal velocity amplification ratio, sequential phase-lag verification, and Savitzky-Golay Nyquist impulse-clipping analyzer. |
| `kinegate.mujoco_audit` | Static MJCF XML cheat-actuator/gravity scanner + closed-loop zero-external-wrench rollout auditor (upright survival, full/upper-body RMSE, actuator torque saturation, P98 utilization). |
| `kinegate.synthetic` | Purely procedural analytic motion generator + 4 adversarial defect injectors (`arm_collision`, `foot_float`, `elbow_hyperflex`, `nan_spike`). |

---

## Quick Start

```bash
pip install -e ".[dev]"
pytest -v
kinegate-bench
```

Example output from `kinegate-bench`:

```json
{
  "suite": "kinegate-bench-v0.2",
  "tier0_clean_passed": true,
  "adversarial_defect_catches": {
    "arm_collision": { "caught": true, "failed_gates": ["G04_capsule_clearance"] },
    "foot_float": { "caught": true, "failed_gates": ["G05_ground_and_contact"] },
    "elbow_hyperflex": { "caught": true, "failed_gates": ["G03_elbow_rom"] },
    "nan_spike": { "caught": true, "failed_gates": ["G01_finite_integrity"] }
  },
  "camera_integrity_clean": true,
  "camera_tamper_caught": true,
  "mjcf_static_audit_pass": true
}
```

## Protocol & License

See [PROTOCOL.md](PROTOCOL.md) for the immutable evaluation contract (`kinegate-protocol-1.2`). Released under the [MIT License](LICENSE).
