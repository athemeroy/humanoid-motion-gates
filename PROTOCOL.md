# Unified Motion & Humanoid Control Verification Protocol (`kinegate-protocol-1.2`)

> Any change to threshold constants in `kinegate/tier0_gates.py` or `kinegate/mujoco_audit.py` bumps the protocol version and requires re-running all baseline reports before comparing candidates.

## 1. Core Invariants

1. **One immutable protocol for every candidate.** Every solver run and RL policy checkpoint is evaluated on identical frame indices, identical frozen camera projections, identical contact thresholds, and identical actuator torque clamping.
2. **Deterministic veto first.** Tier-0 hard physical and anatomical gates act as a strict binary veto. A candidate that violates capsule clearance, joint range-of-motion, ground contact, or zero-external-wrench constraints is rejected regardless of higher-level visual or reward scores.
3. **No closed-loop reward hacking.** Nothing produced by a candidate solver (refitted cameras, candidate-reprojected 2D overlays, cached LLM judgments) may enter a judge input.
4. **No trajectory-name branching in verifier code.** Category-level limits live strictly in external metadata manifests, never in hard-coded clip branches.

## 2. Frame-Set Definitions

| Frame Set | Definition | Consumer |
| --- | --- | --- |
| `ALL` | Every grid frame `0 .. T-1` | Tier-0 physical/anatomical veto gates |
| `EVAL` | True source exposures (`is_true_frame & ~cut_mask`) with valid foreground mask | Tier-1 pooled silhouette IoU & 2D alignment |
| `SIM_500HZ` | Native 500 Hz MuJoCo physics step with 50 Hz control targets | Closed-loop humanoid tracking & torque saturation audit |

Synthetic interpolated frames (e.g., optical-flow upsampling) are checked for physical legality in `ALL` but **never** enter image-space IoU metrics.

## 3. Anti-Cheat Frozen Camera Contract

Evaluation cameras are fitted once against reference observations and hashed via SHA-256 (`FrozenCamera.digest()`):

```
uv = center[t] + scale[t] * (R_view @ (X - anchor[t]))[:2]
```

Per-frame scale refits, candidate-anchored torso shifts, or self-projected 2D overlay replacements invalidate the run immediately.

## 4. Zero-External-Wrench Humanoid Control Contract

Whole-body humanoid policies (e.g., 29-DoF bipedal platforms in MuJoCo 4.1.0 at 500 Hz) must satisfy:

- `external_root_wrenches = false` (no invisible pelvis stabilization springs or virtual forces).
- Exact hardware actuator `ctrlrange` and `forcerange` clamping.
- Zero `NaN` / `Inf` states across all simulation substeps.
- Upright survival terminates at the first frame where pelvis height drops below `0.52 m` or torso inclination exceeds `42°`.
