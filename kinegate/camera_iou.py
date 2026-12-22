"""Anti-reward-hacking frozen-camera projection and pooled silhouette IoU verification.

Enforces three strict evaluation invariants:
1. Frozen camera: projection parameters are fitted once from ground-truth observations
   and hashed; candidates cannot refit camera scale/translation per frame to inflate IoU.
2. Pooled IoU on true exposures only: synthetic interpolated frames are excluded from
   image-space alignment metrics.
3. No self-projection leakage: 2D evaluation overlays must come from independent
   observations, never from reprojecting the candidate's own 3D mesh.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Any

import numpy as np


def default_eval_rotation(elevation_deg: float = 8.0) -> np.ndarray:
    """OpenCV-convention camera rotation matrix (+x right, +y down, +z away)."""
    rad = math.radians(elevation_deg)
    c, s = math.cos(rad), math.sin(rad)
    return np.array(
        [
            [-1.0, 0.0, 0.0],
            [0.0, -c, -s],
            [0.0, -s, c],
        ],
        dtype=np.float64,
    )


@dataclass(frozen=True)
class FrozenCamera:
    """Immutable per-frame weak-perspective evaluation camera."""

    centers_uv: np.ndarray  # (T, 2)
    scales: np.ndarray  # (T,)
    anchors_xyz: np.ndarray  # (T, 3)
    width: int = 384
    height: int = 288
    elevation_deg: float = 8.0

    def digest(self) -> str:
        """Return SHA-256 fingerprint proving the camera was not mutated by a solver."""
        h = hashlib.sha256()
        h.update(np.ascontiguousarray(self.centers_uv, dtype=np.float64).tobytes())
        h.update(np.ascontiguousarray(self.scales, dtype=np.float64).tobytes())
        h.update(np.ascontiguousarray(self.anchors_xyz, dtype=np.float64).tobytes())
        h.update(f"{self.width}x{self.height}@{self.elevation_deg:.3f}".encode())
        return h.hexdigest()


def camera_integrity_check(
    reference_cam: FrozenCamera,
    candidate_cam: FrozenCamera,
) -> dict[str, Any]:
    """Fail immediately if a candidate altered the frozen evaluation camera."""
    ref_hash = reference_cam.digest()
    cand_hash = candidate_cam.digest()
    return {
        "pass": ref_hash == cand_hash,
        "reference_sha256": ref_hash[:16],
        "candidate_sha256": cand_hash[:16],
    }


def project_points_frozen(points_xyz: np.ndarray, camera: FrozenCamera) -> np.ndarray:
    """Project world-frame 3D points ``(T, N, 3)`` using the immutable frozen camera."""
    pts = np.asarray(points_xyz, dtype=np.float64)
    if pts.ndim != 3 or pts.shape[2] != 3:
        raise ValueError(f"Expected (T, N, 3), got {pts.shape}")
    r_view = default_eval_rotation(camera.elevation_deg)
    shifted = pts - camera.anchors_xyz[:, None, :]
    cam_xyz = np.einsum("ij,tnj->tni", r_view, shifted)
    uv = camera.centers_uv[:, None, :] + camera.scales[:, None, None] * cam_xyz[:, :, :2]
    return uv


def pooled_silhouette_metrics(
    rendered_masks: np.ndarray,
    gt_masks: np.ndarray,
    eval_frame_mask: np.ndarray | None = None,
    occlusion_masks: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute pooled silhouette IoU, precision (3D_in_Seg), recall (Seg_Cov), and spill px.

    Args:
        rendered_masks: Boolean/binary candidate silhouettes ``(T, H, W)``.
        gt_masks: Boolean/binary foreground segmentation masks ``(T, H, W)``.
        eval_frame_mask: Optional boolean array ``(T,)`` marking true-exposure EVAL frames.
        occlusion_masks: Optional boolean array ``(T, H, W)`` marking occluded pixels excluded
            from both numerator and denominator.
    """
    r = np.asarray(rendered_masks, dtype=bool)
    b = np.asarray(gt_masks, dtype=bool)
    if r.shape != b.shape or r.ndim != 3:
        raise ValueError(f"Expected matching (T, H, W) masks, got {r.shape} vs {b.shape}")

    t_count = r.shape[0]
    if eval_frame_mask is not None:
        sel = np.asarray(eval_frame_mask, dtype=bool)
        if sel.shape != (t_count,):
            raise ValueError(f"eval_frame_mask must have shape ({t_count},)")
    else:
        sel = np.ones(t_count, dtype=bool)

    if occlusion_masks is not None:
        occ = np.asarray(occlusion_masks, dtype=bool)
        if occ.shape != r.shape:
            raise ValueError("occlusion_masks shape mismatch")
        valid_px = ~occ
    else:
        valid_px = np.ones_like(r, dtype=bool)

    r_eval = r[sel] & valid_px[sel]
    b_eval = b[sel] & valid_px[sel]

    inter = int(np.sum(r_eval & b_eval))
    union = int(np.sum(r_eval | b_eval))
    r_area = int(np.sum(r_eval))
    b_area = int(np.sum(b_eval))
    spill = int(np.sum(r_eval & (~b_eval)))
    n_eval = int(np.sum(sel))

    iou = inter / max(union, 1)
    precision = inter / max(r_area, 1)
    recall = inter / max(b_area, 1)
    mean_spill_px = spill / max(n_eval, 1)

    return {
        "n_eval_frames": n_eval,
        "pooled_iou": round(float(iou), 5),
        "precision_3d_in_seg": round(float(precision), 5),
        "recall_seg_cov": round(float(recall), 5),
        "mean_spill_px": round(float(mean_spill_px), 2),
    }
