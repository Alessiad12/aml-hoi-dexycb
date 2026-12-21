"""Batched DexYCB metrics. Coordinates are in meters and errors in millimeters.

RR and PA functions return individual errors [B, N]. Absolute means and
normalized AUCs return one value per hand [B]. To average across batches,
accumulate the sum and element count of each output separately.
"""

import torch

from utils.config import NUM_JOINTS, NUM_VERTICES


def _check_points(
    pred: torch.Tensor, target: torch.Tensor, num_points: int | None = None
) -> None:
    """Reject mismatched point sets before broadcasting or alignment."""
    if pred.shape != target.shape or pred.ndim != 3 or pred.shape[-1] != 3:
        raise ValueError(
            f"Expected matching shapes [B, N, 3], got {pred.shape} and {target.shape}."
        )
    if pred.shape[1] == 0:
        raise ValueError("Expected at least one point per sample.")
    if num_points is not None and pred.shape[1] != num_points:
        raise ValueError(f"Expected {num_points} points, got {pred.shape[1]}.")
    if not pred.is_floating_point() or not target.is_floating_point():
        raise TypeError("3D coordinates must be floating-point tensors.")


def point_errors_mm(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Return Euclidean distances in millimeters for corresponding 3D points.

    Both inputs must have shape [B, N, 3] and use meters in the same
    coordinate frame. The result has shape [B, N], with no averaging.
    """
    _check_points(pred, target)
    diff = pred - target  # [B, N, 3]
    errors_m = torch.linalg.vector_norm(diff, ord=2, dim=-1)  # [B, N]
    return errors_m * 1000.0


def rrj_mm(pred_joints: torch.Tensor, target_joints: torch.Tensor) -> torch.Tensor:
    """Return wrist-relative joint errors in millimeters, including the wrist.

    Both inputs have shape [B, 21, 3] in meters, with the wrist at index 0.
    The result has shape [B, 21]. Each hand is centered at its own wrist.
    """
    _check_points(pred_joints, target_joints, NUM_JOINTS)
    pred_wrist = pred_joints[:, 0:1, :]  # [B, 1, 3]
    target_wrist = target_joints[:, 0:1, :]  # [B, 1, 3]

    pred_rel = pred_joints - pred_wrist  # [B, J, 3]
    target_rel = target_joints - target_wrist  # [B, J, 3]
    return point_errors_mm(pred_rel, target_rel)


def rrv_mm(
    pred_vertices: torch.Tensor,
    target_vertices: torch.Tensor,
    pred_joints: torch.Tensor,
    target_joints: torch.Tensor,
) -> torch.Tensor:
    """Return wrist-relative vertex errors [B, 778] in millimeters.

    Each mesh [B, 778, 3] and its joints [B, 21, 3] must share a frame.
    Use joint 0 as the wrist for each mesh, not vertex 0.
    """
    _check_points(pred_vertices, target_vertices, NUM_VERTICES)
    _check_points(pred_joints, target_joints, NUM_JOINTS)
    if pred_vertices.shape[0] != pred_joints.shape[0]:
        raise ValueError("Vertices and joints must have the same batch size.")

    pred_rel = pred_vertices - pred_joints[:, 0:1, :]  # [B, 778, 3]
    target_rel = target_vertices - target_joints[:, 0:1, :]  # [B, 778, 3]
    return point_errors_mm(pred_rel, target_rel)


def procrustes_align(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Fit a similarity transform from pred to target for each [N, 3] point set.

    Inputs and output have shape [B, N, 3]. Points are row vectors.
    Fit translation, a proper rotation and one uniform scale per sample.
    A collapsed prediction is mapped to the target centroid.
    """
    _check_points(pred, target)
    # SVD requires at least float32. Preserve double precision when provided.
    dtype = torch.promote_types(pred.dtype, target.dtype)
    if dtype in (torch.float16, torch.bfloat16):
        dtype = torch.float32
    pred = pred.to(dtype)
    target = target.to(dtype)

    pred_center = pred.mean(dim=1, keepdim=True)  # [B, 1, 3]
    target_center = target.mean(dim=1, keepdim=True)
    x = pred - pred_center  # [B, N, 3]
    y = target - target_center

    covariance = x.transpose(1, 2) @ y  # [B, 3, 3]
    u, singular_values, vh = torch.linalg.svd(covariance, full_matrices=False)

    # Flip only the last singular direction if U @ Vh is a reflection.
    det = torch.linalg.det(u @ vh)  # [B]
    one = torch.ones_like(det)
    signs = torch.stack((one, one, torch.where(det < 0, -one, one)), dim=1)
    rotation = (u * signs[:, None, :]) @ vh  # [B, 3, 3]

    numerator = (singular_values * signs).sum(dim=1)  # [B]
    denominator = x.square().sum(dim=(1, 2))  # [B]
    scale = numerator / denominator.clamp_min(torch.finfo(dtype).tiny)
    return scale[:, None, None] * (x @ rotation) + target_center


def paj_mm(pred_joints: torch.Tensor, target_joints: torch.Tensor) -> torch.Tensor:
    """Return Procrustes-aligned joint errors [B, 21] in millimeters."""
    _check_points(pred_joints, target_joints, NUM_JOINTS)
    aligned = procrustes_align(pred_joints, target_joints)
    return point_errors_mm(aligned, target_joints)


def pav_mm(pred_vertices: torch.Tensor, target_vertices: torch.Tensor) -> torch.Tensor:
    """Return vertex errors [B, 778] in millimeters after fitting the mesh itself."""
    _check_points(pred_vertices, target_vertices, NUM_VERTICES)
    aligned = procrustes_align(pred_vertices, target_vertices)
    return point_errors_mm(aligned, target_vertices)


def _auc_from_pa_errors(
    errors_mm: torch.Tensor, thresholds_mm: torch.Tensor, num_points: int
) -> torch.Tensor:
    """Integrate the fraction of aligned points within each threshold.

    Use a strictly increasing threshold grid [T] in millimeters. Normalize
    the trapezoidal area by the interval width to return scores in [0, 1].
    """
    if errors_mm.ndim != 2 or errors_mm.shape[1] != num_points:
        raise ValueError(f"Expected aligned errors of shape [B, {num_points}].")
    if thresholds_mm.ndim != 1 or thresholds_mm.numel() < 2:
        raise ValueError("Expected a 1D grid of at least two thresholds.")

    dtype = torch.float64 if errors_mm.dtype == torch.float64 else torch.float32
    thresholds = thresholds_mm.to(device=errors_mm.device, dtype=dtype)
    valid_grid = (
        torch.isfinite(thresholds).all()
        & (thresholds[0] >= 0)
        & (thresholds.diff() > 0).all()
    )
    if not valid_grid:
        raise ValueError("Thresholds must be finite, nonnegative and strictly increasing.")
    if not (torch.isfinite(errors_mm) & (errors_mm >= 0)).all():
        raise ValueError("Point errors must be finite and nonnegative.")

    # Count errors <= each threshold without allocating a [B, N, T] tensor.
    sorted_errors = errors_mm.to(dtype).sort(dim=1).values  # [B, N]
    grid = thresholds.expand(errors_mm.shape[0], -1).contiguous()  # [B, T]
    counts = torch.searchsorted(sorted_errors, grid, right=True)
    fractions = counts.to(dtype) / num_points  # [B, T]
    area = torch.trapezoid(fractions, thresholds, dim=1)  # [B]
    return area / (thresholds[-1] - thresholds[0])


def aucj(pa_joint_errors_mm: torch.Tensor, thresholds_mm: torch.Tensor) -> torch.Tensor:
    """Return normalized joint AUC [B] from paj_mm output [B, 21] and a grid [T]."""
    return _auc_from_pa_errors(pa_joint_errors_mm, thresholds_mm, NUM_JOINTS)


def aucv(pa_vertex_errors_mm: torch.Tensor, thresholds_mm: torch.Tensor) -> torch.Tensor:
    """Return normalized mesh AUC [B] from pav_mm output [B, 778] and a grid [T]."""
    return _auc_from_pa_errors(pa_vertex_errors_mm, thresholds_mm, NUM_VERTICES)


def mpjpe_mm(
    *, pred_joints_cam: torch.Tensor, target_joints_cam: torch.Tensor
) -> torch.Tensor:
    """Return absolute mean joint errors [B] in millimeters.

    Both [B, 21, 3] inputs must already be in the original camera frame in
    meters. Raw HaMeR joints lack the required global camera translation.
    """
    _check_points(pred_joints_cam, target_joints_cam, NUM_JOINTS)
    return point_errors_mm(pred_joints_cam, target_joints_cam).mean(dim=1)


def mpvpe_mm(
    *, pred_vertices_cam: torch.Tensor, target_vertices_cam: torch.Tensor
) -> torch.Tensor:
    """Return absolute mean vertex errors [B] in millimeters.

    Both [B, 778, 3] inputs must already be in the original camera frame in
    meters. Raw HaMeR vertices lack the required global camera translation.
    """
    _check_points(pred_vertices_cam, target_vertices_cam, NUM_VERTICES)
    return point_errors_mm(pred_vertices_cam, target_vertices_cam).mean(dim=1)
