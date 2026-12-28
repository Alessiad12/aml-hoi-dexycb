"""Batched DexYCB metrics. Coordinates are in meters and errors in millimeters.

RR and PA functions return individual errors [B, N]. Absolute means,
normalized AUCs, ADD and penetration depth return one value per sample [B].
To average across batches, accumulate the sum and element count separately.
"""

import math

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


def _check_poses(obj_R: torch.Tensor, obj_t: torch.Tensor) -> None:
    """Validate batched 6D object poses R [B, 3, 3] and t [B, 3]."""
    if obj_R.ndim != 3 or obj_R.shape[1:] != (3, 3):
        raise ValueError(f"Expected rotation matrices [B, 3, 3], got {obj_R.shape}.")
    if obj_t.ndim != 2 or obj_t.shape[1] != 3:
        raise ValueError(f"Expected translations [B, 3], got {obj_t.shape}.")
    if obj_R.shape[0] != obj_t.shape[0]:
        raise ValueError("Rotation and translation batch sizes must match.")
    if not obj_R.is_floating_point() or not obj_t.is_floating_point():
        raise TypeError("Object poses must be floating-point tensors.")


def add_mm(
    pred_obj_R: torch.Tensor,
    pred_obj_t: torch.Tensor,
    target_obj_R: torch.Tensor,
    target_obj_t: torch.Tensor,
    model_points: torch.Tensor,
) -> torch.Tensor:
    """Return Average Distance of Model Points (ADD) [B] in millimeters.

    Poses have shapes R [B, 3, 3] and t [B, 3] in meters. model_points are
    local-frame 3D object points in meters, shaped either [N, 3] (shared
    across the batch) or [B, N, 3] (per sample).
    """
    _check_poses(pred_obj_R, pred_obj_t)
    _check_poses(target_obj_R, target_obj_t)
    if pred_obj_R.shape != target_obj_R.shape:
        raise ValueError(
            f"Pose batch sizes must match, got {pred_obj_R.shape[0]} and {target_obj_R.shape[0]}."
        )
    if not model_points.is_floating_point():
        raise TypeError("model_points must be a floating-point tensor.")

    batch_size = pred_obj_R.shape[0]
    if model_points.ndim == 2 and model_points.shape[1] == 3:
        pts = model_points.unsqueeze(0).expand(batch_size, -1, -1)
    elif model_points.ndim == 3 and model_points.shape[0] == batch_size and model_points.shape[2] == 3:
        pts = model_points
    else:
        raise ValueError(
            f"Expected model_points [N, 3] or [{batch_size}, N, 3], got {model_points.shape}."
        )
    if pts.shape[1] == 0:
        raise ValueError("Expected at least one object model point.")

    dtype = torch.promote_types(pred_obj_R.dtype, target_obj_R.dtype)
    dtype = torch.promote_types(dtype, pts.dtype)
    if dtype in (torch.float16, torch.bfloat16):
        dtype = torch.float32

    pts = pts.to(device=pred_obj_R.device, dtype=dtype)
    p_R = pred_obj_R.to(dtype)
    p_t = pred_obj_t.to(dtype)
    t_R = target_obj_R.to(device=pred_obj_R.device, dtype=dtype)
    t_t = target_obj_t.to(device=pred_obj_R.device, dtype=dtype)

    pred_pts = torch.bmm(pts, p_R.transpose(1, 2)) + p_t[:, None, :]
    target_pts = torch.bmm(pts, t_R.transpose(1, 2)) + t_t[:, None, :]
    return point_errors_mm(pred_pts, target_pts).mean(dim=1)


def _winding_number(
    points: torch.Tensor, triangles: torch.Tensor, chunk_size: int = 32
) -> torch.Tensor:
    """Compute exact generalized winding number [K] via solid angles."""
    v0 = triangles[:, 0, :]  # [F, 3]
    v1 = triangles[:, 1, :]
    v2 = triangles[:, 2, :]
    out = torch.empty(points.shape[0], device=points.device, dtype=points.dtype)

    for start in range(0, points.shape[0], chunk_size):
        p = points[start : start + chunk_size, None, :]  # [C, 1, 3]
        a = v0[None, :, :] - p  # [C, F, 3]
        b = v1[None, :, :] - p
        c = v2[None, :, :] - p

        la = torch.linalg.vector_norm(a, dim=-1)  # [C, F]
        lb = torch.linalg.vector_norm(b, dim=-1)
        lc = torch.linalg.vector_norm(c, dim=-1)

        num = (a * torch.linalg.cross(b, c, dim=-1)).sum(dim=-1)
        den = (
            la * lb * lc
            + (a * b).sum(dim=-1) * lc
            + (b * c).sum(dim=-1) * la
            + (c * a).sum(dim=-1) * lb
        )
        omega = 2.0 * torch.atan2(num, den)
        out[start : start + chunk_size] = omega.sum(dim=-1) / (4.0 * math.pi)
    return out


def _point_to_triangles_dist(
    points: torch.Tensor, triangles: torch.Tensor, chunk_size: int = 32
) -> torch.Tensor:
    """Return exact Euclidean distance [K] from each point to the nearest triangle."""
    a = triangles[:, 0, :]  # [F, 3]
    b = triangles[:, 1, :]
    c = triangles[:, 2, :]
    ab = b - a  # [F, 3]
    ac = c - a
    bc = c - b
    eps = 1e-12
    out = torch.empty(points.shape[0], device=points.device, dtype=points.dtype)

    for start in range(0, points.shape[0], chunk_size):
        p = points[start : start + chunk_size, None, :]  # [C, 1, 3]
        ap = p - a[None, :, :]  # [C, F, 3]
        d1 = (ab[None, :, :] * ap).sum(dim=-1)
        d2 = (ac[None, :, :] * ap).sum(dim=-1)

        bp = p - b[None, :, :]
        d3 = (ab[None, :, :] * bp).sum(dim=-1)
        d4 = (ac[None, :, :] * bp).sum(dim=-1)

        cp = p - c[None, :, :]
        d5 = (ab[None, :, :] * cp).sum(dim=-1)
        d6 = (ac[None, :, :] * cp).sum(dim=-1)

        vc = d1 * d4 - d3 * d2
        vb = d5 * d2 - d1 * d6
        va = d3 * d6 - d5 * d4

        # Region 7: inside triangle face
        denom = (va + vb + vc).clamp_min(eps)
        v_face = vb / denom
        w_face = vc / denom
        closest = (
            a[None, :, :]
            + v_face[..., None] * ab[None, :, :]
            + w_face[..., None] * ac[None, :, :]
        )

        # Region 6: edge bc
        d43 = d4 - d3
        d56 = d5 - d6
        r6 = (va <= 0.0) & (d43 >= 0.0) & (d56 >= 0.0)
        w_bc = d43 / (d43 + d56).clamp_min(eps)
        q6 = b[None, :, :] + w_bc[..., None] * bc[None, :, :]
        closest = torch.where(r6[..., None], q6, closest)

        # Region 5: edge ac
        r5 = (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
        w_ac = d2 / (d2 - d6).clamp_min(eps)
        q5 = a[None, :, :] + w_ac[..., None] * ac[None, :, :]
        closest = torch.where(r5[..., None], q5, closest)

        # Region 3: vertex c
        r3 = (d6 >= 0.0) & (d5 <= d6)
        closest = torch.where(r3[..., None], c[None, :, :], closest)

        # Region 4: edge ab
        r4 = (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
        v_ab = d1 / (d1 - d3).clamp_min(eps)
        q4 = a[None, :, :] + v_ab[..., None] * ab[None, :, :]
        closest = torch.where(r4[..., None], q4, closest)

        # Region 2: vertex b
        r2 = (d3 >= 0.0) & (d4 <= d3)
        closest = torch.where(r2[..., None], b[None, :, :], closest)

        # Region 1: vertex a
        r1 = (d1 <= 0.0) & (d2 <= 0.0)
        closest = torch.where(r1[..., None], a[None, :, :], closest)

        dists = torch.linalg.vector_norm(p - closest, dim=-1)  # [C, F]
        out[start : start + chunk_size] = dists.min(dim=-1).values
    return out


def penetration_depth_mm(
    pred_hand_vertices: torch.Tensor,
    pred_obj_R: torch.Tensor,
    pred_obj_t: torch.Tensor,
    obj_vertices: torch.Tensor,
    obj_faces: torch.Tensor,
    *,
    chunk_size: int = 32,
) -> torch.Tensor:
    """Return max hand-into-object penetration depth per frame [B] in millimeters.

    pred_hand_vertices [B, N, 3] and object poses (pred_obj_R [B, 3, 3],
    pred_obj_t [B, 3]) are in camera coordinates (meters). obj_vertices [V, 3]
    (meters) and obj_faces [F, 3] (int) define the closed object triangle mesh
    in its canonical local frame. Returns 0.0 when no hand vertex lies inside.
    """
    if pred_hand_vertices.ndim != 3 or pred_hand_vertices.shape[-1] != 3:
        raise ValueError(
            f"Expected hand vertices [B, N, 3], got {pred_hand_vertices.shape}."
        )
    if pred_hand_vertices.shape[1] == 0:
        raise ValueError("Expected at least one hand vertex.")
    _check_poses(pred_obj_R, pred_obj_t)
    if pred_hand_vertices.shape[0] != pred_obj_R.shape[0]:
        raise ValueError("Hand vertices and object pose batch sizes must match.")
    if obj_vertices.ndim != 2 or obj_vertices.shape[1] != 3 or obj_vertices.shape[0] < 3:
        raise ValueError(f"Expected obj_vertices [V, 3], got {obj_vertices.shape}.")
    if obj_faces.ndim != 2 or obj_faces.shape[1] != 3 or obj_faces.shape[0] == 0:
        raise ValueError(f"Expected obj_faces [F, 3], got {obj_faces.shape}.")
    if obj_faces.is_floating_point():
        raise TypeError("obj_faces must be an integer tensor.")

    dtype = torch.promote_types(pred_hand_vertices.dtype, obj_vertices.dtype)
    if dtype in (torch.float16, torch.bfloat16):
        dtype = torch.float32
    device = pred_hand_vertices.device

    verts_cam = pred_hand_vertices.to(dtype)
    obj_R = pred_obj_R.to(device=device, dtype=dtype)
    obj_t = pred_obj_t.to(device=device, dtype=dtype)
    mesh_v = obj_vertices.to(device=device, dtype=dtype)
    mesh_f = obj_faces.to(device=device, dtype=torch.long)

    # Transform hand vertices into the static object's local frame
    verts_obj = torch.bmm(verts_cam - obj_t[:, None, :], obj_R)  # [B, N, 3]

    bmin = mesh_v.min(dim=0).values  # [3]
    bmax = mesh_v.max(dim=0).values  # [3]
    triangles = mesh_v[mesh_f]       # [F, 3, 3]

    batch_size = verts_obj.shape[0]
    pd_mm = torch.zeros(batch_size, device=device, dtype=dtype)

    for i in range(batch_size):
        pts = verts_obj[i]  # [N, 3]
        in_aabb = ((pts >= bmin) & (pts <= bmax)).all(dim=-1)
        if not in_aabb.any():
            continue
        cand = pts[in_aabb]
        winding = _winding_number(cand, triangles, chunk_size=chunk_size)
        inside_mask = winding.abs() > 0.5
        if not inside_mask.any():
            continue
        dists_m = _point_to_triangles_dist(cand[inside_mask], triangles, chunk_size=chunk_size)
        pd_mm[i] = dists_m.max() * 1000.0

    return pd_mm
