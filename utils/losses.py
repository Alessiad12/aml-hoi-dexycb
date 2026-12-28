"""Hand pose, mesh, and HOI multi-task supervision losses for DexYCB."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.mano import ManoHelper


def safe_camera_translation(
    pred_cam: torch.Tensor,
    box_center: torch.Tensor,
    box_size: torch.Tensor,
    K: torch.Tensor,
    min_scale: float = 0.05,
) -> torch.Tensor:
    """Differentiable crop-to-camera translation [B, 3] in meters.

    Matches eval.camera_translation when pred_cam[:, 0] >= min_scale, while
    clamping the weak-perspective scale to prevent NaN/Inf gradients early in training.
    """
    cam = pred_cam.float()
    center = box_center.to(cam)
    K = K.to(cam)
    scale = cam[:, 0].clamp(min=min_scale)
    q = box_size.to(cam).reshape(-1) * scale / 2.0
    focal = torch.stack((K[:, 0, 0], K[:, 1, 1]), dim=1)

    depth = focal.mean(dim=1, keepdim=True) / q[:, None]
    origin_px = center + q[:, None] * cam[:, 1:3]
    xy = (origin_px - K[:, :2, 2]) * depth / focal
    return torch.cat((xy, depth), dim=1)


def project_3d_to_crop_2d(
    joints_cam: torch.Tensor,
    K: torch.Tensor,
    crop_transform: torch.Tensor,
) -> torch.Tensor:
    """Project camera-space 3D joints [B, 21, 3] into crop pixel coordinates [B, 21, 2]."""
    K = K.to(joints_cam)
    crop_transform = crop_transform.to(joints_cam)

    proj = torch.bmm(joints_cam, K.transpose(1, 2))  # [B, 21, 3]
    z = proj[:, :, 2:3].clamp(min=1e-4)
    uv_orig = proj[:, :, :2] / z  # [B, 21, 2] in original 640x480 frame

    A = crop_transform[:, :, :2]  # [B, 2, 2]
    b = crop_transform[:, :, 2]   # [B, 2]
    uv_crop = torch.bmm(uv_orig, A.transpose(1, 2)) + b[:, None, :]
    return uv_crop


@torch.no_grad()
def gt_vertices_batched(batch: dict, mano: ManoHelper, device: torch.device) -> torch.Tensor:
    """Reconstruct ground-truth camera-space MANO vertices [B, 778, 3] in meters.

    Groups samples by hand side ('right'/'left') to run at most two batched MANO calls.
    """
    sides = batch["mano_side"]
    batch_size = len(sides)
    mano_pose = batch["mano_pose"].to(device=device, dtype=torch.float32)
    mano_trans = batch["mano_trans"].to(device=device, dtype=torch.float32)
    mano_betas = batch["mano_betas"].to(device=device, dtype=torch.float32)

    verts = torch.empty((batch_size, 778, 3), dtype=torch.float32, device=device)
    for side in ("right", "left"):
        idxs = [i for i, s in enumerate(sides) if s == side]
        if not idxs:
            continue
        idx_t = torch.tensor(idxs, dtype=torch.long, device=device)
        pose_s = mano_pose[idx_t]
        hand_pose_aa = torch.matmul(pose_s[:, 3:48], mano.hand_components[side])
        out = mano.layers[side](
            global_orient=pose_s[:, :3],
            hand_pose=hand_pose_aa,
            betas=mano_betas[idx_t],
            transl=mano_trans[idx_t],
        )
        verts[idx_t] = out.vertices
    return verts


class HaMeRHandLoss(nn.Module):
    """Multi-task hand loss combining local pose, camera-space depth, and 2D alignment."""

    def __init__(
        self,
        w_j3d_rel: float = 5.0,
        w_v3d_rel: float = 5.0,
        w_j3d_cam: float = 2.0,
        w_v3d_cam: float = 1.0,
        w_j2d: float = 1.0,
        w_betas: float = 0.01,
        crop_size: float = 256.0,
        min_scale: float = 0.05,
        cam_smooth_beta: float = 0.05,
    ):
        super().__init__()
        self.w_j3d_rel = w_j3d_rel
        self.w_v3d_rel = w_v3d_rel
        self.w_j3d_cam = w_j3d_cam
        self.w_v3d_cam = w_v3d_cam
        self.w_j2d = w_j2d
        self.w_betas = w_betas
        self.crop_size = float(crop_size)
        self.min_scale = float(min_scale)
        self.cam_smooth_beta = float(cam_smooth_beta)

    def forward(
        self,
        pred: dict,
        batch: dict,
        gt_vertices: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        # Always compute geometric losses in float32 for numerical stability under AMP
        pred_j3d = pred["pred_keypoints_3d"].float()  # [B, 21, 3]
        pred_v3d = pred["pred_vertices"].float()      # [B, 778, 3]
        pred_cam = pred["pred_cam"].float()           # [B, 3]

        gt_j3d = batch["joint_3d"].to(pred_j3d)       # [B, 21, 3]
        gt_v3d = gt_vertices.to(pred_v3d)             # [B, 778, 3]
        gt_j2d = batch["joint_2d"].to(pred_j3d)       # [B, 21, 2]

        # 1. Root-relative 3D losses (anchor finger articulation & local surface shape)
        pred_j3d_rel = pred_j3d - pred_j3d[:, 0:1, :]
        gt_j3d_rel = gt_j3d - gt_j3d[:, 0:1, :]
        loss_j3d_rel = F.l1_loss(pred_j3d_rel, gt_j3d_rel)

        pred_v3d_rel = pred_v3d - pred_j3d[:, 0:1, :]
        gt_v3d_rel = gt_v3d - gt_j3d[:, 0:1, :]
        loss_v3d_rel = F.l1_loss(pred_v3d_rel, gt_v3d_rel)

        # 2. Global camera-space 3D losses (adapt weak-perspective depth/translation to DexYCB)
        T = safe_camera_translation(
            pred_cam,
            batch["box_center"],
            batch["box_size"],
            batch["K"],
            min_scale=self.min_scale,
        )
        pred_j3d_cam = pred_j3d + T[:, None, :]
        pred_v3d_cam = pred_v3d + T[:, None, :]
        loss_j3d_cam = F.smooth_l1_loss(pred_j3d_cam, gt_j3d, beta=self.cam_smooth_beta)
        loss_v3d_cam = F.smooth_l1_loss(pred_v3d_cam, gt_v3d, beta=self.cam_smooth_beta)

        # 3. 2D keypoint reprojection loss in normalized crop coordinates
        pred_j2d = project_3d_to_crop_2d(pred_j3d_cam, batch["K"], batch["crop_transform"])
        loss_j2d = F.l1_loss(pred_j2d / self.crop_size, gt_j2d / self.crop_size)

        # 4. Shape regularization (betas) + positive scale barrier
        pred_betas = pred["pred_mano_params"]["betas"].float()
        gt_betas = batch["mano_betas"].to(pred_betas)
        loss_betas = F.mse_loss(pred_betas, gt_betas)
        loss_scale_barrier = F.relu(self.min_scale - pred_cam[:, 0]).mean()

        total = (
            self.w_j3d_rel * loss_j3d_rel
            + self.w_v3d_rel * loss_v3d_rel
            + self.w_j3d_cam * loss_j3d_cam
            + self.w_v3d_cam * loss_v3d_cam
            + self.w_j2d * loss_j2d
            + self.w_betas * loss_betas
            + 10.0 * loss_scale_barrier
        )

        logs = {
            "loss_total": float(total.detach().item()),
            "loss_j3d_rel": float(loss_j3d_rel.detach().item()),
            "loss_v3d_rel": float(loss_v3d_rel.detach().item()),
            "loss_j3d_cam": float(loss_j3d_cam.detach().item()),
            "loss_v3d_cam": float(loss_v3d_cam.detach().item()),
            "loss_j2d": float(loss_j2d.detach().item()),
            "loss_betas": float(loss_betas.detach().item()),
        }
        return total, logs


def rotmat_to_quat(R: torch.Tensor) -> torch.Tensor:
    """Convert rotation matrices [..., 3, 3] to unit quaternions [..., 4] in (w, x, y, z) order.

    Uses Shepperd's branch selection for numerical stability across all SO(3) rotations
    (including 180-degree rotations) and matches models.hoi_model.quat_to_rotmat.
    """
    if R.shape[-2:] != (3, 3):
        raise ValueError(f"Expected rotation matrices [..., 3, 3], got {tuple(R.shape)}.")
    R = R.float()
    r00, r01, r02 = R[..., 0, 0], R[..., 0, 1], R[..., 0, 2]
    r10, r11, r12 = R[..., 1, 0], R[..., 1, 1], R[..., 1, 2]
    r20, r21, r22 = R[..., 2, 0], R[..., 2, 1], R[..., 2, 2]

    trace = r00 + r11 + r22
    # Four candidate branches; pick the one with the largest diagonal term per sample.
    s0 = torch.sqrt((1.0 + trace).clamp(min=1e-8)) * 2.0
    q0 = torch.stack((0.25 * s0, (r21 - r12) / s0, (r02 - r20) / s0, (r10 - r01) / s0), dim=-1)

    s1 = torch.sqrt((1.0 + r00 - r11 - r22).clamp(min=1e-8)) * 2.0
    q1 = torch.stack(((r21 - r12) / s1, 0.25 * s1, (r01 + r10) / s1, (r02 + r20) / s1), dim=-1)

    s2 = torch.sqrt((1.0 + r11 - r00 - r22).clamp(min=1e-8)) * 2.0
    q2 = torch.stack(((r02 - r20) / s2, (r01 + r10) / s2, 0.25 * s2, (r12 + r21) / s2), dim=-1)

    s3 = torch.sqrt((1.0 + r22 - r00 - r11).clamp(min=1e-8)) * 2.0
    q3 = torch.stack(((r10 - r01) / s3, (r02 + r20) / s3, (r12 + r21) / s3, 0.25 * s3), dim=-1)

    candidates = torch.stack((q0, q1, q2, q3), dim=-2)  # [..., 4, 4]
    scores = torch.stack((trace, r00, r11, r22), dim=-1)  # [..., 4]
    best = scores.argmax(dim=-1)  # [...]
    gather_idx = best[..., None, None].expand(*best.shape, 1, 4)
    q = torch.gather(candidates, dim=-2, index=gather_idx).squeeze(-2)
    return F.normalize(q, p=2, dim=-1, eps=1e-8)


def quaternion_mse_loss(pred_q: torch.Tensor, gt_q: torch.Tensor) -> torch.Tensor:
    """Antipodal-invariant MSE between unit quaternions [B, 4], accounting for q == -q."""
    pred_q = F.normalize(pred_q.float(), p=2, dim=-1, eps=1e-8)
    gt_q = F.normalize(gt_q.to(pred_q), p=2, dim=-1, eps=1e-8)
    mse_pos = (pred_q - gt_q).square().mean(dim=-1)
    mse_neg = (pred_q + gt_q).square().mean(dim=-1)
    return torch.minimum(mse_pos, mse_neg).mean()


class HOILoss(nn.Module):
    """Multi-task MSE loss for joint Hand-Object Interaction pose estimation (Part 3).

    Supervises:
    - L_mesh: MANO parameters (pose, betas), global hand translation, and 778-vertex mesh
      (both camera-space and wrist-relative).
    - L_joints: 21 wrist-relative 3D hand joints (Head 2) and anchored camera-space joints.
    - L_obj: active object 3D translation and 3D rotation (antipodal-invariant quaternion MSE
      + rotation matrix MSE).
    - L_rel: relative hand-object 3D translation (obj_t - hand_trans).
    """

    def __init__(
        self,
        w_verts_cam: float = 50.0,
        w_verts_rel: float = 100.0,
        w_hand_trans: float = 50.0,
        w_mano_pose: float = 0.5,
        w_mano_betas: float = 0.05,
        w_joints_rel: float = 100.0,
        w_joints_cam: float = 50.0,
        w_obj_t: float = 50.0,
        w_obj_rot: float = 4.0,
        w_rel_t: float = 50.0,
        w_add: float = 50.0,
        w_pen: float = 150.0,
        pen_margin: float = 0.003,
    ) -> None:
        super().__init__()
        self.w_verts_cam = float(w_verts_cam)
        self.w_verts_rel = float(w_verts_rel)
        self.w_hand_trans = float(w_hand_trans)
        self.w_mano_pose = float(w_mano_pose)
        self.w_mano_betas = float(w_mano_betas)
        self.w_joints_rel = float(w_joints_rel)
        self.w_joints_cam = float(w_joints_cam)
        self.w_obj_t = float(w_obj_t)
        self.w_obj_rot = float(w_obj_rot)
        self.w_rel_t = float(w_rel_t)
        self.w_add = float(w_add)
        self.w_pen = float(w_pen)
        self.pen_margin = float(pen_margin)

    def _geometric_obj_and_pen_losses(
        self,
        pred_vertices: torch.Tensor,
        pred_hand_trans: torch.Tensor,
        pred_obj_R: torch.Tensor,
        pred_obj_t: torch.Tensor,
        gt_obj_R: torch.Tensor,
        gt_obj_t: torch.Tensor,
        ycb_ids: torch.Tensor,
        ycb_geom: dict[int, dict[str, torch.Tensor]],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute differentiable 3D ADD MSE and rigid-hand penetration penalty."""
        device = pred_vertices.device
        add_acc = torch.zeros((), device=device, dtype=torch.float32)
        pen_acc = torch.zeros((), device=device, dtype=torch.float32)
        add_count = 0
        pen_count = 0

        ycb_ids = ycb_ids.to(device=device, dtype=torch.long)
        for yid_val in ycb_ids.unique().tolist():
            geom = ycb_geom.get(int(yid_val))
            if geom is None:
                continue
            mask = ycb_ids == int(yid_val)
            k = int(mask.sum().item())
            p_R = pred_obj_R[mask]
            p_t = pred_obj_t[mask]

            if self.w_add > 0.0 and "add_points" in geom:
                pts = geom["add_points"].to(device=device, dtype=torch.float32)
                pts_b = pts.unsqueeze(0).expand(k, -1, -1)
                pred_pts = torch.bmm(pts_b, p_R.transpose(1, 2)) + p_t[:, None, :]
                gt_pts = torch.bmm(pts_b, gt_obj_R[mask].transpose(1, 2)) + gt_obj_t[mask][:, None, :]
                add_acc = add_acc + (pred_pts - gt_pts).square().mean(dim=(1, 2)).sum()
                add_count += k

            if self.w_pen > 0.0 and "surf_points" in geom and "surf_normals" in geom:
                surf_pts = geom["surf_points"].to(device=device, dtype=torch.float32)
                surf_norms = geom["surf_normals"].to(device=device, dtype=torch.float32)
                bmin = geom["bmin"].to(device=device, dtype=torch.float32) - self.pen_margin
                bmax = geom["bmax"].to(device=device, dtype=torch.float32) + self.pen_margin

                # Translate hand rigidly inside L_pen (detach local finger shape and object pose)
                # so penetration avoidance never warps MANO fingers (PAV) or object ADD.
                h_t = pred_hand_trans[mask][:, None, :]
                v_rigid = (pred_vertices[mask] - h_t).detach() + h_t
                v_obj = torch.bmm(v_rigid - p_t.detach()[:, None, :], p_R.detach())  # [k, 778, 3]
                in_aabb = ((v_obj >= bmin) & (v_obj <= bmax)).all(dim=-1)
                with torch.no_grad():
                    nn_idx = torch.cdist(v_obj, surf_pts).argmin(dim=-1)  # [k, 778]
                q = surf_pts[nn_idx]
                n = surf_norms[nn_idx]
                sd = ((v_obj - q) * n).sum(dim=-1)  # negative inside object
                pen = F.relu(self.pen_margin - sd) * in_aabb.float()
                pen_max_sq = pen.max(dim=1).values.square().sum()
                pen_mean_sq = pen.square().mean(dim=1).sum()
                pen_acc = pen_acc + pen_max_sq + 5.0 * pen_mean_sq
                pen_count += k

        raw_add = add_acc / max(add_count, 1)
        raw_pen = pen_acc / max(pen_count, 1)
        return raw_add, raw_pen

    def forward(
        self,
        pred: dict[str, torch.Tensor],
        batch: dict,
        gt_vertices: torch.Tensor,
        ycb_geom: dict[int, dict[str, torch.Tensor]] | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        # Compute all geometric MSE losses in float32 for numerical stability under AMP
        pred_mano_pose = pred["pred_mano_pose"].float()       # [B, 48]
        pred_mano_betas = pred["pred_mano_betas"].float()     # [B, 10]
        pred_hand_trans = pred["pred_hand_trans"].float()     # [B, 3]
        pred_vertices = pred["pred_vertices"].float()         # [B, 778, 3]
        pred_joints_mano = pred["pred_joints_mano"].float()   # [B, 21, 3]
        pred_joints_rel = pred["pred_joints_3d_rel"].float()  # [B, 21, 3]
        pred_joints_cam = pred["pred_joints_3d"].float()      # [B, 21, 3]
        pred_obj_t = pred["pred_obj_t"].float()               # [B, 3]
        pred_obj_q = pred["pred_obj_q"].float()               # [B, 4] (w, x, y, z)
        pred_obj_R = pred["pred_obj_R"].float()               # [B, 3, 3]

        gt_mano_pose = batch["mano_pose"].to(pred_mano_pose)
        gt_mano_betas = batch["mano_betas"].to(pred_mano_betas)
        gt_hand_trans = batch["mano_trans"].to(pred_hand_trans)
        gt_verts = gt_vertices.to(pred_vertices)
        gt_joints_rel = batch["joint_3d_rel"].to(pred_joints_rel)
        gt_joints_cam = batch["joint_3d"].to(pred_joints_cam)
        gt_obj_t = batch["obj_t"].to(pred_obj_t)
        gt_obj_R = batch["obj_R"].to(pred_obj_R)
        gt_obj_q = rotmat_to_quat(gt_obj_R)

        # 1. L_mesh: Head 1 (MANO parameters, global translation, camera & wrist-relative mesh)
        loss_mano_pose = F.mse_loss(pred_mano_pose, gt_mano_pose)
        loss_mano_betas = F.mse_loss(pred_mano_betas, gt_mano_betas)
        loss_hand_trans = F.mse_loss(pred_hand_trans, gt_hand_trans)
        loss_verts_cam = F.mse_loss(pred_vertices, gt_verts)
        loss_verts_rel = F.mse_loss(
            pred_vertices - pred_joints_mano[:, 0:1, :],
            gt_verts - gt_joints_cam[:, 0:1, :],
        )
        loss_mesh = (
            self.w_verts_cam * loss_verts_cam
            + self.w_verts_rel * loss_verts_rel
            + self.w_hand_trans * loss_hand_trans
            + self.w_mano_pose * loss_mano_pose
            + self.w_mano_betas * loss_mano_betas
        )

        # 2. L_joints: Head 2 (wrist-relative 21 joints + camera-space anchored joints)
        loss_joints_rel = F.mse_loss(pred_joints_rel, gt_joints_rel)
        loss_joints_cam = F.mse_loss(pred_joints_cam, gt_joints_cam)
        loss_joints = (
            self.w_joints_rel * loss_joints_rel
            + self.w_joints_cam * loss_joints_cam
        )

        # 3. L_obj: Head 3 (object 3D translation + rotation via unit quaternion and SO(3) matrix)
        loss_obj_t = F.mse_loss(pred_obj_t, gt_obj_t)
        loss_obj_q = quaternion_mse_loss(pred_obj_q, gt_obj_q)
        loss_obj_R = F.mse_loss(pred_obj_R, gt_obj_R)
        loss_obj_rot = loss_obj_q + 0.5 * loss_obj_R
        loss_obj = self.w_obj_t * loss_obj_t + self.w_obj_rot * loss_obj_rot

        # 4. L_rel: Relative hand-object 3D translation
        loss_rel_t = F.mse_loss(pred_obj_t - pred_hand_trans, gt_obj_t - gt_hand_trans)
        loss_rel = self.w_rel_t * loss_rel_t

        # 5. L_add & L_pen: Direct 3D object ADD MSE + differentiable penetration penalty
        if ycb_geom and "ycb_id" in batch and (self.w_add > 0.0 or self.w_pen > 0.0):
            raw_add, raw_pen = self._geometric_obj_and_pen_losses(
                pred_vertices, pred_hand_trans, pred_obj_R, pred_obj_t, gt_obj_R, gt_obj_t, batch["ycb_id"], ycb_geom
            )
            loss_add = self.w_add * raw_add
            loss_pen = self.w_pen * raw_pen
        else:
            raw_add = torch.zeros((), device=pred_vertices.device)
            raw_pen = torch.zeros((), device=pred_vertices.device)
            loss_add = raw_add
            loss_pen = raw_pen

        total = loss_mesh + loss_joints + loss_obj + loss_rel + loss_add + loss_pen

        logs = {
            "loss_total": float(total.detach().item()),
            "loss_mesh": float(loss_mesh.detach().item()),
            "loss_joints": float(loss_joints.detach().item()),
            "loss_obj": float(loss_obj.detach().item()),
            "loss_rel": float(loss_rel.detach().item()),
            "loss_add": float(loss_add.detach().item()),
            "loss_pen": float(loss_pen.detach().item()),
            "raw_verts_cam": float(loss_verts_cam.detach().item()),
            "raw_verts_rel": float(loss_verts_rel.detach().item()),
            "raw_hand_trans": float(loss_hand_trans.detach().item()),
            "raw_mano_pose": float(loss_mano_pose.detach().item()),
            "raw_joints_rel": float(loss_joints_rel.detach().item()),
            "raw_joints_cam": float(loss_joints_cam.detach().item()),
            "raw_obj_t": float(loss_obj_t.detach().item()),
            "raw_obj_q": float(loss_obj_q.detach().item()),
            "raw_obj_R": float(loss_obj_R.detach().item()),
            "raw_rel_t": float(loss_rel_t.detach().item()),
            "raw_add": float(raw_add.detach().item()),
            "raw_pen": float(raw_pen.detach().item()),
        }
        return total, logs
