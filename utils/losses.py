"""Hand pose and mesh supervision losses for HaMeR fine-tuning on DexYCB."""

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
