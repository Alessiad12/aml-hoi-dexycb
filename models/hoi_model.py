from pathlib import Path
import numpy as np
import smplx
import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.mano import _ensure_clean_npz
from hamer.models import load_hamer
from utils.config import NUM_JOINTS, YCB_CLASSES

def quat_to_rotmat(q: torch.Tensor) -> torch.Tensor:
    #Convert unit quaternions [..., 4] in (w, x, y, z) order to rotation matrices [..., 3, 3].
    q = F.normalize(q, p=2, dim=-1, eps=1e-8)
    w, x, y, z = q.unbind(dim=-1)
    r00 = 1.0 - 2.0 * (y * y + z * z)
    r01 = 2.0 * (x * y - w * z)
    r02 = 2.0 * (x * z + w * y)
    r10 = 2.0 * (x * y + w * z)
    r11 = 1.0 - 2.0 * (x * x + z * z)
    r12 = 2.0 * (y * z - w * x)
    r20 = 2.0 * (x * z - w * y)
    r21 = 2.0 * (y * z + w * x)
    r22 = 1.0 - 2.0 * (x * x + y * y)
    row0 = torch.stack((r00, r01, r02), dim=-1)
    row1 = torch.stack((r10, r11, r12), dim=-1)
    row2 = torch.stack((r20, r21, r22), dim=-1)
    return torch.stack((row0, row1, row2), dim=-2)

def axis_angle_to_quat(aa: torch.Tensor) -> torch.Tensor:
    #Convert axis-angle vectors [..., 3] to unit quaternions [..., 4] in (w, x, y, z) order.
    aa = aa.float()
    theta_sq = (aa * aa).sum(dim=-1, keepdim=True)
    theta = torch.sqrt(theta_sq.clamp(min=1e-12))
    half_theta = 0.5 * theta
    sinc_half = torch.where(theta_sq < 1e-8, 0.5 - theta_sq / 48.0, torch.sin(half_theta) / theta)
    q = torch.cat((torch.cos(half_theta), aa * sinc_half), dim=-1)
    return F.normalize(q, p=2, dim=-1, eps=1e-8)

def quat_mul(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    #Hamilton product of quaternions [..., 4] in (w, x, y, z) order.
    w1, x1, y1, z1 = q1.unbind(dim=-1)
    w2, x2, y2, z2 = q2.unbind(dim=-1)
    return torch.stack(
        (
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ),
        dim=-1,
    )

class DifferentiableMANO(nn.Module):
    #Differentiable right/left MANO layer matching DexYCB PCA and 21-joint conventions.
    def __init__(self, mano_dir: str | Path) -> None:
        super().__init__()
        self.mano_dir = Path(mano_dir)
        self.layers = nn.ModuleDict()
        for side, fname in (("right", "MANO_RIGHT.pkl"), ("left", "MANO_LEFT.pkl")):
            pkl_path = self.mano_dir / fname
            if not pkl_path.exists():
                raise FileNotFoundError(f"MANO file not found: {pkl_path}")
            npz_path = _ensure_clean_npz(pkl_path)
            comps = torch.from_numpy(np.load(npz_path)["hands_components"].astype(np.float32))
            self.register_buffer(f"hand_components_{side}", comps)
            layer = smplx.MANO(
                model_path=str(npz_path),
                is_rhand=(side == "right"),
                use_pca=False,
                flat_hand_mean=False,
                ext="npz",
            )
            # Freeze MANO template parameters while keeping inputs differentiable
            for p in layer.parameters():
                p.requires_grad = False
            self.layers[side] = layer
        # Fingertip vertex indices matching DexYCB 21-joint ordering
        self.tip_indices = {
            "right": [745, 317, 444, 556, 673],
            "left": [745, 317, 445, 556, 673],
        }
      
    def _run_side(
        self,
        mano_pose: torch.Tensor,
        mano_trans: torch.Tensor,
        mano_betas: torch.Tensor,
        side: str,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        comps = getattr(self, f"hand_components_{side}")
        hand_pose_aa = torch.matmul(mano_pose[:, 3:48], comps)
        out = self.layers[side](
            global_orient=mano_pose[:, :3],
            hand_pose=hand_pose_aa,
            betas=mano_betas,
            transl=mano_trans,
        )
        verts = out.vertices  # [N, 778, 3]
        j16 = out.joints      # [N, 16, 3]
        tips = verts[:, self.tip_indices[side], :]  # [N, 5, 3]
        joints_21 = torch.cat(
            [
                j16[:, 0:1, :],    # 0: wrist
                j16[:, 13:16, :],  # 1-3: thumb
                tips[:, 0:1, :],   # 4: thumb tip
                j16[:, 1:4, :],    # 5-7: index
                tips[:, 1:2, :],   # 8: index tip
                j16[:, 4:7, :],    # 9-11: middle
                tips[:, 2:3, :],   # 12: middle tip
                j16[:, 10:13, :],  # 13-15: ring
                tips[:, 3:4, :],   # 16: ring tip
                j16[:, 7:10, :],   # 17-19: little
                tips[:, 4:5, :],   # 20: little tip
            ],
            dim=1,
        )
        return verts, joints_21

    def forward(
        self,
        mano_pose: torch.Tensor,
        mano_trans: torch.Tensor,
        mano_betas: torch.Tensor,
        mano_side: list[str],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        #Return differentiable (vertices [B, 778, 3], joints_21 [B, 21, 3]) in camera coords (m).
        # Run LBS in float32 for numerical stability under AMP
        mano_pose = mano_pose.float()
        mano_trans = mano_trans.float()
        mano_betas = mano_betas.float()
        batch_size = mano_pose.shape[0]
        if len(mano_side) != batch_size or any(s not in ("right", "left") for s in mano_side):
            raise ValueError("Expected one 'right' or 'left' label per sample.")
        device = mano_pose.device
        right_idxs = [i for i, s in enumerate(mano_side) if s == "right"]
        left_idxs = [i for i, s in enumerate(mano_side) if s == "left"]
        if len(right_idxs) == batch_size:
            return self._run_side(mano_pose, mano_trans, mano_betas, "right")
        if len(left_idxs) == batch_size:
            return self._run_side(mano_pose, mano_trans, mano_betas, "left")
        r_idx = torch.tensor(right_idxs, dtype=torch.long, device=device)
        l_idx = torch.tensor(left_idxs, dtype=torch.long, device=device)
        v_r, j_r = self._run_side(mano_pose[r_idx], mano_trans[r_idx], mano_betas[r_idx], "right")
        v_l, j_l = self._run_side(mano_pose[l_idx], mano_trans[l_idx], mano_betas[l_idx], "left")
        inv_perm = torch.argsort(torch.cat([r_idx, l_idx], dim=0))
        verts = torch.cat([v_r, v_l], dim=0)[inv_perm]
        joints_21 = torch.cat([j_r, j_l], dim=0)[inv_perm]
        return verts, joints_21

def _make_mlp(in_dim: int, hidden_dim: int, out_dim: int, dropout: float = 0.1) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, hidden_dim),
        nn.LayerNorm(hidden_dim),
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Linear(hidden_dim, hidden_dim),
        nn.LayerNorm(hidden_dim),
        nn.GELU(),
        nn.Linear(hidden_dim, out_dim),
    )

class HOIModel(nn.Module):
    #Joint Hand-Object Interaction 3D pose model built on HaMeR's frozen ViT backbone.
    def __init__(
        self,
        checkpoint_path: str | Path,
        mano_dir: str | Path,
        *,
        latent_dim: int = 512,
        hidden_dim: int = 512,
        obj_emb_dim: int = 64,
        num_obj_classes: int = len(YCB_CLASSES),
        dropout: float = 0.3,
        pool_grid: int = 2,
        use_camera_ray: bool = True,
        use_hand_frame_obj: bool = True,
        backbone: nn.Module | None = None,
    ) -> None:
        super().__init__()
        if backbone is None:
            hamer, _ = load_hamer(str(checkpoint_path))
            self.backbone = hamer.backbone
        else:
            self.backbone = backbone
        # Freeze the ViT encoder completely
        for p in self.backbone.parameters():
            p.requires_grad = False
        self.backbone.eval()
        self.mano = DifferentiableMANO(mano_dir)
        self.mano.eval()
        self.pool_grid = int(pool_grid)
        self.use_camera_ray = bool(use_camera_ray)
        self.use_hand_frame_obj = bool(use_hand_frame_obj)
        feat_dim = int(getattr(self.backbone, "embed_dim", 1280))
        pooled_dim = feat_dim * self.pool_grid * self.pool_grid
        geom_dim = 8  # [cx/W, cy/H, box_size/W, fx/W, fy/H, ppx/W, ppy/H, is_left]
        self.pool = nn.AdaptiveAvgPool2d((self.pool_grid, self.pool_grid))
        self.feat_drop = nn.Dropout(dropout)
        if self.use_camera_ray:
            self.hand_scale_prior = nn.Parameter(torch.tensor(0.35, dtype=torch.float32))
        self.shared_proj = nn.Sequential(
            nn.Linear(pooled_dim + geom_dim, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(latent_dim, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.GELU(),
        )
        # Head 1: Hand MANO parameters (48 pose + 10 betas + 3 global translation/ray residual)
        self.hand_mano_head = _make_mlp(latent_dim, hidden_dim, 48 + 10 + 3, dropout=dropout)
        # Head 2: Direct wrist-relative 3D coordinates for 21 hand joints
        self.hand_joints_head = _make_mlp(latent_dim, hidden_dim, NUM_JOINTS * 3, dropout=dropout)
        # Head 3: Active object 6D pose conditioned on object category embedding
        self.obj_embedding = nn.Embedding(num_obj_classes, obj_emb_dim)
        self.obj_pose_head = _make_mlp(latent_dim + obj_emb_dim, hidden_dim, 3 + 4, dropout=dropout)
        self._init_output_heads()

    def _init_output_heads(self) -> None:
        #Start translations near the camera ray (or 0.8 m fallback) and object rotation near identity.
        mano_out = self.hand_mano_head[-1]
        nn.init.normal_(mano_out.weight, std=0.01)
        nn.init.zeros_(mano_out.bias)
        if not self.use_camera_ray:
            with torch.no_grad():
                mano_out.bias[58:61] = torch.tensor([0.0, 0.0, 0.8])
        joints_out = self.hand_joints_head[-1]
        nn.init.normal_(joints_out.weight, std=0.01)
        nn.init.zeros_(joints_out.bias)
        obj_out = self.obj_pose_head[-1]
        nn.init.normal_(obj_out.weight, std=0.01)
        nn.init.zeros_(obj_out.bias)
        with torch.no_grad():
            if not self.use_camera_ray:
                obj_out.bias[0:3] = torch.tensor([0.0, 0.0, 0.8])        # obj_t
            obj_out.bias[3:7] = torch.tensor([1.0, 0.0, 0.0, 0.0])       # identity quat (w, x, y, z)

    def _backproject_hand_trans(self, raw_t: torch.Tensor, batch: dict) -> torch.Tensor:
        #Map predicted (du, dv, d_log_z) onto the calibrated 3D camera ray of the hand crop.
        raw_t = raw_t.float()
        batch_size = raw_t.shape[0]
        if not all(k in batch for k in ("box_center", "box_size", "K")):
            return raw_t + raw_t.new_tensor([[0.0, 0.0, 0.8]])
        box_center = batch["box_center"].to(raw_t)
        box_size = batch["box_size"].to(raw_t).reshape(batch_size, 1).clamp(min=1.0)
        K = batch["K"].to(raw_t)
        fx = K[:, 0, 0:1].clamp(min=1.0)
        fy = K[:, 1, 1:2].clamp(min=1.0)
        ppx = K[:, 0, 2:3]
        ppy = K[:, 1, 2:3]
        f_mean = 0.5 * (fx + fy)
        scale_m = self.hand_scale_prior.to(raw_t).clamp(min=0.1, max=1.0)
        z_prior = (f_mean * scale_m) / box_size
        z = z_prior * torch.exp(raw_t[:, 2:3].clamp(-1.0, 1.0))
        u = box_center[:, 0:1] + raw_t[:, 0:1] * box_size
        v = box_center[:, 1:2] + raw_t[:, 1:2] * box_size
        x = (u - ppx) * z / fx
        y = (v - ppy) * z / fy
        return torch.cat([x, y, z], dim=1)

    def train(self, mode: bool = True):
        #Keep frozen ViT backbone and MANO layers in eval mode even during training.
        super().train(mode)
        self.backbone.eval()
        self.mano.eval()
        return self
    
    def _encode_geometry(
        self,
        batch: dict,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        #Build an 8-D normalized vector of crop position/scale, intrinsics, and hand side.
        mano_side = batch["mano_side"]
        is_left = torch.tensor(
            [1.0 if s == "left" else 0.0 for s in mano_side],
            device=device,
            dtype=dtype,
        ).unsqueeze(1)  # [B, 1]
        if all(k in batch for k in ("box_center", "box_size", "img_size", "K")):
            img_size = batch["img_size"].to(device=device, dtype=dtype)          # [B, 2] (W, H)
            w = img_size[:, 0:1].clamp(min=1.0)
            h = img_size[:, 1:2].clamp(min=1.0)
            box_center = batch["box_center"].to(device=device, dtype=dtype)      # [B, 2]
            box_size = batch["box_size"].to(device=device, dtype=dtype).reshape(batch_size, 1)
            K = batch["K"].to(device=device, dtype=dtype)                        # [B, 3, 3]
            cam_geom = torch.cat(
                [
                    box_center[:, 0:1] / w,
                    box_center[:, 1:2] / h,
                    box_size / w,
                    K[:, 0, 0:1] / w,
                    K[:, 1, 1:2] / h,
                    K[:, 0, 2:3] / w,
                    K[:, 1, 2:3] / h,
                ],
                dim=1,
            )  # [B, 7]
        else:
            default_geom = torch.tensor(
                [0.5, 0.5, 0.4, 1.0, 1.3, 0.5, 0.5], device=device, dtype=dtype
            )
            cam_geom = default_geom.unsqueeze(0).expand(batch_size, -1)
        return torch.cat([cam_geom, is_left], dim=1)  # [B, 8]
    
    def trainable_state_dict(self) -> dict[str, torch.Tensor]:
        #Return only trainable parameters (~10 MB) for compact checkpoints.
        trainable_names = {n for n, p in self.named_parameters() if p.requires_grad}
        state = self.state_dict()
        return {k: v.detach().cpu() for k, v in state.items() if k in trainable_names}

    def forward(self, batch: dict) -> dict[str, torch.Tensor]:
        images = batch["image"]          # [B, 3, 256, 256]
        obj_class = batch["obj_class"]   # [B] int64 in 0..20
        mano_side = batch["mano_side"]   # list[str] of 'right' / 'left'
        batch_size = images.shape[0]
        # 1. Frozen ViT spatial feature extraction (HaMeR ViT expects 256x192)
        vit_in = images[:, :, :, 32:-32] if images.shape[-1] == 256 else images
        with torch.no_grad():
            spatial_feats = self.backbone(vit_in)  # [B, 1280, 16, 12]
        # 2. Adaptive average pooling + geometry conditioning -> shared latent vector
        pooled = self.feat_drop(self.pool(spatial_feats).flatten(1))
        geom = self._encode_geometry(batch, batch_size, pooled.device, pooled.dtype)
        latent = self.shared_proj(torch.cat([pooled, geom], dim=1))  # [B, 512]
        # 3. Head 1: Hand MANO parameters + differentiable MANO surface/joints
        mano_raw = self.hand_mano_head(latent)  # [B, 61]
        pred_mano_pose = mano_raw[:, :48]
        pred_mano_betas = mano_raw[:, 48:58]
        if self.use_camera_ray:
            pred_hand_trans = self._backproject_hand_trans(mano_raw[:, 58:61], batch)
        else:
            pred_hand_trans = mano_raw[:, 58:61]
        pred_vertices, pred_joints_mano = self.mano(
            pred_mano_pose, pred_hand_trans, pred_mano_betas, mano_side
        )
        # 4. Head 2: Direct wrist-relative 3D hand joints + camera-space anchor at MANO wrist
        joints_raw = self.hand_joints_head(latent).reshape(batch_size, NUM_JOINTS, 3)
        pred_joints_3d_rel = joints_raw - joints_raw[:, 0:1, :]
        pred_joints_3d = pred_joints_3d_rel + pred_joints_mano[:, 0:1, :]
        # 5. Head 3: Active object 6D pose conditioned on object category embedding
        obj_emb = self.obj_embedding(obj_class.to(device=latent.device, dtype=torch.long))
        obj_raw = self.obj_pose_head(torch.cat([latent, obj_emb], dim=1))  # [B, 7]
        q_raw = F.normalize(obj_raw[:, 3:7].float(), p=2, dim=-1, eps=1e-8)
        if self.use_hand_frame_obj:
            # Predict object translation & rotation in the hand wrist's local frame (viewpoint-invariant)
            q_hand = axis_angle_to_quat(pred_mano_pose[:, :3]).detach()
            R_hand = quat_to_rotmat(q_hand)
            delta_cam = torch.bmm(R_hand, obj_raw[:, :3].float().unsqueeze(-1)).squeeze(-1)
            pred_obj_t = pred_hand_trans.detach() + delta_cam
            pred_obj_q = F.normalize(quat_mul(q_hand, q_raw), p=2, dim=-1, eps=1e-8)
            pred_obj_R = quat_to_rotmat(pred_obj_q)
        elif self.use_camera_ray:
            pred_obj_t = pred_hand_trans + obj_raw[:, :3].float()
            pred_obj_q = q_raw
            pred_obj_R = quat_to_rotmat(pred_obj_q)
        else:
            pred_obj_t = obj_raw[:, :3]
            pred_obj_q = q_raw
            pred_obj_R = quat_to_rotmat(pred_obj_q)
        return {
            "latent": latent,
            "pred_mano_pose": pred_mano_pose,
            "pred_mano_betas": pred_mano_betas,
            "pred_hand_trans": pred_hand_trans,
            "pred_vertices": pred_vertices,
            "pred_joints_mano": pred_joints_mano,
            "pred_joints_3d_rel": pred_joints_3d_rel,
            "pred_joints_3d": pred_joints_3d,
            "pred_obj_t": pred_obj_t,
            "pred_obj_q": pred_obj_q,
            "pred_obj_R": pred_obj_R,
        }