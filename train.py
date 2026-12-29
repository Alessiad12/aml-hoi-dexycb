"""Train the joint Hand-Object Interaction (HOI) pose estimation model on DexYCB (Part 3)."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from dataset.dexycb import DexYCBDataset
from utils import metrics
from utils.config import YCB_CLASSES
from utils.losses import HOILoss


def build_lr_lambda(warmup_steps: int, total_steps: int):
    """Linear warmup followed by cosine decay down to 5% of initial LR."""
    total_steps = max(total_steps, 1)
    warmup_steps = min(warmup_steps, total_steps)

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        denom = max(total_steps - warmup_steps, 1)
        progress = min(max(step - warmup_steps, 0) / float(denom), 1.0)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))

    return lr_lambda


def load_ycb_training_geometry(
    models_dir: str | Path,
    device: torch.device,
    *,
    max_add_points: int = 256,
    max_surf_points: int = 512,
) -> dict[int, dict[str, torch.Tensor]]:
    """Load YCB point clouds, outward surface samples/normals, and meshes for ADD & PD."""
    models_dir = Path(models_dir)
    if not models_dir.is_dir():
        return {}
    import trimesh

    geom: dict[int, dict[str, torch.Tensor]] = {}
    for ycb_id, name in YCB_CLASSES.items():
        obj_dir = models_dir / name
        if not obj_dir.is_dir():
            continue

        entry: dict[str, torch.Tensor] = {}
        obj_path = obj_dir / "textured_simple.obj"
        if not obj_path.is_file():
            obj_path = obj_dir / "textured.obj"

        mesh_verts = None
        if obj_path.is_file():
            mesh = trimesh.load(str(obj_path), force="mesh")
            if mesh.is_watertight and mesh.volume < 0:
                mesh.invert()
            v_np = np.asarray(mesh.vertices, dtype=np.float32)
            f_np = np.asarray(mesh.faces, dtype=np.int64)
            mesh_verts = v_np

            surf_pts, face_idx = trimesh.sample.sample_surface(mesh, max_surf_points)
            surf_pts = np.asarray(surf_pts, dtype=np.float32)
            surf_norms = np.asarray(mesh.face_normals[face_idx], dtype=np.float32)
            # Ensure normals point outward from mesh centroid
            centroid = v_np.mean(axis=0, keepdims=True)
            if float(((surf_pts - centroid) * surf_norms).sum(axis=-1).mean()) < 0.0:
                surf_norms = -surf_norms
            norm_len = np.linalg.norm(surf_norms, axis=-1, keepdims=True).clip(min=1e-8)
            surf_norms = surf_norms / norm_len

            entry["surf_points"] = torch.from_numpy(surf_pts).to(device=device, dtype=torch.float32)
            entry["surf_normals"] = torch.from_numpy(surf_norms).to(device=device, dtype=torch.float32)
            entry["bmin"] = torch.from_numpy(v_np.min(axis=0)).to(device=device, dtype=torch.float32)
            entry["bmax"] = torch.from_numpy(v_np.max(axis=0)).to(device=device, dtype=torch.float32)
            entry["mesh_vertices"] = torch.from_numpy(v_np).to(device=device, dtype=torch.float32)
            entry["mesh_faces"] = torch.from_numpy(f_np).to(device=device, dtype=torch.long)

        pts_path = obj_dir / "points.xyz"
        if pts_path.is_file():
            pts = np.loadtxt(pts_path, dtype=np.float32)
            if pts.ndim == 1:
                pts = pts[None, :]
        elif mesh_verts is not None:
            pts = mesh_verts
        else:
            continue

        if pts.shape[0] > max_add_points:
            stride = np.linspace(0, pts.shape[0] - 1, max_add_points, dtype=np.int64)
            pts = pts[stride]
        entry["add_points"] = torch.from_numpy(pts).to(device=device, dtype=torch.float32)
        geom[ycb_id] = entry

    return geom


def load_hoi_weights(
    model: torch.nn.Module,
    weights_path: str | Path,
    device: torch.device,
    *,
    skip_prefixes: tuple[str, ...] = (),
) -> dict:
    """Load saved HOI trainable weights onto HOIModel (strict=False for frozen backbone/MANO)."""
    ckpt = torch.load(weights_path, map_location=device, weights_only=False)
    state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    if skip_prefixes:
        state = {k: v for k, v in state.items() if not k.startswith(skip_prefixes)}
    incompatible = model.load_state_dict(state, strict=False)
    if incompatible.unexpected_keys:
        raise RuntimeError(f"Unexpected keys in {weights_path}: {incompatible.unexpected_keys[:5]}")
    return ckpt if isinstance(ckpt, dict) else {}


def _move_batch(batch: dict, device: torch.device) -> dict:
    """Move batch tensors used by HOIModel onto device."""
    moved = dict(batch)
    for key in ("image", "obj_class", "box_center", "box_size", "img_size", "K"):
        if key in batch and isinstance(batch[key], torch.Tensor):
            moved[key] = batch[key].to(device, non_blocking=True)
    return moved


@torch.no_grad()
def _gt_vertices_from_model(model: torch.nn.Module, batch: dict, device: torch.device) -> torch.Tensor:
    """Reconstruct ground-truth camera-space MANO vertices [B, 778, 3] using model.mano."""
    verts, _ = model.mano(
        batch["mano_pose"].to(device, non_blocking=True),
        batch["mano_trans"].to(device, non_blocking=True),
        batch["mano_betas"].to(device, non_blocking=True),
        batch["mano_side"],
    )
    return verts


def train_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    criterion: HOILoss,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    *,
    epoch: int,
    grad_accum: int,
    max_grad_norm: float,
    use_amp: bool,
    ycb_geom: dict[int, dict[str, torch.Tensor]] | None = None,
    max_batches: int | None = None,
) -> dict[str, float]:
    """Run one HOI training epoch with frozen ViT, AMP fp16, grad accumulation, and clipping."""
    model.train()  # HOIModel.train() keeps frozen backbone and MANO layers in eval()
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer.zero_grad(set_to_none=True)

    totals: dict[str, float] = {}
    num_batches = 0
    total_iters = len(loader) if max_batches is None else min(len(loader), max_batches)
    pbar = tqdm(loader, total=total_iters, desc=f"Train epoch {epoch}")

    for step, batch in enumerate(pbar, start=1):
        model_batch = _move_batch(batch, device)
        gt_verts = _gt_vertices_from_model(model, batch, device)

        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            pred = model(model_batch)

        loss, logs = criterion(pred, batch, gt_verts, ycb_geom=ycb_geom)
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss at epoch {epoch} step {step}: {logs}")

        scaler.scale(loss / grad_accum).backward()

        is_update_step = (step % grad_accum == 0) or (step == total_iters)
        if is_update_step:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()

        for key, value in logs.items():
            totals[key] = totals.get(key, 0.0) + value
        num_batches += 1
        pbar.set_postfix(
            loss=f"{logs['loss_total']:.4f}",
            obj=f"{logs['loss_obj']:.3f}",
            pen=f"{logs['loss_pen']:.3f}",
        )

        if max_batches is not None and step >= max_batches:
            break

    return {key: val / max(num_batches, 1) for key, val in totals.items()}


@torch.inference_mode()
def validate_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    criterion: HOILoss,
    device: torch.device,
    *,
    ycb_geom: dict[int, dict[str, torch.Tensor]] | None = None,
    use_amp: bool = True,
    max_batches: int | None = None,
) -> dict[str, float]:
    """Evaluate validation loss, all 8 hand metrics, ADD, and exact PD."""
    model.eval()
    thresholds = torch.linspace(0.0, 50.0, 51, device=device)
    totals: dict[str, float] = {}
    loss_totals: dict[str, float] = {}
    count = 0
    num_batches = 0
    add_sum = 0.0
    add_count = 0
    pd_sum = 0.0
    pd_count = 0

    total_iters = len(loader) if max_batches is None else min(len(loader), max_batches)
    for step, batch in enumerate(tqdm(loader, total=total_iters, desc="Val"), start=1):
        model_batch = _move_batch(batch, device)
        gt_verts = _gt_vertices_from_model(model, batch, device)

        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            pred = model(model_batch)

        _, logs = criterion(pred, batch, gt_verts, ycb_geom=ycb_geom)
        for key, value in logs.items():
            loss_totals[key] = loss_totals.get(key, 0.0) + value
        num_batches += 1

        pred_v = pred["pred_vertices"].float()
        pred_j = pred["pred_joints_3d"].float()
        pred_j_mano = pred["pred_joints_mano"].float()
        gt_j = batch["joint_3d"].to(pred_j)

        pa_j = metrics.paj_mm(pred_j, gt_j)
        pa_v = metrics.pav_mm(pred_v, gt_verts)

        pred_obj_t = pred["pred_obj_t"].float()
        gt_obj_t = batch["obj_t"].to(pred_obj_t)
        pred_obj_R = pred["pred_obj_R"].float()
        gt_obj_R = batch["obj_R"].to(pred_obj_R)

        # Geodesic rotation error in degrees: arccos((tr(R_pred^T R_gt) - 1) / 2)
        rel_R = torch.bmm(pred_obj_R.transpose(1, 2), gt_obj_R)
        cos_theta = ((rel_R[:, 0, 0] + rel_R[:, 1, 1] + rel_R[:, 2, 2]) - 1.0) * 0.5
        rot_err_deg = torch.rad2deg(torch.acos(cos_theta.clamp(-1.0, 1.0)))
        obj_trans_mm = torch.linalg.vector_norm(pred_obj_t - gt_obj_t, dim=-1) * 1000.0

        scores = {
            "MPVPE_mm": metrics.mpvpe_mm(pred_vertices_cam=pred_v, target_vertices_cam=gt_verts),
            "RRV_mm": metrics.rrv_mm(pred_v, gt_verts, pred_j_mano, gt_j).mean(dim=1),
            "PAV_mm": pa_v.mean(dim=1),
            "AUCV": metrics.aucv(pa_v, thresholds),
            "MPJPE_mm": metrics.mpjpe_mm(pred_joints_cam=pred_j, target_joints_cam=gt_j),
            "RRJ_mm": metrics.rrj_mm(pred_j, gt_j).mean(dim=1),
            "PAJ_mm": pa_j.mean(dim=1),
            "AUCJ": metrics.aucj(pa_j, thresholds),
            "obj_trans_mm": obj_trans_mm,
            "obj_rot_deg": rot_err_deg,
        }
        for key, values in scores.items():
            totals[key] = totals.get(key, 0.0) + float(values.double().sum().item())

        if ycb_geom:
            ycb_ids = batch["ycb_id"].to(device=device, dtype=torch.long)
            for yid_val in ycb_ids.unique().tolist():
                g = ycb_geom.get(int(yid_val))
                if g is None:
                    continue
                mask = ycb_ids == int(yid_val)
                k = int(mask.sum().item())
                if "add_points" in g:
                    add_vals = metrics.add_mm(
                        pred_obj_R[mask], pred_obj_t[mask], gt_obj_R[mask], gt_obj_t[mask], g["add_points"]
                    )
                    add_sum += float(add_vals.double().sum().item())
                    add_count += k
                if "mesh_vertices" in g and "mesh_faces" in g:
                    pd_vals = metrics.penetration_depth_mm(
                        pred_v[mask], pred_obj_R[mask], pred_obj_t[mask], g["mesh_vertices"], g["mesh_faces"]
                    )
                    pd_sum += float(pd_vals.double().sum().item())
                    pd_count += k

        count += pred_v.shape[0]
        if max_batches is not None and step >= max_batches:
            break

    result = {key: val / max(count, 1) for key, val in totals.items()}
    if add_count > 0:
        result["ADD_mm"] = add_sum / add_count
    if pd_count > 0:
        result["PD_mm"] = pd_sum / pd_count
    result["val_loss_total"] = loss_totals.get("loss_total", 0.0) / max(num_batches, 1)
    return result


def parse_args():
    parser = argparse.ArgumentParser(description="Train HOI pose estimation model on DexYCB (Part 3)")
    parser.add_argument("--data_dir", type=str, default="data/dex-ycb")
    parser.add_argument("--mano_dir", type=str, required=True)
    parser.add_argument("--models_dir", type=str, default=None)
    parser.add_argument("--checkpoint", type=str, required=True, help="Pretrained HaMeR .ckpt")
    parser.add_argument("--save_dir", type=str, default="checkpoints/hoi_v2")
    parser.add_argument("--init_weights", type=str, default=None, help="Warm-start model weights only (fresh optimizer)")
    parser.add_argument("--reset_obj_head", action="store_true", help="Skip loading obj_pose_head/obj_embedding on --init_weights")
    parser.add_argument("--resume", type=str, default=None, help="Path to last_hoi.pth to resume")

    # Model hyperparameters
    parser.add_argument("--latent_dim", type=int, default=512)
    parser.add_argument("--hidden_dim", type=int, default=512)
    parser.add_argument("--obj_emb_dim", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--pool_grid", type=int, default=2)
    parser.add_argument("--no_camera_ray", action="store_true")
    parser.add_argument("--no_hand_frame_obj", action="store_true")

    # Optimization hyperparameters
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--grad_accum", type=int, default=1)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-2)
    parser.add_argument("--warmup_ratio", type=float, default=0.05)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--no_amp", action="store_true")
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)

    # Multi-task loss weights (HOILoss)
    parser.add_argument("--w_verts_cam", type=float, default=50.0)
    parser.add_argument("--w_verts_rel", type=float, default=100.0)
    parser.add_argument("--w_hand_trans", type=float, default=50.0)
    parser.add_argument("--w_mano_pose", type=float, default=0.5)
    parser.add_argument("--w_mano_betas", type=float, default=0.05)
    parser.add_argument("--w_joints_rel", type=float, default=100.0)
    parser.add_argument("--w_joints_cam", type=float, default=50.0)
    parser.add_argument("--w_obj_t", type=float, default=50.0)
    parser.add_argument("--w_obj_rot", type=float, default=4.0)
    parser.add_argument("--w_rel_t", type=float, default=50.0)
    parser.add_argument("--w_add", type=float, default=50.0)
    parser.add_argument("--w_pen", type=float, default=150.0)
    parser.add_argument("--pen_margin", type=float, default=0.003)
    parser.add_argument("--pen_warmup_epochs", type=int, default=0, help="Keep w_pen=0 for the first N epochs")

    # Logging & debugging
    parser.add_argument("--wandb_project", type=str, default="aml-hoi-dexycb")
    parser.add_argument("--wandb_run_name", type=str, default=None)
    parser.add_argument("--no_wandb", action="store_true")
    parser.add_argument("--max_train_batches", type=int, default=None)
    parser.add_argument("--max_val_batches", type=int, default=None)
    return parser.parse_args()


def main():
    from models.hoi_model import HOIModel

    args = parse_args()
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = (device.type == "cuda") and (not args.no_amp)
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    print(f"Using device: {device} | AMP fp16: {use_amp}")

    train_dataset = DexYCBDataset(
        data_dir=args.data_dir,
        split="train",
        mode="hoi",
        crop_size=256,
        mano_dir=args.mano_dir,
        models_dir=args.models_dir,
        seed=args.seed,
    )
    val_dataset = DexYCBDataset(
        data_dir=args.data_dir,
        split="val",
        mode="hoi",
        crop_size=256,
        mano_dir=args.mano_dir,
        models_dir=args.models_dir,
        seed=args.seed,
    )
    if not (train_dataset.use_mesh and val_dataset.use_mesh):
        raise RuntimeError(
            "5mm mesh contact cache is not active. Copy cache_{train,val,test}_s42_mesh_d0.0050.pkl "
            f"into {args.data_dir} and pass --mano_dir."
        )
    print(f"Dataset loaded -> train: {len(train_dataset)} | val: {len(val_dataset)}")

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )

    models_dir = Path(args.models_dir) if args.models_dir is not None else Path(args.data_dir) / "models"
    ycb_geom = load_ycb_training_geometry(models_dir, device=device)
    print(f"Loaded YCB geometry (ADD + PD) for {len(ycb_geom)}/{len(YCB_CLASSES)} objects")

    use_camera_ray = not args.no_camera_ray
    use_hand_frame_obj = not args.no_hand_frame_obj
    model = HOIModel(
        checkpoint_path=args.checkpoint,
        mano_dir=args.mano_dir,
        latent_dim=args.latent_dim,
        hidden_dim=args.hidden_dim,
        obj_emb_dim=args.obj_emb_dim,
        dropout=args.dropout,
        pool_grid=args.pool_grid,
        use_camera_ray=use_camera_ray,
        use_hand_frame_obj=use_hand_frame_obj,
    ).to(device)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    trainable_count = sum(p.numel() for p in trainable_params)
    total_count = sum(p.numel() for p in model.parameters())
    print(f"Trainable parameters: {trainable_count / 1e6:.2f}M / {total_count / 1e6:.2f}M")

    optimizer = torch.optim.AdamW(
        trainable_params, lr=args.lr, weight_decay=args.weight_decay
    )
    batches_per_epoch = (
        len(train_loader)
        if args.max_train_batches is None
        else min(len(train_loader), args.max_train_batches)
    )
    opt_steps_per_epoch = math.ceil(batches_per_epoch / args.grad_accum)
    total_opt_steps = opt_steps_per_epoch * args.epochs
    warmup_steps = int(total_opt_steps * args.warmup_ratio)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=build_lr_lambda(warmup_steps, total_opt_steps)
    )
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

    criterion = HOILoss(
        w_verts_cam=args.w_verts_cam,
        w_verts_rel=args.w_verts_rel,
        w_hand_trans=args.w_hand_trans,
        w_mano_pose=args.w_mano_pose,
        w_mano_betas=args.w_mano_betas,
        w_joints_rel=args.w_joints_rel,
        w_joints_cam=args.w_joints_cam,
        w_obj_t=args.w_obj_t,
        w_obj_rot=args.w_obj_rot,
        w_rel_t=args.w_rel_t,
        w_add=args.w_add,
        w_pen=args.w_pen,
        pen_margin=args.pen_margin,
    )

    saved_args = dict(vars(args))
    saved_args["use_camera_ray"] = use_camera_ray
    saved_args["use_hand_frame_obj"] = use_hand_frame_obj

    start_epoch = 1
    best_val_score = float("inf")
    history: list[dict] = []
    history_path = save_dir / "train_history.json"

    if args.init_weights is not None and args.resume is None:
        skip = ("obj_pose_head.", "obj_embedding.") if args.reset_obj_head else ()
        load_hoi_weights(model, args.init_weights, device, skip_prefixes=skip)
        note = " (fresh obj head)" if args.reset_obj_head else ""
        print(f"Warm-started model weights from {args.init_weights}{note}")

    if args.resume is not None:
        ckpt = load_hoi_weights(model, args.resume, device)
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if "scheduler_state_dict" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if "scaler_state_dict" in ckpt and use_amp:
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_val_score = float(ckpt.get("best_val_score", float("inf")))
        if history_path.is_file():
            history = json.loads(history_path.read_text(encoding="utf-8"))
        print(
            f"Resumed from {args.resume} -> next epoch: {start_epoch}, "
            f"best val score: {best_val_score:.2f} mm"
        )

    wandb_run = None
    if not args.no_wandb:
        import wandb

        wandb_run = wandb.init(
            project=args.wandb_project,
            name=args.wandb_run_name,
            config=saved_args,
            resume="allow",
        )

    for epoch in range(start_epoch, args.epochs + 1):
        if args.pen_warmup_epochs > 0:
            if epoch <= args.pen_warmup_epochs:
                criterion.w_pen = 0.0
            else:
                if epoch == args.pen_warmup_epochs + 1:
                    best_val_score = float("inf")
                criterion.w_pen = float(args.w_pen)
        train_logs = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            scheduler,
            scaler,
            device,
            epoch=epoch,
            grad_accum=args.grad_accum,
            max_grad_norm=args.max_grad_norm,
            use_amp=use_amp,
            ycb_geom=ycb_geom,
            max_batches=args.max_train_batches,
        )
        val_metrics = validate_epoch(
            model,
            val_loader,
            criterion,
            device,
            ycb_geom=ycb_geom,
            use_amp=use_amp,
            max_batches=args.max_val_batches,
        )

        # Combined selection metric balancing hand mesh, hand joints, object ADD, and PD
        obj_err = val_metrics.get("ADD_mm", val_metrics["obj_trans_mm"])
        pd_err = val_metrics.get("PD_mm", 0.0)
        val_score = val_metrics["MPVPE_mm"] + val_metrics["MPJPE_mm"] + 2.0 * obj_err + 20.0 * pd_err

        add_str = (
            f"ADD={val_metrics['ADD_mm']:.2f} mm"
            if "ADD_mm" in val_metrics
            else f"obj_t={val_metrics['obj_trans_mm']:.2f} mm"
        )
        pd_str = f" | PD={pd_err:.2f} mm" if "PD_mm" in val_metrics else ""
        print(
            f"[Epoch {epoch}/{args.epochs}] "
            f"train_loss={train_logs['loss_total']:.4f} | "
            f"val MPVPE={val_metrics['MPVPE_mm']:.2f} mm | "
            f"MPJPE={val_metrics['MPJPE_mm']:.2f} mm | "
            f"PAJ={val_metrics['PAJ_mm']:.2f} mm | "
            f"{add_str}{pd_str} | rot={val_metrics['obj_rot_deg']:.1f} deg"
        )

        record = {"epoch": epoch, "val_score": val_score, "train": train_logs, "val": val_metrics}
        history.append(record)
        history_path.write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")

        if wandb_run is not None:
            flat_log = {"epoch": epoch, "lr": optimizer.param_groups[0]["lr"], "val/score": val_score}
            flat_log.update({f"train/{k}": v for k, v in train_logs.items()})
            flat_log.update({f"val/{k}": v for k, v in val_metrics.items()})
            wandb_run.log(flat_log)

        weights_only = model.trainable_state_dict()
        if val_score < best_val_score:
            best_val_score = val_score
            best_path = save_dir / "best_hoi.pth"
            torch.save(
                {
                    "epoch": epoch,
                    "best_val_score": best_val_score,
                    "val_metrics": val_metrics,
                    "model_state_dict": weights_only,
                    "args": saved_args,
                },
                best_path,
            )
            print(f"--> Saved new best checkpoint to {best_path} (val score: {best_val_score:.2f} mm)")

        last_path = save_dir / "last_hoi.pth"
        torch.save(
            {
                "epoch": epoch,
                "best_val_score": best_val_score,
                "val_metrics": val_metrics,
                "model_state_dict": weights_only,
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "scaler_state_dict": scaler.state_dict(),
                "args": saved_args,
            },
            last_path,
        )

    if wandb_run is not None:
        wandb_run.finish()


if __name__ == "__main__":
    main()
