"""Evaluate the Part 3 HOI pose estimation model on DexYCB val or test splits.

Computes all 10 Table 2 metrics (MPVPE, RRV, PAV, AUCV, MPJPE, RRJ, PAJ, AUCJ,
ADD, PD), compares them against the project Baseline thresholds, saves a JSON
report, and prints a ready-to-paste LaTeX row for Table 2.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from utils import metrics
from utils.config import YCB_CLASSES

# Official Table 2 Baseline thresholds from project_1_HOI_AML2026.pdf
# Format: metric_key -> (threshold, higher_is_better)
BASELINE_TABLE2: dict[str, tuple[float, bool]] = {
    "MPVPE_mm": (72.82, False),
    "RRV_mm": (64.51, False),
    "PAV_mm": (8.80, False),
    "AUCV": (0.17, True),
    "MPJPE_mm": (57.62, False),
    "RRJ_mm": (21.20, False),
    "PAJ_mm": (11.02, False),
    "AUCJ": (0.11, True),
    "ADD_mm": (96.90, False),
    "PD_mm": (2.42, False),
}

TABLE2_KEYS = tuple(BASELINE_TABLE2.keys())


def _read_obj_mesh(obj_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load vertices [V, 3] and triangle faces [F, 3] from a Wavefront .obj file."""
    try:
        import trimesh

        mesh = trimesh.load(str(obj_path), force="mesh")
        verts = np.asarray(mesh.vertices, dtype=np.float32)
        faces = np.asarray(mesh.faces, dtype=np.int64)
        return verts, faces
    except ImportError:
        verts_list: list[list[float]] = []
        faces_list: list[list[int]] = []
        with obj_path.open("r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if line.startswith("v "):
                    parts = line.split()
                    verts_list.append([float(parts[1]), float(parts[2]), float(parts[3])])
                elif line.startswith("f "):
                    idxs = [int(tok.split("/")[0]) - 1 for tok in line.split()[1:]]
                    for k in range(1, len(idxs) - 1):
                        faces_list.append([idxs[0], idxs[k], idxs[k + 1]])
        return np.asarray(verts_list, dtype=np.float32), np.asarray(faces_list, dtype=np.int64)


def load_ycb_objects(
    models_dir: str | Path,
    device: torch.device,
    *,
    max_add_points: int | None = None,
) -> dict[int, dict[str, torch.Tensor]]:
    """Load YCB 3D point clouds (for ADD) and triangle meshes (for PD) onto device."""
    models_dir = Path(models_dir)
    if not models_dir.is_dir():
        raise FileNotFoundError(
            f"YCB models directory not found: {models_dir}. "
            "Extract models.tar.gz and pass --models_dir."
        )

    objects: dict[int, dict[str, torch.Tensor]] = {}
    for ycb_id, name in YCB_CLASSES.items():
        obj_dir = models_dir / name
        if not obj_dir.is_dir():
            continue

        obj_path = obj_dir / "textured_simple.obj"
        if not obj_path.is_file():
            obj_path = obj_dir / "textured.obj"
        if not obj_path.is_file():
            continue

        verts_np, faces_np = _read_obj_mesh(obj_path)
        pts_path = obj_dir / "points.xyz"
        if pts_path.is_file():
            pts_np = np.loadtxt(pts_path, dtype=np.float32)
            if pts_np.ndim == 1:
                pts_np = pts_np[None, :]
        else:
            pts_np = verts_np

        if max_add_points is not None and pts_np.shape[0] > max_add_points:
            stride = np.linspace(0, pts_np.shape[0] - 1, max_add_points, dtype=np.int64)
            pts_np = pts_np[stride]

        objects[ycb_id] = {
            "points": torch.from_numpy(pts_np).to(device=device, dtype=torch.float32),
            "vertices": torch.from_numpy(verts_np).to(device=device, dtype=torch.float32),
            "faces": torch.from_numpy(faces_np).to(device=device, dtype=torch.long),
        }

    if not objects:
        raise FileNotFoundError(
            f"No YCB object meshes found inside {models_dir}. "
            "Expected subfolders like 002_master_chef_can/textured_simple.obj."
        )
    return objects


def load_hoi_weights(
    model: torch.nn.Module,
    weights_path: str | Path,
    device: torch.device,
) -> dict:
    """Load saved HOI trainable weights onto HOIModel and verify no trainable keys are missing."""
    ckpt = torch.load(weights_path, map_location=device, weights_only=False)
    state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    incompatible = model.load_state_dict(state, strict=False)
    if incompatible.unexpected_keys:
        raise RuntimeError(f"Unexpected keys in {weights_path}: {incompatible.unexpected_keys[:5]}")
    trainable_names = {n for n, p in model.named_parameters() if p.requires_grad}
    missing_trainable = [k for k in incompatible.missing_keys if k in trainable_names]
    if missing_trainable:
        raise RuntimeError(
            f"Missing trainable HOIModel keys in {weights_path}: {missing_trainable[:5]}"
        )
    return ckpt if isinstance(ckpt, dict) else {}


def _move_batch(batch: dict, device: torch.device) -> dict:
    """Move model input tensors onto device."""
    moved = dict(batch)
    for key in ("image", "obj_class", "box_center", "box_size", "img_size", "K"):
        if key in batch and isinstance(batch[key], torch.Tensor):
            moved[key] = batch[key].to(device, non_blocking=True)
    return moved


def batch_hoi_scores(
    pred: dict[str, torch.Tensor],
    batch: dict,
    gt_vertices: torch.Tensor,
    ycb_objects: dict[int, dict[str, torch.Tensor]],
    thresholds: torch.Tensor,
    *,
    pd_chunk_size: int = 32,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Compute per-sample [B] official Table 2 metrics and object diagnostics."""
    pred_v = pred["pred_vertices"].float()
    pred_j = pred["pred_joints_3d"].float()
    pred_j_mano = pred["pred_joints_mano"].float()
    gt_j = batch["joint_3d"].to(pred_j)
    gt_v = gt_vertices.to(pred_v)

    pa_j = metrics.paj_mm(pred_j, gt_j)
    pa_v = metrics.pav_mm(pred_v, gt_v)

    pred_obj_R = pred["pred_obj_R"].float()
    pred_obj_t = pred["pred_obj_t"].float()
    gt_obj_R = batch["obj_R"].to(pred_obj_R)
    gt_obj_t = batch["obj_t"].to(pred_obj_t)

    batch_size = pred_v.shape[0]
    device = pred_v.device
    add_vals = torch.empty(batch_size, device=device, dtype=torch.float32)
    pd_vals = torch.empty(batch_size, device=device, dtype=torch.float32)

    ycb_ids = batch["ycb_id"].to(device=device, dtype=torch.long)
    for ycb_id_val in ycb_ids.unique().tolist():
        ycb_id_int = int(ycb_id_val)
        if ycb_id_int not in ycb_objects:
            name = YCB_CLASSES.get(ycb_id_int, str(ycb_id_int))
            raise KeyError(f"Missing 3D model for YCB object {ycb_id_int} ({name}).")
        obj = ycb_objects[ycb_id_int]
        mask = ycb_ids == ycb_id_int
        add_vals[mask] = metrics.add_mm(
            pred_obj_R[mask],
            pred_obj_t[mask],
            gt_obj_R[mask],
            gt_obj_t[mask],
            obj["points"],
        )
        pd_vals[mask] = metrics.penetration_depth_mm(
            pred_v[mask],
            pred_obj_R[mask],
            pred_obj_t[mask],
            obj["vertices"],
            obj["faces"],
            chunk_size=pd_chunk_size,
        )

    # Extra object diagnostics (pure translation error and geodesic rotation angle)
    obj_trans_mm = torch.linalg.vector_norm(pred_obj_t - gt_obj_t, dim=-1) * 1000.0
    rel_R = torch.bmm(pred_obj_R.transpose(1, 2), gt_obj_R)
    cos_theta = ((rel_R[:, 0, 0] + rel_R[:, 1, 1] + rel_R[:, 2, 2]) - 1.0) * 0.5
    obj_rot_deg = torch.rad2deg(torch.acos(cos_theta.clamp(-1.0, 1.0)))

    official = {
        "MPVPE_mm": metrics.mpvpe_mm(pred_vertices_cam=pred_v, target_vertices_cam=gt_v),
        "RRV_mm": metrics.rrv_mm(pred_v, gt_v, pred_j_mano, gt_j).mean(dim=1),
        "PAV_mm": pa_v.mean(dim=1),
        "AUCV": metrics.aucv(pa_v, thresholds),
        "MPJPE_mm": metrics.mpjpe_mm(pred_joints_cam=pred_j, target_joints_cam=gt_j),
        "RRJ_mm": metrics.rrj_mm(pred_j, gt_j).mean(dim=1),
        "PAJ_mm": pa_j.mean(dim=1),
        "AUCJ": metrics.aucj(pa_j, thresholds),
        "ADD_mm": add_vals,
        "PD_mm": pd_vals,
    }
    diagnostics = {
        "obj_trans_mm": obj_trans_mm,
        "obj_rot_deg": obj_rot_deg,
        "pd_nonzero_rate": (pd_vals > 0.0).float(),
    }
    return official, diagnostics


def check_baseline(means: dict[str, float]) -> dict[str, dict]:
    """Compare each official Table 2 metric against the project Baseline threshold."""
    checks: dict[str, dict] = {}
    for key, (threshold, higher_is_better) in BASELINE_TABLE2.items():
        val = means[key]
        passed = (val >= threshold) if higher_is_better else (val <= threshold)
        checks[key] = {
            "value": round(val, 4),
            "baseline": threshold,
            "better": passed,
        }
    return checks


def format_latex_table2_row(means: dict[str, float], model_name: str = "Our model") -> str:
    """Format the 10 official metrics into a Table 2 LaTeX row matching report/main.tex."""
    return (
        f"{model_name} & "
        f"{means['MPVPE_mm']:.2f} & {means['RRV_mm']:.2f} & {means['PAV_mm']:.2f} & {means['AUCV']:.4f} & "
        f"{means['MPJPE_mm']:.2f} & {means['RRJ_mm']:.2f} & {means['PAJ_mm']:.2f} & {means['AUCJ']:.4f} & "
        f"{means['ADD_mm']:.2f} & {means['PD_mm']:.2f} \\\\"
    )


@torch.inference_mode()
def evaluate_hoi(
    model: torch.nn.Module,
    loader: DataLoader,
    ycb_objects: dict[int, dict[str, torch.Tensor]],
    *,
    split: str = "test",
    contact_filter: str = "mesh_3d<=5.0mm",
    auc_min_mm: float = 0.0,
    auc_max_mm: float = 50.0,
    auc_steps: int = 51,
    pd_chunk_size: int = 32,
    use_amp: bool = True,
    max_batches: int | None = None,
    model_name: str = "Our model",
    output: str | Path | None = None,
) -> dict:
    """Evaluate HOIModel across all batches and return the full metrics dictionary."""
    if not (0 <= auc_min_mm < auc_max_mm and auc_steps >= 2):
        raise ValueError("Invalid AUC threshold grid.")
    device = next(model.parameters()).device
    amp_enabled = use_amp and (device.type == "cuda")
    thresholds = torch.linspace(auc_min_mm, auc_max_mm, auc_steps, device=device)
    model.eval()

    totals: dict[str, float] = {}
    diag_totals: dict[str, float] = {}
    count = 0
    total_iters = len(loader) if max_batches is None else min(len(loader), max_batches)

    for step, batch in enumerate(tqdm(loader, total=total_iters, desc=f"HOI eval ({split})"), start=1):
        model_batch = _move_batch(batch, device)
        gt_v, _ = model.mano(
            batch["mano_pose"].to(device, non_blocking=True),
            batch["mano_trans"].to(device, non_blocking=True),
            batch["mano_betas"].to(device, non_blocking=True),
            batch["mano_side"],
        )
        with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
            pred = model(model_batch)

        scores, diag = batch_hoi_scores(
            pred, batch, gt_v, ycb_objects, thresholds, pd_chunk_size=pd_chunk_size
        )
        for key, values in scores.items():
            totals[key] = totals.get(key, 0.0) + float(values.double().sum().item())
        for key, values in diag.items():
            diag_totals[key] = diag_totals.get(key, 0.0) + float(values.double().sum().item())
        count += gt_v.shape[0]

        if max_batches is not None and step >= max_batches:
            break

    if count == 0:
        raise ValueError(f"Evaluated 0 samples on {split!r} split.")

    means = {key: totals[key] / count for key in TABLE2_KEYS}
    diag_means = {key: val / count for key, val in diag_totals.items()}
    diag_means["pd_nonzero_pct"] = diag_means.pop("pd_nonzero_rate") * 100.0
    baseline_checks = check_baseline(means)
    latex_row = format_latex_table2_row(means, model_name=model_name)

    result = {
        "subject": "20200709-subject-01",
        "split": split,
        "samples": count,
        "contact_filter": contact_filter,
        "auc_thresholds_mm": {"min": auc_min_mm, "max": auc_max_mm, "count": auc_steps},
        "metrics": means,
        "diagnostics": diag_means,
        "baseline_check": baseline_checks,
        "beats_all_baseline": all(c["better"] for c in baseline_checks.values()),
        "latex_table2_row": latex_row,
    }
    report = json.dumps(result, indent=2, allow_nan=False)
    print(report)
    print("\nTable 2 LaTeX row:")
    print(latex_row)
    passed_count = sum(1 for c in baseline_checks.values() if c["better"])
    print(f"Baseline check: {passed_count}/{len(baseline_checks)} metrics beat Table 2 Baseline.")

    if output is not None:
        path = Path(output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(report + "\n", encoding="utf-8")
    return result


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_dir", type=str, default="data/dex-ycb")
    parser.add_argument("--mano_dir", type=str, required=True)
    parser.add_argument("--models_dir", type=str, default=None)
    parser.add_argument("--checkpoint", type=str, required=True, help="Pretrained HaMeR .ckpt (frozen ViT)")
    parser.add_argument("--hoi_weights", type=str, required=True, help="Trained HOI weights (best_hoi.pth)")
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--latent_dim", type=int, default=None)
    parser.add_argument("--hidden_dim", type=int, default=None)
    parser.add_argument("--obj_emb_dim", type=int, default=None)
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--max_add_points", type=int, default=None, help="Optional cap on ADD points per object")
    parser.add_argument("--pd_chunk_size", type=int, default=32)
    parser.add_argument("--auc_min_mm", type=float, default=0.0)
    parser.add_argument("--auc_max_mm", type=float, default=50.0)
    parser.add_argument("--auc_steps", type=int, default=51)
    parser.add_argument("--allow_center_filter", action="store_true")
    parser.add_argument("--no_amp", action="store_true")
    parser.add_argument("--max_batches", type=int, default=None)
    parser.add_argument("--model_name", type=str, default="Our model")
    parser.add_argument("--output", type=str, default=None)
    return parser.parse_args()


def main():
    from dataset.dexycb import DexYCBDataset
    from models.hoi_model import HOIModel

    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models_dir = Path(args.models_dir) if args.models_dir is not None else Path(args.data_dir) / "models"
    output = args.output if args.output is not None else f"results/hoi_{args.split}.json"

    dataset = DexYCBDataset(
        data_dir=args.data_dir,
        split=args.split,
        mode="hoi",
        crop_size=256,
        mano_dir=args.mano_dir,
        models_dir=models_dir,
    )
    if (not args.allow_center_filter) and not dataset.use_mesh:
        raise RuntimeError(
            "Exact 3D mesh contact filter is not active. Copy cache_{train,val,test}_s42_mesh_d0.0050.pkl "
            f"into {args.data_dir} and pass --mano_dir / --models_dir."
        )
    if len(dataset) == 0:
        raise ValueError(f"{args.split!r} split is empty. Check --data_dir.")

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        drop_last=False,
        pin_memory=(device.type == "cuda"),
    )

    # Read architecture hyperparameters from checkpoint when not explicitly overridden
    ckpt_peek = torch.load(args.hoi_weights, map_location="cpu", weights_only=False)
    ckpt_args = ckpt_peek.get("args", {}) if isinstance(ckpt_peek, dict) else {}
    latent_dim = args.latent_dim if args.latent_dim is not None else int(ckpt_args.get("latent_dim", 512))
    hidden_dim = args.hidden_dim if args.hidden_dim is not None else int(ckpt_args.get("hidden_dim", 512))
    obj_emb_dim = args.obj_emb_dim if args.obj_emb_dim is not None else int(ckpt_args.get("obj_emb_dim", 64))
    dropout = args.dropout if args.dropout is not None else float(ckpt_args.get("dropout", 0.1))

    model = HOIModel(
        args.checkpoint,
        args.mano_dir,
        latent_dim=latent_dim,
        hidden_dim=hidden_dim,
        obj_emb_dim=obj_emb_dim,
        dropout=dropout,
    ).to(device)
    load_hoi_weights(model, args.hoi_weights, device)

    ycb_objects = load_ycb_objects(models_dir, device, max_add_points=args.max_add_points)
    contact_filter = (
        f"mesh_3d<={dataset.contact_dist_thresh * 1000:.1f}mm"
        if dataset.use_mesh
        else f"center<={dataset.contact_dist_thresh * 1000:.0f}mm"
    )
    evaluate_hoi(
        model,
        loader,
        ycb_objects,
        split=args.split,
        contact_filter=contact_filter,
        auc_min_mm=args.auc_min_mm,
        auc_max_mm=args.auc_max_mm,
        auc_steps=args.auc_steps,
        pd_chunk_size=args.pd_chunk_size,
        use_amp=not args.no_amp,
        max_batches=args.max_batches,
        model_name=args.model_name,
        output=output,
    )


if __name__ == "__main__":
    main()
