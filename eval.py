"""Evaluate pretrained HaMeR on DexYCB subject-01 validation or test splits."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from dataset.dexycb import DexYCBDataset
from utils import metrics
from utils.mano import ManoHelper


def camera_translation(pred_cam, box_center, box_size, K):
    """Estimate full-frame translation [B, 3] in meters from HaMeR crop cameras.

    Adaptation of HaMeR's cam_crop_to_full for a calibrated principal point.
    Weak perspective gives a single pixel scale q = box_size * s / 2.
    Approximate depth with the mean focal length, then back-project the
    predicted MANO origin using the two calibrated focal lengths separately.
    The wrapper has already restored left-hand orientation.
    """
    cam = pred_cam.float()
    center = box_center.to(cam)
    K = K.to(cam)
    q = box_size.to(cam).reshape(-1) * cam[:, 0] / 2
    focal = torch.stack((K[:, 0, 0], K[:, 1, 1]), dim=1)
    if not ((q > 0).all() and (focal > 0).all()):
        raise ValueError("Invalid crop scale or focal length in camera conversion.")

    depth = focal.mean(dim=1, keepdim=True) / q[:, None]
    origin_px = center + q[:, None] * cam[:, 1:3]
    xy = (origin_px - K[:, :2, 2]) * depth / focal
    return torch.cat((xy, depth), dim=1)


def reference_vertices(batch, mano, device):
    """Reconstruct ground-truth camera-space vertices in meters on the CPU."""
    vertices = []
    for i, side in enumerate(batch["mano_side"]):
        v, _ = mano.get_hand_vertices_and_joints(
            mano_pose=batch["mano_pose"][i].numpy(),
            mano_trans=batch["mano_trans"][i].numpy(),
            mano_betas=batch["mano_betas"][i].numpy(),
            side=side,
        )
        vertices.append(v)
    return torch.from_numpy(np.stack(vertices)).to(device, dtype=torch.float32)


def batch_scores(pred, batch, mano, thresholds):
    """Return one value per hand for each of the eight Part 2 metrics."""
    joints = pred["pred_keypoints_3d"].float()
    verts = pred["pred_vertices"].float()
    T = camera_translation(
        pred["pred_cam"], batch["box_center"], batch["box_size"], batch["K"]
    )
    joints_cam = joints + T[:, None, :]
    verts_cam = verts + T[:, None, :]

    gt_j = batch["joint_3d"].to(joints)
    gt_v = reference_vertices(batch, mano, joints.device)
    pa_j = metrics.paj_mm(joints, gt_j)
    pa_v = metrics.pav_mm(verts, gt_v)

    return {
        "MPVPE_mm": metrics.mpvpe_mm(pred_vertices_cam=verts_cam, target_vertices_cam=gt_v),
        "RRV_mm": metrics.rrv_mm(verts, gt_v, joints, gt_j).mean(dim=1),
        "PAV_mm": pa_v.mean(dim=1),
        "AUCV": metrics.aucv(pa_v, thresholds),
        "MPJPE_mm": metrics.mpjpe_mm(pred_joints_cam=joints_cam, target_joints_cam=gt_j),
        "RRJ_mm": metrics.rrj_mm(joints, gt_j).mean(dim=1),
        "PAJ_mm": pa_j.mean(dim=1),
        "AUCJ": metrics.aucj(pa_j, thresholds),
    }


@torch.inference_mode()
def evaluate(model, data_dir, mano_dir, *, split="val", models_dir=None,
             require_mesh_filter=True, batch_size=8, num_workers=2,
             auc_min_mm=0.0, auc_max_mm=50.0, auc_steps=51, output=None):
    """Run evaluation on val or test with an existing wrapper, including the final partial batch."""
    if split not in ("val", "test"):
        raise ValueError(f"Expected split 'val' or 'test', got {split!r}.")
    if not (0 <= auc_min_mm < auc_max_mm and auc_steps >= 2):
        raise ValueError("Invalid AUC threshold grid.")
    device = next(model.parameters()).device
    dataset = DexYCBDataset(
        data_dir=data_dir,
        split=split,
        mode="hoi",
        crop_size=256,
        mano_dir=mano_dir,
        models_dir=models_dir,
    )
    if require_mesh_filter and not dataset.use_mesh:
        raise RuntimeError(
            "Exact 3D mesh contact filter is not active. Pass mano_dir and ensure "
            f"'{dataset.models_dir}' exists (or copy the mesh cache and create that folder)."
        )
    if len(dataset) == 0:
        raise ValueError(f"{split!r} split is empty. Check data_dir.")
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        num_workers=num_workers, drop_last=False,
                        pin_memory=device.type == "cuda")
    mano = ManoHelper(mano_dir, device="cpu")
    thresholds = torch.linspace(auc_min_mm, auc_max_mm, auc_steps, device=device)
    model.eval()
    totals = {}
    count = 0

    for batch in tqdm(loader, desc=f"DexYCB {split}"):
        images = batch["image"].to(device, non_blocking=True)
        pred = model({"image": images, "mano_side": batch["mano_side"]})
        scores = batch_scores(pred, batch, mano, thresholds)
        for key, values in scores.items():
            totals[key] = totals.get(key, 0.0) + values.double().sum()
        count += images.shape[0]

    means = {key: (value / count).item() for key, value in totals.items()}
    result = {
        "subject": "20200709-subject-01",
        "split": split,
        "samples": count,
        "contact_filter": (
            f"mesh_3d<={dataset.contact_dist_thresh * 1000:.1f}mm"
            if dataset.use_mesh
            else f"center<={dataset.contact_dist_thresh * 1000:.0f}mm"
        ),
        "crop_source": "DexYCB annotated 2D joints",
        "camera": "Weak perspective, calibrated principal point, mean focal depth",
        "auc_thresholds_mm": {"min": auc_min_mm, "max": auc_max_mm, "count": auc_steps},
        "metrics": means,
    }
    report = json.dumps(result, indent=2, allow_nan=False)
    print(report)
    if output is not None:
        path = Path(output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(report + "\n", encoding="utf-8")
    return result


def main():
    from models.hamer_wrapper import HaMeRWrapper

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_dir", default="data/dex-ycb")
    parser.add_argument("--mano_dir", required=True)
    parser.add_argument("--models_dir", default=None)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--checkpoint", required=True, help="Pretrained HaMeR .ckpt")
    parser.add_argument(
        "--finetuned_weights",
        default=None,
        help="Optional fine-tuned weights .pth saved by train_hamer.py",
    )
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--auc_min_mm", type=float, default=0.0)
    parser.add_argument("--auc_max_mm", type=float, default=50.0)
    parser.add_argument("--auc_steps", type=int, default=51)
    parser.add_argument("--allow_center_filter", action="store_true")
    parser.add_argument("--output", default=None)
    args = vars(parser.parse_args())
    args["require_mesh_filter"] = not args.pop("allow_center_filter")
    finetuned_weights = args.pop("finetuned_weights")
    if args["output"] is None:
        tag = "hamer_finetuned" if finetuned_weights else "hamer_pretrained"
        args["output"] = f"results/{tag}_{args['split']}.json"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = HaMeRWrapper(args.pop("checkpoint")).to(device)
    if finetuned_weights is not None:
        ckpt = torch.load(finetuned_weights, map_location=device, weights_only=False)
        state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
        incompatible = model.load_state_dict(state, strict=False)
        if incompatible.unexpected_keys:
            raise RuntimeError(f"Unexpected keys in {finetuned_weights}: {incompatible.unexpected_keys[:5]}")
    evaluate(model, **args)


if __name__ == "__main__":
    main()
