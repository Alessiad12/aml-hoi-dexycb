"""Fine-tune HaMeR on DexYCB subject-01 (Mandatory Part 2) with AMP and checkpoint resume."""

import argparse
import json
import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

import eval as hamer_eval
from dataset.dexycb import DexYCBDataset
from utils.losses import HaMeRHandLoss, gt_vertices_batched
from utils.mano import ManoHelper


def configure_trainable_params(
    model: torch.nn.Module,
    unfreeze_vit_blocks: int,
    lr: float,
    backbone_lr: float,
    weight_decay: float,
    grad_checkpointing: bool,
) -> list[dict]:
    """Freeze MANO/discriminator/unused ViT blocks and return AdamW param groups.

    unfreeze_vit_blocks:
        0  -> train only mano_head (~30M params, fastest and safest on Colab T4)
        N  -> train mano_head + last N ViT blocks + last_norm
       -1  -> train mano_head + full ViT backbone
    """
    for p in model.parameters():
        p.requires_grad = False

    hamer = model.hamer
    head_params = []
    for p in hamer.mano_head.parameters():
        p.requires_grad = True
        head_params.append(p)

    backbone_params = []
    backbone = hamer.backbone
    if hasattr(backbone, "use_checkpoint"):
        # Legacy reentrant checkpointing in HaMeR ViT drops gradients if input x has requires_grad=False,
        # so only enable it when the full backbone (including patch_embed) is trainable.
        backbone.use_checkpoint = bool(grad_checkpointing and unfreeze_vit_blocks < 0)

    if unfreeze_vit_blocks != 0:
        if unfreeze_vit_blocks < 0:
            modules_to_unfreeze = [backbone]
        else:
            blocks = list(backbone.blocks)
            n = min(unfreeze_vit_blocks, len(blocks))
            modules_to_unfreeze = blocks[-n:]
            if hasattr(backbone, "last_norm"):
                modules_to_unfreeze.append(backbone.last_norm)

        for mod in modules_to_unfreeze:
            for p in mod.parameters():
                if not p.requires_grad:
                    p.requires_grad = True
                    backbone_params.append(p)

    param_groups = [{"params": head_params, "lr": lr, "weight_decay": weight_decay}]
    if backbone_params:
        param_groups.append(
            {"params": backbone_params, "lr": backbone_lr, "weight_decay": weight_decay}
        )
    return param_groups


def set_train_mode(model: torch.nn.Module, unfreeze_vit_blocks: int) -> None:
    """Keep frozen modules (MANO, frozen ViT blocks) in eval mode during training."""
    model.eval()
    hamer = model.hamer
    hamer.mano_head.train()
    if unfreeze_vit_blocks < 0:
        hamer.backbone.train()
    elif unfreeze_vit_blocks > 0:
        blocks = list(hamer.backbone.blocks)
        for blk in blocks[-min(unfreeze_vit_blocks, len(blocks)):]:
            blk.train()
        if hasattr(hamer.backbone, "last_norm"):
            hamer.backbone.last_norm.train()


def trainable_state_dict(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    """Extract only trainable tensors so Drive checkpoints stay compact (~120-450 MB)."""
    trainable_names = {n for n, p in model.named_parameters() if p.requires_grad}
    state = model.state_dict()
    return {k: v.detach().cpu() for k, v in state.items() if k in trainable_names}


def load_finetuned_weights(
    model: torch.nn.Module,
    weights_path: str | Path,
    device: torch.device,
) -> dict:
    """Load saved fine-tuned weights (partial or full state_dict) onto HaMeRWrapper."""
    ckpt = torch.load(weights_path, map_location=device, weights_only=False)
    state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    incompatible = model.load_state_dict(state, strict=False)
    if incompatible.unexpected_keys:
        raise RuntimeError(f"Unexpected keys in {weights_path}: {incompatible.unexpected_keys[:5]}")
    return ckpt if isinstance(ckpt, dict) else {}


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


def train_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    criterion: HaMeRHandLoss,
    mano: ManoHelper,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    *,
    epoch: int,
    unfreeze_vit_blocks: int,
    grad_accum: int,
    max_grad_norm: float,
    use_amp: bool,
    max_batches: int | None = None,
) -> dict[str, float]:
    """Run one training epoch with AMP fp16, gradient accumulation, and grad clipping."""
    set_train_mode(model, unfreeze_vit_blocks)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer.zero_grad(set_to_none=True)

    totals: dict[str, float] = {}
    num_batches = 0
    total_iters = len(loader) if max_batches is None else min(len(loader), max_batches)
    pbar = tqdm(loader, total=total_iters, desc=f"Train epoch {epoch}")

    for step, batch in enumerate(pbar, start=1):
        images = batch["image"].to(device, non_blocking=True)
        gt_verts = gt_vertices_batched(batch, mano, device)

        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            pred = model({"image": images, "mano_side": batch["mano_side"]})

        loss, logs = criterion(pred, batch, gt_verts)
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

        for k, v in logs.items():
            totals[k] = totals.get(k, 0.0) + v
        num_batches += 1
        pbar.set_postfix(
            loss=f"{logs['loss_total']:.4f}",
            cam=f"{logs['loss_j3d_cam']:.4f}",
            rel=f"{logs['loss_j3d_rel']:.4f}",
        )

        if max_batches is not None and step >= max_batches:
            break

    return {k: v / max(num_batches, 1) for k, v in totals.items()}


@torch.inference_mode()
def validate_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    mano_cpu: ManoHelper,
    device: torch.device,
    *,
    use_amp: bool,
    max_batches: int | None = None,
) -> dict[str, float]:
    """Evaluate all 8 Part 2 metrics on validation split using eval.batch_scores."""
    model.eval()
    thresholds = torch.linspace(0.0, 50.0, 51, device=device)
    totals: dict[str, torch.Tensor] = {}
    count = 0
    total_iters = len(loader) if max_batches is None else min(len(loader), max_batches)

    for step, batch in enumerate(tqdm(loader, total=total_iters, desc="Val"), start=1):
        images = batch["image"].to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            pred = model({"image": images, "mano_side": batch["mano_side"]})
        scores = hamer_eval.batch_scores(pred, batch, mano_cpu, thresholds)
        for key, values in scores.items():
            totals[key] = totals.get(key, 0.0) + values.double().sum()
        count += images.shape[0]
        if max_batches is not None and step >= max_batches:
            break

    return {key: (val / max(count, 1)).item() for key, val in totals.items()}


def parse_args():
    parser = argparse.ArgumentParser(description="Fine-tune HaMeR on DexYCB (Part 2)")
    parser.add_argument("--data_dir", type=str, default="data/dex-ycb")
    parser.add_argument("--mano_dir", type=str, required=True)
    parser.add_argument("--models_dir", type=str, default=None)
    parser.add_argument("--checkpoint", type=str, required=True, help="Pretrained HaMeR .ckpt")
    parser.add_argument("--save_dir", type=str, default="checkpoints/hamer")
    parser.add_argument("--resume", type=str, default=None, help="Path to last_hamer.pth to resume")

    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--grad_accum", type=int, default=2, help="Effective batch = batch_size * grad_accum")
    parser.add_argument("--lr", type=float, default=1e-5, help="Learning rate for mano_head")
    parser.add_argument("--backbone_lr", type=float, default=1e-5, help="Learning rate for unfrozen ViT blocks")
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--warmup_ratio", type=float, default=0.1)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument(
        "--unfreeze_vit_blocks",
        type=int,
        default=0,
        help="0: head only, N>0: last N ViT blocks + head, -1: full ViT + head",
    )
    parser.add_argument("--no_grad_checkpointing", action="store_true")
    parser.add_argument("--no_amp", action="store_true")
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)

    # Loss weights
    parser.add_argument("--w_j3d_rel", type=float, default=5.0)
    parser.add_argument("--w_v3d_rel", type=float, default=5.0)
    parser.add_argument("--w_j3d_cam", type=float, default=2.0)
    parser.add_argument("--w_v3d_cam", type=float, default=1.0)
    parser.add_argument("--w_j2d", type=float, default=1.0)
    parser.add_argument("--w_betas", type=float, default=0.01)

    # Logging, debugging & final test eval
    parser.add_argument("--wandb_project", type=str, default="aml-hoi-dexycb")
    parser.add_argument("--wandb_run_name", type=str, default=None)
    parser.add_argument("--no_wandb", action="store_true")
    parser.add_argument("--max_train_batches", type=int, default=None)
    parser.add_argument("--max_val_batches", type=int, default=None)
    parser.add_argument("--eval_test", action="store_true", help="Evaluate best_hamer.pth on test split after training")
    parser.add_argument("--test_output", type=str, default="results/hamer_finetuned_test.json")
    return parser.parse_args()


def main():
    from models.hamer_wrapper import HaMeRWrapper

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

    model = HaMeRWrapper(args.checkpoint).to(device)
    param_groups = configure_trainable_params(
        model,
        unfreeze_vit_blocks=args.unfreeze_vit_blocks,
        lr=args.lr,
        backbone_lr=args.backbone_lr,
        weight_decay=args.weight_decay,
        grad_checkpointing=not args.no_grad_checkpointing,
    )
    trainable_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_count = sum(p.numel() for p in model.parameters())
    print(f"Trainable parameters: {trainable_count / 1e6:.2f}M / {total_count / 1e6:.2f}M")

    optimizer = torch.optim.AdamW(param_groups)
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

    criterion = HaMeRHandLoss(
        w_j3d_rel=args.w_j3d_rel,
        w_v3d_rel=args.w_v3d_rel,
        w_j3d_cam=args.w_j3d_cam,
        w_v3d_cam=args.w_v3d_cam,
        w_j2d=args.w_j2d,
        w_betas=args.w_betas,
    )
    mano_train = ManoHelper(args.mano_dir, device=str(device))
    mano_val_cpu = ManoHelper(args.mano_dir, device="cpu")

    start_epoch = 1
    best_val_mpjpe = float("inf")
    if args.resume is not None:
        ckpt = load_finetuned_weights(model, args.resume, device)
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if "scheduler_state_dict" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if "scaler_state_dict" in ckpt and use_amp:
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_val_mpjpe = float(ckpt.get("best_val_mpjpe", float("inf")))
        print(f"Resumed from {args.resume} -> next epoch: {start_epoch}, best val MPJPE: {best_val_mpjpe:.2f} mm")

    wandb_run = None
    if not args.no_wandb:
        import wandb

        wandb_run = wandb.init(
            project=args.wandb_project,
            name=args.wandb_run_name,
            config=vars(args),
            resume="allow",
        )

    history = []
    for epoch in range(start_epoch, args.epochs + 1):
        train_logs = train_one_epoch(
            model,
            train_loader,
            criterion,
            mano_train,
            optimizer,
            scheduler,
            scaler,
            device,
            epoch=epoch,
            unfreeze_vit_blocks=args.unfreeze_vit_blocks,
            grad_accum=args.grad_accum,
            max_grad_norm=args.max_grad_norm,
            use_amp=use_amp,
            max_batches=args.max_train_batches,
        )
        val_metrics = validate_epoch(
            model,
            val_loader,
            mano_val_cpu,
            device,
            use_amp=use_amp,
            max_batches=args.max_val_batches,
        )

        val_mpjpe = val_metrics["MPJPE_mm"]
        print(
            f"[Epoch {epoch}/{args.epochs}] "
            f"train_loss={train_logs['loss_total']:.4f} | "
            f"val MPJPE={val_mpjpe:.2f} mm | MPVPE={val_metrics['MPVPE_mm']:.2f} mm | "
            f"PAJ={val_metrics['PAJ_mm']:.2f} mm | PAV={val_metrics['PAV_mm']:.2f} mm"
        )

        record = {"epoch": epoch, "train": train_logs, "val": val_metrics}
        history.append(record)
        if wandb_run is not None:
            flat_log = {"epoch": epoch, "lr_head": optimizer.param_groups[0]["lr"]}
            flat_log.update({f"train/{k}": v for k, v in train_logs.items()})
            flat_log.update({f"val/{k}": v for k, v in val_metrics.items()})
            wandb_run.log(flat_log)

        weights_only = trainable_state_dict(model)
        if val_mpjpe < best_val_mpjpe:
            best_val_mpjpe = val_mpjpe
            best_path = save_dir / "best_hamer.pth"
            torch.save(
                {
                    "epoch": epoch,
                    "best_val_mpjpe": best_val_mpjpe,
                    "val_metrics": val_metrics,
                    "model_state_dict": weights_only,
                    "args": vars(args),
                },
                best_path,
            )
            print(f"--> Saved new best checkpoint to {best_path} (val MPJPE: {best_val_mpjpe:.2f} mm)")

        last_path = save_dir / "last_hamer.pth"
        torch.save(
            {
                "epoch": epoch,
                "best_val_mpjpe": best_val_mpjpe,
                "val_metrics": val_metrics,
                "model_state_dict": weights_only,
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "scaler_state_dict": scaler.state_dict(),
                "args": vars(args),
            },
            last_path,
        )

    (save_dir / "train_history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")

    if args.eval_test and (save_dir / "best_hamer.pth").exists():
        print("\nEvaluating best fine-tuned checkpoint on DexYCB test split...")
        load_finetuned_weights(model, save_dir / "best_hamer.pth", device)
        test_res = hamer_eval.evaluate(
            model,
            args.data_dir,
            args.mano_dir,
            split="test",
            models_dir=args.models_dir,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            output=args.test_output,
        )
        if wandb_run is not None:
            wandb_run.log({f"test/{k}": v for k, v in test_res["metrics"].items()})

    if wandb_run is not None:
        wandb_run.finish()


if __name__ == "__main__":
    main()
