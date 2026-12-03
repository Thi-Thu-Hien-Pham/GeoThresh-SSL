import argparse
import gc
import json
import os
import sys
import time
from collections import OrderedDict

import numpy as np
import torch
import torch.nn as nn
from monai.data import DataLoader
from monai.inferers import sliding_window_inference
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import Dataset as TorchDataset

sys.path.insert(0, os.path.abspath("."))

from src.data.semi_supervised_loader import split_dataset
from src.data.transforms import (
    get_mri_preprocessing_transforms,
    get_preprocessing_transforms,
    get_unlabeled_patch_transforms,
    get_weak_patch_transforms,
)
from src.losses.boundary_consistency_loss import DiceLoss3D, extract_3d_edges
from src.models.base import ModelConfig
from src.models.residual_unet3d import SemiResidualUNet3D
from src.training.mean_teacher import MeanTeacherTrainer
from src.utils.metrics import compute_3d_segmentation_metrics


class MemoryCachedDataset(TorchDataset):
    """LRU in-memory cache wrapper around MONAI preprocessing transforms."""

    def __init__(self, data_list, transform, max_cache: int = 16):
        super().__init__()
        self.data_list = data_list
        self.transform = transform
        self.max_cache = max(1, max_cache)
        self.cache = OrderedDict()

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, idx):
        item = self.data_list[idx]
        key = item["image"]
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]

        data = self.transform(item)
        if len(self.cache) >= self.max_cache:
            self.cache.popitem(last=False)
        self.cache[key] = data
        return data


def _resolve_amp_dtype(device: torch.device) -> torch.dtype:
    if device.type == "cuda" and torch.cuda.is_available():
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.float32


def evaluate_model(
    model,
    val_loader,
    device,
    patch_size=(96, 96, 96),
    is_mri=False,
    compute_full_metrics=True,
    overlap=0.25,
    sw_batch_size=4,
    num_classes=2,
):
    model.eval()
    dice_scores = []
    hd95_scores = []
    nsd_scores = []
    spacing = (1.0, 1.0, 1.0) if is_mri else (1.5, 1.5, 2.0)
    dtype = _resolve_amp_dtype(device)
    use_amp = (device.type == "cuda") and (dtype in (torch.float16, torch.bfloat16))

    def predictor(x):
        return model(x).seg_logits

    with torch.no_grad():
        with torch.amp.autocast(device_type=device.type, dtype=dtype, enabled=use_amp):
            for batch in val_loader:
                val_img = batch["image"].to(device)
                val_lbl = batch["label"].to(device)

                val_logits = sliding_window_inference(
                    inputs=val_img,
                    roi_size=patch_size,
                    sw_batch_size=sw_batch_size,
                    predictor=predictor,
                    overlap=overlap,
                    mode="gaussian",
                )
                val_preds = torch.argmax(val_logits, dim=1, keepdim=True)

                if compute_full_metrics:
                    metrics = compute_3d_segmentation_metrics(
                        pred=val_preds,
                        target=val_lbl,
                        spacing=spacing,
                        tolerance_mm=2.0,
                    )
                    dice_scores.append(metrics["dsc"])
                    hd95_scores.append(metrics["hd95_mm"])
                    nsd_scores.append(metrics["nsd_2mm"])
                else:
                    if num_classes > 2:
                        c_dices = []
                        for c in range(1, num_classes):
                            p = (val_preds == c).float()
                            t = (val_lbl == c).float()
                            inter = (p * t).sum().item()
                            denom = p.sum().item() + t.sum().item()
                            c_d = (2.0 * inter) / (denom + 1e-7) if denom > 0 else 1.0
                            c_dices.append(c_d)
                        d = float(np.mean(c_dices))
                    else:
                        p = (val_preds > 0.5).float()
                        t = (val_lbl > 0.5).float()
                        inter = (p * t).sum().item()
                        denom = p.sum().item() + t.sum().item()
                        d = (2.0 * inter) / (denom + 1e-7) if denom > 0 else 1.0
                    dice_scores.append(d)

    res = {
        "dsc": float(np.mean(dice_scores)),
        "dsc_mean": float(np.mean(dice_scores)),
        "dsc_std": float(np.std(dice_scores)),
        "case_dice": [float(d) for d in dice_scores],
    }
    if compute_full_metrics:
        res["hd95_mm"] = float(np.mean(hd95_scores))
        res["hd95_mean"] = float(np.mean(hd95_scores))
        res["hd95_std"] = float(np.std(hd95_scores))
        res["nsd"] = float(np.mean(nsd_scores))
        res["nsd_mean"] = float(np.mean(nsd_scores))
        res["nsd_std"] = float(np.std(nsd_scores))
        res["case_hd95"] = [float(h) for h in hd95_scores]
        res["case_nsd"] = [float(n) for n in nsd_scores]
    return res


def train_pipeline(args):
    seed = getattr(args, "seed", 42)
    val_seed = getattr(args, "val_seed", 42)
    val_ratio = getattr(args, "val_ratio", 0.2)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)

    os.makedirs(args.checkpoint_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = _resolve_amp_dtype(device)
    use_amp = (device.type == "cuda") and (dtype in (torch.float16, torch.bfloat16))

    print("\n=======================================================", flush=True)
    print(f"Starting Training: Mode={args.mode} | Labeled Ratio={args.labeled_ratio * 100:.0f}%", flush=True)
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})", flush=True)
    print("=======================================================", flush=True)

    eval_all_val = getattr(args, "eval_all_val", True)
    labeled_files, unlabeled_files, val_files = split_dataset(
        data_dir=args.data_dir,
        labeled_ratio=args.labeled_ratio,
        val_ratio=val_ratio,
        seed=seed,
        val_seed=val_seed,
    )
    print(
        f"Data Splits: Labeled={len(labeled_files)}, Unlabeled={len(unlabeled_files)}, Val={len(val_files)}",
        flush=True,
    )

    dataset_json = os.path.join(args.data_dir, "dataset.json")
    is_mri = False
    in_channels = 1
    num_classes = 2
    if os.path.exists(dataset_json):
        with open(dataset_json, "r", encoding="utf-8") as f:
            d_meta = json.load(f)
        modalities = d_meta.get("modality", {})
        in_channels = len(modalities) if modalities else 1
        labels = d_meta.get("labels", {})
        num_classes = len(labels) if labels else 2
        mod_names = " ".join(str(v).lower() for v in modalities.values())
        if "flair" in mod_names or "t1" in mod_names or "mri" in mod_names or in_channels > 1:
            is_mri = True

    print(
        f"Dataset Modality: {'MRI (Multi-Channel)' if is_mri else 'CT (Single-Channel)'} "
        f"| Channels: {in_channels} | Classes: {num_classes}",
        flush=True,
    )

    prep_tf = get_mri_preprocessing_transforms() if is_mri else get_preprocessing_transforms()
    patch_tf = get_weak_patch_transforms(patch_size=tuple(args.patch_size))
    unlabeled_patch_tf = get_unlabeled_patch_transforms(patch_size=tuple(args.patch_size))

    print("Caching datasets into memory...", flush=True)
    val_subset = val_files if eval_all_val else val_files[:8]
    labeled_ds = MemoryCachedDataset(labeled_files, prep_tf, max_cache=max(16, len(labeled_files)))
    val_ds = MemoryCachedDataset(val_subset, prep_tf, max_cache=max(16, len(val_subset)))
    val_loader = DataLoader(val_ds, batch_size=1, num_workers=0)

    is_semi = args.mode in [
        "semi_supervised",
        "standard_mean_teacher",
        "enhanced_semi_supervised",
        "bcp_mcnet",
        "improved_proposed",
    ]
    if is_semi:
        default_unlabeled_cache = min(48, max(16, len(unlabeled_files)))
        max_cache_unlabeled = getattr(args, "max_cache_unlabeled", None) or default_unlabeled_cache
        unlabeled_ds = MemoryCachedDataset(unlabeled_files, prep_tf, max_cache=max_cache_unlabeled)
    print("Dataset caching complete!", flush=True)

    config = ModelConfig(
        arch="semi_residual_unet3d",
        in_channels=in_channels,
        num_seg_classes=num_classes,
        base_channels=args.base_channels,
        dropout=0.1,
    )
    model = SemiResidualUNet3D(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)

    iters_per_epoch = (
        args.iters_per_epoch if args.iters_per_epoch > 0 else max(10, len(labeled_files) * 3)
    )
    ema_mode = getattr(args, "ema_mode", "cosine")
    ema_decay = getattr(args, "ema_decay", 0.99)
    alpha_min = getattr(args, "alpha_min", 0.980)
    alpha_max = getattr(args, "alpha_max", 0.992)
    conf_threshold = getattr(args, "conf_threshold", 0.75)
    total_steps_arg = getattr(args, "total_steps", None)
    if total_steps_arg is None:
        total_steps_arg = args.epochs * iters_per_epoch
    ckpt_tag = getattr(args, "ckpt_tag", "")
    tag_suffix = f"_{ckpt_tag}" if ckpt_tag else ""

    if args.mode == "enhanced_semi_supervised":
        trainer = MeanTeacherTrainer(
            student_model=model,
            optimizer=optimizer,
            ema_decay=ema_decay,
            ema_mode=ema_mode,
            alpha_min=alpha_min,
            alpha_max=alpha_max,
            total_steps=total_steps_arg,
            max_consistency_weight=1.0,
            warmup_epochs=max(5, args.epochs // 6),
            rampup_epochs=max(10, args.epochs // 3),
            entropy_threshold=0.85,
            boundary_weight=2.0,
            teacher_temperature=1.0,
            use_bcp=False,
            use_centering=False,
            use_mvc=False,
            use_weak_strong=False,
            use_scale_equivariance=True,
            scale_consistency_weight=0.5,
            use_soft_dice=True,
            dice_consistency_weight=1.0,
            is_standard_mean_teacher=False,
            is_mri=is_mri,
            device=device,
            dtype=dtype,
        )
    elif args.mode in ["bcp_mcnet", "improved_proposed"]:
        is_improved = args.mode == "improved_proposed"
        use_cadt = getattr(args, "use_cadt", False) or is_improved
        use_fbgs = getattr(args, "use_fbgs", False) or is_improved
        fbgs_weight = getattr(args, "fbgs_weight", 0.3)
        fbgs_stop_grad = getattr(args, "fbgs_stop_grad", False)
        trainer = MeanTeacherTrainer(
            student_model=model,
            optimizer=optimizer,
            ema_decay=ema_decay,
            ema_mode=ema_mode,
            alpha_min=alpha_min,
            alpha_max=alpha_max,
            conf_threshold=conf_threshold,
            total_steps=total_steps_arg,
            max_consistency_weight=1.0,
            warmup_epochs=max(5, args.epochs // 6),
            rampup_epochs=max(10, args.epochs // 3),
            entropy_threshold=0.85,
            boundary_weight=2.0,
            use_bcp=True,
            use_cadt=use_cadt,
            use_fbgs=use_fbgs,
            fbgs_weight=fbgs_weight,
            fbgs_stop_grad=fbgs_stop_grad,
            num_classes=num_classes,
            is_standard_mean_teacher=False,
            is_mri=is_mri,
            device=device,
            dtype=dtype,
        )
    elif args.mode == "standard_mean_teacher":
        trainer = MeanTeacherTrainer(
            student_model=model,
            optimizer=optimizer,
            ema_decay=ema_decay,
            ema_mode=ema_mode,
            alpha_min=alpha_min,
            alpha_max=alpha_max,
            total_steps=total_steps_arg,
            max_consistency_weight=1.0,
            warmup_epochs=max(5, args.epochs // 6),
            rampup_epochs=max(10, args.epochs // 3),
            is_standard_mean_teacher=True,
            is_mri=is_mri,
            device=device,
            dtype=dtype,
        )
    elif args.mode == "semi_supervised":
        trainer = MeanTeacherTrainer(
            student_model=model,
            optimizer=optimizer,
            ema_decay=ema_decay,
            ema_mode=ema_mode,
            alpha_min=alpha_min,
            alpha_max=alpha_max,
            total_steps=total_steps_arg,
            max_consistency_weight=1.0,
            warmup_epochs=max(5, args.epochs // 6),
            rampup_epochs=max(10, args.epochs // 3),
            entropy_threshold=0.85,
            boundary_weight=2.0,
            teacher_temperature=0.8,
            use_bcp=False,
            use_centering=False,
            use_mvc=False,
            use_weak_strong=True,
            use_scale_equivariance=False,
            use_soft_dice=True,
            dice_consistency_weight=1.0,
            is_standard_mean_teacher=False,
            is_mri=is_mri,
            device=device,
            dtype=dtype,
        )
    else:
        dice_loss = DiceLoss3D().to(device)
        ce_loss = nn.CrossEntropyLoss().to(device)
        bce_edge = nn.BCEWithLogitsLoss().to(device)
        scaler = torch.amp.GradScaler(
            "cuda", enabled=(device.type == "cuda" and dtype == torch.float16)
        )

    best_dsc = 0.0
    chosen_model = model
    peak_train_vram_gb = 0.0
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    batch_size = max(1, getattr(args, "batch_size", 2))
    task_name = os.path.basename(os.path.normpath(args.data_dir))
    seed_suffix = f"_seed{seed}" if seed != 42 else ""

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        epoch_losses = []

        for _ in range(iters_per_epoch):
            imgs_l, lbls_l = [], []
            for _ in range(batch_size):
                idx_l = torch.randint(0, len(labeled_ds), (1,)).item()
                patch_l = patch_tf(labeled_ds[idx_l])
                if isinstance(patch_l, list):
                    patch_l = patch_l[0]
                imgs_l.append(patch_l["image"])
                lbls_l.append(patch_l["label"])
            labeled_batch = {
                "image": torch.stack(imgs_l, dim=0).to(device),
                "label": torch.stack(lbls_l, dim=0).to(device),
            }

            if is_semi:
                imgs_u = []
                for _ in range(batch_size):
                    idx_u = torch.randint(0, len(unlabeled_ds), (1,)).item()
                    patch_u = unlabeled_patch_tf(unlabeled_ds[idx_u])
                    if isinstance(patch_u, list):
                        patch_u = patch_u[0]
                    imgs_u.append(patch_u["image"])
                unlabeled_batch = {
                    "image": torch.stack(imgs_u, dim=0).to(device),
                }
                step_res = trainer.train_step(labeled_batch, unlabeled_batch, epoch=epoch)
                epoch_losses.append(step_res["total_loss"])
            else:
                optimizer.zero_grad()
                with torch.amp.autocast(device_type=device.type, dtype=dtype, enabled=use_amp):
                    img = labeled_batch["image"]
                    lbl = labeled_batch["label"]
                    out = model(img)
                    logits = out.seg_logits
                    aux = out.aux_seg_logits
                    edge = out.edge_logits
                    gt_edges = extract_3d_edges(lbl)

                    loss = (
                        (dice_loss(logits, lbl) + ce_loss(logits, lbl.squeeze(1).long()))
                        + 0.4 * dice_loss(aux, lbl)
                        + 0.2 * bce_edge(edge, gt_edges)
                    )

                if scaler.is_enabled():
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

                epoch_losses.append(float(loss.item()))

        scheduler.step()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        elapsed = time.time() - t0
        avg_loss = sum(epoch_losses) / len(epoch_losses)
        peak_vram = (
            torch.cuda.max_memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0
        )
        peak_train_vram_gb = max(peak_train_vram_gb, peak_vram)

        if epoch % 5 == 0 or epoch == args.epochs:
            if is_semi:
                val_s = evaluate_model(
                    trainer.student,
                    val_loader,
                    device,
                    patch_size=tuple(args.patch_size),
                    is_mri=is_mri,
                    compute_full_metrics=False,
                    overlap=0.25,
                    sw_batch_size=4,
                    num_classes=num_classes,
                )
                val_t = evaluate_model(
                    trainer.teacher,
                    val_loader,
                    device,
                    patch_size=tuple(args.patch_size),
                    is_mri=is_mri,
                    compute_full_metrics=False,
                    overlap=0.25,
                    sw_batch_size=4,
                    num_classes=num_classes,
                )
                print(
                    f"Epoch [{epoch:02d}/{args.epochs:02d}] - Loss: {avg_loss:.4f} | "
                    f"Student DSC: {val_s['dsc']:.4f} | Teacher DSC: {val_t['dsc']:.4f} | "
                    f"VRAM: {peak_vram:.2f}GB | Time: {elapsed:.1f}s",
                    flush=True,
                )
                chosen_res = val_t if val_t["dsc"] >= val_s["dsc"] else val_s
                chosen_model = trainer.teacher if val_t["dsc"] >= val_s["dsc"] else trainer.student
                chosen_tag = "Teacher" if val_t["dsc"] >= val_s["dsc"] else "Student"
                if chosen_res["dsc"] > best_dsc:
                    best_dsc = chosen_res["dsc"]
                    ckpt_name = (
                        f"best_{task_name}_{args.mode}_ratio{int(args.labeled_ratio * 100)}"
                        f"{seed_suffix}{tag_suffix}.pt"
                    )
                    torch.save(
                        chosen_model.state_dict(), os.path.join(args.checkpoint_dir, ckpt_name)
                    )
                    print(
                        f"  --> Saved new best {chosen_tag} checkpoint to {ckpt_name} "
                        f"(DSC: {best_dsc:.4f})",
                        flush=True,
                    )
            else:
                val_res = evaluate_model(
                    model,
                    val_loader,
                    device,
                    patch_size=tuple(args.patch_size),
                    is_mri=is_mri,
                    compute_full_metrics=False,
                    overlap=0.25,
                    sw_batch_size=4,
                    num_classes=num_classes,
                )
                print(
                    f"Epoch [{epoch:02d}/{args.epochs:02d}] - Loss: {avg_loss:.4f} | "
                    f"Val DSC: {val_res['dsc']:.4f} | VRAM: {peak_vram:.2f}GB | Time: {elapsed:.1f}s",
                    flush=True,
                )
                if val_res["dsc"] > best_dsc:
                    best_dsc = val_res["dsc"]
                    ckpt_name = (
                        f"best_{task_name}_{args.mode}_ratio{int(args.labeled_ratio * 100)}"
                        f"{seed_suffix}{tag_suffix}.pt"
                    )
                    torch.save(model.state_dict(), os.path.join(args.checkpoint_dir, ckpt_name))
                    print(
                        f"  --> Saved new best Supervised checkpoint to {ckpt_name} "
                        f"(DSC: {best_dsc:.4f})",
                        flush=True,
                    )
        else:
            print(
                f"Epoch [{epoch:02d}/{args.epochs:02d}] - Loss: {avg_loss:.4f} | "
                f"Peak VRAM: {peak_vram:.2f}GB | Time: {elapsed:.1f}s",
                flush=True,
            )

    # Save leak-free final-epoch checkpoint (teacher for SSL, student for supervised)
    final_ckpt_name = (
        f"final_{task_name}_{args.mode}_ratio{int(args.labeled_ratio * 100)}"
        f"{seed_suffix}{tag_suffix}.pt"
    )
    final_model = trainer.teacher if is_semi else model
    torch.save(final_model.state_dict(), os.path.join(args.checkpoint_dir, final_ckpt_name))
    print(f"  --> Saved final-epoch checkpoint to {final_ckpt_name}", flush=True)

    # Evaluate best saved checkpoint with full metrics (DSC, HD95, NSD)
    ckpt_name = (
        f"best_{task_name}_{args.mode}_ratio{int(args.labeled_ratio * 100)}"
        f"{seed_suffix}{tag_suffix}.pt"
    )
    best_ckpt_path = os.path.join(args.checkpoint_dir, ckpt_name)
    eval_model = SemiResidualUNet3D(config).to(device)
    if os.path.exists(best_ckpt_path):
        eval_model.load_state_dict(
            torch.load(best_ckpt_path, map_location=device, weights_only=True)
        )
    else:
        eval_model = chosen_model if is_semi else model

    print(f"\nEvaluating best {args.mode} checkpoint for full metrics (HD95 + NSD)...", flush=True)
    best_metrics = evaluate_model(
        eval_model,
        val_loader,
        device,
        patch_size=tuple(args.patch_size),
        is_mri=is_mri,
        compute_full_metrics=True,
        overlap=0.5,
        sw_batch_size=4,
        num_classes=num_classes,
    )
    best_metrics["peak_train_vram_gb"] = float(peak_train_vram_gb)
    print(f"Finished {args.mode} training!", flush=True)
    print(
        f"Best Full Validation DSC: {best_metrics['dsc']:.4f} | "
        f"HD95: {best_metrics.get('hd95_mm', 0):.2f}mm | "
        f"NSD: {best_metrics.get('nsd', 0):.4f} | Peak Train VRAM: {peak_train_vram_gb:.2f}GB",
        flush=True,
    )
    return best_metrics


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train 3D semi-supervised medical image segmentation models (GeoThresh-SSL)."
    )
    parser.add_argument("--data_dir", type=str, default="./data/Task09_Spleen")
    parser.add_argument(
        "--mode",
        type=str,
        default="improved_proposed",
        choices=[
            "supervised",
            "standard_mean_teacher",
            "semi_supervised",
            "enhanced_semi_supervised",
            "bcp_mcnet",
            "improved_proposed",
        ],
    )
    parser.add_argument("--labeled_ratio", type=float, default=0.1)
    parser.add_argument("--val_ratio", type=float, default=0.2)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--iters_per_epoch", type=int, default=20)
    parser.add_argument("--total_steps", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--base_channels", type=int, default=24)
    parser.add_argument("--patch_size", type=int, nargs=3, default=[96, 96, 96])
    parser.add_argument("--checkpoint_dir", type=str, default="./checkpoints")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val_seed", type=int, default=42)
    parser.add_argument("--eval_all_val", action="store_true", default=True)
    parser.add_argument("--no_eval_all_val", action="store_false", dest="eval_all_val")
    parser.add_argument("--ema_mode", type=str, default="cosine", choices=["cosine", "fixed"])
    parser.add_argument("--ema_decay", type=float, default=0.99)
    parser.add_argument("--alpha_min", type=float, default=0.980)
    parser.add_argument("--alpha_max", type=float, default=0.992)
    parser.add_argument("--conf_threshold", type=float, default=0.75)
    parser.add_argument("--use_cadt", action="store_true", default=False)
    parser.add_argument("--use_fbgs", action="store_true", default=False)
    parser.add_argument("--fbgs_weight", type=float, default=0.3)
    parser.add_argument("--fbgs_stop_grad", action="store_true", default=False)
    parser.add_argument("--ckpt_tag", type=str, default="")
    parser.add_argument("--max_cache_unlabeled", type=int, default=None)
    return parser


if __name__ == "__main__":
    args = build_arg_parser().parse_args()
    train_pipeline(args)
