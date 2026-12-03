import argparse
import json
import os
import sys
from typing import Optional

import numpy as np
import torch
from monai.data import DataLoader, Dataset
from monai.inferers import sliding_window_inference

sys.path.insert(0, os.path.abspath("."))

from src.data.semi_supervised_loader import split_dataset
from src.data.transforms import get_mri_preprocessing_transforms, get_preprocessing_transforms
from src.models.base import ModelConfig
from src.models.residual_unet3d import SemiResidualUNet3D
from src.utils.metrics import compute_3d_segmentation_metrics, compute_per_class_dsc
from src.utils.postprocessing import keep_largest_connected_component_3d


def evaluate_checkpoint(
    checkpoint_path: str,
    data_dir: str = "./data/Task09_Spleen",
    patch_size: tuple = (96, 96, 96),
    base_channels: int = 24,
    device_str: str = "cuda",
    seed: int = 42,
    val_seed: int = 42,
    max_val_cases: Optional[int] = None,
    apply_lcc: bool = False,
    overlap: float = 0.5,
    sw_batch_size: int = 2,
    output_json: Optional[str] = None,
):
    device = torch.device(device_str if (device_str == "cuda" and torch.cuda.is_available()) else "cpu")
    dtype = (
        torch.bfloat16
        if (device.type == "cuda" and torch.cuda.is_bf16_supported())
        else (torch.float16 if device.type == "cuda" else torch.float32)
    )
    use_amp = (device.type == "cuda") and (dtype in (torch.float16, torch.bfloat16))

    print(f"=== Evaluating Checkpoint: {checkpoint_path} ===", flush=True)
    print(
        f"Device: {device} | apply_lcc={apply_lcc} | max_val_cases={max_val_cases}",
        flush=True,
    )

    _, _, val_files = split_dataset(
        data_dir=data_dir,
        labeled_ratio=0.1,
        val_ratio=0.2,
        seed=seed,
        val_seed=val_seed,
    )
    val_subset = val_files[:max_val_cases] if max_val_cases is not None else val_files
    print(f"Validation cases: {len(val_subset)} (from total {len(val_files)})", flush=True)

    dataset_json = os.path.join(data_dir, "dataset.json")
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

    prep_tf = get_mri_preprocessing_transforms() if is_mri else get_preprocessing_transforms()
    val_ds = Dataset(data=val_subset, transform=prep_tf)
    val_loader = DataLoader(val_ds, batch_size=1, num_workers=0)

    state_dict = torch.load(checkpoint_path, map_location=device, weights_only=True)
    if "seg_head.weight" in state_dict:
        ckpt_classes = state_dict["seg_head.weight"].shape[0]
        if ckpt_classes != num_classes:
            print(
                f"Warning: dataset has {num_classes} classes but checkpoint has {ckpt_classes} classes. "
                f"Overriding to {ckpt_classes}."
            )
            num_classes = ckpt_classes

    config = ModelConfig(
        arch="semi_residual_unet3d",
        in_channels=in_channels,
        num_seg_classes=num_classes,
        base_channels=base_channels,
        dropout=0.0,
    )
    model = SemiResidualUNet3D(config).to(device)
    model.load_state_dict(state_dict)
    model.eval()

    def model_inferer(x):
        return model(x).seg_logits

    dice_scores = []
    hd95_scores = []
    nsd_scores = []
    per_class_scores = {f"class_{c}": [] for c in range(1, num_classes)}

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    spacing = (1.0, 1.0, 1.0) if is_mri else (1.5, 1.5, 2.0)
    with torch.no_grad():
        with torch.amp.autocast(device_type=device.type, dtype=dtype, enabled=use_amp):
            for i, batch in enumerate(val_loader):
                val_img = batch["image"].to(device)
                val_lbl = batch["label"].to(device)

                val_logits = sliding_window_inference(
                    inputs=val_img,
                    roi_size=patch_size,
                    sw_batch_size=sw_batch_size,
                    predictor=model_inferer,
                    overlap=overlap,
                    mode="gaussian",
                )
                val_preds = torch.argmax(val_logits, dim=1, keepdim=True)
                if apply_lcc:
                    val_preds = keep_largest_connected_component_3d(val_preds)

                metrics = compute_3d_segmentation_metrics(
                    pred=val_preds,
                    target=val_lbl,
                    spacing=spacing,
                    tolerance_mm=2.0,
                )
                dice_scores.append(metrics["dsc"])
                hd95_scores.append(metrics["hd95_mm"])
                nsd_scores.append(metrics["nsd_2mm"])

                if num_classes > 2:
                    pc = compute_per_class_dsc(val_preds, val_lbl, num_classes)
                    for ck, cv in pc.items():
                        if cv is not None:
                            per_class_scores[ck].append(cv)

                print(
                    f"Case [{i + 1:02d}/{len(val_loader):02d}] - "
                    f"DSC: {metrics['dsc']:.4f} | HD95: {metrics['hd95_mm']:.2f} mm | "
                    f"NSD: {metrics['nsd_2mm']:.4f}",
                    flush=True,
                )

    mean_dsc = float(np.mean(dice_scores))
    std_dsc = float(np.std(dice_scores))
    mean_hd95 = float(np.mean(hd95_scores))
    std_hd95 = float(np.std(hd95_scores))
    mean_nsd = float(np.mean(nsd_scores))
    std_nsd = float(np.std(nsd_scores))
    peak_vram = (
        torch.cuda.max_memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0
    )

    print("\n=== Validation Results Summary ===", flush=True)
    print(f"Mean Dice (DSC):       {mean_dsc:.4f} \u00b1 {std_dsc:.4f}", flush=True)
    print(f"Mean HD95 (mm):        {mean_hd95:.2f} \u00b1 {std_hd95:.2f} mm", flush=True)
    print(f"Mean Surface Dice/NSD: {mean_nsd:.4f} \u00b1 {std_nsd:.4f}", flush=True)
    if num_classes > 2:
        for ck, vals in per_class_scores.items():
            if vals:
                print(
                    f"  {ck} DSC:          {float(np.mean(vals)):.4f} \u00b1 {float(np.std(vals)):.4f} (n={len(vals)})",
                    flush=True,
                )
    print(f"Inference Peak VRAM:   {peak_vram:.2f} GB", flush=True)

    result = {
        "dsc_mean": mean_dsc,
        "dsc_std": std_dsc,
        "hd95_mean": mean_hd95,
        "hd95_std": std_hd95,
        "nsd_mean": mean_nsd,
        "nsd_std": std_nsd,
        "case_dice": [float(x) for x in dice_scores],
        "case_hd95": [float(x) for x in hd95_scores],
        "case_nsd": [float(x) for x in nsd_scores],
        "peak_vram_gb": float(peak_vram),
    }
    if num_classes > 2:
        result["per_class_dsc"] = {
            ck: {
                "mean": float(np.mean(vals)) if vals else None,
                "std": float(np.std(vals)) if vals else None,
                "n": len(vals),
            }
            for ck, vals in per_class_scores.items()
        }

    if output_json:
        out_dir = os.path.dirname(os.path.abspath(output_json))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(output_json, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
        print(f"Saved evaluation results to {output_json}", flush=True)

    return result


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate a trained 3D segmentation checkpoint via sliding-window inference."
    )
    parser.add_argument("--checkpoint", type=str, default="./checkpoints/best_model.pt")
    parser.add_argument(
        "--data_dir", "--dataset", type=str, default="./data/Task09_Spleen", dest="data_dir"
    )
    parser.add_argument("--patch_size", type=int, nargs=3, default=[96, 96, 96])
    parser.add_argument("--base_channels", type=int, default=24)
    parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val_seed", type=int, default=42)
    parser.add_argument("--max_val_cases", type=int, default=None)
    parser.add_argument("--apply_lcc", action="store_true", default=False)
    parser.add_argument("--overlap", type=float, default=0.5)
    parser.add_argument("--sw_batch_size", type=int, default=2)
    parser.add_argument("--output_json", type=str, default=None)
    return parser


if __name__ == "__main__":
    args = build_arg_parser().parse_args()
    evaluate_checkpoint(
        checkpoint_path=args.checkpoint,
        data_dir=args.data_dir,
        patch_size=tuple(args.patch_size),
        base_channels=args.base_channels,
        device_str=args.device,
        seed=args.seed,
        val_seed=args.val_seed,
        max_val_cases=args.max_val_cases,
        apply_lcc=args.apply_lcc,
        overlap=args.overlap,
        sw_batch_size=args.sw_batch_size,
        output_json=args.output_json,
    )
