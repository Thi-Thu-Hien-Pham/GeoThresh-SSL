from typing import Dict, Optional

import numpy as np
import torch
from monai.metrics import compute_hausdorff_distance, compute_surface_dice


def compute_3d_segmentation_metrics(
    pred: torch.Tensor,
    target: torch.Tensor,
    spacing: tuple = (1.5, 1.5, 2.0),
    tolerance_mm: float = 2.0,
) -> dict:
    """
    Computes volumetric and boundary segmentation metrics for 3D scans:
    - Dice Similarity Coefficient (DSC)
    - 95th Percentile Hausdorff Distance (HD95, in mm)
    - Normalized Surface Distance (NSD / Surface Dice, in tolerance_mm)
    """
    pred_int = pred.long()
    target_int = target.long()
    max_class = max(int(pred_int.max().item()), int(target_int.max().item()), 1)

    vol_diag_mm = float(np.sqrt(sum((s * sp) ** 2 for s, sp in zip(pred.shape[2:], spacing))))

    dsc_list, hd95_list, nsd_list = [], [], []
    for c in range(1, max_class + 1):
        pred_c = (pred_int == c).float()
        target_c = (target_int == c).float()

        if pred_c.sum().item() == 0 and target_c.sum().item() == 0:
            continue

        intersection = (pred_c * target_c).sum().item()
        cardinality = pred_c.sum().item() + target_c.sum().item()
        dsc_c = (2.0 * intersection) / (cardinality + 1e-7) if cardinality > 0 else 1.0
        dsc_list.append(dsc_c)

        try:
            hd95_tensor = compute_hausdorff_distance(
                y_pred=pred_c,
                y=target_c,
                include_background=False,
                distance_metric="euclidean",
                percentile=95,
                spacing=spacing,
            )
            hd95_c = float(hd95_tensor.nanmean().item())
            if np.isnan(hd95_c) or np.isinf(hd95_c):
                hd95_c = vol_diag_mm
        except Exception:
            hd95_c = vol_diag_mm
        hd95_list.append(hd95_c)

        try:
            nsd_tensor = compute_surface_dice(
                y_pred=pred_c,
                y=target_c,
                class_thresholds=[tolerance_mm],
                spacing=spacing,
            )
            nsd_c = float(nsd_tensor.nanmean().item())
            if np.isnan(nsd_c):
                nsd_c = 0.0
        except Exception:
            nsd_c = 0.0
        nsd_list.append(nsd_c)

    dsc = float(np.mean(dsc_list)) if dsc_list else 1.0
    hd95 = float(np.mean(hd95_list)) if hd95_list else 0.0
    nsd = float(np.mean(nsd_list)) if nsd_list else 1.0

    return {
        "dsc": dsc,
        "hd95_mm": hd95,
        "nsd_2mm": nsd,
    }


def compute_per_class_dsc(
    pred: torch.Tensor,
    target: torch.Tensor,
    num_classes: int,
) -> Dict[str, Optional[float]]:
    """
    Computes foreground per-class Dice Similarity Coefficient (classes 1..num_classes-1).
    Returns None for classes absent from both prediction and ground truth.
    """
    pred_int = pred.long()
    target_int = target.long()
    out: Dict[str, Optional[float]] = {}
    for c in range(1, num_classes):
        p_c = (pred_int == c).float()
        t_c = (target_int == c).float()
        p_sum = float(p_c.sum().item())
        t_sum = float(t_c.sum().item())
        if p_sum == 0.0 and t_sum == 0.0:
            out[f"class_{c}"] = None
        else:
            inter = float((p_c * t_c).sum().item())
            out[f"class_{c}"] = float((2.0 * inter) / (p_sum + t_sum + 1e-7))
    return out
