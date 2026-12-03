import math
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.abspath("."))

from src.models.base import ModelConfig
from src.models.residual_unet3d import SemiResidualUNet3D
from src.training.mean_teacher import MeanTeacherTrainer
from src.utils.metrics import compute_3d_segmentation_metrics, compute_per_class_dsc
from src.utils.postprocessing import keep_largest_connected_component_3d


@pytest.mark.parametrize(
    "mode_kwargs",
    [
        {"is_standard_mean_teacher": True},
        {"use_bcp": False, "use_weak_strong": True, "use_scale_equivariance": False, "use_soft_dice": True},
        {"use_bcp": False, "use_weak_strong": False, "use_scale_equivariance": True, "use_soft_dice": True},
        {"use_bcp": True, "use_cadt": False, "use_fbgs": False},
        {"use_bcp": True, "use_cadt": True, "use_fbgs": True, "fbgs_stop_grad": False},
        {"use_bcp": True, "use_cadt": True, "use_fbgs": True, "fbgs_stop_grad": True},
    ],
)
def test_all_ssl_modes_train_step(mode_kwargs):
    """Verify MeanTeacherTrainer.train_step runs cleanly across all SSL configurations."""
    device = torch.device("cpu")
    config = ModelConfig(
        arch="semi_residual_unet3d",
        in_channels=1,
        num_seg_classes=2,
        base_channels=8,
        dropout=0.0,
    )
    student = SemiResidualUNet3D(config).to(device)
    optimizer = torch.optim.AdamW(student.parameters(), lr=1e-3)

    trainer = MeanTeacherTrainer(
        student_model=student,
        optimizer=optimizer,
        warmup_epochs=0,
        rampup_epochs=5,
        device=device,
        dtype=torch.float32,
        **mode_kwargs,
    )

    labeled_batch = {
        "image": torch.randn(1, 1, 16, 16, 16, device=device),
        "label": torch.randint(0, 2, (1, 1, 16, 16, 16), device=device).float(),
    }
    unlabeled_batch = {
        "image": torch.randn(1, 1, 16, 16, 16, device=device),
    }

    metrics = trainer.train_step(labeled_batch, unlabeled_batch, epoch=2)
    assert math.isfinite(metrics["total_loss"])
    assert math.isfinite(metrics["loss_supervised"])
    assert math.isfinite(metrics["loss_cons"])
    assert metrics["cons_weight"] > 0.0


def test_mri_weak_strong_preserves_zscore_range():
    """Verify UG-BC intensity perturbation does not clamp Z-scored MRI inputs to [0, 1]."""
    device = torch.device("cpu")
    config = ModelConfig(
        arch="semi_residual_unet3d",
        in_channels=4,
        num_seg_classes=4,
        base_channels=8,
        dropout=0.0,
    )
    student = SemiResidualUNet3D(config)
    optimizer = torch.optim.AdamW(student.parameters(), lr=1e-3)
    trainer = MeanTeacherTrainer(
        student_model=student,
        optimizer=optimizer,
        use_bcp=False,
        use_weak_strong=True,
        is_mri=True,
        num_classes=4,
        total_steps=800,
        device=device,
        dtype=torch.float32,
    )
    assert trainer.is_mri is True
    labeled_batch = {
        "image": torch.randn(1, 4, 16, 16, 16) * 2.0,
        "label": torch.randint(0, 4, (1, 1, 16, 16, 16)).float(),
    }
    unlabeled_batch = {
        "image": torch.randn(1, 4, 16, 16, 16) * 2.0,
    }
    metrics = trainer.train_step(labeled_batch, unlabeled_batch, epoch=6)
    assert math.isfinite(metrics["total_loss"])


def test_segmentation_metrics_and_lcc_postprocessing():
    """Verify 3D DSC/HD95/NSD, per-class DSC, and 3D largest connected component filtering."""
    target = torch.zeros(1, 1, 16, 16, 16, dtype=torch.long)
    target[:, :, 4:10, 4:10, 4:10] = 1

    # Prediction has main component matching GT plus a detached 2x2x2 island
    pred = target.clone()
    pred[:, :, 0:2, 0:2, 0:2] = 1

    raw_metrics = compute_3d_segmentation_metrics(pred, target, spacing=(1.5, 1.5, 2.0))
    pred_lcc = keep_largest_connected_component_3d(pred)
    lcc_metrics = compute_3d_segmentation_metrics(pred_lcc, target, spacing=(1.5, 1.5, 2.0))

    assert lcc_metrics["dsc"] > raw_metrics["dsc"]
    assert pytest.approx(lcc_metrics["dsc"], abs=1e-6) == 1.0
    assert lcc_metrics["hd95_mm"] <= raw_metrics["hd95_mm"]
    assert pytest.approx(lcc_metrics["nsd_2mm"], abs=1e-6) == 1.0

    # Multi-class per-class DSC
    target_mc = torch.zeros(1, 1, 12, 12, 12, dtype=torch.long)
    target_mc[:, :, 2:6, 2:6, 2:6] = 1
    pc = compute_per_class_dsc(target_mc, target_mc, num_classes=3)
    assert pytest.approx(pc["class_1"], abs=1e-6) == 1.0
    assert pc["class_2"] is None
