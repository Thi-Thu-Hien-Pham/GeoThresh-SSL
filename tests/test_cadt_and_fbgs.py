import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.abspath("."))

from src.losses.geometric_losses import (
    ClassSemanticPrototypeDistillationLoss,
    FarBackgroundSuppressionLoss,
)
from src.models.base import ModelConfig
from src.models.residual_unet3d import SemiResidualUNet3D
from src.modules.dynamic_threshold import ClassAwareDynamicThresholding
from src.training.mean_teacher import MeanTeacherTrainer


def test_cadt_adaptive_behavior():
    """Verify CADT calibration and class-specific confidence mask generation."""
    cadt = ClassAwareDynamicThresholding(
        num_classes=2, initial_threshold=0.75, tau_min=0.60, tau_max=0.92
    )
    t_logits = torch.randn(2, 2, 16, 16, 16)
    gt = torch.zeros(2, 1, 16, 16, 16, dtype=torch.long)
    gt[:, :, 4:12, 4:12, 4:12] = 1

    cadt.calibrate_from_labeled(t_logits, gt)

    assert cadt.thresholds[0].item() >= 0.60
    assert cadt.thresholds[1].item() <= 0.92

    u_probs = F.softmax(torch.randn(2, 2, 16, 16, 16), dim=1)
    pseudo_labels, conf_mask = cadt.get_class_mask(u_probs)

    assert pseudo_labels.shape == (2, 1, 16, 16, 16)
    assert conf_mask.shape == (2, 1, 16, 16, 16)
    assert ((conf_mask == 0) | (conf_mask == 1)).all()


def test_fbgs_penalizes_distant_false_positives():
    """Verify FBGS returns near-zero loss on compact foregrounds and penalizes distant activations."""
    fbgs = FarBackgroundSuppressionLoss(margin_ratio=2.0, min_fg_voxels=10)

    probs_clean = torch.zeros(1, 2, 32, 32, 32)
    probs_clean[0, 0] = 1.0
    probs_clean[0, 1, 14:18, 14:18, 14:18] = 1.0
    probs_clean[0, 0, 14:18, 14:18, 14:18] = 0.0

    loss_clean = fbgs(probs_clean)
    assert loss_clean.item() < 1e-4

    probs_noisy = probs_clean.clone()
    probs_noisy[0, 1, 0:3, 0:3, 0:3] = 0.95
    probs_noisy[0, 0, 0:3, 0:3, 0:3] = 0.05

    loss_noisy = fbgs(probs_noisy)
    assert loss_noisy.item() > loss_clean.item()


def test_fbgs_stop_gradient_backward_pass():
    """Verify FarBackgroundSuppressionLoss(stop_gradient=True) yields finite loss and gradients."""
    fbgs_sg = FarBackgroundSuppressionLoss(margin_ratio=2.0, min_fg_voxels=10, stop_gradient=True)
    logits = torch.randn(1, 2, 24, 24, 24, requires_grad=True)
    probs = F.softmax(logits, dim=1)

    loss = fbgs_sg(probs)
    assert torch.isfinite(loss)
    loss.backward()
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()


def test_cspd_prototype_update_and_loss():
    """Verify ClassSemanticPrototypeDistillationLoss prototype tracking and alignment loss."""
    cspd = ClassSemanticPrototypeDistillationLoss(num_classes=2, feat_dim=8)
    features = torch.randn(1, 8, 8, 8, 8, requires_grad=True)
    labels = torch.zeros(1, 1, 8, 8, 8, dtype=torch.long)
    labels[:, :, 2:6, 2:6, 2:6] = 1

    cspd.update_prototypes(features.detach(), labels)
    assert cspd.initialized.all()

    loss = cspd(features, labels)
    assert torch.isfinite(loss)
    loss.backward()
    assert features.grad is not None


def test_mean_teacher_step_with_cadt_and_fbgs():
    """Verify MeanTeacherTrainer with CADT + FBGS executes cleanly on synthetic 3D volumes."""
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
        alpha_min=0.980,
        alpha_max=0.992,
        total_steps=100,
        use_bcp=True,
        use_cadt=True,
        use_fbgs=True,
        fbgs_weight=0.3,
        fbgs_stop_grad=True,
        num_classes=2,
        device=device,
        dtype=torch.float32,
    )

    labeled_batch = {
        "image": torch.randn(2, 1, 16, 16, 16, device=device),
        "label": torch.randint(0, 2, (2, 1, 16, 16, 16), device=device).float(),
    }
    unlabeled_batch = {
        "image": torch.randn(2, 1, 16, 16, 16, device=device),
    }

    metrics = trainer.train_step(labeled_batch, unlabeled_batch, epoch=10)
    assert not torch.isnan(torch.tensor(metrics["total_loss"]))
    assert not torch.isinf(torch.tensor(metrics["total_loss"]))
    assert metrics["total_loss"] > 0.0
