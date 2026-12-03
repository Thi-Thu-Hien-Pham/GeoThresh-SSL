import math
import os
import sys

import pytest
import torch
import torch.nn as nn

sys.path.insert(0, os.path.abspath("."))

from src.models.base import ModelConfig
from src.models.residual_unet3d import SemiResidualUNet3D
from src.training.mean_teacher import MeanTeacherTrainer


class DummyModuleWithBuffers(nn.Module):
    """Simple model containing both learnable parameters and registered buffers."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv3d(1, 4, kernel_size=3, padding=1)
        self.register_buffer("running_stat", torch.zeros(4, dtype=torch.float32))
        self.register_buffer("step_counter", torch.tensor(0, dtype=torch.long))

    def forward(self, x):
        return x


def test_ema_schedule_bounds_and_continuity_2000_steps():
    """
    Verifies that over a 2,000-step training trajectory (100 epochs * 20 iters):
    1. Alpha starts at 0.980 and smoothly reaches 0.992 at step 2000.
    2. Alpha strictly stays in [0.980, 0.995] at every step.
    3. There are NO step discontinuities (max step diff < 1e-4).
    """
    config = ModelConfig(arch="semi_residual_unet3d", in_channels=1, num_seg_classes=2, base_channels=8)
    student = SemiResidualUNet3D(config)
    optimizer = torch.optim.AdamW(student.parameters(), lr=1e-3)

    total_steps = 2000
    trainer = MeanTeacherTrainer(
        student_model=student,
        optimizer=optimizer,
        alpha_min=0.980,
        alpha_max=0.992,
        alpha_clamp_max=0.995,
        total_steps=total_steps,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )

    alphas = [trainer.update_teacher_weights() for _ in range(total_steps)]

    assert min(alphas) >= 0.980
    assert max(alphas) <= 0.995
    assert pytest.approx(alphas[0], abs=1e-5) == 0.980
    assert pytest.approx(alphas[-1], abs=1e-5) == 0.992

    step_diffs = [abs(alphas[i] - alphas[i - 1]) for i in range(1, len(alphas))]
    assert max(step_diffs) < 1e-4

    diff_at_step_500 = abs(alphas[500] - alphas[499])
    assert diff_at_step_500 < 1e-5
    assert alphas[500] < 0.995


def test_ema_schedule_bounds_and_continuity_3000_steps():
    """
    Verifies that over a 3,000-step training trajectory plus 500 extra steps,
    alpha remains strictly within [0.980, 0.995] without divergence.
    """
    config = ModelConfig(arch="semi_residual_unet3d", in_channels=1, num_seg_classes=2, base_channels=8)
    student = SemiResidualUNet3D(config)
    optimizer = torch.optim.AdamW(student.parameters(), lr=1e-3)

    total_steps = 3000
    trainer = MeanTeacherTrainer(
        student_model=student,
        optimizer=optimizer,
        alpha_min=0.980,
        alpha_max=0.992,
        alpha_clamp_max=0.995,
        total_steps=total_steps,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )

    alphas = [trainer.update_teacher_weights() for _ in range(total_steps + 500)]

    assert min(alphas) >= 0.980
    assert max(alphas) <= 0.995
    assert pytest.approx(alphas[0], abs=1e-5) == 0.980
    assert pytest.approx(alphas[2999], abs=1e-5) == 0.992
    assert alphas[3400] <= 0.995


def test_physical_memory_horizon_bounded_3_to_7_epochs():
    """
    Verifies that the effective physical memory horizon (tau_epoch = 1 / (1 - alpha^K))
    remains strictly bounded between 3.0 and 7.0 epochs throughout 100-epoch training (K=20).
    """
    config = ModelConfig(arch="semi_residual_unet3d", in_channels=1, num_seg_classes=2, base_channels=8)
    student = SemiResidualUNet3D(config)
    optimizer = torch.optim.AdamW(student.parameters(), lr=1e-3)

    total_steps = 2000
    K = 20
    trainer = MeanTeacherTrainer(
        student_model=student,
        optimizer=optimizer,
        alpha_min=0.980,
        alpha_max=0.992,
        total_steps=total_steps,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )

    horizons = []
    for _ in range(total_steps):
        trainer.update_teacher_weights()
        horizons.append(trainer.get_memory_horizon(iters_per_epoch=K))

    assert min(horizons) >= 3.0
    assert max(horizons) <= 7.0

    old_tau_epoch = 1.0 / (1.0 - (0.999 ** K))
    assert old_tau_epoch > 50.0
    assert max(horizons) < old_tau_epoch / 7.0


def test_teacher_smoothly_tracks_student_without_freezing():
    """
    Verifies that teacher parameters absorb student updates at every step without freezing.
    """
    config = ModelConfig(arch="semi_residual_unet3d", in_channels=1, num_seg_classes=2, base_channels=8)
    student = SemiResidualUNet3D(config)
    optimizer = torch.optim.AdamW(student.parameters(), lr=1e-3)

    trainer = MeanTeacherTrainer(
        student_model=student,
        optimizer=optimizer,
        alpha_min=0.980,
        alpha_max=0.992,
        total_steps=2000,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )

    s_param = next(trainer.student.parameters())
    t_param = next(trainer.teacher.parameters())
    assert torch.allclose(s_param, t_param)

    velocity = 0.01
    for step in range(1, 2001):
        with torch.no_grad():
            s_param.add_(velocity)
        prev_t = t_param.clone()
        trainer.update_teacher_weights()
        t_delta = (t_param - prev_t).abs().mean().item()
        assert t_delta > 0.0
        if step >= 1000:
            expected_min_t_delta = (1.0 - 0.992) * velocity * 0.99
            assert t_delta >= expected_min_t_delta

    lag = (s_param - t_param).abs().mean().item()
    assert 0.5 < lag < 2.0


def test_named_buffers_synchronization():
    """
    Verifies that update_teacher_weights synchronizes named_buffers() from student to teacher.
    """
    student = DummyModuleWithBuffers()
    optimizer = torch.optim.AdamW(student.parameters(), lr=1e-3)

    trainer = MeanTeacherTrainer(
        student_model=student,
        optimizer=optimizer,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )

    student.running_stat.copy_(torch.tensor([1.5, 2.5, 3.5, 4.5]))
    student.step_counter.copy_(torch.tensor(1234))

    assert not torch.allclose(trainer.teacher.running_stat, student.running_stat)
    assert trainer.teacher.step_counter.item() != student.step_counter.item()

    trainer.update_teacher_weights()

    assert torch.allclose(trainer.teacher.running_stat, student.running_stat)
    assert trainer.teacher.step_counter.item() == 1234


def test_bcp_pseudo_label_confidence_gating_dice_and_ce():
    """
    Verifies that in BCP mode, pseudo-label confidence thresholding is strictly respected
    across both CE and Dice loss calculations.
    """
    config = ModelConfig(arch="semi_residual_unet3d", in_channels=1, num_seg_classes=2, base_channels=8)
    student = SemiResidualUNet3D(config)
    optimizer = torch.optim.AdamW(student.parameters(), lr=1e-3)

    trainer = MeanTeacherTrainer(
        student_model=student,
        optimizer=optimizer,
        use_bcp=True,
        conf_threshold=0.75,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )

    B, C, D, H, W = 1, 2, 8, 8, 8
    student_logits = torch.randn(B, C, D, H, W, requires_grad=True)

    target_lbl = torch.zeros(B, 1, D, H, W, dtype=torch.long)
    target_lbl[:, :, :, :, W // 2 :] = 1

    mask = torch.zeros(B, 1, D, H, W, dtype=torch.float32)
    mask[:, :, :, :, : W // 2] = 1.0

    loss_1 = trainer.compute_dice_loss(student_logits, target_lbl, mask=mask)

    target_lbl_modified = target_lbl.clone()
    target_lbl_modified[:, :, :, :, W // 2 :] = 0
    loss_2 = trainer.compute_dice_loss(student_logits, target_lbl_modified, mask=mask)
    assert torch.allclose(loss_1, loss_2, atol=1e-6)

    target_lbl_confident_flipped = target_lbl.clone()
    target_lbl_confident_flipped[:, :, :, :, : W // 2] = 1
    loss_3 = trainer.compute_dice_loss(student_logits, target_lbl_confident_flipped, mask=mask)
    assert not torch.allclose(loss_1, loss_3)

    labeled_batch = {
        "image": torch.randn(1, 1, 16, 16, 16),
        "label": torch.randint(0, 2, (1, 1, 16, 16, 16)).float(),
    }
    unlabeled_batch = {
        "image": torch.randn(1, 1, 16, 16, 16),
    }

    metrics = trainer.train_step(labeled_batch, unlabeled_batch, epoch=1)
    assert not math.isnan(metrics["total_loss"])
    assert not math.isinf(metrics["total_loss"])
    assert metrics["total_loss"] > 0.0


def test_interface_compatibility_with_epoch_and_max_epochs():
    """
    Verifies update_teacher_weights works with epoch/max_epochs, total_steps, or no arguments.
    """
    config = ModelConfig(arch="semi_residual_unet3d", in_channels=1, num_seg_classes=2, base_channels=8)
    student = SemiResidualUNet3D(config)
    optimizer = torch.optim.AdamW(student.parameters(), lr=1e-3)

    trainer = MeanTeacherTrainer(
        student_model=student,
        optimizer=optimizer,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )

    alpha1 = trainer.update_teacher_weights(epoch=1, max_epochs=100)
    assert isinstance(alpha1, float) and 0.980 <= alpha1 <= 0.995

    alpha2 = trainer.update_teacher_weights(total_steps=1000)
    assert isinstance(alpha2, float) and 0.980 <= alpha2 <= 0.995

    alpha3 = trainer.update_teacher_weights()
    assert isinstance(alpha3, float) and 0.980 <= alpha3 <= 0.995


def test_fixed_ema_mode_behavior():
    """
    Verifies that ema_mode='fixed' follows min(1 - 1/(t+1), ema_decay) for ablation experiments.
    """
    config = ModelConfig(arch="semi_residual_unet3d", in_channels=1, num_seg_classes=2, base_channels=8)
    student = SemiResidualUNet3D(config)
    optimizer = torch.optim.AdamW(student.parameters(), lr=1e-3)

    trainer = MeanTeacherTrainer(
        student_model=student,
        optimizer=optimizer,
        ema_mode="fixed",
        ema_decay=0.999,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    alphas = [trainer.update_teacher_weights() for _ in range(1500)]
    assert pytest.approx(alphas[0], abs=1e-6) == 0.5
    assert pytest.approx(alphas[98], abs=1e-6) == 0.99
    assert pytest.approx(alphas[99], abs=1e-6) == 100.0 / 101.0
    assert pytest.approx(alphas[-1], abs=1e-6) == 0.999
