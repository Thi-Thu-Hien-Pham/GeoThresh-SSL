import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.losses.geometric_losses import (
    ClassSemanticPrototypeDistillationLoss,
    FarBackgroundSuppressionLoss,
)
from src.modules.dynamic_threshold import ClassAwareDynamicThresholding


class DiceLoss3D(nn.Module):
    """
    Multiclass / Binary Soft Dice Loss with smooth factor.
    """

    def __init__(self, smooth: float = 1e-5):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        num_classes = logits.shape[1]
        probs = F.softmax(logits, dim=1)

        if targets.dim() == 5 and targets.shape[1] == 1:
            targets = targets.squeeze(1)

        targets_one_hot = F.one_hot(targets.long(), num_classes=num_classes)
        targets_one_hot = targets_one_hot.permute(0, 4, 1, 2, 3).float()

        dims = (0, 2, 3, 4)
        intersection = torch.sum(probs * targets_one_hot, dim=dims)
        cardinality = torch.sum(probs + targets_one_hot, dim=dims)

        dice_score = (2.0 * intersection + self.smooth) / (cardinality + self.smooth)
        if num_classes > 1:
            loss = 1.0 - dice_score[1:].mean()
        else:
            loss = 1.0 - dice_score.mean()
        return loss


def extract_3d_edges(labels: torch.Tensor) -> torch.Tensor:
    """
    Extracts 3D boundary voxels from discrete label maps using morphological gradient.
    """
    kernel_size = 3
    padding = 1
    labels_float = labels.float()
    dilated = F.max_pool3d(labels_float, kernel_size=kernel_size, stride=1, padding=padding)
    eroded = -F.max_pool3d(-labels_float, kernel_size=kernel_size, stride=1, padding=padding)
    boundary = (dilated - eroded) > 0
    return boundary.float()


def generate_bcp_mask(
    shape: Tuple[int, ...],
    min_ratio: float = 0.3,
    max_ratio: float = 0.7,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """
    Generates a 3D binary cuboid mask for Bidirectional Copy-Paste (BCP).
    Selects a random spatial bounding sub-volume across depth, height, and width to copy-paste
    between labeled and unlabeled scans.
    """
    B, C, D, H, W = shape
    mask = torch.zeros((B, 1, D, H, W), dtype=torch.float32, device=device)
    for b in range(B):
        rd = max(4, int(torch.empty(1).uniform_(min_ratio * D, max_ratio * D).item()))
        rh = max(4, int(torch.empty(1).uniform_(min_ratio * H, max_ratio * H).item()))
        rw = max(4, int(torch.empty(1).uniform_(min_ratio * W, max_ratio * W).item()))
        zd = torch.randint(0, max(1, D - rd), (1,), device=device).item()
        zh = torch.randint(0, max(1, H - rh), (1,), device=device).item()
        zw = torch.randint(0, max(1, W - rw), (1,), device=device).item()
        mask[b, :, zd:zd + rd, zh:zh + rh, zw:zw + rw] = 1.0
    return mask


def generate_3d_block_mask(
    shape: Tuple[int, ...],
    mask_ratio: float = 0.25,
    num_blocks: int = 3,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """
    Generates a 3D binary cuboid mask for Masked Volumetric Consistency (MVC).
    Returns tensor of shape `shape` with 1.0 for masked voxels and 0.0 for visible voxels.
    """
    B, C, D, H, W = shape
    mask = torch.zeros(shape, dtype=torch.float32, device=device)
    vol = D * H * W
    target_voxels = int(vol * mask_ratio)
    voxels_per_block = max(1, target_voxels // num_blocks)
    block_len = max(2, int(round(voxels_per_block ** (1 / 3))))

    for b in range(B):
        for _ in range(num_blocks):
            sd = max(2, min(D // 2, block_len))
            sh = max(2, min(H // 2, block_len))
            sw = max(2, min(W // 2, block_len))
            z = torch.randint(0, max(1, D - sd), (1,), device=device).item()
            y = torch.randint(0, max(1, H - sh), (1,), device=device).item()
            x = torch.randint(0, max(1, W - sw), (1,), device=device).item()
            mask[b, :, z:z + sd, y:y + sh, x:x + sw] = 1.0

    return mask


class SoftDiceConsistencyLoss(nn.Module):
    """
    Foreground-Balanced Soft Dice Consistency Loss for Semi-Supervised 3D Medical Segmentation.
    """

    def __init__(self, smooth: float = 1e-5):
        super().__init__()
        self.smooth = smooth

    def forward(
        self,
        student_probs: torch.Tensor,
        teacher_probs: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if mask is not None:
            student_probs = student_probs * mask
            teacher_probs = teacher_probs * mask

        dims = (0, 2, 3, 4) if student_probs.ndim == 5 else (0, 2, 3)
        intersection = torch.sum(student_probs * teacher_probs, dim=dims)
        cardinality = torch.sum(student_probs ** 2 + teacher_probs ** 2, dim=dims)

        dice = (2.0 * intersection + self.smooth) / (cardinality + self.smooth)
        if dice.shape[0] > 1:
            return 1.0 - dice[1:].mean()
        return 1.0 - dice.mean()


class UncertaintyGuidedBoundaryConsistencyLoss(nn.Module):
    """
    Uncertainty-Guided Boundary & Scale Consistency Loss for Semi-Supervised 3D Medical Segmentation.

    Combines:
    1. Epistemic Uncertainty Gating via normalized teacher entropy.
    2. Boundary-Prior Weighting along morphological edges.
    3. Foreground-Balanced Soft Dice Consistency.
    4. Multi-Scale Auxiliary Consistency between student auxiliary heads and teacher predictions.
    """

    def __init__(
        self,
        entropy_threshold: float = 0.5,
        boundary_weight: float = 2.0,
        use_kl: bool = False,
        teacher_temperature: float = 1.0,
        use_centering: bool = False,
        center_momentum: float = 0.9,
        scale_consistency_weight: float = 0.5,
        use_soft_dice: bool = True,
        dice_consistency_weight: float = 1.0,
    ):
        super().__init__()
        self.entropy_threshold = entropy_threshold
        self.boundary_weight = boundary_weight
        self.use_kl = use_kl
        self.teacher_temperature = teacher_temperature
        self.use_centering = use_centering
        self.center_momentum = center_momentum
        self.scale_consistency_weight = scale_consistency_weight
        self.use_soft_dice = use_soft_dice
        self.dice_consistency_weight = dice_consistency_weight
        self.soft_dice_fn = SoftDiceConsistencyLoss()

        self.register_buffer("center", None)

    def _update_center(self, teacher_logits: torch.Tensor) -> None:
        with torch.no_grad():
            batch_center = teacher_logits.mean(dim=(0, 2, 3, 4), keepdim=True)
            if self.center is None:
                self.center = batch_center.clone()
            else:
                self.center = (
                    self.center * self.center_momentum
                    + batch_center * (1.0 - self.center_momentum)
                )

    def forward(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        student_aux_logits: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.use_centering:
            self._update_center(teacher_logits)
            centered_teacher_logits = teacher_logits - self.center
        else:
            centered_teacher_logits = teacher_logits

        temp = max(0.1, self.teacher_temperature)
        teacher_probs = F.softmax(centered_teacher_logits / temp, dim=1)
        student_probs = F.softmax(student_logits, dim=1)

        eps = 1e-7
        num_classes = teacher_probs.shape[1]
        max_entropy = math.log(max(2, num_classes))
        entropy = -torch.sum(teacher_probs * torch.log(teacher_probs + eps), dim=1, keepdim=True)
        norm_entropy = entropy / max_entropy
        interior_conf_mask = (norm_entropy < self.entropy_threshold).float()

        pseudo_labels = torch.argmax(teacher_probs, dim=1, keepdim=True)
        boundary_map = extract_3d_edges(pseudo_labels)

        effective_mask = interior_conf_mask * (1.0 - boundary_map) + self.boundary_weight * boundary_map
        soft_dice_mask = torch.clamp(interior_conf_mask + boundary_map, max=1.0)

        if self.use_kl:
            kl = F.kl_div(
                F.log_softmax(student_logits, dim=1),
                teacher_probs,
                reduction="none",
            )
            weighted_diff = effective_mask * kl.sum(dim=1, keepdim=True)
        else:
            diff = torch.sum((student_probs - teacher_probs) ** 2, dim=1, keepdim=True)
            weighted_diff = effective_mask * diff

        primary_loss = torch.sum(weighted_diff) / (torch.sum(effective_mask) + eps)
        total_loss = primary_loss

        if self.use_soft_dice and self.dice_consistency_weight > 0:
            soft_dice = self.soft_dice_fn(student_probs, teacher_probs, mask=soft_dice_mask)
            total_loss = total_loss + self.dice_consistency_weight * soft_dice

        if student_aux_logits is not None and self.scale_consistency_weight > 0:
            student_aux_probs = F.softmax(student_aux_logits, dim=1)
            aux_diff = torch.sum((student_aux_probs - teacher_probs) ** 2, dim=1, keepdim=True)
            scale_loss = torch.sum(effective_mask * aux_diff) / (torch.sum(effective_mask) + eps)
            if self.use_soft_dice:
                aux_soft_dice = self.soft_dice_fn(
                    student_aux_probs, teacher_probs, mask=soft_dice_mask
                )
                scale_loss = scale_loss + aux_soft_dice
            total_loss = total_loss + self.scale_consistency_weight * scale_loss

        return total_loss
