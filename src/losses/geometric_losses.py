import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class FarBackgroundSuppressionLoss(nn.Module):
    """
    Geometric Far-Background False-Positive Suppression Loss (FBGS).

    Penalizes spurious foreground activations located far beyond the expected anatomical extent
    of the target organ, reducing runaway 95th-percentile Hausdorff Distance (HD95)
    in semi-supervised 3D volumetric medical segmentation.
    """

    def __init__(
        self,
        margin_ratio: float = 2.5,
        min_fg_voxels: int = 20,
        reduction: str = "mean",
        stop_gradient: bool = False,
    ):
        super().__init__()
        self.margin_ratio = margin_ratio
        self.min_fg_voxels = min_fg_voxels
        self.reduction = reduction
        self.stop_gradient = stop_gradient

    def forward(
        self,
        probs: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            probs: Predicted probabilities (B, C, D, H, W) or (B, C, H, W).
                   If C > 1, operates on foreground classes (c >= 1).
        """
        if probs.ndim == 5:
            B, C, D, H, W = probs.shape
            dims = 3
        elif probs.ndim == 4:
            B, C, H, W = probs.shape
            D = 1
            dims = 2
        else:
            raise ValueError(f"Expected 4D or 5D probs, got shape {probs.shape}")

        if C > 1:
            fg_probs = torch.sum(probs[:, 1:], dim=1, keepdim=True)
        else:
            fg_probs = probs

        device = probs.device
        if dims == 3:
            gz, gy, gx = torch.meshgrid(
                torch.arange(D, device=device, dtype=torch.float32),
                torch.arange(H, device=device, dtype=torch.float32),
                torch.arange(W, device=device, dtype=torch.float32),
                indexing="ij",
            )
            coords = torch.stack([gz, gy, gx], dim=0).unsqueeze(0)
            diag = math.sqrt(D**2 + H**2 + W**2)
        else:
            gy, gx = torch.meshgrid(
                torch.arange(H, device=device, dtype=torch.float32),
                torch.arange(W, device=device, dtype=torch.float32),
                indexing="ij",
            )
            coords = torch.stack([gy, gx], dim=0).unsqueeze(0)
            diag = math.sqrt(H**2 + W**2)

        losses = []
        for b in range(B):
            p_b = fg_probs[b]
            fg_mass = p_b.sum()
            if fg_mass < self.min_fg_voxels:
                continue

            reduce_dims = tuple(range(1, p_b.ndim))
            weighted_coords = (coords[0] * p_b).sum(dim=reduce_dims)
            center = weighted_coords / (fg_mass + 1e-6)

            if dims == 3:
                r_eff = (3.0 * fg_mass / (4.0 * math.pi + 1e-6)) ** (1.0 / 3.0)
                if self.stop_gradient:
                    center = center.detach()
                    r_eff = r_eff.detach()
                dist = torch.sqrt(
                    (gz - center[0]) ** 2
                    + (gy - center[1]) ** 2
                    + (gx - center[2]) ** 2
                    + 1e-6
                ).unsqueeze(0)
            else:
                r_eff = torch.sqrt(fg_mass / (math.pi + 1e-6))
                if self.stop_gradient:
                    center = center.detach()
                    r_eff = r_eff.detach()
                dist = torch.sqrt(
                    (gy - center[0]) ** 2
                    + (gx - center[1]) ** 2
                    + 1e-6
                ).unsqueeze(0)

            r_margin = self.margin_ratio * r_eff
            norm_far = torch.clamp((dist - r_margin) / (diag + 1e-6), min=0.0)
            w_far = norm_far ** 2

            loss_b = (w_far * p_b).sum() / (w_far.sum() + 1e-6)
            losses.append(loss_b)

        if len(losses) == 0:
            return torch.tensor(0.0, device=device, requires_grad=True)

        return torch.stack(losses).mean() if self.reduction == "mean" else torch.stack(losses).sum()


class ClassSemanticPrototypeDistillationLoss(nn.Module):
    """
    Class Semantic Prototype Distillation (CSPD) Loss.

    Transfers class-level semantic representations from verified labeled data and high-confidence
    pseudo-labels to student feature representations via online class prototype alignment.
    """

    def __init__(
        self,
        num_classes: int = 2,
        feat_dim: int = 24,
        momentum: float = 0.95,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.feat_dim = feat_dim
        self.momentum = momentum
        self.eps = eps
        self.register_buffer("prototypes", torch.zeros(num_classes, feat_dim))
        self.register_buffer("initialized", torch.zeros(num_classes, dtype=torch.bool))

    def update_prototypes(
        self,
        features: torch.Tensor,
        labels: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> None:
        with torch.no_grad():
            feat_flat = features.transpose(1, -1).reshape(-1, self.feat_dim)
            labels_flat = labels.reshape(-1).long()

            if mask is not None:
                mask_flat = mask.reshape(-1) > 0.5
                if mask_flat.sum() == 0:
                    return
                feat_flat = feat_flat[mask_flat]
                labels_flat = labels_flat[mask_flat]

            for c in range(self.num_classes):
                c_mask = labels_flat == c
                if c_mask.sum() > 0:
                    c_proto = feat_flat[c_mask].mean(dim=0)
                    c_proto = F.normalize(c_proto, dim=0, eps=self.eps)
                    if not self.initialized[c]:
                        self.prototypes[c] = c_proto
                        self.initialized[c] = True
                    else:
                        updated = self.momentum * self.prototypes[c] + (1.0 - self.momentum) * c_proto
                        self.prototypes[c] = F.normalize(updated, dim=0, eps=self.eps)

    def forward(
        self,
        student_features: torch.Tensor,
        class_assignments: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        feat_flat = student_features.transpose(1, -1).reshape(-1, self.feat_dim)
        labels_flat = class_assignments.reshape(-1).long()

        if mask is not None:
            valid = mask.reshape(-1) > 0.5
            if valid.sum() == 0:
                return torch.tensor(0.0, device=student_features.device, requires_grad=True)
            feat_flat = feat_flat[valid]
            labels_flat = labels_flat[valid]

        losses = []
        for c in range(self.num_classes):
            if not self.initialized[c]:
                continue
            c_mask = labels_flat == c
            if c_mask.sum() == 0:
                continue

            c_feat = feat_flat[c_mask].mean(dim=0)
            c_feat = F.normalize(c_feat, dim=0, eps=self.eps)
            proto = self.prototypes[c]
            cos_sim = torch.dot(c_feat, proto)
            losses.append(1.0 - cos_sim)

        if len(losses) == 0:
            return torch.tensor(0.0, device=student_features.device, requires_grad=True)

        return torch.stack(losses).mean()
