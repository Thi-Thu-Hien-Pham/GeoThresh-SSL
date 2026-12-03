import copy
import math
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.losses.boundary_consistency_loss import (
    DiceLoss3D,
    UncertaintyGuidedBoundaryConsistencyLoss,
    extract_3d_edges,
    generate_3d_block_mask,
    generate_bcp_mask,
)
from src.losses.geometric_losses import (
    ClassSemanticPrototypeDistillationLoss,
    FarBackgroundSuppressionLoss,
)
from src.modules.dynamic_threshold import ClassAwareDynamicThresholding


def get_current_consistency_weight(
    epoch: int,
    warmup_epochs: int = 10,
    rampup_length: int = 25,
    max_weight: float = 1.0,
) -> float:
    """
    Consistency weight schedule with pure supervised warmup followed by Gaussian ramp-up.
    """
    if epoch <= warmup_epochs:
        return 0.0
    active_epoch = epoch - warmup_epochs
    if active_epoch >= rampup_length:
        return max_weight
    phase = 1.0 - (active_epoch / rampup_length)
    return float(max_weight * math.exp(-5.0 * phase * phase))


class MeanTeacherTrainer:
    """
    Horizon-Calibrated Semi-Supervised 3D Medical Image Segmentation Framework.

    Supports:
    1. Horizon-Calibrated Cosine EMA Scheduling (bounded 3-7 epoch physical memory horizon).
    2. Bidirectional Copy-Paste (BCP) and MC-Net mutual consistency.
    3. Class-Aware Dynamic Thresholding (CADT) and Far-Background Geometric Suppression (FBGS).
    4. Uncertainty-Guided Boundary Consistency (UG-BC) and Scale-Equivariant Consistency (SEC).
    5. Standard Mean Teacher baseline mode.
    """

    def __init__(
        self,
        student_model: nn.Module,
        optimizer: torch.optim.Optimizer,
        ema_decay: float = 0.99,
        max_consistency_weight: float = 1.0,
        warmup_epochs: int = 5,
        rampup_epochs: int = 20,
        entropy_threshold: float = 0.85,
        boundary_weight: float = 2.0,
        teacher_temperature: float = 0.8,
        use_bcp: bool = True,
        use_centering: bool = False,
        use_mvc: bool = False,
        mask_ratio: float = 0.20,
        use_weak_strong: bool = True,
        use_scale_equivariance: bool = True,
        scale_consistency_weight: float = 0.4,
        use_soft_dice: bool = True,
        dice_consistency_weight: float = 1.0,
        is_standard_mean_teacher: bool = False,
        alpha_min: float = 0.980,
        alpha_max: float = 0.992,
        alpha_clamp_max: float = 0.995,
        ema_mode: str = "cosine",
        total_steps: Optional[int] = None,
        conf_threshold: float = 0.75,
        use_cadt: bool = False,
        use_fbgs: bool = False,
        fbgs_weight: float = 0.5,
        fbgs_stop_grad: bool = False,
        use_cspd: bool = False,
        cspd_weight: float = 0.2,
        num_classes: int = 2,
        feat_dim: int = 24,
        is_mri: bool = False,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ):
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if dtype is None:
            if device.type == "cuda" and torch.cuda.is_available():
                dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            else:
                dtype = torch.float32

        self.device = device
        self.dtype = dtype
        self.use_amp = (self.device.type == "cuda") and (self.dtype in (torch.float16, torch.bfloat16))
        self.is_mri = is_mri
        self.ema_decay = ema_decay
        self.alpha_min = alpha_min
        self.alpha_max = alpha_max
        self.alpha_clamp_max = alpha_clamp_max
        self.ema_mode = ema_mode
        self.total_steps = total_steps
        self.conf_threshold = conf_threshold
        self._global_step = 0
        self.alpha = 0.5 if ema_mode == "fixed" else alpha_min
        self.max_consistency_weight = max_consistency_weight
        self.warmup_epochs = warmup_epochs
        self.rampup_epochs = rampup_epochs

        self.use_bcp = use_bcp
        self.use_mvc = use_mvc
        self.mask_ratio = mask_ratio
        self.use_weak_strong = use_weak_strong
        self.use_scale_equivariance = use_scale_equivariance
        self.use_soft_dice = use_soft_dice
        self.dice_consistency_weight = dice_consistency_weight
        self.is_standard_mean_teacher = is_standard_mean_teacher
        self.entropy_threshold = entropy_threshold

        self.use_cadt = use_cadt
        self.use_fbgs = use_fbgs
        self.fbgs_weight = fbgs_weight
        self.fbgs_stop_grad = fbgs_stop_grad
        self.use_cspd = use_cspd
        self.cspd_weight = cspd_weight
        self.num_classes = num_classes
        self.feat_dim = feat_dim

        if use_cadt:
            self.cadt = ClassAwareDynamicThresholding(
                num_classes=num_classes,
                initial_threshold=conf_threshold,
            ).to(self.device)

        if use_fbgs:
            self.fbgs_loss = FarBackgroundSuppressionLoss(
                stop_gradient=fbgs_stop_grad
            ).to(self.device)

        if use_cspd:
            self.cspd_loss = ClassSemanticPrototypeDistillationLoss(
                num_classes=num_classes,
                feat_dim=feat_dim,
            ).to(self.device)

        # Student model
        self.student = student_model.to(self.device)
        self.optimizer = optimizer

        # Teacher model (cloned, strictly detached, no gradients)
        self.teacher = copy.deepcopy(self.student).to(self.device)
        for param in self.teacher.parameters():
            param.requires_grad = False
            param.detach_()

        # Loss functions
        self.dice_loss = DiceLoss3D().to(self.device)
        self.ce_loss = nn.CrossEntropyLoss().to(self.device)
        self.bce_edge = nn.BCEWithLogitsLoss().to(self.device)

        if is_standard_mean_teacher:
            self.consistency_loss = UncertaintyGuidedBoundaryConsistencyLoss(
                entropy_threshold=100.0,
                boundary_weight=1.0,
                teacher_temperature=1.0,
                use_centering=False,
                scale_consistency_weight=0.0,
                use_soft_dice=False,
                dice_consistency_weight=0.0,
            ).to(self.device)
            self.use_bcp = False
            self.use_mvc = False
            self.use_weak_strong = False
            self.use_scale_equivariance = False
        else:
            self.consistency_loss = UncertaintyGuidedBoundaryConsistencyLoss(
                entropy_threshold=entropy_threshold,
                boundary_weight=boundary_weight,
                teacher_temperature=teacher_temperature,
                use_centering=use_centering,
                scale_consistency_weight=scale_consistency_weight if use_scale_equivariance else 0.0,
                use_soft_dice=use_soft_dice,
                dice_consistency_weight=dice_consistency_weight,
            ).to(self.device)

        self.scaler = torch.amp.GradScaler(
            "cuda", enabled=(self.device.type == "cuda" and self.dtype == torch.float16)
        )

    def compute_dice_loss(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        smooth: float = 1e-5,
    ) -> torch.Tensor:
        """
        Multiclass 3D Soft Dice Loss with optional spatial confidence gating.
        Ensures unconfident pseudo-labels do not contribute to Dice loss cardinality
        or intersection, preventing gradient corruption.
        """
        num_classes = logits.shape[1]
        probs = F.softmax(logits, dim=1)

        if targets.dim() == 5 and targets.shape[1] == 1:
            targets = targets.squeeze(1)

        targets_one_hot = F.one_hot(targets.long(), num_classes=num_classes)
        targets_one_hot = targets_one_hot.permute(0, 4, 1, 2, 3).float()

        if mask is not None:
            if mask.dim() == 4:
                mask = mask.unsqueeze(1)
            probs = probs * mask
            targets_one_hot = targets_one_hot * mask

        dims = (0, 2, 3, 4)
        intersection = torch.sum(probs * targets_one_hot, dim=dims)
        cardinality = torch.sum(probs + targets_one_hot, dim=dims)

        dice_score = (2.0 * intersection + smooth) / (cardinality + smooth)
        if num_classes > 1:
            loss = 1.0 - dice_score[1:].mean()
        else:
            loss = 1.0 - dice_score.mean()
        return loss

    def update_teacher_weights(
        self,
        total_steps: Optional[int] = None,
        epoch: Optional[int] = None,
        max_epochs: Optional[int] = None,
    ) -> float:
        """
        Updates Teacher model parameters via Cosine-Calibrated Exponential Moving Average (EMA).
        Maintains a bounded physical memory horizon (3 to 7 epochs) across 3D training budgets
        and synchronizes named_buffers() alongside named_parameters().
        """
        if not hasattr(self, "_global_step"):
            self._global_step = 0
        self._global_step += 1

        t_total = total_steps
        if t_total is None and max_epochs is not None:
            t_total = max_epochs * getattr(self, "iters_per_epoch", 20)
        if t_total is None:
            t_total = getattr(self, "total_steps", 2000)
        if t_total is None or t_total <= 0:
            t_total = 2000

        ema_mode = getattr(self, "ema_mode", "cosine")
        if ema_mode == "fixed":
            alpha = float(
                min(1.0 - 1.0 / (self._global_step + 1.0), getattr(self, "ema_decay", 0.99))
            )
        else:
            progress = min(1.0, max(0.0, (self._global_step - 1) / max(1, t_total - 1)))
            alpha_min = getattr(self, "alpha_min", 0.980)
            alpha_max = getattr(self, "alpha_max", 0.992)
            alpha_cos = alpha_max - 0.5 * (alpha_max - alpha_min) * (
                1.0 + math.cos(math.pi * progress)
            )
            clamp_max = getattr(self, "alpha_clamp_max", 0.995)
            alpha = float(min(max(alpha_cos, alpha_min), clamp_max))
        self.alpha = alpha

        with torch.no_grad():
            for (_, t_param), (_, s_param) in zip(
                self.teacher.named_parameters(), self.student.named_parameters()
            ):
                t_param.data.mul_(alpha).add_(s_param.data, alpha=1.0 - alpha)

            for (_, t_buf), (_, s_buf) in zip(
                self.teacher.named_buffers(), self.student.named_buffers()
            ):
                t_buf.data.copy_(s_buf.data)

        return alpha

    def get_memory_horizon(self, iters_per_epoch: int = 20) -> float:
        """
        Calculates effective physical memory horizon in epochs:
        tau_epoch = 1 / (1 - alpha^K), where K = iters_per_epoch.
        """
        current_alpha = getattr(self, "alpha", getattr(self, "alpha_min", 0.980))
        alpha_epoch = current_alpha ** iters_per_epoch
        return 1.0 / max(1e-6, 1.0 - alpha_epoch)

    def train_step(
        self,
        labeled_batch: Dict[str, torch.Tensor],
        unlabeled_batch: Dict[str, torch.Tensor],
        epoch: int,
    ) -> Dict[str, float]:
        self.student.train()
        self.teacher.eval()
        self.optimizer.zero_grad()

        img_l = labeled_batch["image"].to(self.device)
        lbl_l = labeled_batch["label"].to(self.device)
        img_u = unlabeled_batch["image"].to(self.device)

        with torch.amp.autocast(
            device_type=self.device.type, dtype=self.dtype, enabled=self.use_amp
        ):
            if self.use_bcp:
                with torch.no_grad():
                    out_t_u = self.teacher(img_u)
                    probs_t_u = F.softmax(out_t_u.seg_logits, dim=1)
                    if getattr(self, "use_cadt", False):
                        out_t_l = self.teacher(img_l)
                        self.cadt.calibrate_from_labeled(out_t_l.seg_logits, lbl_l)
                        pseudo_lbl_u, conf_u = self.cadt.get_class_mask(probs_t_u)
                        pseudo_lbl_u = pseudo_lbl_u.float()
                    else:
                        max_probs, pseudo_lbl_u = torch.max(probs_t_u, dim=1, keepdim=True)
                        pseudo_lbl_u = pseudo_lbl_u.float()
                        conf_threshold = getattr(self, "conf_threshold", 0.75)
                        conf_u = (max_probs >= conf_threshold).float()

                # Supervised branch on labeled scan
                out_s_l = self.student(img_l)
                gt_edges = extract_3d_edges(lbl_l)
                loss_sup = (
                    self.dice_loss(out_s_l.seg_logits, lbl_l)
                    + self.ce_loss(out_s_l.seg_logits, lbl_l.squeeze(1).long())
                    + 0.4 * self.dice_loss(out_s_l.aux_seg_logits, lbl_l)
                    + 0.2 * self.bce_edge(out_s_l.edge_logits, gt_edges)
                )

                # Sample 3D CutBox Mask for Bidirectional Copy-Paste
                M = generate_bcp_mask(img_l.shape, min_ratio=0.3, max_ratio=0.7, device=self.device)

                # l2u: Labeled sub-volume pasted into Unlabeled context
                img_l2u = img_l * M + img_u * (1.0 - M)
                lbl_l2u = lbl_l * M + pseudo_lbl_u * (1.0 - M)

                # u2l: Unlabeled sub-volume pasted into Labeled context
                img_u2l = img_u * M + img_l * (1.0 - M)
                lbl_u2l = pseudo_lbl_u * M + lbl_l * (1.0 - M)

                out_s_l2u = self.student(img_l2u)
                out_s_u2l = self.student(img_u2l)

                conf_l2u = M + conf_u * (1.0 - M)
                conf_u2l = conf_u * M + (1.0 - M)
                ce_l2u = (
                    F.cross_entropy(
                        out_s_l2u.seg_logits, lbl_l2u.squeeze(1).long(), reduction="none"
                    )
                    * conf_l2u.squeeze(1)
                ).sum() / (conf_l2u.sum() + 1e-6)
                ce_u2l = (
                    F.cross_entropy(
                        out_s_u2l.seg_logits, lbl_u2l.squeeze(1).long(), reduction="none"
                    )
                    * conf_u2l.squeeze(1)
                ).sum() / (conf_u2l.sum() + 1e-6)

                dice_l2u = self.compute_dice_loss(out_s_l2u.seg_logits, lbl_l2u, mask=conf_l2u)
                dice_u2l = self.compute_dice_loss(out_s_u2l.seg_logits, lbl_u2l, mask=conf_u2l)

                loss_l2u = dice_l2u + ce_l2u
                loss_u2l = dice_u2l + ce_u2l
                loss_bcp = 0.5 * (loss_l2u + loss_u2l)

                # MC-Net Mutual Consistency
                probs_s1 = F.softmax(out_s_l2u.seg_logits, dim=1)
                probs_s2 = F.softmax(out_s_l2u.aux_seg_logits, dim=1)
                loss_mc = torch.mean((probs_s1 - probs_s2) ** 2)

                # Far-Background Geometric Suppression (FBGS)
                if getattr(self, "use_fbgs", False):
                    loss_fbgs = 0.5 * (
                        self.fbgs_loss(probs_s1)
                        + self.fbgs_loss(F.softmax(out_s_u2l.seg_logits, dim=1))
                    )
                else:
                    loss_fbgs = torch.tensor(0.0, device=self.device)

                cons_weight = get_current_consistency_weight(
                    epoch=epoch,
                    warmup_epochs=self.warmup_epochs,
                    rampup_length=self.rampup_epochs,
                    max_weight=self.max_consistency_weight,
                )

                total_loss = loss_sup + cons_weight * (
                    loss_bcp + 0.4 * loss_mc + self.fbgs_weight * loss_fbgs
                )
                loss_cons = loss_bcp

            else:
                img_student_u = img_u
                if self.use_weak_strong:
                    gamma = torch.empty(
                        img_u.shape[0], 1, 1, 1, 1, device=self.device
                    ).uniform_(0.9, 1.1)
                    noise = torch.randn_like(img_u) * 0.02
                    img_student_u = img_student_u * gamma + noise
                    if not getattr(self, "is_mri", False):
                        img_student_u = torch.clamp(img_student_u, 0.0, 1.0)

                if self.use_mvc:
                    block_mask = generate_3d_block_mask(
                        img_u.shape, mask_ratio=self.mask_ratio, num_blocks=2, device=self.device
                    )
                    img_student_u = img_student_u * (1.0 - block_mask)

                out_s_l = self.student(img_l)
                gt_edges = extract_3d_edges(lbl_l)
                loss_sup = (
                    self.dice_loss(out_s_l.seg_logits, lbl_l)
                    + self.ce_loss(out_s_l.seg_logits, lbl_l.squeeze(1).long())
                    + 0.4 * self.dice_loss(out_s_l.aux_seg_logits, lbl_l)
                    + 0.2 * self.bce_edge(out_s_l.edge_logits, gt_edges)
                )

                out_s_u = self.student(img_student_u)
                with torch.no_grad():
                    out_t_u = self.teacher(img_u)

                if getattr(self, "use_fbgs", False):
                    student_probs = F.softmax(out_s_u.seg_logits, dim=1)
                    loss_fbgs = self.fbgs_loss(student_probs)
                else:
                    loss_fbgs = torch.tensor(0.0, device=self.device)

                cons_weight = get_current_consistency_weight(
                    epoch=epoch,
                    warmup_epochs=self.warmup_epochs,
                    rampup_length=self.rampup_epochs,
                    max_weight=self.max_consistency_weight,
                )

                loss_cons = self.consistency_loss(
                    student_logits=out_s_u.seg_logits,
                    teacher_logits=out_t_u.seg_logits,
                    student_aux_logits=out_s_u.aux_seg_logits if self.use_scale_equivariance else None,
                )
                total_loss = loss_sup + cons_weight * (loss_cons + self.fbgs_weight * loss_fbgs)

        if self.scaler.is_enabled():
            self.scaler.scale(total_loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            total_loss.backward()
            self.optimizer.step()

        self.update_teacher_weights()

        return {
            "total_loss": float(total_loss.item()),
            "loss_supervised": float(loss_sup.item()),
            "loss_cons": float(loss_cons.item()),
            "cons_weight": float(cons_weight),
            "alpha": float(getattr(self, "alpha", self.alpha_min)),
        }
