import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class ClassAwareDynamicThresholding(nn.Module):
    """
    Class-Aware Labeled-Guided Dynamic Thresholding (CADT).

    Dynamically balances per-class precision and coverage on labeled batches via F_beta utility,
    setting adaptive pseudo-label acceptance thresholds for heterogeneous anatomical classes.
    """

    def __init__(
        self,
        num_classes: int = 2,
        initial_threshold: float = 0.75,
        tau_min: float = 0.60,
        tau_max: float = 0.92,
        ema_momentum: float = 0.90,
        num_candidate_points: int = 20,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.tau_min = tau_min
        self.tau_max = tau_max
        self.ema_momentum = ema_momentum
        self.num_candidate_points = num_candidate_points

        self.register_buffer("thresholds", torch.full((num_classes,), initial_threshold, dtype=torch.float32))
        self.register_buffer("running_volume", torch.ones(num_classes, dtype=torch.float32) / num_classes)
        self.register_buffer("running_error", torch.zeros(num_classes, dtype=torch.float32))

    @torch.no_grad()
    def calibrate_from_labeled(
        self,
        teacher_logits: torch.Tensor,
        ground_truth: torch.Tensor,
    ) -> None:
        probs = F.softmax(teacher_logits, dim=1)
        max_probs, preds = torch.max(probs, dim=1)
        targets = ground_truth.squeeze(1).long()

        flat_probs = max_probs.reshape(-1)
        flat_preds = preds.reshape(-1)
        flat_targets = targets.reshape(-1)

        candidate_taus = torch.linspace(
            self.tau_min, self.tau_max, self.num_candidate_points, device=teacher_logits.device
        )

        for c in range(self.num_classes):
            c_pred_mask = flat_preds == c
            c_gt_mask = flat_targets == c
            n_gt = c_gt_mask.sum().float()

            frac = n_gt / max(1.0, float(flat_targets.numel()))
            self.running_volume[c] = (
                self.ema_momentum * self.running_volume[c] + (1.0 - self.ema_momentum) * frac
            )

            if c_pred_mask.sum() == 0 or n_gt == 0:
                continue

            c_probs = flat_probs[c_pred_mask]
            c_correct = (flat_targets[c_pred_mask] == c).float()

            err = 1.0 - c_correct.mean()
            self.running_error[c] = (
                self.ema_momentum * self.running_error[c] + (1.0 - self.ema_momentum) * err
            )

            vol = max(1e-5, float(self.running_volume[c].item()))
            beta_c = (1.0 / (1.0 - math.log(vol))) * math.exp(-float(self.running_error[c].item()))
            beta_sq = max(1e-4, beta_c ** 2)

            best_tau = self.thresholds[c].item()
            best_f_beta = -1.0

            for tau in candidate_taus:
                acc = c_probs >= tau
                tp = c_correct[acc].sum()
                k = max(1.0, float(acc.sum()))
                prec = tp / k
                cov = tp / max(1.0, float(n_gt))

                f_b = (1.0 + beta_sq) * prec * cov / (beta_sq * prec + cov + 1e-6)
                if f_b > best_f_beta:
                    best_f_beta = float(f_b.item())
                    best_tau = float(tau.item())

            new_thresh = (
                self.ema_momentum * self.thresholds[c].item()
                + (1.0 - self.ema_momentum) * best_tau
            )
            self.thresholds[c] = min(max(new_thresh, self.tau_min), self.tau_max)

    def get_class_mask(self, probs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        max_probs, pseudo_labels = torch.max(probs, dim=1, keepdim=True)
        class_thresh = self.thresholds.to(probs.device)[pseudo_labels]
        conf_mask = (max_probs >= class_thresh).float()
        return pseudo_labels, conf_mask
