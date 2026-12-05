"""
================================================================================
GIẢI THÍCH DỄ HIỂU (DÀNH CHO HỌC SINH CẤP 3):
--------------------------------------------------------------------------------
Vai trò của file này:
  File này định nghĩa "thước đo phạt lỗi" (Loss Function) để dạy mô hình AI.

Ví dụ dễ hiểu:
  Nếu dùng cách phạt thông thường, AI rất dễ làm qua loa ở những câu hỏi khó
  (vì câu dễ chiếm đa số). Hàm **Focal Loss** làm 2 việc thông minh:
    1. Bỏ qua các vùng mờ (`target == -1`, Low-confidence) không tính điểm phạt
       để tránh dạy AI kiến thức sai lệch.
    2. Phạt nặng gấp nhiều lần ở những ca ranh giới khó phân biệt (dùng hệ số
       tập trung `gamma = 2.0`), buộc mô hình phải học kỹ các ca đột biến ít ỏi
       và các ca nhiễu giả mạo tinh vi.
================================================================================
"""

from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class SomaticFocalLoss(nn.Module):
    """Binary Focal Loss có mặt nạ bỏ qua nhãn `-1` (vùng Low/Med confidence)."""

    def __init__(self, alpha: float = 0.75, gamma: float = 2.0) -> None:
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        valid_mask = targets >= 0
        if not torch.any(valid_mask):
            return logits.sum() * 0.0

        valid_logits = logits[valid_mask]
        valid_targets = targets[valid_mask].float()

        bce = F.binary_cross_entropy_with_logits(valid_logits, valid_targets, reduction="none")
        probs = torch.sigmoid(valid_logits)
        pt = torch.where(valid_targets > 0.5, probs, 1.0 - probs)
        alpha_t = torch.where(valid_targets > 0.5, self.alpha, 1.0 - self.alpha)

        focal_weight = alpha_t * torch.pow((1.0 - pt).clamp(min=1e-6), self.gamma)
        return (focal_weight * bce).mean()


class MultiTaskSomaticLoss(nn.Module):
    """Kết hợp hàm mất mát cấp vị trí (Site-level) và cấp đọc (Node-level)."""

    def __init__(
        self,
        alpha: float = 0.75,
        gamma: float = 2.0,
        node_loss_weight: float = 0.25,
    ) -> None:
        super().__init__()
        self.site_loss_fn = SomaticFocalLoss(alpha=alpha, gamma=gamma)
        self.node_loss_weight = node_loss_weight

    def forward(
        self,
        site_logits: torch.Tensor,
        site_targets: torch.Tensor,
        node_logits: torch.Tensor,
        node_targets: torch.Tensor,
    ) -> Tuple[torch.Tensor, float, float]:
        l_site = self.site_loss_fn(site_logits, site_targets)

        valid_nodes = node_targets >= 0
        if self.node_loss_weight > 0.0 and torch.any(valid_nodes):
            l_node = F.binary_cross_entropy_with_logits(
                node_logits[valid_nodes], node_targets[valid_nodes].float()
            )
            total = l_site + self.node_loss_weight * l_node
            return total, float(l_site.item()), float(l_node.item())

        return l_site, float(l_site.item()), 0.0
