"""
================================================================================
GIẢI THÍCH DỄ HIỂU (DÀNH CHO HỌC SINH CẤP 3):
--------------------------------------------------------------------------------
Vai trò của file này:
  Gom các công cụ chấm điểm, hàm phạt lỗi (Loss), vòng lặp huấn luyện (Train)
  và bộ chạy thí nghiệm so sánh (Ablation) trong thư mục `src/training/`.
================================================================================
"""

from src.training.losses import MultiTaskSomaticLoss, SomaticFocalLoss
from src.training.metrics import (
    compute_classification_metrics,
    compute_pr_auc,
    compute_roc_auc,
    plot_pr_curves,
)
from src.training.train import evaluate_model, run_ablation_study, train_somatic_model

__all__ = [
    "SomaticFocalLoss",
    "MultiTaskSomaticLoss",
    "compute_pr_auc",
    "compute_roc_auc",
    "compute_classification_metrics",
    "plot_pr_curves",
    "evaluate_model",
    "train_somatic_model",
    "run_ablation_study",
]
