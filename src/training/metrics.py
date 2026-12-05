"""
================================================================================
GIẢI THÍCH DỄ HIỂU (DÀNH CHO HỌC SINH CẤP 3):
--------------------------------------------------------------------------------
Vai trò của file này:
  File này là "giám khảo chấm điểm" và "người vẽ biểu đồ kết quả" cho mô hình AI.

Ví dụ dễ hiểu:
  Trong bài toán tìm đột biến ung thư, 90%–99% vị trí là bình thường (nhiễu).
  Nếu dùng thước đo "Accuracy" (tỷ lệ đoán đúng chung), một mô hình lười biếng
  đoán tất cả là "Không có ung thư" vẫn đạt 95% điểm nhưng vô dụng hoàn toàn!
  Vì thế file này tính 2 chỉ số chuẩn vàng:
    1. **PR-AUC** (Diện tích dưới đường cong Precision-Recall): Đo khả năng xếp
       hạng các đột biến thật lên đầu bảng mà ít lẫn báo động giả.
    2. **F1-Score**: Điểm trung bình điều hòa giữa Precision (bắt trúng đột biến
       thật) và Recall (không bỏ sót đột biến thật).
  File cũng tự vẽ biểu đồ `pr_curve_ablation.png` để so sánh trực quan GNN
  với DeepSets (viết thuần NumPy + Matplotlib, không cần scikit-learn).
================================================================================
"""

from pathlib import Path
from typing import Dict, List, Tuple
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _precision_recall_curve(
    y_true: np.ndarray, y_scores: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tính đường cong Precision-Recall và các ngưỡng tương ứng (thuần NumPy)."""
    order = np.argsort(-y_scores, kind="mergesort")
    y_sorted = y_true[order]
    scores_sorted = y_scores[order]

    total_pos = float(np.sum(y_true == 1))
    if total_pos <= 0:
        return np.array([1.0]), np.array([0.0]), np.array([1.0])

    tps = np.cumsum(y_sorted == 1).astype(np.float64)
    fps = np.cumsum(y_sorted == 0).astype(np.float64)

    # Giữ điểm cuối cùng tại mỗi giá trị score trùng nhau
    distinct_mask = np.r_[np.diff(scores_sorted) != 0, True]
    tps = tps[distinct_mask]
    fps = fps[distinct_mask]
    thresholds = scores_sorted[distinct_mask]

    precision = tps / np.maximum(tps + fps, 1e-12)
    recall = tps / total_pos

    # Thêm điểm neo (recall=0, precision=1) ở đầu đường cong
    precision = np.r_[1.0, precision]
    recall = np.r_[0.0, recall]
    return precision, recall, thresholds


def compute_pr_auc(y_true: np.ndarray, y_scores: np.ndarray) -> float:
    """Tính Average Precision (PR-AUC) theo công thức bước chuẩn."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_scores = np.asarray(y_scores, dtype=np.float64)
    if np.sum(y_true == 1) == 0:
        return 0.0

    precision, recall, _ = _precision_recall_curve(y_true, y_scores)
    return float(np.sum(np.diff(recall) * precision[1:]))


def compute_roc_auc(y_true: np.ndarray, y_scores: np.ndarray) -> float:
    """Tính ROC-AUC theo công thức xếp hạng Mann-Whitney U (thuần NumPy)."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_scores = np.asarray(y_scores, dtype=np.float64)
    n_pos = int(np.sum(y_true == 1))
    n_neg = int(np.sum(y_true == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.5

    order = np.argsort(y_scores, kind="mergesort")
    sorted_scores = y_scores[order]
    sorted_labels = y_true[order]

    # Xử lý hạng trung bình cho các giá trị score bằng nhau (tie-aware ranks)
    ranks = np.arange(1, len(sorted_scores) + 1, dtype=np.float64)
    i = 0
    while i < len(sorted_scores):
        j = i + 1
        while j < len(sorted_scores) and sorted_scores[j] == sorted_scores[i]:
            j += 1
        if j - i > 1:
            ranks[i:j] = 0.5 * (ranks[i] + ranks[j - 1])
        i = j

    pos_rank_sum = float(np.sum(ranks[sorted_labels == 1]))
    auc = (pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auc)


def find_best_f1_threshold(
    y_true: np.ndarray, y_scores: np.ndarray
) -> Tuple[float, float, float, float]:
    """Tìm ngưỡng xác suất tối đa hóa F1-score, trả về (best_f1, best_thresh, prec, rec)."""
    precision, recall, thresholds = _precision_recall_curve(y_true, y_scores)
    # Bỏ điểm neo đầu tiên
    p = precision[1:]
    r = recall[1:]
    denom = np.maximum(p + r, 1e-12)
    f1s = 2.0 * p * r / denom
    if len(f1s) == 0:
        return 0.0, 0.5, 0.0, 0.0
    best_idx = int(np.argmax(f1s))
    return float(f1s[best_idx]), float(thresholds[best_idx]), float(p[best_idx]), float(r[best_idx])


def compute_classification_metrics(
    y_true: np.ndarray,
    y_scores: np.ndarray,
    fixed_threshold: float = 0.5,
) -> Dict[str, float]:
    """Tổng hợp đầy đủ PR-AUC, ROC-AUC, F1 tối ưu và F1 tại ngưỡng cố định."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_scores = np.asarray(y_scores, dtype=np.float64)

    pr_auc = compute_pr_auc(y_true, y_scores)
    roc_auc = compute_roc_auc(y_true, y_scores)
    best_f1, best_thr, best_p, best_r = find_best_f1_threshold(y_true, y_scores)

    preds = (y_scores >= fixed_threshold).astype(np.int64)
    tp = int(np.sum((preds == 1) & (y_true == 1)))
    fp = int(np.sum((preds == 1) & (y_true == 0)))
    fn = int(np.sum((preds == 0) & (y_true == 1)))
    prec_fixed = tp / max(1, tp + fp)
    rec_fixed = tp / max(1, tp + fn)
    f1_fixed = 2.0 * prec_fixed * rec_fixed / max(1e-12, prec_fixed + rec_fixed)

    return {
        "pr_auc": round(pr_auc, 4),
        "roc_auc": round(roc_auc, 4),
        "best_f1": round(best_f1, 4),
        "best_threshold": round(best_thr, 4),
        "best_precision": round(best_p, 4),
        "best_recall": round(best_r, 4),
        "f1_at_0.5": round(float(f1_fixed), 4),
        "num_pos": int(np.sum(y_true == 1)),
        "num_neg": int(np.sum(y_true == 0)),
    }


def plot_pr_curves(
    curves: List[Tuple[str, np.ndarray, np.ndarray, float]],
    out_path: Path,
    title: str = "Precision-Recall Curve: SomaticGNN vs DeepSets",
) -> None:
    """Vẽ và lưu biểu đồ đường cong Precision-Recall ra file PNG."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 5.5), dpi=140)

    for label, y_true, y_scores, pr_auc in curves:
        precision, recall, _ = _precision_recall_curve(
            np.asarray(y_true, dtype=np.int64),
            np.asarray(y_scores, dtype=np.float64),
        )
        ax.plot(recall, precision, linewidth=2.0, label=f"{label} (PR-AUC = {pr_auc:.4f})")

    ax.set_xlabel("Recall (Tỷ lệ phát hiện đúng đột biến thật)", fontsize=10)
    ax.set_ylabel("Precision (Độ chính xác khi gọi đột biến)", fontsize=10)
    ax.set_title(title, fontsize=11.5, fontweight="bold")
    ax.set_xlim(0.0, 1.02)
    ax.set_ylim(0.0, 1.05)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower left", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
