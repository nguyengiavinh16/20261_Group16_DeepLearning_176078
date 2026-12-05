"""
================================================================================
GIẢI THÍCH DỄ HIỂU (DÀNH CHO HỌC SINH CẤP 3):
--------------------------------------------------------------------------------
Vai trò của file này:
  File này là "người huấn luyện viên" tổ chức toàn bộ quá trình học và kiểm tra
  cho mô hình AI.

Ví dụ dễ hiểu:
  1. Hàm `train_somatic_model`:
     - Mỗi vòng học (Epoch), lấy dữ liệu Train đã được cân bằng lại (1 mẫu ung
       thư : 5 mẫu nhiễu) để AI không bị "lười".
     - Cho AI làm bài, chấm lỗi bằng Focal Loss, rồi cập nhật trọng số.
     - Cuối mỗi vòng, đưa AI đi thi thử trên tập `val.pt` (giữ nguyên tỷ lệ
       khắc nghiệt tự nhiên ngoài đời thực) và lưu lại bộ não giỏi nhất theo
       điểm `PR-AUC`.
  2. Hàm `run_ablation_study` (Thí nghiệm đối chứng):
     - Huấn luyện song song 2 phiên bản cùng cấu hình:
       + Bản A: `SomaticGNN` đầy đủ (có cạnh Phasing/Mate/Overlap).
       + Bản B: `DeepSets` (cắt toàn bộ cạnh nối).
     - Sau đó đem cả 2 đi thi trên 3 bài kiểm tra: Validation, Depth-Shift
       (độ sâu thấp ~64x), và New Cell Line (dòng tế bào lạ) rồi xuất bảng
       so sánh + biểu đồ để chứng minh đồ thị thực sự mang lại giá trị!
================================================================================
"""

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch

from src.data.dataset import SomaticGraphDataset, sample_train_epoch_indices
from src.data.graph_schema import collate_graphs
from src.models.somatic_gnn import SomaticGNN
from src.training.losses import MultiTaskSomaticLoss
from src.training.metrics import compute_classification_metrics, plot_pr_curves


def resolve_device(preferred: Optional[str] = None) -> torch.device:
    """Chọn GPU CUDA nếu có, ngược lại tự động chạy CPU."""
    if preferred:
        return torch.device(preferred)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _iter_batches(dataset: SomaticGraphDataset, indices: List[int], batch_size: int):
    """Chia danh sách chỉ số thành từng mini-batch GraphBatch."""
    for start in range(0, len(indices), batch_size):
        chunk = [dataset[i] for i in indices[start : start + batch_size]]
        yield collate_graphs(chunk)


@torch.no_grad()
def evaluate_model(
    model: SomaticGNN,
    dataset: SomaticGraphDataset,
    device: torch.device,
    batch_size: int = 32,
) -> Tuple[Dict[str, float], np.ndarray, np.ndarray]:
    """Đánh giá mô hình trên toàn bộ tập Val/Test (KHÔNG downsample)."""
    model.eval()
    all_targets: List[np.ndarray] = []
    all_probs: List[np.ndarray] = []

    indices = list(range(len(dataset)))
    for batch in _iter_batches(dataset, indices, batch_size):
        batch = batch.to(device)
        site_logits, _, _ = model(
            batch.x, batch.edge_index, batch.edge_attr, batch.batch, batch.is_tumor, batch.num_graphs
        )
        probs = torch.sigmoid(site_logits).cpu().numpy()
        targets = batch.y_site.cpu().numpy()

        valid = targets >= 0
        if np.any(valid):
            all_targets.append(targets[valid])
            all_probs.append(probs[valid])

    y_true = np.concatenate(all_targets) if all_targets else np.array([], dtype=np.int64)
    y_scores = np.concatenate(all_probs) if all_probs else np.array([], dtype=np.float64)
    metrics = compute_classification_metrics(y_true, y_scores)
    return metrics, y_true, y_scores


def train_somatic_model(
    train_ds: SomaticGraphDataset,
    val_ds: SomaticGraphDataset,
    cfg: Dict,
    out_checkpoint: Path,
    use_edges: bool = True,
    epochs_override: Optional[int] = None,
    device_str: Optional[str] = None,
    verbose: bool = True,
) -> Dict:
    """Huấn luyện 1 mô hình SomaticGNN (hoặc DeepSets khi `use_edges=False`)."""
    seed = int(cfg.get("seed", 42))
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    device = resolve_device(device_str)
    data_cfg = cfg["data"]
    model_cfg = cfg["model"]
    train_cfg = cfg["training"]

    epochs = int(epochs_override or train_cfg["epochs"])
    batch_size = int(train_cfg["batch_size"])

    model = SomaticGNN(
        node_dim=int(data_cfg["node_feature_dim"]),
        edge_dim=int(data_cfg["edge_feature_dim"]),
        hidden_dim=int(model_cfg["hidden_dim"]),
        num_layers=int(model_cfg["num_layers"]),
        num_heads=int(model_cfg["num_heads"]),
        dropout=float(model_cfg["dropout"]),
        conv_type=str(model_cfg["conv_type"]),
        use_edges=use_edges,
    ).to(device)

    criterion = MultiTaskSomaticLoss(
        alpha=float(train_cfg["focal_alpha"]),
        gamma=float(train_cfg["focal_gamma"]),
        node_loss_weight=float(train_cfg["node_loss_weight"]),
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg["learning_rate"]),
        weight_decay=float(train_cfg["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    best_pr_auc = -1.0
    best_metrics: Dict[str, float] = {}
    history: List[Dict] = []
    out_checkpoint.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_indices = sample_train_epoch_indices(
            train_ds,
            neg_pos_ratio=float(data_cfg["train_neg_pos_ratio"]),
            hard_negative_fraction=float(data_cfg["hard_negative_fraction"]),
            rng=rng,
        )

        total_loss = 0.0
        steps = 0
        for batch in _iter_batches(train_ds, epoch_indices, batch_size):
            batch = batch.to(device)
            optimizer.zero_grad(set_to_none=True)

            site_logits, node_logits, _ = model(
                batch.x, batch.edge_index, batch.edge_attr, batch.batch, batch.is_tumor, batch.num_graphs
            )
            loss, _, _ = criterion(site_logits, batch.y_site, node_logits, batch.y_node)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(train_cfg["grad_clip"]))
            optimizer.step()

            total_loss += float(loss.item())
            steps += 1

        scheduler.step()
        val_metrics, _, _ = evaluate_model(model, val_ds, device=device, batch_size=batch_size)
        avg_loss = total_loss / max(1, steps)

        history.append({"epoch": epoch, "train_loss": round(avg_loss, 4), **val_metrics})
        if val_metrics["pr_auc"] > best_pr_auc:
            best_pr_auc = val_metrics["pr_auc"]
            best_metrics = val_metrics
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "use_edges": use_edges,
                    "cfg": cfg,
                    "val_metrics": val_metrics,
                },
                out_checkpoint,
            )

        if verbose:
            tag = "GNN" if use_edges else "DeepSets"
            print(
                f"[{tag}] Epoch {epoch:02d}/{epochs:02d} | Loss={avg_loss:.4f} | "
                f"Val PR-AUC={val_metrics['pr_auc']:.4f} | Val Best-F1={val_metrics['best_f1']:.4f}"
            )

    return {
        "checkpoint": str(out_checkpoint),
        "device": str(device),
        "best_val_metrics": best_metrics,
        "history": history,
    }


def _load_model_from_checkpoint(ckpt_path: Path, device: torch.device) -> SomaticGNN:
    """Khôi phục đúng cấu hình và trọng số SomaticGNN từ file `.pt`."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt["cfg"]
    data_cfg = cfg["data"]
    model_cfg = cfg["model"]
    model = SomaticGNN(
        node_dim=int(data_cfg["node_feature_dim"]),
        edge_dim=int(data_cfg["edge_feature_dim"]),
        hidden_dim=int(model_cfg["hidden_dim"]),
        num_layers=int(model_cfg["num_layers"]),
        num_heads=int(model_cfg["num_heads"]),
        dropout=float(model_cfg["dropout"]),
        conv_type=str(model_cfg["conv_type"]),
        use_edges=bool(ckpt["use_edges"]),
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model


def run_ablation_study(
    data_dir: Path,
    out_dir: Path,
    cfg: Dict,
    epochs_override: Optional[int] = None,
    device_str: Optional[str] = None,
) -> Dict:
    """
    Chạy thí nghiệm Ablation hoàn chỉnh:
      So sánh SomaticGNN (có cạnh) vs DeepSets (không cạnh) trên:
        - val.pt (SEQC2 Chr19-22)
        - test_depth_shift.pt (SEQC2-FD độ sâu thấp)
        - test_new_cellline.pt (HCC1143 dòng tế bào mới)
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device(device_str)

    train_ds = SomaticGraphDataset(data_dir / "train.pt")
    val_ds = SomaticGraphDataset(data_dir / "val.pt")

    eval_splits: Dict[str, SomaticGraphDataset] = {"val": val_ds}
    for extra_name in ["test_depth_shift", "test_new_cellline"]:
        extra_path = data_dir / f"{extra_name}.pt"
        if extra_path.exists():
            eval_splits[extra_name] = SomaticGraphDataset(extra_path)

    gnn_ckpt = out_dir / "gnn_best.pt"
    ds_ckpt = out_dir / "deepsets_best.pt"

    print(f"Thiết bị chạy: {device}")
    print(f"Train dataset: {train_ds.summary()}")
    print(f"Val   dataset: {val_ds.summary()}")

    gnn_train = train_somatic_model(
        train_ds, val_ds, cfg, gnn_ckpt, use_edges=True, epochs_override=epochs_override, device_str=device_str
    )
    ds_train = train_somatic_model(
        train_ds, val_ds, cfg, ds_ckpt, use_edges=False, epochs_override=epochs_override, device_str=device_str
    )

    gnn_model = _load_model_from_checkpoint(gnn_ckpt, device)
    ds_model = _load_model_from_checkpoint(ds_ckpt, device)
    batch_size = int(cfg["training"]["batch_size"])

    comparison: Dict[str, Dict] = {"gnn": {}, "deepsets": {}, "delta_pr_auc": {}}
    pr_curves_to_plot = []

    for split_name, ds in eval_splits.items():
        gnn_m, y_t_gnn, y_s_gnn = evaluate_model(gnn_model, ds, device=device, batch_size=batch_size)
        ds_m, y_t_ds, y_s_ds = evaluate_model(ds_model, ds, device=device, batch_size=batch_size)
        comparison["gnn"][split_name] = gnn_m
        comparison["deepsets"][split_name] = ds_m
        comparison["delta_pr_auc"][split_name] = round(gnn_m["pr_auc"] - ds_m["pr_auc"], 4)

        if split_name in ("val", "test_new_cellline"):
            pr_curves_to_plot.append((f"SomaticGNN [{split_name}]", y_t_gnn, y_s_gnn, gnn_m["pr_auc"]))
            pr_curves_to_plot.append((f"DeepSets [{split_name}]", y_t_ds, y_s_ds, ds_m["pr_auc"]))

    plot_path = out_dir / "pr_curve_ablation.png"
    plot_pr_curves(pr_curves_to_plot, plot_path)

    result_payload = {
        "device": str(device),
        "dataset_summary": {k: v.summary() for k, v in [("train", train_ds), *eval_splits.items()]},
        "comparison": comparison,
        "gnn_history": gnn_train["history"],
        "deepsets_history": ds_train["history"],
        "plot_path": str(plot_path),
    }

    with open(out_dir / "ablation_results.json", "w", encoding="utf-8") as f:
        json.dump(result_payload, f, indent=2, ensure_ascii=False)

    return result_payload
