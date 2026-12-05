"""
================================================================================
GIẢI THÍCH DỄ HIỂU (DÀNH CHO HỌC SINH CẤP 3):
--------------------------------------------------------------------------------
Vai trò của file này:
  File này là "bài kiểm tra tổng hợp" tự động chạy thử mọi mảnh ghép của
  dự án xem có bị lỗi hay sai logic không.

Các phép thử được kiểm tra:
  1. Tạo đồ thị ReadGraph và gộp batch (kể cả ca đặc biệt thiếu read Normal).
  2. Chạy mạng SomaticGNN ở cả 2 chế độ: có cạnh (GATv2/GINE) và không cạnh (DeepSets).
  3. Kiểm tra hàm Focal Loss bỏ qua đúng các vị trí nhãn `-1` (Low-confidence).
  4. Kiểm tra bộ lọc downsample 1:5 cho tập Train (không làm mất mẫu Positive).
  5. Chạy trọn vẹn 1 vòng sinh dữ liệu -> huấn luyện 2 epoch -> phân tách dòng
     tế bào -> xuất file `.vcf` và `.tsv`.
================================================================================
"""

from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np
import torch
import yaml

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.data.dataset import SomaticGraphDataset, sample_train_epoch_indices
from src.data.graph_schema import ReadGraph, collate_graphs
from src.data.synthetic_generator import generate_synthetic_suite
from src.models.somatic_gnn import SomaticGNN
from src.subclone.deconvolution import run_prediction_and_deconvolution
from src.training.losses import SomaticFocalLoss
from src.training.metrics import compute_classification_metrics
from src.training.train import train_somatic_model
import src.cli  # Đảm bảo toàn bộ CLI và module phụ trợ import không lỗi


class TestSomaticGNNPipeline(unittest.TestCase):
    def test_collate_and_forward_with_missing_normal(self) -> None:
        # Đồ thị 1 có cả Tumor và Normal; Đồ thị 2 chỉ có Tumor (cố ý thiếu Normal)
        g1 = ReadGraph(
            x=torch.randn(10, 18),
            edge_index=torch.tensor([[0, 1, 2], [1, 0, 3]], dtype=torch.long),
            edge_attr=torch.rand(3, 4),
            is_tumor=torch.tensor([True] * 5 + [False] * 5),
            y_site=1,
            y_node=torch.tensor([1.0] * 5 + [0.0] * 5),
        )
        g2 = ReadGraph(
            x=torch.randn(6, 18),
            edge_index=torch.zeros((2, 0), dtype=torch.long),
            edge_attr=torch.zeros((0, 4), dtype=torch.float32),
            is_tumor=torch.tensor([True] * 6),
            y_site=0,
            y_node=None,
        )
        batch = collate_graphs([g1, g2])
        self.assertEqual(batch.x.shape, (16, 18))
        self.assertEqual(batch.num_graphs, 2)

        for conv_type, use_edges in [("gatv2", True), ("gine", True), ("gatv2", False)]:
            model = SomaticGNN(conv_type=conv_type, use_edges=use_edges, hidden_dim=32, num_layers=2)
            site_logits, node_logits, h = model(
                batch.x, batch.edge_index, batch.edge_attr, batch.batch, batch.is_tumor, batch.num_graphs
            )
            self.assertEqual(site_logits.shape, (2,))
            self.assertEqual(node_logits.shape, (16,))
            self.assertEqual(h.shape, (16, 32))
            self.assertFalse(torch.isnan(site_logits).any())

    def test_focal_loss_ignores_minus_one(self) -> None:
        loss_fn = SomaticFocalLoss(alpha=0.75, gamma=2.0)
        logits = torch.tensor([2.0, -2.0, 50.0])
        targets = torch.tensor([1.0, 0.0, -1.0])
        loss_with_ignore = loss_fn(logits, targets)
        loss_clean = loss_fn(logits[:2], targets[:2])
        self.assertAlmostEqual(float(loss_with_ignore.item()), float(loss_clean.item()), places=5)

    def test_metrics_perfect_separation(self) -> None:
        y_true = np.array([1, 1, 0, 0, 0, 0])
        y_scores = np.array([0.95, 0.85, 0.2, 0.1, 0.05, 0.01])
        m = compute_classification_metrics(y_true, y_scores)
        self.assertAlmostEqual(m["pr_auc"], 1.0, places=4)
        self.assertAlmostEqual(m["roc_auc"], 1.0, places=4)
        self.assertAlmostEqual(m["best_f1"], 1.0, places=4)

    def test_end_to_end_synthetic_train_and_subclone(self) -> None:
        with open(ROOT_DIR / "configs/default.yaml", "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            data_dir = tmp_path / "data"
            out_dir = tmp_path / "out"
            generate_synthetic_suite(
                out_dir=data_dir,
                seed=7,
                num_train=140,
                num_val=80,
                num_test_depth=60,
                num_test_cellline=60,
            )

            train_ds = SomaticGraphDataset(data_dir / "train.pt", drop_ignored=True)
            val_ds = SomaticGraphDataset(data_dir / "val.pt", drop_ignored=True)
            self.assertGreater(train_ds.ignored_count, 0)

            sampled = sample_train_epoch_indices(train_ds, neg_pos_ratio=5.0)
            pos_in_sample = sum(1 for i in sampled if train_ds[i].y_site == 1)
            self.assertEqual(pos_in_sample, len(train_ds.pos_indices))

            ckpt_path = out_dir / "model.pt"
            train_res = train_somatic_model(
                train_ds, val_ds, cfg, ckpt_path, use_edges=True, epochs_override=2, verbose=False
            )
            self.assertTrue(ckpt_path.exists())
            self.assertIn("pr_auc", train_res["best_val_metrics"])

            pred_summary = run_prediction_and_deconvolution(
                checkpoint_path=ckpt_path,
                eval_pt_path=data_dir / "val.pt",
                out_dir=out_dir / "pred",
                site_prob_threshold=0.4,
            )
            self.assertTrue((out_dir / "pred" / "somatic_calls.vcf").exists())
            self.assertTrue((out_dir / "pred" / "read_subclones.tsv").exists())
            self.assertGreaterEqual(pred_summary["num_predicted_somatic_sites"], 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
