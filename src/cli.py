"""
================================================================================
GIẢI THÍCH DỄ HIỂU (DÀNH CHO HỌC SINH CẤP 3):
--------------------------------------------------------------------------------
Vai trò của file này:
  Đây là "bảng điều khiển trung tâm" (Command-Line Interface - CLI) giúp bạn
  chạy mọi bước của dự án chỉ bằng 1 câu lệnh ngắn gọn trong terminal.

5 lệnh chính hỗ trợ:
  1. `generate-demo`: Tạo 4 bộ dữ liệu đồ thị mô phỏng (Train, Val, Depth-Shift,
     New Cell Line) để chạy thử ngay trên máy cá nhân.
  2. `extract-bam`:   Trích xuất đồ thị từ file `.bam` thật (chạy trên Linux/WSL2).
  3. `train`:         Huấn luyện một mô hình SomaticGNN từ dữ liệu `.pt`.
  4. `ablation`:      Huấn luyện & so sánh song song GNN vs DeepSets (bỏ cạnh),
                      rồi vẽ biểu đồ `pr_curve_ablation.png`.
  5. `predict`:       Dùng mô hình đã train để gọi đột biến ra file `.vcf` và
                      phân tách dòng tế bào ra file `.tsv`.
================================================================================
"""

import argparse
import json
from pathlib import Path
from typing import Dict
import yaml

from src.data.bam_extractor import extract_bam_to_shards
from src.data.dataset import SomaticGraphDataset
from src.data.synthetic_generator import generate_synthetic_suite
from src.subclone.deconvolution import run_prediction_and_deconvolution
from src.training.train import run_ablation_study, train_somatic_model


def _load_config(config_path: Path) -> Dict:
    """Đọc file cấu hình YAML mặc định."""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="somatic-gnn",
        description="CLI Dự án Phát hiện Đột biến Soma & Phân tách Dòng tế bào Ung thư bằng GNN",
    )
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    subparsers = parser.add_subparsers(dest="command", required=True)

    # 1. generate-demo
    p_demo = subparsers.add_parser("generate-demo", help="Sinh dữ liệu đồ thị mô phỏng")
    p_demo.add_argument("--out-dir", type=Path, default=Path("data/synthetic"))
    p_demo.add_argument("--seed", type=int, default=42)
    p_demo.add_argument("--num-train", type=int, default=900)
    p_demo.add_argument("--num-val", type=int, default=360)

    # 2. extract-bam
    p_bam = subparsers.add_parser("extract-bam", help="Trích xuất đồ thị từ file BAM thật (cần pysam)")
    p_bam.add_argument("--tumor-bam", type=Path, required=True)
    p_bam.add_argument("--normal-bam", type=Path, required=True)
    p_bam.add_argument("--ref-fasta", type=Path, required=True)
    p_bam.add_argument("--bed", type=Path, required=True)
    p_bam.add_argument("--truth-vcf", type=Path, default=None)
    p_bam.add_argument("--out-dir", type=Path, default=Path("data/processed_pt"))

    # 3. train
    p_train = subparsers.add_parser("train", help="Huấn luyện mô hình SomaticGNN")
    p_train.add_argument("--data-dir", type=Path, default=Path("data/synthetic"))
    p_train.add_argument("--out-ckpt", type=Path, default=Path("outputs/gnn_best.pt"))
    p_train.add_argument("--epochs", type=int, default=None)
    p_train.add_argument("--no-edges", action="store_true", help="Chạy chế độ DeepSets không cạnh")
    p_train.add_argument("--device", type=str, default=None)

    # 4. ablation
    p_abl = subparsers.add_parser("ablation", help="Chạy thí nghiệm so sánh SomaticGNN vs DeepSets")
    p_abl.add_argument("--data-dir", type=Path, default=Path("data/synthetic"))
    p_abl.add_argument("--out-dir", type=Path, default=Path("outputs/ablation"))
    p_abl.add_argument("--epochs", type=int, default=None)
    p_abl.add_argument("--device", type=str, default=None)

    # 5. predict
    p_pred = subparsers.add_parser("predict", help="Gọi đột biến VCF & Phân tách dòng tế bào TSV")
    p_pred.add_argument("--data-dir", type=Path, default=Path("data/synthetic"))
    p_pred.add_argument("--split", type=str, default="val", help="Tên file .pt trong data-dir (vd: val, test_new_cellline)")
    p_pred.add_argument("--checkpoint", type=Path, required=True)
    p_pred.add_argument("--out-dir", type=Path, default=Path("outputs/inference"))
    p_pred.add_argument("--device", type=str, default=None)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    cfg = _load_config(args.config)

    if args.command == "generate-demo":
        paths = generate_synthetic_suite(
            out_dir=args.out_dir,
            seed=args.seed,
            num_train=args.num_train,
            num_val=args.num_val,
        )
        print("Đã sinh dữ liệu mô phỏng thành công:")
        for k, p in paths.items():
            print(f"  - {k}: {p}")

    elif args.command == "extract-bam":
        data_cfg = cfg["data"]
        counts = extract_bam_to_shards(
            tumor_bam_path=args.tumor_bam,
            normal_bam_path=args.normal_bam,
            ref_fasta_path=args.ref_fasta,
            bed_path=args.bed,
            truth_vcf_path=args.truth_vcf,
            out_dir=args.out_dir,
            train_chroms=data_cfg["train_chroms"],
            val_chroms=data_cfg["val_chroms"],
            min_tumor_alt_reads=int(data_cfg["min_tumor_alt_reads"]),
            max_normal_alt_vaf=float(data_cfg["max_normal_alt_vaf"]),
            min_overlap_ratio=float(data_cfg["min_overlap_ratio"]),
        )
        print("Hoàn tất trích xuất BAM -> .pt:", counts)

    elif args.command == "train":
        train_ds = SomaticGraphDataset(args.data_dir / "train.pt")
        val_ds = SomaticGraphDataset(args.data_dir / "val.pt")
        res = train_somatic_model(
            train_ds=train_ds,
            val_ds=val_ds,
            cfg=cfg,
            out_checkpoint=args.out_ckpt,
            use_edges=not args.no_edges,
            epochs_override=args.epochs,
            device_str=args.device,
        )
        print("Kết quả tốt nhất trên tập Val:", json.dumps(res["best_val_metrics"], indent=2))

    elif args.command == "ablation":
        res = run_ablation_study(
            data_dir=args.data_dir,
            out_dir=args.out_dir,
            cfg=cfg,
            epochs_override=args.epochs,
            device_str=args.device,
        )
        print("\n=== TỔNG HỢP KẾT QUẢ ABLATION (GNN vs DeepSets) ===")
        print(json.dumps(res["comparison"], indent=2, ensure_ascii=False))

    elif args.command == "predict":
        sub_cfg = cfg["subclone"]
        eval_pt = args.data_dir / f"{args.split}.pt"
        summary = run_prediction_and_deconvolution(
            checkpoint_path=args.checkpoint,
            eval_pt_path=eval_pt,
            out_dir=args.out_dir,
            site_prob_threshold=float(sub_cfg["site_prob_threshold"]),
            read_tumor_threshold=float(sub_cfg["read_tumor_threshold"]),
            max_subclones=int(sub_cfg["max_subclones"]),
            min_reads_for_clustering=int(sub_cfg["min_reads_for_clustering"]),
            device_str=args.device,
        )
        print("=== KẾT QUẢ PHÂN TÍCH ĐỘT BIẾN & DÒNG TẾ BÀO ===")
        print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
