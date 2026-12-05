# Progress.md — Nhật Ký Tiến Độ Dự Án

**Tên dự án:** Phát Hiện Đột Biến Soma & Phân Tách Dòng Tế Bào Ung Thư Bằng Mạng Nơ-Ron Đồ Thị (SomaticGNN)  
**Cập nhật lần cuối:** 2026-12-05  
**Môi trường kiểm thử đã xác minh:** Windows + Python 3.12 (`py -3.12`), PyTorch `2.6.0+cu124`, GPU NVIDIA GeForce RTX 3060 (12 GB VRAM).

---

## 1. Tổng Quan Tiến Độ Theo 6 Giai Đoạn (Dựa trên Sổ Tay Hướng Dẫn)

| Giai đoạn | Nội dung chính | Trạng thái | Ghi chú thực tế |
| :--- | :--- | :--- | :--- |
| **Giai đoạn 1** | Thiết lập môi trường & Tiền xử lý dữ liệu chuẩn (`bwa-mem2` → `MarkDuplicates` → `BED` filter) | 🟡 Code sẵn sàng / Chờ dữ liệu FASTQ thật | Đã viết script [preprocess_bioinfo.sh](scripts/preprocess_bioinfo.sh) và cấu hình [default.yaml](configs/default.yaml). Cần Linux/WSL2 + tải dữ liệu thô SEQC2 & HCC1143 để chạy trên file thật. |
| **Giai đoạn 2** | Trích xuất điểm ứng viên & Xây dựng bộ dữ liệu Đồ thị | 🟢 Hoàn thành code & Đã chạy trên dữ liệu mô phỏng | Đã xây dựng [graph_schema.py](src/data/graph_schema.py), [bam_extractor.py](src/data/bam_extractor.py), [synthetic_generator.py](src/data/synthetic_generator.py), [dataset.py](src/data/dataset.py). Đã sinh bộ 4 tập `.pt` trong `data/synthetic/`. |
| **Giai đoạn 3** | Xây dựng Baseline (DeepSets) & Huấn luyện Mô hình GNN | 🟢 Hoàn thành & Đã huấn luyện trên GPU | Đã cài đặt thuần PyTorch [layers.py](src/models/layers.py) (`EdgeAwareGATv2Conv`, `GINEConv`, `Split-Group Readout`) và [somatic_gnn.py](src/models/somatic_gnn.py), kèm Focal Loss bỏ qua nhãn `-1` và downsample `1:5` khi Train. |
| **Giai đoạn 4** | Thí nghiệm Ablation (GNN vs DeepSets) & Kiểm thử tổng quát hóa chéo | 🟢 Hoàn thành trên bộ mô phỏng (Chờ dữ liệu thật) | Đã chạy `ablation` 12 epochs so sánh GNN vs DeepSets trên `val`, `test_depth_shift`, `test_new_cellline`; xuất biểu đồ `outputs/ablation/pr_curve_ablation.png`. |
| **Giai đoạn 5** | Mở rộng phân tách dòng tế bào ung thư (Subclonal Deconvolution) | 🟢 Hoàn thành & Đã kiểm chứng đầu ra | Đã cài đặt [deconvolution.py](src/subclone/deconvolution.py) dùng Spectral Clustering (`scipy.linalg.eigh`) + ước lượng CCF, tách thành công `Normal`, `Clone_1`, `Subclone_2`. |
| **Giai đoạn 6** | Đóng gói công cụ CLI & Bộ kiểm thử tự động | 🟢 Hoàn thành | Đã đóng gói CLI [cli.py](src/cli.py), viết [README.md](README.md) (có cấu hình máy tối thiểu), và chạy pass `4/4` test trong [test_pipeline.py](tests/test_pipeline.py). |

---

## 2. Kết Quả Thực Nghiệm Đã Chạy Thực Tế (Trên Dữ Liệu Mô Phỏng Sinh Học)

### 2.1. Kiểm thử tự động (`py -3.12 tests/test_pipeline.py`)
- **Trạng thái:** **PASS (`4/4` tests trong 6.994s)**.
- Các ca đã kiểm tra:
  - Gộp batch `ReadGraph` kể cả trường hợp đồ thị thiếu read `Normal`.
  - Forward cả `GATv2Conv`, `GINEConv` và chế độ không cạnh `DeepSets`.
  - Hàm `SomaticFocalLoss` bỏ qua hoàn toàn nhãn `y_site = -1` (Low-confidence).
  - Pipeline đầu-cuối: sinh dữ liệu → downsample `1:5` → huấn luyện → xuất `somatic_calls.vcf` & `read_subclones.tsv`.

### 2.2. Kết quả thí nghiệm Ablation (`py -3.12 -m src.cli ablation --data-dir data/synthetic --out-dir outputs/ablation --epochs 12`)
Quy mô dữ liệu kiểm chứng:
- `train`: `831` mẫu hợp lệ (`94` Positive, `737` Negative, `69` Ignored `-1`) — train downsample `1:5` mỗi epoch.
- `val`: `337` mẫu hợp lệ (`33` Positive, `304` Negative, `23` Ignored `-1`) — giữ nguyên phân phối tự nhiên.

| Tập đánh giá | SomaticGNN PR-AUC | DeepSets PR-AUC | Chênh lệch ($\Delta$ PR-AUC) | SomaticGNN Best-F1 | DeepSets Best-F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`val` (Chr19–22)** | **0.9935** | 0.8947 | **+0.0988** | **0.9846** | 0.8136 |
| **`test_depth_shift` (~64x)** | **0.9836** | 0.9134 | **+0.0702** | **0.9620** | 0.8611 |
| **`test_new_cellline` (Dòng mới)** | **0.9949** | 0.9048 | **+0.0901** | **0.9870** | 0.8608 |

> **Nhận xét:** Kết quả chứng minh các cạnh **Phasing (đồng biến thể)** và **Mate (cặp đôi)** trong đồ thị giúp `SomaticGNN` vượt trội `DeepSets` từ **+7.0% đến +9.9% PR-AUC** trên cả 3 tập đánh giá (đặc biệt khi phân biệt nhiễu Hard Negative).

### 2.3. Kết quả Suy luận & Phân tách Dòng tế bào (`py -3.12 -m src.cli predict`)
- Chạy trên tập `val.pt` với checkpoint `outputs/ablation/gnn_best.pt`:
  - Số vị trí đột biến soma phát hiện được: **39** vị trí (`outputs/inference/somatic_calls.vcf`).
  - Tổng số read duy nhất đi qua các vị trí đột biến: **978** reads (**418** `Normal`, **560** `Tumor`).
  - Số dòng tế bào ung thư tách được: **2 dòng** (`Clone_1`: 320 reads, CCF ước lượng = **57.14%**; `Subclone_2`: 240 reads, CCF ước lượng = **42.86%**).
  - File đầu ra: `outputs/inference/somatic_calls.vcf`, `outputs/inference/read_subclones.tsv`, `outputs/inference/subclone_summary.json`.

---

## 3. Danh Sách Việc Cần Làm Tiếp Theo (Khi Triển Khai Trên Dữ Liệu Thật)

1. [ ] Tải bộ dữ liệu WES thật: **SEQC2 (HCC1395/HCC1395BL)**, **SEQC2-FD (76x)**, **HCC1143/HCC1143BL**, hệ gen tham chiếu `hg38` và các file Truth VCF / High-Confidence BED.
2. [ ] Chạy [scripts/preprocess_bioinfo.sh](scripts/preprocess_bioinfo.sh) trên môi trường **Linux hoặc WSL2** để tạo file `.clean.bam`.
3. [ ] Cài đặt `pysam` trên Linux/WSL2 và chạy lệnh `py -3.12 -m src.cli extract-bam ...` để tạo bộ shard `.pt` từ BAM thật.
4. [ ] Chạy lại `ablation` và `predict` trên dữ liệu `.pt` thật để chốt số liệu báo cáo cuối kỳ cho Nhóm 16.
