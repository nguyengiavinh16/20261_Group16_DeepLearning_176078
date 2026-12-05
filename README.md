# Somatic Variant Calling & Subclonal Deconvolution bằng GNN

Dự án Deep Learning phát hiện **đột biến soma (Somatic Variants)** và **phân tách dòng tế bào ung thư (Subclonal Deconvolution)** sử dụng **Mạng Nơ-ron Đồ Thị (Graph Neural Network - GNN)** trên dữ liệu giải trình tự gen (WES/WGS).

---

## 1. Cấu hình máy tính tối thiểu & khuyến nghị để chạy dự án

Dự án được chia thành 2 mức độ sử dụng tài nguyên để bạn dễ lựa chọn theo phần cứng hiện có:

### Mức 1: Chạy huấn luyện GNN, kiểm thử & dữ liệu mô phỏng / dữ liệu đồ thị `.pt` đã trích xuất
*(Dành cho sinh viên, chạy trên laptop hoặc PC cá nhân)*

| Thành phần | Cấu hình tối thiểu (CPU fallback) | Cấu hình khuyến nghị (GPU mượt mà) |
| :--- | :--- | :--- |
| **CPU** | Intel Core i5 (thế hệ 8+) / AMD Ryzen 5 (4 nhân) | Intel Core i5/i7 hoặc AMD Ryzen 5/7 (6–8 nhân+) |
| **RAM** | **8 GB** | **16 GB – 32 GB** |
| **GPU** | Không bắt buộc (chạy bằng CPU sẽ chậm hơn ~5–10 lần) | **NVIDIA GPU VRAM ≥ 6 GB** (hỗ trợ CUDA 11.8+, VD: GTX 1660 / RTX 3060) |
| **Ổ cứng trống** | **5 GB** | **20 GB SSD** |
| **Hệ điều hành** | Windows 10/11, Linux (Ubuntu 20.04+), macOS | Windows 10/11 (CUDA) hoặc Ubuntu 22.04 |
| **Python** | Python **3.10 – 3.12** (64-bit) | Python **3.12** + PyTorch có CUDA |

> **Lưu ý kiểm thử thực tế:** Trên máy trạm có GPU **NVIDIA RTX 3060 12GB VRAM**, PyTorch 2.6.0+cu124, thời gian chạy toàn bộ thí nghiệm Ablation (GNN + DeepSets, 12 epochs) chỉ mất vài chục giây.

### Mức 2: Chạy tiền xử lý dữ liệu tin sinh học thô (FASTQ / BAM thật từ SEQC2 & HCC1143)
*(Chỉ cần khi bạn tự chạy `scripts/preprocess_bioinfo.sh` và `extract-bam` trên file giải trình tự thật)*

| Thành phần | Cấu hình tối thiểu | Cấu hình khuyến nghị |
| :--- | :--- | :--- |
| **CPU** | 8 luồng (threads) | 16–32 luồng (`bwa-mem2` rất ngốn CPU) |
| **RAM** | **16 GB** (bắt buộc cho `bwa-mem2` nạp index hệ gen `hg38`) | **32 GB – 64 GB** |
| **Ổ cứng trống** | **150 GB SSD** (FASTA `hg38` ~3 GB, file BAM/FASTQ WES hàng chục GB) | **300 GB+ NVMe SSD** |
| **Hệ điều hành** | **Linux (Ubuntu) hoặc Windows + WSL2** (`pysam`, `bwa-mem2`, `samtools`, `bedtools` chạy ổn định trên Linux) | Ubuntu 22.04 LTS / Server Linux |

---

## 2. Cấu trúc thư mục dự án

```text
20261_Group16_DeepLearning_176078/
├── Progress.md                    # Nhật ký tiến độ chi tiết 6 giai đoạn & kết quả chạy thực tế
├── README.md                      # Tài liệu hướng dẫn & cấu hình phần cứng
├── requirements.txt               # Danh sách thư viện Python cần cài
├── configs/
│   └── default.yaml               # Toàn bộ siêu tham số (kiến trúc GNN, tỷ lệ downsample, loss...)
├── scripts/
│   └── preprocess_bioinfo.sh      # Pipeline Bash Giai đoạn 1: bwa-mem2 -> MarkDuplicates -> BED filter
├── src/
│   ├── cli.py                     # Giao diện dòng lệnh (generate-demo, extract-bam, train, ablation, predict)
│   ├── data/
│   │   ├── graph_schema.py        # Định nghĩa cấu trúc đồ thị ReadGraph & hàm gộp batch
│   │   ├── bam_extractor.py       # Trích xuất đồ thị từ file BAM thật (dùng pysam trên Linux/WSL2)
│   │   ├── synthetic_generator.py # Sinh dữ liệu đồ thị mô phỏng sinh học thực tế để chạy & test
│   │   └── dataset.py             # Nạp shard .pt, lọc nhãn -1, downsample 1:5 cho tập Train
│   ├── models/
│   │   ├── layers.py              # Các lớp GATv2Conv, GINEConv & Split Pooling viết thuần PyTorch
│   │   └── somatic_gnn.py         # Mô hình Dual-Head SomaticGNN (hỗ trợ bật/tắt cạnh cho Ablation)
│   ├── training/
│   │   ├── losses.py              # Focal Loss bỏ qua nhãn -1 & Multi-task Loss
│   │   ├── metrics.py             # Tính PR-AUC, ROC-AUC, F1 tối ưu & vẽ biểu đồ Precision-Recall
│   │   └── train.py               # Vòng lặp huấn luyện, đánh giá & chạy thí nghiệm Ablation
│   └── subclone/
│       └── deconvolution.py       # Phân tách dòng tế bào (Normal / Clone / Subclone) & xuất VCF/TSV
└── tests/
    └── test_pipeline.py           # Bộ kiểm thử tự động toàn bộ luồng từ dữ liệu -> GNN -> Subclone
```

---

## 3. Cài đặt môi trường Python

Lõi mô hình GNN và phân cụm trong dự án được viết **thuần PyTorch + NumPy + SciPy** nên chạy trực tiếp trên Windows/Linux/macOS mà không gặp lỗi biên dịch C++ của `torch_geometric` hay `pysam`.

```bash
# Kiểm tra phiên bản Python (khuyến nghị Python 3.12)
py -3.12 --version

# Cài đặt các thư viện cần thiết (nếu chưa có PyTorch CUDA, cài theo hướng dẫn pytorch.org)
py -3.12 -m pip install -r requirements.txt
```

Nếu bạn chạy bước trích xuất từ file `.bam` thật trên **Linux / WSL2**, cài thêm:
```bash
pip install pysam cyvcf2
```

---

## 4. Hướng dẫn chạy nhanh (Quickstart)

### Bước 1: Chạy kiểm thử đơn vị (Unit & Integration Tests)
```bash
py -3.12 tests/test_pipeline.py
```

### Bước 2: Sinh dữ liệu đồ thị mô phỏng chuẩn sinh học
Tạo 4 tập dữ liệu mô phỏng đúng kịch bản của dự án: `train` (Chr1–18), `val` (Chr19–22), `test_depth_shift` (mô phỏng SEQC2-FD 76x), và `test_new_cellline` (mô phỏng HCC1143).
```bash
py -3.12 -m src.cli generate-demo --out-dir data/synthetic
```

### Bước 3: Huấn luyện & chạy thí nghiệm Ablation (GNN vs DeepSets)
So sánh trực tiếp **SomaticGNN** (có cạnh Phasing/Mate/Overlap) với **DeepSets** (loại bỏ toàn bộ cạnh) trên tập Validation, Depth-Shift và New Cell Line:
```bash
py -3.12 -m src.cli ablation --data-dir data/synthetic --out-dir outputs/ablation --epochs 12
```
Kết quả lưu tại `outputs/ablation/ablation_results.json` và biểu đồ `outputs/ablation/pr_curve_ablation.png`.

### Bước 4: Dự đoán đột biến soma & Phân tách dòng tế bào (Subclonal Deconvolution)
```bash
py -3.12 -m src.cli predict --data-dir data/synthetic --checkpoint outputs/ablation/gnn_best.pt --out-dir outputs/inference
```
Đầu ra gồm:
- `outputs/inference/somatic_calls.vcf`: Danh sách vị trí đột biến soma phát hiện được kèm xác suất.
- `outputs/inference/read_subclones.tsv`: Nhãn phân dòng từng read (`Normal`, `Clone_1`, `Subclone_2`...) và ước lượng tỷ lệ tế bào ung thư (CCF).
