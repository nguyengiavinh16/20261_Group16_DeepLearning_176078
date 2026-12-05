#!/usr/bin/env bash
# ==============================================================================
# GIẢI THÍCH DỄ HIỂU (DÀNH CHO HỌC SINH CẤP 3):
# ------------------------------------------------------------------------------
# Vai trò của file này:
#   Đây là "dây chuyền sơ chế nguyên liệu" chạy trên Linux/WSL2 trước khi đưa
#   dữ liệu ADN vào AI.
#
# Ví dụ dễ hiểu:
#   Máy đọc gen cắt cuốn sách ADN dài 3 tỷ chữ cái thành hàng triệu mẩu giấy nhỏ
#   (file FASTQ). Script này làm 4 việc:
#     1. Ghép từng mẩu giấy vào đúng vị trí trên cuốn sách mẫu (bwa-mem2 -> file BAM).
#     2. Đánh dấu các mẩu giấy bị photo trùng lặp do máy nhân bản (MarkDuplicates).
#     3. Chỉ giữ lại những trang sách quan trọng (vùng Exome có độ tin cậy cao).
#     4. Nếu dữ liệu quá dày (250x), giảm bớt xuống ~80x để máy học nhanh và
#        giống bệnh viện thực tế hơn.
#
# Đầu vào: File FASTQ của mẫu khối u (Tumor), mẫu máu lành (Normal), hệ gen hg38,
#          file Exome BED và High-Confidence BED.
# Đầu ra:  Hai file BAM sạch (.clean.bam) đã đánh index (.bai), sẵn sàng đưa vào
#          `src/data/bam_extractor.py`.
# ==============================================================================

set -euo pipefail

# Kiểm tra tham số đầu vào
if [ "$#" -lt 7 ]; then
    echo "Cách dùng: $0 <ref_hg38.fa> <tumor_R1.fq.gz> <tumor_R2.fq.gz> <normal_R1.fq.gz> <normal_R2.fq.gz> <exome.bed> <highconf.bed> [out_dir] [threads]"
    exit 1
fi

REF_FA="$1"
TUMOR_R1="$2"
TUMOR_R2="$3"
NORMAL_R1="$4"
NORMAL_R2="$5"
EXOME_BED="$6"
HIGHCONF_BED="$7"
OUT_DIR="${8:-data/processed_bam}"
THREADS="${9:-8}"
TARGET_DOWNSAMPLE_FRAC="${TARGET_DOWNSAMPLE_FRAC:-}" # VD: "0.35" nếu muốn giảm từ ~250x xuống ~85x

mkdir -p "${OUT_DIR}"

echo "[1/4] Giao vùng Exome BED và High-Confidence BED..."
TARGET_BED="${OUT_DIR}/target_highconf_exome.bed"
bedtools intersect -a "${EXOME_BED}" -b "${HIGHCONF_BED}" | bedtools sort -i - | bedtools merge -i - > "${TARGET_BED}"

process_sample() {
    local SAMPLE_NAME="$1"
    local R1="$2"
    local R2="$3"
    local RAW_BAM="${OUT_DIR}/${SAMPLE_NAME}.sorted.bam"
    local DEDUP_BAM="${OUT_DIR}/${SAMPLE_NAME}.dedup.bam"
    local CLEAN_BAM="${OUT_DIR}/${SAMPLE_NAME}.clean.bam"

    echo "[2/4] Căn gióng (bwa-mem2) và sắp xếp cho mẫu: ${SAMPLE_NAME}..."
    bwa-mem2 mem -t "${THREADS}" -R "@RG\tID:${SAMPLE_NAME}\tSM:${SAMPLE_NAME}\tPL:ILLUMINA" "${REF_FA}" "${R1}" "${R2}" \
        | samtools sort -@ "${THREADS}" -o "${RAW_BAM}" -
    samtools index "${RAW_BAM}"

    echo "[3/4] Đánh dấu bản sao PCR trùng lặp (MarkDuplicates)..."
    gatk MarkDuplicates \
        -I "${RAW_BAM}" \
        -O "${DEDUP_BAM}" \
        -M "${OUT_DIR}/${SAMPLE_NAME}.dup_metrics.txt" \
        --CREATE_INDEX true

    echo "[4/4] Lọc theo vùng BED mục tiêu (và downsample nếu cần)..."
    if [ -n "${TARGET_DOWNSAMPLE_FRAC}" ]; then
        # Định dạng -s <seed>.<frac> của samtools view (VD: 42.35 giữ lại 35% reads)
        local FRAC_SUFFIX="${TARGET_DOWNSAMPLE_FRAC#0.}"
        samtools view -@ "${THREADS}" -b -L "${TARGET_BED}" -s "42.${FRAC_SUFFIX}" -F 0x400 "${DEDUP_BAM}" > "${CLEAN_BAM}"
    else
        samtools view -@ "${THREADS}" -b -L "${TARGET_BED}" -F 0x400 "${DEDUP_BAM}" > "${CLEAN_BAM}"
    fi
    samtools index "${CLEAN_BAM}"

    echo "Thống kê độ sâu phủ (coverage) cho ${SAMPLE_NAME}:"
    samtools depth -b "${TARGET_BED}" "${CLEAN_BAM}" | awk '{sum+=$3; n++} END {if(n>0) printf "  Mean depth: %.2fx over %d bases\n", sum/n, n; else print "  No coverage"}'
}

process_sample "tumor" "${TUMOR_R1}" "${TUMOR_R2}"
process_sample "normal" "${NORMAL_R1}" "${NORMAL_R2}"

echo "Hoàn tất tiền xử lý! File đầu ra nằm tại: ${OUT_DIR}"
