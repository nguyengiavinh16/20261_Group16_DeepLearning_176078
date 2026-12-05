"""
================================================================================
GIẢI THÍCH DỄ HIỂU (DÀNH CHO HỌC SINH CẤP 3):
--------------------------------------------------------------------------------
Vai trò của file này:
  File này thực hiện bước cuối cùng và thú vị nhất: sau khi GNN đã chỉ ra đâu
  là các đột biến ung thư thật, ta dùng chính bộ não đó để phân loại từng mẩu
  giấy (Read) xem mẩu nào thuộc tế bào lành, mẩu nào thuộc dòng ung thư chính,
  và mẩu nào thuộc dòng ung thư phụ mới tiến hóa!

Ví dụ dễ hiểu:
  Hãy tưởng tượng một lớp học có 3 nhóm bạn:
    - Nhóm 0 (Tế bào lành): không mang vết mực đột biến nào.
    - Nhóm 1 (Clone 1 - Dòng gốc): chỉ mang Đột biến A.
    - Nhóm 2 (Subclone 2 - Dòng tiến hóa): mang cả Đột biến A lẫn Đột biến B.
  File này gom vector đặc trưng `H_i` của các read đi qua những điểm đột biến
  đã xác nhận, nối những read có hành vi giống nhau thành một mạng lưới toàn cục,
  rồi dùng thuật toán **Spectral Clustering** (phân cụm quang phổ viết bằng
  SciPy + NumPy) để tách thành từng dòng tế bào và tính tỷ lệ % mỗi dòng (CCF).

Đầu ra:
  - `somatic_calls.vcf`: Danh sách các đột biến ung thư tìm được.
  - `read_subclones.tsv`: Bảng phân loại từng read vào Normal / Clone_1 / Subclone_2.
  - `subclone_summary.json`: Tỷ lệ phần trăm từng dòng tế bào (CCF).
================================================================================
"""

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
from scipy.linalg import eigh
import torch

from src.data.dataset import SomaticGraphDataset
from src.data.graph_schema import collate_graphs
from src.training.train import _load_model_from_checkpoint, resolve_device


def _kmeans_numpy(x: np.ndarray, k: int, max_iters: int = 40, seed: int = 42) -> np.ndarray:
    """Thuật toán K-Means viết thuần NumPy (không cần scikit-learn)."""
    n = x.shape[0]
    if k <= 1 or n <= k:
        return np.zeros(n, dtype=np.int64)

    rng = np.random.default_rng(seed)
    # Khởi tạo tâm cụm theo kiểu k-means++ đơn giản
    centers = [x[int(rng.integers(0, n))]]
    for _ in range(1, k):
        dists = np.min(
            np.stack([np.sum((x - c) ** 2, axis=1) for c in centers], axis=1), axis=1
        )
        probs = dists / max(1e-12, float(np.sum(dists)))
        next_idx = int(rng.choice(n, p=probs))
        centers.append(x[next_idx])
    centroids = np.stack(centers, axis=0)

    labels = np.zeros(n, dtype=np.int64)
    for _ in range(max_iters):
        dist_mat = np.sum((x[:, None, :] - centroids[None, :, :]) ** 2, axis=2)
        new_labels = np.argmin(dist_mat, axis=1)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for c_id in range(k):
            members = x[labels == c_id]
            if len(members) > 0:
                centroids[c_id] = members.mean(axis=0)
    return labels


def _spectral_clustering(
    affinity: np.ndarray,
    max_clusters: int = 4,
    seed: int = 42,
) -> Tuple[np.ndarray, int]:
    """
    Phân cụm quang phổ (Normalized Spectral Clustering) dựa trên ma trận độ tương đồng:
      - Tự động ước lượng số cụm k trong [2, max_clusters] bằng khoảng cách trị riêng (eigengap).
    """
    n = affinity.shape[0]
    if n < 4:
        return np.zeros(n, dtype=np.int64), 1

    w = np.maximum(affinity, 0.0)
    np.fill_diagonal(w, 0.0)
    deg = w.sum(axis=1)
    inv_sqrt_deg = 1.0 / np.sqrt(np.maximum(deg, 1e-8))
    # Normalized Laplacian: L_sym = I - D^{-1/2} W D^{-1/2}
    l_norm = np.eye(n, dtype=np.float64) - (inv_sqrt_deg[:, None] * w * inv_sqrt_deg[None, :])
    l_norm = 0.5 * (l_norm + l_norm.T)

    k_max = min(max_clusters, n - 1)
    eigvals, eigvecs = eigh(l_norm, subset_by_index=[0, k_max])

    # Chọn k theo eigengap lớn nhất trong [2, k_max]
    if k_max >= 2:
        gaps = np.diff(eigvals[1 : k_max + 1])
        best_k = int(np.argmax(gaps)) + 2 if len(gaps) > 0 else 2
        best_k = max(2, min(best_k, max_clusters))
    else:
        best_k = 1

    u = eigvecs[:, :best_k]
    row_norm = np.linalg.norm(u, axis=1, keepdims=True)
    u_norm = u / np.maximum(row_norm, 1e-12)
    labels = _kmeans_numpy(u_norm, k=best_k, seed=seed)
    return labels, best_k


def _write_vcf(calls: List[Dict], out_vcf: Path) -> None:
    """Xuất danh sách đột biến soma dự đoán ra chuẩn file VCFv4.2."""
    with open(out_vcf, "w", encoding="utf-8") as f:
        f.write("##fileformat=VCFv4.2\n")
        f.write("##source=SomaticGNN_Group16\n")
        f.write('##INFO=<ID=PROB,Number=1,Type=Float,Description="Somatic GNN posterior probability">\n')
        f.write('##INFO=<ID=TALT,Number=1,Type=Integer,Description="Tumor alt supporting reads">\n')
        f.write('##INFO=<ID=NALT,Number=1,Type=Integer,Description="Normal alt supporting reads">\n')
        f.write("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n")
        for c in calls:
            qual = int(round(min(99.0, max(1.0, -10.0 * np.log10(max(1e-5, 1.0 - c["prob"]))))))
            info = f"PROB={c['prob']:.4f};TALT={c['tumor_alt']};NALT={c['normal_alt']}"
            f.write(f"{c['chrom']}\t{c['pos']}\t.\t{c['ref']}\t{c['alt']}\t{qual}\tPASS\t{info}\n")


@torch.no_grad()
def run_prediction_and_deconvolution(
    checkpoint_path: Path,
    eval_pt_path: Path,
    out_dir: Path,
    site_prob_threshold: float = 0.55,
    read_tumor_threshold: float = 0.50,
    max_subclones: int = 4,
    min_reads_for_clustering: int = 12,
    device_str: Optional[str] = None,
) -> Dict:
    """
    Chạy suy luận Somatic Variant Calling + Phân tách dòng tế bào (Subclonal Deconvolution).
    Trả về thống kê số đột biến phát hiện được và tỷ lệ từng dòng tế bào (CCF).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device(device_str)
    model = _load_model_from_checkpoint(checkpoint_path, device)

    dataset = SomaticGraphDataset(eval_pt_path, drop_ignored=False)
    batch_size = 32

    somatic_calls: List[Dict] = []
    # Lưu hồ sơ gộp theo từng `read_id` qua các vị trí đột biến soma đã xác nhận
    read_records: Dict[str, Dict] = {}

    for start in range(0, len(dataset), batch_size):
        chunk = [dataset[i] for i in range(start, min(len(dataset), start + batch_size))]
        batch = collate_graphs(chunk).to(device)
        site_logits, node_logits, h_all = model(
            batch.x, batch.edge_index, batch.edge_attr, batch.batch, batch.is_tumor, batch.num_graphs
        )
        site_probs = torch.sigmoid(site_logits).cpu().numpy()
        node_probs = torch.sigmoid(node_logits).cpu().numpy()
        h_np = h_all.cpu().numpy()
        batch_idx = batch.batch.cpu().numpy()

        for g_idx, g in enumerate(chunk):
            prob = float(site_probs[g_idx])
            if prob < site_prob_threshold:
                continue

            site_key = f"{g.chrom}:{g.pos}:{g.ref}>{g.alt}"
            somatic_calls.append(
                {
                    "chrom": g.chrom,
                    "pos": g.pos,
                    "ref": g.ref,
                    "alt": g.alt,
                    "prob": prob,
                    "tumor_alt": g.tumor_alt_count,
                    "normal_alt": g.normal_alt_count,
                    "y_true": g.y_site,
                }
            )

            mask = np.where(batch_idx == g_idx)[0]
            x_np = g.x.numpy()
            for local_i, global_i in enumerate(mask):
                rid = g.read_ids[local_i] if local_i < len(g.read_ids) else f"{site_key}_r{local_i}"
                is_tumor_sample = bool(g.is_tumor[local_i].item())
                is_alt = bool(x_np[local_i, 6] > 0.5)
                true_clone = g.subclone_true[local_i] if g.subclone_true is not None else -1

                rec = read_records.setdefault(
                    rid,
                    {
                        "read_id": rid,
                        "is_tumor_sample": is_tumor_sample,
                        "embs": [],
                        "node_probs": [],
                        "alt_sites": set(),
                        "covered_sites": set(),
                        "true_clone": true_clone,
                    },
                )
                rec["embs"].append(h_np[global_i])
                rec["node_probs"].append(float(node_probs[global_i]))
                rec["covered_sites"].add(site_key)
                if is_alt:
                    rec["alt_sites"].add(site_key)

    _write_vcf(somatic_calls, out_dir / "somatic_calls.vcf")

    # Phân tách từng read vào Normal vs Clone_1 / Subclone_k
    all_reads = list(read_records.values())
    tumor_candidates: List[Dict] = []
    normal_reads: List[Dict] = []

    for rec in all_reads:
        mean_emb = np.mean(np.stack(rec["embs"], axis=0), axis=0)
        mean_p = float(np.mean(rec["node_probs"]))
        rec["mean_emb"] = mean_emb
        rec["mean_tumor_prob"] = mean_p

        if (not rec["is_tumor_sample"]) or (mean_p < read_tumor_threshold and len(rec["alt_sites"]) == 0):
            rec["assigned_label"] = "Normal"
            normal_reads.append(rec)
        else:
            tumor_candidates.append(rec)

    num_clusters = 0
    if len(tumor_candidates) >= min_reads_for_clustering:
        emb_mat = np.stack([r["mean_emb"] for r in tumor_candidates], axis=0)
        norms = np.linalg.norm(emb_mat, axis=1, keepdims=True)
        emb_norm = emb_mat / np.maximum(norms, 1e-8)
        cosine_sim = np.clip(emb_norm @ emb_norm.T, 0.0, 1.0)

        # Kết hợp độ tương đồng đồng xuất hiện đột biến soma giữa các reads
        n_tc = len(tumor_candidates)
        cooccur = np.zeros((n_tc, n_tc), dtype=np.float64)
        for i in range(n_tc):
            ai = tumor_candidates[i]["alt_sites"]
            ci = tumor_candidates[i]["covered_sites"]
            for j in range(i + 1, n_tc):
                aj = tumor_candidates[j]["alt_sites"]
                cj = tumor_candidates[j]["covered_sites"]
                shared_alt = len(ai & aj)
                union_alt = len(ai | aj)
                if union_alt > 0:
                    score = shared_alt / union_alt
                elif len(ci & cj) > 0:
                    score = 0.2
                else:
                    score = 0.0
                cooccur[i, j] = score
                cooccur[j, i] = score

        affinity = 0.55 * cosine_sim + 0.45 * cooccur
        cluster_ids, num_clusters = _spectral_clustering(affinity, max_clusters=max_subclones)

        # Đặt tên Clone theo kích thước cụm giảm dần (Clone_1 lớn nhất -> Subclone_2...)
        unique_ids, counts = np.unique(cluster_ids, return_counts=True)
        rank_order = [int(u) for u, _ in sorted(zip(unique_ids, counts), key=lambda x: -x[1])]
        id_to_name = {
            cid: ("Clone_1" if rank == 0 else f"Subclone_{rank + 1}")
            for rank, cid in enumerate(rank_order)
        }
        for r, cid in zip(tumor_candidates, cluster_ids):
            r["assigned_label"] = id_to_name[int(cid)]
    else:
        for r in tumor_candidates:
            r["assigned_label"] = "Clone_1"
        num_clusters = 1 if tumor_candidates else 0

    # Ghi file read_subclones.tsv và tính CCF (Cancer Cell Fraction)
    tsv_path = out_dir / "read_subclones.tsv"
    label_counts: Dict[str, int] = {}
    with open(tsv_path, "w", encoding="utf-8") as f:
        f.write("read_id\tsample_origin\ttumor_prob\tnum_somatic_alts\tassigned_subclone\ttrue_clone_if_known\n")
        for r in normal_reads + tumor_candidates:
            lbl = r["assigned_label"]
            label_counts[lbl] = label_counts.get(lbl, 0) + 1
            origin = "Tumor" if r["is_tumor_sample"] else "Normal"
            f.write(
                f"{r['read_id']}\t{origin}\t{r['mean_tumor_prob']:.4f}\t"
                f"{len(r['alt_sites'])}\t{lbl}\t{r['true_clone']}\n"
            )

    total_tumor_reads = max(1, len(tumor_candidates))
    ccf_by_clone = {
        lbl: round(cnt / total_tumor_reads, 4)
        for lbl, cnt in label_counts.items()
        if lbl != "Normal"
    }

    summary = {
        "num_predicted_somatic_sites": len(somatic_calls),
        "total_unique_reads_analyzed": len(all_reads),
        "normal_reads_count": len(normal_reads),
        "tumor_reads_count": len(tumor_candidates),
        "detected_tumor_clones": num_clusters,
        "read_counts_by_group": label_counts,
        "estimated_ccf_among_tumor": ccf_by_clone,
        "vcf_path": str(out_dir / "somatic_calls.vcf"),
        "tsv_path": str(tsv_path),
    }
    with open(out_dir / "subclone_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    return summary
