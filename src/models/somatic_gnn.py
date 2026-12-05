"""
================================================================================
GIẢI THÍCH DỄ HIỂU (DÀNH CHO HỌC SINH CẤP 3):
--------------------------------------------------------------------------------
Vai trò của file này:
  Đây là "bộ não chính" của dự án (`SomaticGNN`).

Ví dụ dễ hiểu:
  Mô hình nhận vào mạng lưới các mẩu giấy (Reads) ở một vị trí nghi ngờ và hoạt
  động theo 3 bước:
    1. Mã hóa hồ sơ: Đổi 18 thông số của mỗi read thành một vector 64 chiều.
    2. Truyền tin qua 3 tầng GNN: Các read nói chuyện với hàng xóm qua cạnh
       Phasing / Mate / Overlap để cùng xác minh: "Liệu đột biến này có tập
       trung ở riêng một dòng tế bào ung thư không, hay chỉ là lỗi máy đọc?"
       *Mẹo thí nghiệm Ablation*: Khi đặt `use_edges=False`, bộ não sẽ bịt tai
       không cho các read nói chuyện với nhau -> trở thành mô hình DeepSets để
       so sánh xem đồ thị giúp ích được bao nhiêu!
    3. Đọc kết quả theo 2 đầu ra (Dual-Head):
       - Đầu ra 1 (Site Head): Tách riêng ý kiến của nhóm Tumor và nhóm Normal,
         rồi lấy hiệu số để đưa ra xác suất vị trí này có phải Đột biến Soma thật.
       - Đầu ra 2 (Node Head): Dự đoán từng read một xem read nào thuộc tế bào
         ung thư, đồng thời xuất ra vector ẩn `H` dùng để phân tách dòng tế bào.
================================================================================
"""

from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.layers import (
    EdgeAwareGATv2Conv,
    GINEConv,
    global_max_pool,
    global_mean_pool,
)


class SomaticGNN(nn.Module):
    """
    Kiến trúc Dual-Head Edge-Aware GNN cho Somatic Variant Calling & Subclone Embedding.
    Hỗ trợ chế độ `use_edges=False` (DeepSets) để chạy thí nghiệm Ablation chuẩn.
    """

    def __init__(
        self,
        node_dim: int = 18,
        edge_dim: int = 4,
        hidden_dim: int = 64,
        num_layers: int = 3,
        num_heads: int = 4,
        dropout: float = 0.2,
        conv_type: str = "gatv2",
        use_edges: bool = True,
    ) -> None:
        super().__init__()
        if conv_type == "gatv2" and hidden_dim % num_heads != 0:
            raise ValueError(f"hidden_dim ({hidden_dim}) phải chia hết cho num_heads ({num_heads}).")

        self.use_edges = use_edges
        self.conv_type = conv_type
        self.hidden_dim = hidden_dim

        self.node_enc = nn.Sequential(
            nn.Linear(node_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )

        self.layers = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(num_layers):
            if not use_edges:
                # Chế độ DeepSets: chỉ xử lý từng nút độc lập, không truyền tin qua cạnh
                self.layers.append(
                    nn.Sequential(
                        nn.Linear(hidden_dim, hidden_dim),
                        nn.GELU(),
                        nn.Dropout(dropout),
                        nn.Linear(hidden_dim, hidden_dim),
                    )
                )
            elif conv_type == "gatv2":
                self.layers.append(
                    EdgeAwareGATv2Conv(
                        in_channels=hidden_dim,
                        out_channels=hidden_dim // num_heads,
                        heads=num_heads,
                        edge_dim=edge_dim,
                        dropout=dropout,
                    )
                )
            elif conv_type == "gine":
                self.layers.append(GINEConv(hidden_dim=hidden_dim, edge_dim=edge_dim))
            else:
                raise ValueError(f"conv_type không hỗ trợ: {conv_type}")

            self.norms.append(nn.LayerNorm(hidden_dim))

        # Split-Group Readout: [Tumor(mean||max), Normal(mean||max), Diff(T - N)] => 6 * hidden_dim
        self.site_head = nn.Sequential(
            nn.Linear(hidden_dim * 6, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )

        # Đầu ra mức nút (Node-level): phân loại read thuộc tế bào ung thư hay tế bào lành
        self.node_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        batch: torch.Tensor,
        is_tumor_mask: torch.Tensor,
        num_graphs: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Trả về:
          - `site_logits`: [B] logit cho bài toán phát hiện đột biến soma.
          - `node_logits`: [Total_N] logit cho từng read (Tumor cell vs Normal cell).
          - `h`: [Total_N, hidden_dim] vector biểu diễn ẩn dùng để phân cụm subclone.
        """
        h = self.node_enc(x)
        for layer, norm in zip(self.layers, self.norms):
            if self.use_edges:
                h_res = layer(h, edge_index, edge_attr)
            else:
                h_res = layer(h)
            h = norm(h + F.gelu(h_res))

        if num_graphs <= 0:
            num_graphs = int(batch.max().item()) + 1 if batch.numel() > 0 else 1

        tumor_idx = is_tumor_mask.bool()
        normal_idx = ~tumor_idx

        t_mean = global_mean_pool(h[tumor_idx], batch[tumor_idx], size=num_graphs)
        t_max = global_max_pool(h[tumor_idx], batch[tumor_idx], size=num_graphs)
        n_mean = global_mean_pool(h[normal_idx], batch[normal_idx], size=num_graphs)
        n_max = global_max_pool(h[normal_idx], batch[normal_idx], size=num_graphs)

        t_pool = torch.cat([t_mean, t_max], dim=-1)
        n_pool = torch.cat([n_mean, n_max], dim=-1)
        g_emb = torch.cat([t_pool, n_pool, t_pool - n_pool], dim=-1)

        site_logits = self.site_head(g_emb).squeeze(-1)
        node_logits = self.node_head(h).squeeze(-1)
        return site_logits, node_logits, h
