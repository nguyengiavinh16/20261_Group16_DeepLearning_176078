"""
================================================================================
GIẢI THÍCH DỄ HIỂU (DÀNH CHO HỌC SINH CẤP 3):
--------------------------------------------------------------------------------
Vai trò của file này:
  File này chứa các "viên gạch lắp ghép" cốt lõi của Mạng Nơ-ron Đồ Thị (GNN),
  được viết hoàn toàn bằng PyTorch thuần (không cần cài `torch_geometric` nặng nề).

Ví dụ dễ hiểu:
  1. `EdgeAwareGATv2Conv` (Lớp truyền tin có chú ý):
     Mỗi mẩu giấy (Read) sẽ "hỏi thăm" hàng xóm xung quanh mình. Nếu một hàng
     xóm nối với nó qua sợi dây Phasing (cùng đột biến lân cận) hoặc Mate (cặp đôi),
     trọng số chú ý (attention) sẽ cao hơn hẳn hàng xóm chỉ nằm chồng lấp mờ nhạt.
  2. `GINEConv` (Lớp truyền tin đẳng cấu đồ thị có cạnh):
     Một lựa chọn thay thế giúp cộng dồn đặc trưng của hàng xóm kèm thông tin cạnh.
  3. `global_mean_pool` & `global_max_pool`:
     Sau khi các mẩu giấy trao đổi thông tin xong, hai hàm này tóm tắt toàn bộ
     ý kiến của nhóm khối u (Tumor) và nhóm máu lành (Normal) thành các vector
     đại diện, xử lý an toàn kể cả khi một vị trí bị thiếu mẩu giấy Normal.
================================================================================
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def segment_softmax(src: torch.Tensor, index: torch.Tensor, num_nodes: int) -> torch.Tensor:
    """
    Tính softmax theo từng nhóm nút đích (`index`) một cách ổn định số học.
    src: [E, H], index: [E] -> output: [E, H]
    """
    if src.numel() == 0:
        return src

    # Tìm giá trị max cho từng nút đích để tránh tràn số khi tính exp()
    max_per_node = torch.full(
        (num_nodes, src.shape[1]), float("-inf"), device=src.device, dtype=src.dtype
    )
    max_per_node.scatter_reduce_(
        0, index.unsqueeze(-1).expand_as(src), src, reduce="amax", include_self=True
    )
    # Các nút không có cạnh vào sẽ có -inf; thay bằng 0 cho phép trừ an toàn
    max_per_node = torch.where(torch.isinf(max_per_node), torch.zeros_like(max_per_node), max_per_node)

    exp_val = torch.exp(src - max_per_node[index])
    sum_per_node = torch.zeros((num_nodes, src.shape[1]), device=src.device, dtype=src.dtype)
    sum_per_node.index_add_(0, index, exp_val)
    return exp_val / (sum_per_node[index] + 1e-12)


def global_mean_pool(x: torch.Tensor, batch: torch.Tensor, size: int) -> torch.Tensor:
    """Tính trung bình đặc trưng nút theo từng đồ thị trong batch (trả về 0 nếu đồ thị trống)."""
    out = torch.zeros((size, x.shape[1]), device=x.device, dtype=x.dtype)
    if x.numel() == 0:
        return out
    out.index_add_(0, batch, x)
    counts = torch.zeros((size, 1), device=x.device, dtype=x.dtype)
    ones = torch.ones((x.shape[0], 1), device=x.device, dtype=x.dtype)
    counts.index_add_(0, batch, ones)
    return out / counts.clamp(min=1.0)


def global_max_pool(x: torch.Tensor, batch: torch.Tensor, size: int) -> torch.Tensor:
    """Lấy giá trị cực đại từng chiều theo từng đồ thị (an toàn trả về 0 nếu đồ thị không có nút)."""
    if x.numel() == 0:
        return torch.zeros((size, x.shape[1]), device=x.device, dtype=x.dtype)

    out = torch.full((size, x.shape[1]), float("-inf"), device=x.device, dtype=x.dtype)
    out.scatter_reduce_(0, batch.unsqueeze(-1).expand_as(x), x, reduce="amax", include_self=True)
    return torch.where(torch.isinf(out), torch.zeros_like(out), out)


class EdgeAwareGATv2Conv(nn.Module):
    """
    Cài đặt thuần PyTorch của GATv2Conv có tích hợp đặc trưng cạnh (`edge_attr`).
    Công thức chú ý động:
      e_ij = a^T LeakyReLU(W_src x_i + W_dst x_j + W_edge e_ij)
      alpha_ij = softmax_j(e_ij)
      out_i = sum_j alpha_ij * (W_dst x_j + W_val_edge e_ij)
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        heads: int = 4,
        edge_dim: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.heads = heads
        self.total_out = out_channels * heads

        self.lin_src = nn.Linear(in_channels, self.total_out, bias=True)
        self.lin_dst = nn.Linear(in_channels, self.total_out, bias=True)
        self.lin_edge = nn.Linear(edge_dim, self.total_out, bias=False)
        self.lin_edge_val = nn.Linear(edge_dim, self.total_out, bias=False)
        self.att = nn.Parameter(torch.empty(1, heads, out_channels))
        self.bias = nn.Parameter(torch.zeros(self.total_out))
        self.dropout = nn.Dropout(dropout)

        nn.init.xavier_uniform_(self.att, gain=math.sqrt(2.0))

    def forward(
        self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor
    ) -> torch.Tensor:
        num_nodes = x.shape[0]
        h_src = self.lin_src(x).view(num_nodes, self.heads, self.out_channels)
        h_dst = self.lin_dst(x).view(num_nodes, self.heads, self.out_channels)

        # Tự giữ thông tin bản thân (self-loop tương đương) nếu đồ thị không có cạnh
        out = h_dst.clone()
        if edge_index.numel() == 0:
            return out.reshape(num_nodes, self.total_out) + self.bias

        src_idx, dst_idx = edge_index[0], edge_index[1]
        e_att = self.lin_edge(edge_attr).view(-1, self.heads, self.out_channels)
        e_val = self.lin_edge_val(edge_attr).view(-1, self.heads, self.out_channels)

        # GATv2 attention logits
        z = F.leaky_relu(h_src[src_idx] + h_dst[dst_idx] + e_att, negative_slope=0.2)
        logits = (z * self.att).sum(dim=-1)  # [E, heads]
        alpha = segment_softmax(logits, dst_idx, num_nodes)
        alpha = self.dropout(alpha)

        msg = (h_src[src_idx] + e_val) * alpha.unsqueeze(-1)  # [E, heads, out_channels]
        agg = torch.zeros_like(out)
        agg.index_add_(0, dst_idx, msg)

        # Kết hợp residual tự thân nhẹ giúp ổn định gradient khi nút cô lập
        return (agg + 0.25 * h_dst).reshape(num_nodes, self.total_out) + self.bias


class GINEConv(nn.Module):
    """Cài đặt thuần PyTorch của GINEConv (Graph Isomorphism Network với Edge features)."""

    def __init__(self, hidden_dim: int, edge_dim: int = 4) -> None:
        super().__init__()
        self.eps = nn.Parameter(torch.zeros(1))
        self.edge_proj = nn.Linear(edge_dim, hidden_dim)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )

    def forward(
        self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor
    ) -> torch.Tensor:
        agg = torch.zeros_like(x)
        if edge_index.numel() > 0:
            src_idx, dst_idx = edge_index[0], edge_index[1]
            msg = F.relu(x[src_idx] + self.edge_proj(edge_attr))
            agg.index_add_(0, dst_idx, msg)
        return self.mlp((1.0 + self.eps) * x + agg)
