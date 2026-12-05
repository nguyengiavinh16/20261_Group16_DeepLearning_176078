"""
================================================================================
GIẢI THÍCH DỄ HIỂU (DÀNH CHO HỌC SINH CẤP 3):
--------------------------------------------------------------------------------
Vai trò của file này:
  File gom các lớp mạng nơ-ron đồ thị (GATv2Conv, GINEConv, Split Pooling) và
  mô hình chính `SomaticGNN` trong thư mục `src/models/` để tiện nhập dùng.
================================================================================
"""

from src.models.layers import EdgeAwareGATv2Conv, GINEConv, global_max_pool, global_mean_pool
from src.models.somatic_gnn import SomaticGNN

__all__ = [
    "EdgeAwareGATv2Conv",
    "GINEConv",
    "global_mean_pool",
    "global_max_pool",
    "SomaticGNN",
]
