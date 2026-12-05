"""
================================================================================
GIẢI THÍCH DỄ HIỂU (DÀNH CHO HỌC SINH CẤP 3):
--------------------------------------------------------------------------------
Vai trò của file này:
  Gom bộ phân tách dòng tế bào ung thư (`Subclonal Deconvolution`) trong thư mục
  `src/subclone/` để phần CLI gọi dùng.
================================================================================
"""

from src.subclone.deconvolution import run_prediction_and_deconvolution

__all__ = ["run_prediction_and_deconvolution"]
