"""
NutriVision CV Studio Engine (tích hợp trực tiếp vào ứng dụng chính).
Bao gồm trọn bộ 6 giai đoạn Xử lý ảnh cổ điển & Đối chiếu Hybrid Deep Learning (YOLOv8),
thuần OpenCV + NumPy (không phụ thuộc scikit-image, tương thích 100% Python 3.14).
"""
from .studio_service import run_cv_studio_pipeline, build_cv_studio_canvas_html

__all__ = [
    "run_cv_studio_pipeline",
    "build_cv_studio_canvas_html",
]

