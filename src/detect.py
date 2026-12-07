# src/detect.py
"""
Kiến trúc Thị Giác Máy Tính & Xử Lý Ảnh Số cho Món ăn Việt Nam (Đơn món & Mâm cơm Đa vật thể):
Bám sát Đề cương môn Thị Giác Máy Tính:
  1) Tiền xử lý ảnh số (Image Preprocessing):
     - Cân bằng biểu đồ độ chói thích nghi có giới hạn độ tương phản `CLAHE` trên kênh `L*`
       của không gian màu `CIE-LAB` kết hợp lọc song phương bảo toàn biên (`cv2.bilateralFilter`),
       khắc phục hiện tượng biến thiên ánh sáng cao và bóng đổ trên mâm cơm.
  2) Phân vùng thực thể 2 chế độ cảnh chụp (`scene_mode`: Đơn món / Mâm cơm gia đình Multi-object):
     - Trích xuất mặt nạ gốc độ phân giải cao từ `models/food_seg.pt` (`retina_masks=True`) kết hợp
       nhận diện tô/chén (`bowl`, `cup`) từ `yolov8n-seg.pt`.
     - Chế độ Đơn món (`single`): Gom cụm Union-Find các thành phần trên cùng một đĩa (cơm, sườn, bì, chả, trứng).
     - Chế độ Mâm cơm nhiều món (`tray` / tự động phát hiện >= 2 tô/đĩa độc lập): Tách biệt rạch ròi
       từng tô/đĩa trên mâm cơm có che khuất nhẹ, không gộp nhầm qua biên giữa 2 tô riêng biệt.
  3) Phân loại hạt mịn cấp độ Đĩa/Tô (`models/food_cls.pt`) kết hợp điều tiết ngữ cảnh thông minh.
  4) Hậu kỳ hình thái học linh hoạt theo Class (`Class-Specific Morphological Post-processing`):
     - Nhóm 1 (Khối rắn, rõ viền: Bánh mì, Gỏi cuốn, Bánh xèo, Bánh bèo, Xôi xéo): Giữ nguyên 100%
       mask gốc sắc nét của YOLOv8-seg.
     - Nhóm 2 (Rời rạc / Món nước: Phở, Bún bò Huế, Bún riêu, Cơm tấm, Bánh cuốn): Đóng hình thái học
       kernel vừa phải (`7×7` hoặc `9×9`) và lọc thành phần liên thông 8 hướng (`connectedComponentsWithStats`).
  5) Trực quan hóa Pipeline Xử lý ảnh 6 bước & Đo thời gian suy luận thực tế (Edge AI Profiling).
"""
from pathlib import Path
import re
import time
import unicodedata
import cv2
import numpy as np
from ultralytics import YOLO

from volume import (
    extract_mask_geometry,
    estimate_monocular_depth_map,
    detect_reference_card,
)


# Các lớp dụng cụ chứa cá nhân / đồ ăn trong COCO (LOẠI BỎ id=60 'dining table' để không gộp cả bàn ăn!)
COCO_CONTAINER_IDS = {41, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55}
COCO_BOWL_CUP_IDS = {41, 45}  # cup, bowl riêng biệt dùng để neo từng bát trên mâm cơm


def _normalize_cls_key(name):
    """Chuẩn hóa tên món ăn ('Bún bò Huế' / 'Bun bo Hue' -> 'bun_bo_hue') để tra cứu từ điển."""
    if name is None:
        return ""
    s = unicodedata.normalize("NFD", str(name))
    s = "".join(c for c in s if unicodedata.category(c) != "Mn")
    s = s.replace("đ", "d").replace("Đ", "D")
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


# ══════════════════════════════════════════════════════════════════════════════
# TỪ ĐIỂN PHÂN LOẠI NHÓM MÓN ĂN (CLASS-SPECIFIC MASK POST-PROCESSING)
# ══════════════════════════════════════════════════════════════════════════════
CLASS_MASK_POSTPROCESS_GROUPS = {
    # ── NHÓM 1: Thực thể khối rắn, rõ viền (Solid & Crisp-Edge Dishes) ──
    "banh_mi": {
        "class_id": 2,
        "group": 1,
        "group_label": "Nhóm 1: Khối rắn, rõ viền",
        "use_morph": False,
        "kernel_size": (3, 3),
        "recover_components": False,
    },
    "goi_cuon": {
        "class_id": 7,
        "group": 1,
        "group_label": "Nhóm 1: Khối rắn, rõ viền",
        "use_morph": False,
        "kernel_size": (3, 3),
        "recover_components": False,
    },
    "banh_xeo": {
        "class_id": 3,
        "group": 1,
        "group_label": "Nhóm 1: Khối rắn, rõ viền",
        "use_morph": False,
        "kernel_size": (3, 3),
        "recover_components": False,
    },
    "banh_beo": {
        "class_id": 0,
        "group": 1,
        "group_label": "Nhóm 1: Khối rắn, rõ viền",
        "use_morph": False,
        "kernel_size": (3, 3),
        "recover_components": False,
    },
    "xoi_xeo": {
        "class_id": 9,
        "group": 1,
        "group_label": "Nhóm 1: Khối rắn, rõ viền",
        "use_morph": False,
        "kernel_size": (3, 3),
        "recover_components": False,
    },

    # ── NHÓM 2: Thực thể rời rạc, lỏng (Discrete / Multi-Component & Liquid Dishes) ──
    "pho": {
        "class_id": 8,
        "group": 2,
        "group_label": "Nhóm 2: Rời rạc / Món nước",
        "use_morph": True,
        "kernel_size": (7, 7),
        "recover_components": False,
    },
    "bun_bo_hue": {
        "class_id": 4,
        "group": 2,
        "group_label": "Nhóm 2: Rời rạc / Món nước",
        "use_morph": True,
        "kernel_size": (7, 7),
        "recover_components": False,
    },
    "bun_rieu": {
        "class_id": 5,
        "group": 2,
        "group_label": "Nhóm 2: Rời rạc / Món nước",
        "use_morph": True,
        "kernel_size": (7, 7),
        "recover_components": False,
    },
    "com_tam": {
        "class_id": 6,
        "group": 2,
        "group_label": "Nhóm 2: Rời rạc trên đĩa",
        "use_morph": True,
        "kernel_size": (9, 9),
        "recover_components": True,
    },
    "banh_cuon": {
        "class_id": 1,
        "group": 2,
        "group_label": "Nhóm 2: Rời rạc trên đĩa",
        "use_morph": True,
        "kernel_size": (7, 7),
        "recover_components": True,
    },
}

CLASS_ID_TO_POSTPROCESS = {
    cfg["class_id"]: cfg for cfg in CLASS_MASK_POSTPROCESS_GROUPS.values()
}


def get_class_postprocess_config(class_name=None, class_id=None):
    """Tra cứu cấu hình xử lý mask theo tên món ăn từ `food_cls.pt` hoặc `class_id`."""
    if class_name:
        key = _normalize_cls_key(class_name)
        if key in CLASS_MASK_POSTPROCESS_GROUPS:
            return CLASS_MASK_POSTPROCESS_GROUPS[key]
        if key.startswith("pho"):
            return CLASS_MASK_POSTPROCESS_GROUPS["pho"]
    if class_id is not None and int(class_id) in CLASS_ID_TO_POSTPROCESS:
        return CLASS_ID_TO_POSTPROCESS[int(class_id)]
    return {
        "class_id": -1,
        "group": 1,
        "group_label": "Nhóm 1: Khối rắn, rõ viền (Mặc định)",
        "use_morph": False,
        "kernel_size": (3, 3),
        "recover_components": False,
    }


def read_image_bgr(path):
    """Đọc ảnh an toàn với đường dẫn có dấu tiếng Việt."""
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Không thể đọc ảnh tại đường dẫn: {path}")
    return img


def resize_max_side(img, max_side=1280):
    """Thu nhỏ ảnh để cạnh dài nhất <= max_side (giữ tỉ lệ bằng nội suy diện tích INTER_AREA)."""
    h, w = img.shape[:2]
    scale = max_side / float(max(h, w))
    if max_side <= 0 or scale >= 1.0:
        return img
    return cv2.resize(img, (int(round(w * scale)), int(round(h * scale))),
                      interpolation=cv2.INTER_AREA)


def preprocess_illumination_clahe(img_bgr, clip_limit=2.0, tile_grid=(8, 8)):
    """
    Tiền xử lý chuẩn hóa độ chiếu sáng và khử nhiễu bảo toàn biên:
      1) Chuyển không gian màu BGR -> CIE-LAB, tách riêng kênh độ chói L* khỏi sắc độ a*, b*.
      2) Áp dụng cân bằng biểu đồ thích nghi giới hạn tương phản (CLAHE) trên kênh L* để làm rõ
         chi tiết món ăn trong vùng tối / ngược sáng mà không làm biến đổi màu sắc tự nhiên.
      3) Lọc song phương nhẹ (`cv2.bilateralFilter`) khử nhiễu cảm biến nhưng giữ sắc nét rìa thức ăn.
    """
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=tile_grid)
    l_eq = clahe.apply(l_chan)
    merged_lab = cv2.merge((l_eq, a_chan, b_chan))
    eq_bgr = cv2.cvtColor(merged_lab, cv2.COLOR_LAB2BGR)
    return cv2.bilateralFilter(eq_bgr, d=5, sigmaColor=28, sigmaSpace=28)


def compute_mask_iou_and_dice(mask_a, mask_b):
    """
    Tính độ đo chồng lấp phân vùng chuẩn trong Thị giác máy tính:
      - IoU (Intersection over Union / Jaccard Index) = |A ∩ B| / |A ∪ B|
      - Dice Score (F1-score mức điểm ảnh)            = 2|A ∩ B| / (|A| + |B|)
    """
    a = np.asarray(mask_a) > 0
    b = np.asarray(mask_b) > 0
    inter = float(np.logical_and(a, b).sum())
    union = float(np.logical_or(a, b).sum())
    sum_ab = float(a.sum() + b.sum())
    iou = (inter / union) if union > 0 else 1.0
    dice = (2.0 * inter / sum_ab) if sum_ab > 0 else 1.0
    return round(iou, 4), round(dice, 4)


def _find_coco_seg_model():
    """Tìm yolov8n-seg.pt có sẵn trong dự án để hỗ trợ bắt viền tô/chén (container)."""
    here = Path(__file__).resolve().parent
    for p in [here.parent / "yolov8n-seg.pt", here / "yolov8n-seg.pt",
              here.parent / "models" / "yolov8n-seg.pt", Path.cwd() / "yolov8n-seg.pt"]:
        if p.exists():
            return str(p)
    return None


def _box_from_mask(mask_u8):
    ys, xs = np.where(mask_u8 > 0)
    if len(xs) == 0:
        return (0, 0, 0, 0)
    return (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)


def _box_area(box):
    return max(0, box[2] - box[0]) * max(0, box[3] - box[1])


def _mask_iou(m1, m2):
    inter = float(np.logical_and(m1 > 0, m2 > 0).sum())
    if inter <= 0:
        return 0.0
    union = float(np.logical_or(m1 > 0, m2 > 0).sum())
    return inter / max(1.0, union)


def _is_background_slab(mask_u8):
    """Loại bỏ các mask thực chất là mặt bàn / toàn khung ảnh chữ nhật."""
    h, w = mask_u8.shape[:2]
    area_ratio = mask_u8.sum() / float(h * w)
    if area_ratio > 0.80:
        return True
    c = max(4, min(h, w) // 24)
    corners = sum([
        mask_u8[:c, :c].mean() > 0.4,
        mask_u8[:c, -c:].mean() > 0.4,
        mask_u8[-c:, :c].mean() > 0.4,
        mask_u8[-c:, -c:].mean() > 0.4,
    ])
    if corners >= 3 and area_ratio > 0.45:
        return True
    edges = sum([
        mask_u8[:3, :].mean() > 0.35,
        mask_u8[-3:, :].mean() > 0.35,
        mask_u8[:, :3].mean() > 0.35,
        mask_u8[:, -3:].mean() > 0.35,
    ])
    return edges >= 3 and area_ratio > 0.55


def _boxes_should_merge(box_a, box_b, mask_a, mask_b, gap_px, strict_tray=False):
    """
    Kiểm tra 2 mảnh thức ăn có thuộc cùng 1 đĩa hay không.
    Khi `strict_tray=True` (chế độ mâm cơm nhiều món), chỉ gộp khi hai mảnh thực sự chồng lấn
    mạnh hoặc một mảnh nằm lọt bên trong mảnh kia (tránh gộp 2 bát đặt cạnh nhau).
    """
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    min_a = min(_box_area(box_a), _box_area(box_b))

    if strict_tray:
        # Cho phép gộp các thành phần thức ăn nằm sát nhau trên CÙNG 1 đĩa (trong phạm vi gap_px vừa phải),
        # nhưng không gộp 2 đĩa/tô nằm cách nhau qua khoảng trống mặt bàn > gap_px
        if not (ax2 + gap_px < bx1 or bx2 + gap_px < ax1 or
                ay2 + gap_px < by1 or by2 + gap_px < ay1):
            return True
        if min_a > 0 and (inter / float(min_a)) >= 0.38:
            return True
        return False

    # Chế độ đơn món (1 đĩa lớn nhiều thành phần như Cơm tấm)
    if not (ax2 + gap_px < bx1 or bx2 + gap_px < ax1 or
            ay2 + gap_px < by1 or by2 + gap_px < ay1):
        return True

    if min_a > 0 and (inter / float(min_a)) >= 0.40:
        return True

    acx, acy = 0.5 * (ax1 + ax2), 0.5 * (ay1 + ay2)
    bcx, bcy = 0.5 * (bx1 + bx2), 0.5 * (by1 + by2)
    dist = np.hypot(acx - bcx, acy - bcy)
    diag = 0.5 * (np.hypot(ax2 - ax1, ay2 - ay1) + np.hypot(bx2 - bx1, by2 - by1))
    return dist <= max(gap_px * 1.6, diag * 0.85)


def _recover_missing_plate_components(img_bgr, seed_mask, container_mask=None):
    """
    Bù khuyết các thành phần thực phẩm giàu sắc độ (sườn nướng, bì, chả) nằm sát vùng seed
    trên cùng một chiếc đĩa bằng phân tích không gian màu HSV + CIE-LAB ΔE và lọc thành phần
    liên thông 8 hướng (`cv2.connectedComponentsWithStats`), giữ nguyên biên dạng gồ ghề tự nhiên.
    """
    h, w = img_bgr.shape[:2]
    seed = (seed_mask > 0).astype(np.uint8)
    if seed.sum() == 0:
        return seed

    x1, y1, x2, y2 = _box_from_mask(seed)
    bw, bh = x2 - x1, y2 - y1
    pad_x = int(max(12, bw * 0.22))
    pad_y = int(max(12, bh * 0.22))
    rx1, ry1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
    rx2, ry2 = min(w, x2 + pad_x), min(h, y2 + pad_y)

    roi_bgr = img_bgr[ry1:ry2, rx1:rx2]
    rh, rw = roi_bgr.shape[:2]
    if rh < 20 or rw < 20:
        return seed

    roi_seed = seed[ry1:ry2, rx1:rx2].copy()
    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    S = hsv[:, :, 1]
    V = hsv[:, :, 2]

    border_ring = np.zeros((rh, rw), dtype=bool)
    b_w = max(3, int(round(min(rh, rw) * 0.05)))
    border_ring[:b_w, :] = True
    border_ring[-b_w:, :] = True
    border_ring[:, :b_w] = True
    border_ring[:, -b_w:] = True
    border_ring &= (roi_seed == 0)

    if border_ring.sum() >= 20:
        bg_lab = np.median(lab[border_ring], axis=0)
        dist_bg = np.linalg.norm(lab - bg_lab, axis=2)
    else:
        dist_bg = np.zeros((rh, rw), dtype=np.float32)

    chroma = np.hypot(lab[:, :, 1] - 128.0, lab[:, :, 2] - 128.0)
    food_pixels = (
        ((S >= 52) & (V >= 38) & (V <= 242))
        | ((chroma >= 16.0) & (dist_bg >= 28.0) & (V >= 38) & (V <= 240))
    ).astype(np.uint8)

    if container_mask is not None and container_mask.sum() > 0:
        roi_cont = (container_mask[ry1:ry2, rx1:rx2] > 0).astype(np.uint8)
        k_er = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        inner_cont = cv2.erode(roi_cont, k_er, iterations=1)
        if inner_cont.sum() > 0:
            food_pixels &= inner_cont

    near_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    near_zone = cv2.dilate(roi_seed, near_k, iterations=1)
    candidate_add = food_pixels & near_zone

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(candidate_add, connectivity=8)
    min_comp_area = max(60, int(roi_seed.sum() * 0.025))
    valid_add = np.zeros_like(roi_seed)
    for lbl in range(1, num_labels):
        if stats[lbl, cv2.CC_STAT_AREA] >= min_comp_area:
            valid_add[labels == lbl] = 1

    merged_roi = np.maximum(roi_seed, valid_add)
    out = seed.copy()
    out[ry1:ry2, rx1:rx2] = merged_roi
    return out


def postprocess_mask_by_class(
    raw_mask,
    class_name=None,
    class_id=None,
    img_bgr=None,
    container_mask=None,
    use_tiny_kernel_for_solid=False,
):
    """
    Hàm xử lý hậu kỳ Mask linh hoạt theo Class (Class-specific Post-processing):
      - Nhóm 1 (Khối rắn, rõ viền): giữ nguyên 100% mask gốc của YOLOv8-seg.
      - Nhóm 2 (Rời rạc, lỏng): đóng hình thái học với kernel vừa phải (7x7 hoặc 9x9).
    """
    mask_u8 = (np.asarray(raw_mask) > 0).astype(np.uint8)
    if mask_u8.sum() == 0:
        return mask_u8

    cfg = get_class_postprocess_config(class_name=class_name, class_id=class_id)
    group = cfg["group"]

    if group == 1 or not cfg.get("use_morph", False):
        if use_tiny_kernel_for_solid:
            k_tiny = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            return cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, k_tiny, iterations=1)
        return mask_u8.copy()

    working_mask = mask_u8.copy()
    if cfg.get("recover_components", False) and img_bgr is not None:
        working_mask = _recover_missing_plate_components(
            img_bgr, working_mask, container_mask=container_mask
        )

    kx, ky = cfg.get("kernel_size", (7, 7))
    kx = min(9, max(3, int(kx) | 1))
    ky = min(9, max(3, int(ky) | 1))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kx, ky))
    closed_mask = cv2.morphologyEx(working_mask, cv2.MORPH_CLOSE, kernel, iterations=1)

    final_mask = np.maximum(closed_mask, mask_u8)
    return final_mask.astype(np.uint8)


def alpha_blend_and_draw_contours(img_bgr, mask_u8, color_bgr, alpha=0.50):
    """
    Vẽ lớp phủ màu bán trong suốt (alpha_blending) và đường viền (`cv2.drawContours`)
    trực tiếp từ ma trận `mask_u8` với `cv2.CHAIN_APPROX_NONE`.
    """
    mask_bin = (np.asarray(mask_u8) > 0).astype(np.uint8)
    mask_bool = mask_bin > 0
    if not mask_bool.any():
        return img_bgr

    img_bgr[mask_bool] = (
        img_bgr[mask_bool].astype(np.float32) * (1.0 - alpha)
        + np.array(color_bgr, dtype=np.float32) * alpha
    ).astype(np.uint8)

    contours, _ = cv2.findContours(mask_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if contours:
        cv2.drawContours(img_bgr, contours, -1, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.drawContours(img_bgr, contours, -1, color_bgr, 2, cv2.LINE_AA)
    return img_bgr


def build_cv_pipeline_stages(img_bgr, detections, ref_card=None):
    """
    Tạo bộ 6 ảnh RGB minh họa trực tiếp từng bước biến đổi ma trận ảnh trong Pipeline
    Xử lý ảnh & Thị giác máy tính (dùng cho nghiên cứu, kiểm chứng thuật toán & bảo vệ đồ án):
      1. `clahe_rgb`       : Cân bằng sáng thích nghi CLAHE (kênh L* CIE-LAB) + Lọc song phương Bilateral
      2. `color_cue_rgb`   : Bản đồ đặc trưng sắc độ thực phẩm (HSV Saturation + CIE-LAB Chromaticity ΔE)
      3. `raw_mask_rgb`    : Mặt nạ phân vùng nhị phân thô ban đầu từ YOLOv8-Seg
      4. `morph_diff_rgb`  : Đối chiếu Hậu kỳ Hình thái học (Xanh lá = Raw Mask, Cam vàng = Vùng bù khuyết/nối liền)
      5. `geometry_rgb`    : Biên Contour (CHAIN_APPROX_NONE), Bao lồi Convex Hull, Khớp Elip & Thẻ chuẩn
      6. `depth_rgb`       : Bản đồ nhiệt Độ sâu / Độ nổi Bề mặt Đơn mục (Monocular Surface Relief Map)
    """
    h, w = img_bgr.shape[:2]

    # Bước 1: CLAHE + Bilateral Filter
    clahe_bgr = preprocess_illumination_clahe(img_bgr)
    clahe_rgb = cv2.cvtColor(clahe_bgr, cv2.COLOR_BGR2RGB)

    # Bước 2: HSV Saturation + CIE-LAB Chromaticity Salience Map
    hsv = cv2.cvtColor(clahe_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    lab = cv2.cvtColor(clahe_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    sat_norm = hsv[:, :, 1] / 255.0
    chroma_norm = np.clip(np.hypot(lab[:, :, 1] - 128.0, lab[:, :, 2] - 128.0) / 90.0, 0.0, 1.0)
    salience_u8 = np.clip((0.55 * chroma_norm + 0.45 * sat_norm) * 255.0, 0, 255).astype(np.uint8)
    color_cue_rgb = cv2.cvtColor(cv2.applyColorMap(salience_u8, cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)

    # Bước 3 & 4: Raw Binary Mask vs Post-processed Morphological Mask
    raw_canvas = np.zeros((h, w, 3), dtype=np.uint8)
    raw_canvas[:] = (15, 23, 42)  # nền tối kỹ thuật giúp nổi bật mặt nạ nhị phân
    morph_canvas = (img_bgr.astype(np.float32) * 0.35).astype(np.uint8)
    geom_canvas = img_bgr.copy()

    palette_bgr = [
        (94, 197, 34), (22, 115, 249), (245, 158, 11),
        (236, 72, 153), (239, 68, 68), (20, 184, 166),
    ]
    masks_list = []

    for idx, det in enumerate(detections):
        col = palette_bgr[idx % len(palette_bgr)]
        raw_m = (np.asarray(det.get("raw_mask", det["mask"])) > 0).astype(np.uint8)
        proc_m = (np.asarray(det["mask"]) > 0).astype(np.uint8)
        masks_list.append(proc_m)

        # Raw mask visualization
        raw_canvas[raw_m > 0] = (240, 253, 244)
        r_cnts, _ = cv2.findContours(raw_m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if r_cnts:
            cv2.drawContours(raw_canvas, r_cnts, -1, col, 2, cv2.LINE_AA)

        # Morphology diff: giữ nguyên = xanh lục bảo, pixel được thêm/đóng hình thái = cam sáng
        kept = (raw_m > 0) & (proc_m > 0)
        added = (proc_m > 0) & (raw_m == 0)
        morph_canvas[kept] = (129, 185, 16)    # BGR emerald
        morph_canvas[added] = (11, 158, 245)   # BGR amber/orange highlight

        # Geometry: Contour + Convex Hull + Fitted Ellipse + Centroid
        p_cnts, _ = cv2.findContours(proc_m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if p_cnts:
            cv2.drawContours(geom_canvas, p_cnts, -1, col, 2, cv2.LINE_AA)
            main_c = max(p_cnts, key=cv2.contourArea)
            hull = cv2.convexHull(main_c)
            cv2.polylines(geom_canvas, [hull], True, (255, 255, 0), 1, cv2.LINE_AA)
            if len(main_c) >= 5:
                try:
                    ell = cv2.fitEllipse(main_c)
                    cv2.ellipse(geom_canvas, ell, (249, 115, 22), 2, cv2.LINE_AA)
                    cx, cy = int(round(ell[0][0])), int(round(ell[0][1]))
                    cv2.circle(geom_canvas, (cx, cy), 5, (0, 0, 255), -1, cv2.LINE_AA)
                except cv2.error:
                    pass

    # Vẽ tứ giác vật chuẩn (Thẻ ATM) nếu phát hiện được trên ảnh hình học
    if ref_card and ref_card.get("found") and ref_card.get("quad"):
        q_pts = np.array(ref_card["quad"], dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(geom_canvas, [q_pts], True, (0, 255, 255), 3, cv2.LINE_AA)

    raw_mask_rgb = cv2.cvtColor(raw_canvas, cv2.COLOR_BGR2RGB)
    morph_diff_rgb = cv2.cvtColor(morph_canvas, cv2.COLOR_BGR2RGB)
    geometry_rgb = cv2.cvtColor(geom_canvas, cv2.COLOR_BGR2RGB)

    # Bước 6: Bản đồ nhiệt Độ sâu / Độ nổi Bề mặt Đơn mục
    _, depth_rgb = estimate_monocular_depth_map(img_bgr, masks=masks_list)

    return {
        "clahe_rgb": clahe_rgb,
        "color_cue_rgb": color_cue_rgb,
        "raw_mask_rgb": raw_mask_rgb,
        "morph_diff_rgb": morph_diff_rgb,
        "geometry_rgb": geometry_rgb,
        "depth_rgb": depth_rgb,
    }


class FoodSegmenter:
    def __init__(self, seg_model_path="models/food_seg.pt",
                 cls_model_path="models/food_cls.pt",
                 coco_seg_path=None,
                 crop_pad=0.15, min_area_ratio=0.005):
        """
        crop_pad: mở rộng khung cắt thêm 15% trước khi đưa vào `food_cls.pt`.
        min_area_ratio: lọc bỏ các đốm nhiễu quá nhỏ trước khi gom cụm.
        """
        self.seg = YOLO(seg_model_path)
        self.cls = YOLO(cls_model_path)
        coco_path = coco_seg_path or _find_coco_seg_model()
        self.coco_seg = YOLO(coco_path) if coco_path else None
        self.crop_pad = crop_pad
        self.min_area_ratio = min_area_ratio
        self.last_timing_ms = {
            "preprocess_ms": 0.0,
            "seg_ms": 0.0,
            "cls_ms": 0.0,
            "post_ms": 0.0,
            "total_ms": 0.0,
            "fps": 0.0,
            "resolved_scene_mode": "single",
        }

    def warmup(self, size=320):
        """Khởi động trước mô hình để đo độ trễ suy luận chính xác."""
        dummy = np.zeros((size, size, 3), dtype=np.uint8)
        self.seg(dummy, verbose=False)
        self.cls(dummy, verbose=False)
        if self.coco_seg is not None:
            self.coco_seg(dummy, verbose=False)

    def _probs_batch(self, images):
        if not images:
            return []
        results = self.cls(images, verbose=False)
        return [np.asarray(r.probs.data.cpu().numpy(), dtype=np.float64) for r in results]

    def _top2(self, p):
        order = np.argsort(-p)
        names = self.cls.names
        top1 = (names[int(order[0])], float(p[order[0]]))
        top2 = (names[int(order[1])], float(p[order[1]])) if len(order) > 1 else (None, 0.0)
        return top1[0], top1[1], top2[0], top2[1]

    def _detect_coco_containers(self, img, h, w):
        """Dùng `yolov8n-seg.pt` tìm các vùng tô/chén/đồ ăn rời để neo từng món trên mâm cơm."""
        if self.coco_seg is None:
            return []
        try:
            res = self.coco_seg(img, conf=0.20, retina_masks=True, verbose=False)[0]
        except Exception:
            return []
        if res.masks is None or res.boxes is None or len(res.boxes) == 0:
            return []

        masks = res.masks.data.cpu().numpy()
        boxes = res.boxes.xyxy.cpu().numpy()
        cls_ids = res.boxes.cls.cpu().numpy().astype(int)
        confs = res.boxes.conf.cpu().numpy()

        containers = []
        img_area = float(h * w)
        for m, b, cid, cf in zip(masks, boxes, cls_ids, confs):
            cid_int = int(cid)
            if cid_int not in COCO_CONTAINER_IDS:
                continue
            if m.shape != (h, w):
                m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
            m_u8 = (m > 0.5).astype(np.uint8)
            if _is_background_slab(m_u8):
                continue
            area_ratio = m_u8.sum() / img_area
            if area_ratio < 0.018 or area_ratio > 0.85:
                continue
            containers.append({
                "mask": m_u8,
                "box": tuple(int(round(v)) for v in b),
                "cid": cid_int,
                "is_vessel": cid_int in COCO_BOWL_CUP_IDS,
                "conf": float(cf),
                "area": int(m_u8.sum()),
            })
        return containers

    def _infer_is_multi_dish_tray(self, fragments, coco_containers, img_area, h, w, whole_conf=0.0):
        """
        Tự động nhận biết ảnh chụp là 1 Đĩa món ăn đơn lẻ hay 1 Mâm cơm gia đình nhiều món:
          - Phải có >= 2 tô/đĩa CHÍNH (mỗi tô >= 9% diện tích ảnh và tô thứ hai >= 38% tô lớn nhất,
            loại trừ chén nước chấm nhỏ đặt cạnh đĩa cơm tấm!), tách rời nhau rõ rệt.
          - Nếu không có container COCO: thử gom cụm nội đĩa bán kính vừa phải (6% cạnh ngắn);
            nếu sau gom cụm vẫn còn >= 2 cụm món ăn lớn (mỗi cụm >= 9% ảnh, tâm cách nhau >= 36% cạnh dài)
            thì mới kết luận là Mâm cơm nhiều món (Multi-object).
        """
        strong_single_prior = float(whole_conf) >= 0.90
        min_vessel_area = (0.12 if strong_single_prior else 0.09) * img_area
        min_vessel_rel = 0.55 if strong_single_prior else 0.38

        main_vessels = [c for c in coco_containers if c.get("is_vessel") and c["area"] >= min_vessel_area]
        main_vessels.sort(key=lambda x: -x["area"])
        distinct_vessels = []
        for v in main_vessels:
            if all(_mask_iou(v["mask"], dv["mask"]) < 0.12 for dv in distinct_vessels):
                distinct_vessels.append(v)
        if len(distinct_vessels) >= 2 and distinct_vessels[1]["area"] >= min_vessel_rel * distinct_vessels[0]["area"]:
            return True

        # Gom thử cấp độ nội đĩa với bán kính 6% cạnh ngắn để kiểm tra số cụm món chính thực sự tách rời
        probe_gap = int(round(min(h, w) * 0.06))
        n = len(fragments)
        parent = list(range(n))

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for i in range(n):
            for j in range(i + 1, n):
                ba, bb = fragments[i]["box"], fragments[j]["box"]
                if not (ba[2] + probe_gap < bb[0] or bb[2] + probe_gap < ba[0] or
                        ba[3] + probe_gap < bb[1] or bb[3] + probe_gap < ba[1]):
                    ra, rb = find(i), find(j)
                    if ra != rb:
                        parent[rb] = ra

        probe_groups = {}
        for i, f in enumerate(fragments):
            probe_groups.setdefault(find(i), []).append(f)

        min_cluster_area = (0.10 if strong_single_prior else 0.075) * img_area
        major_clusters = []
        for grp in probe_groups.values():
            area_sum = sum(f["area"] for f in grp)
            if area_sum >= min_cluster_area:
                xs = [0.5 * (f["box"][0] + f["box"][2]) for f in grp]
                ys = [0.5 * (f["box"][1] + f["box"][3]) for f in grp]
                major_clusters.append((area_sum, float(np.mean(xs)), float(np.mean(ys))))

        major_clusters.sort(key=lambda x: -x[0])
        if len(major_clusters) >= 3 and major_clusters[1][0] >= 0.28 * major_clusters[0][0]:
            return True
        min_rel_c = 0.48 if strong_single_prior else 0.26
        min_dist_c = (0.44 if strong_single_prior else 0.36) * max(h, w)
        if len(major_clusters) >= 2 and major_clusters[1][0] >= min_rel_c * major_clusters[0][0]:
            dist_centers = np.hypot(
                major_clusters[0][1] - major_clusters[1][1],
                major_clusters[0][2] - major_clusters[1][2],
            )
            if dist_centers >= min_dist_c:
                return True
        return False

    def predict(
        self,
        image,
        conf_threshold=0.20,
        context_weight=0.35,
        group_dishes=True,
        scene_mode="auto",
        apply_clahe=False,
    ):
        """
        Chạy toàn bộ chu trình Phân vùng Thực thể + Gom cụm theo Cảnh chụp + Phân loại + Hậu kỳ Mask:
          - `scene_mode`:
              + `"auto"`  : Tự động phát hiện Đơn món hay Mâm cơm nhiều món (Multi-object).
              + `"single"`: Ép chế độ 1 đĩa/tô món ăn chính (tối ưu cho Cơm tấm nhiều thành phần).
              + `"tray"`  : Chế độ Mâm cơm nhiều món (giữ độc lập từng bát/đĩa trên mâm cơm).
          - `apply_clahe` : Bật tiền xử lý cân bằng sáng CLAHE (CIE-LAB) trước khi đưa vào mạng.
        """
        t_start = time.perf_counter()
        raw_img = image if isinstance(image, np.ndarray) else read_image_bgr(image)
        h, w = raw_img.shape[:2]
        img_area = float(h * w)

        img_infer = preprocess_illumination_clahe(raw_img) if apply_clahe else raw_img
        t_pre = time.perf_counter()

        raw_seg_conf = min(float(conf_threshold), 0.18)
        res = self.seg(img_infer, conf=raw_seg_conf, retina_masks=True, verbose=False)[0]
        coco_containers = self._detect_coco_containers(img_infer, h, w)
        t_seg = time.perf_counter()

        fragments = []
        if res.masks is not None and res.boxes is not None and len(res.boxes) > 0:
            masks = res.masks.data.cpu().numpy()
            boxes = res.boxes.xyxy.cpu().numpy()
            seg_confs = res.boxes.conf.cpu().numpy()

            for m, b, sc in zip(masks, boxes, seg_confs):
                if m.shape != (h, w):
                    m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
                m_u8 = (m > 0.5).astype(np.uint8)
                if _is_background_slab(m_u8):
                    continue
                area = int(m_u8.sum())
                if area / img_area < self.min_area_ratio:
                    continue
                x1, y1, x2, y2 = [int(round(v)) for v in b]
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)
                if x2 <= x1 or y2 <= y1:
                    continue
                fragments.append({
                    "mask": m_u8,
                    "box": (x1, y1, x2, y2),
                    "seg_conf": float(sc),
                    "area": area,
                })

        if not fragments and coco_containers:
            for c in coco_containers:
                fragments.append({
                    "mask": c["mask"],
                    "box": c["box"],
                    "seg_conf": c["conf"],
                    "area": c["area"],
                })

        if not fragments:
            total_ms = (time.perf_counter() - t_start) * 1000.0
            self.last_timing_ms = {
                "preprocess_ms": round((t_pre - t_start) * 1000.0, 1),
                "seg_ms": round((t_seg - t_pre) * 1000.0, 1),
                "cls_ms": 0.0,
                "post_ms": 0.0,
                "total_ms": round(total_ms, 1),
                "fps": round(1000.0 / max(1.0, total_ms), 1),
                "resolved_scene_mode": scene_mode,
            }
            return raw_img, []

        whole_prob = self._probs_batch([img_infer])[0]
        whole_top1, whole_conf, _, _ = self._top2(whole_prob)
        is_multi_small_cups = (whole_top1 == "Banh beo" and whole_conf >= 0.65 and len(fragments) >= 4)

        # Xác định chế độ cảnh chụp thực tế: 'single' (Đơn món) hoặc 'tray' (Mâm cơm nhiều món)
        if scene_mode == "single":
            resolved_mode = "single"
        elif scene_mode == "tray" or not group_dishes or is_multi_small_cups:
            resolved_mode = "tray"
        else:
            resolved_mode = (
                "tray"
                if self._infer_is_multi_dish_tray(
                    fragments, coco_containers, img_area, h, w, whole_conf=whole_conf
                )
                else "single"
            )

        if not group_dishes:
            # Khử trùng lặp Mask-NMS cho các mặt nạ chồng lấn trên cùng 1 chén/vật thể
            kept_frags = []
            for f in sorted(fragments, key=lambda x: -x["seg_conf"]):
                if f["seg_conf"] < conf_threshold * 0.75:
                    continue
                if any(_mask_iou(f["mask"], kf["mask"]) >= 0.45 for kf in kept_frags):
                    continue
                kept_frags.append(f)
            dish_regions = [(f["mask"], f["box"], f["seg_conf"], None) for f in kept_frags]
        else:
            dish_regions = self._cluster_dish_fragments(
                img_infer,
                fragments,
                coco_containers,
                conf_threshold,
                strict_tray=(resolved_mode == "tray"),
            )

        if not dish_regions:
            return raw_img, []

        # ── Phân loại từng thực thể món ăn ──
        crops = []
        pad_ratio = 0.10 if resolved_mode == "tray" else self.crop_pad
        for raw_m_u8, box, _, _ in dish_regions:
            x1, y1, x2, y2 = box
            pw = (x2 - x1) * pad_ratio
            ph = (y2 - y1) * pad_ratio
            cx1 = int(max(0, x1 - pw))
            cy1 = int(max(0, y1 - ph))
            cx2 = int(min(w, x2 + pw))
            cy2 = int(min(h, y2 + ph))
            crop = img_infer[cy1:cy2, cx1:cx2]
            crops.append(crop if crop.size > 0 else img_infer)

        crop_probs = self._probs_batch(crops)
        t_cls = time.perf_counter()

        class_ids = {name: i for i, name in self.cls.names.items()}
        single_main_dish = (len(dish_regions) == 1 and resolved_mode == "single")

        # ── Hậu kỳ Mask linh hoạt theo Class & Trích xuất Hình học ──
        detections = []
        for (raw_m_u8, raw_box, sc, matched_cont), p_crop in zip(dish_regions, crop_probs):
            box_ratio = _box_area(raw_box) / img_area
            if single_main_dish or box_ratio >= 0.42:
                eff_ctx = max(float(context_weight), 0.55)
            elif resolved_mode == "tray" and len(dish_regions) >= 2:
                # Trên mâm cơm nhiều món khác nhau, hạn chế ngữ cảnh toàn ảnh để không gán trùng tên 1 món cho cả mâm
                eff_ctx = min(float(context_weight), 0.10)
            else:
                eff_ctx = float(context_weight)

            p = (1.0 - eff_ctx) * p_crop + eff_ctx * whole_prob if eff_ctx > 0 else p_crop
            name, conf, alt, alt_conf = self._top2(p)
            cid = class_ids.get(name, -1)

            processed_mask = postprocess_mask_by_class(
                raw_m_u8,
                class_name=name,
                class_id=cid,
                img_bgr=img_infer,
                container_mask=matched_cont,
            )
            final_box = _box_from_mask(processed_mask)
            if _box_area(final_box) == 0:
                processed_mask = raw_m_u8
                final_box = raw_box

            pp_iou, pp_dice = compute_mask_iou_and_dice(raw_m_u8, processed_mask)
            pp_cfg = get_class_postprocess_config(class_name=name, class_id=cid)
            geom = extract_mask_geometry(processed_mask, box=final_box)

            detections.append({
                "class_id": cid,
                "class_name": name,
                "confidence": conf,
                "seg_confidence": float(sc),
                "alt_name": alt,
                "alt_confidence": alt_conf,
                "mask": processed_mask,
                "raw_mask": raw_m_u8,
                "postprocess_group": pp_cfg["group"],
                "postprocess_label": pp_cfg["group_label"],
                "morph_kernel": pp_cfg["kernel_size"] if pp_cfg["use_morph"] else None,
                "postprocess_iou": pp_iou,
                "postprocess_dice": pp_dice,
                "scene_mode": resolved_mode,
                "box": final_box,
                "bbox_x": geom["bbox_x"],
                "bbox_y": geom["bbox_y"],
                "bbox_area": geom["bbox_area"],
                "cnt_area": geom["cnt_area"],
                "perimeter_px": geom["perimeter_px"],
                "circularity": geom["circularity"],
                "area_ratio": geom["area_ratio"],
                "g_b": geom["g_b"],
                "tilt_angle_deg": geom["tilt_angle_deg"],
            })

        detections.sort(key=lambda d: (d["box"][1] // 80, d["box"][0]))
        t_end = time.perf_counter()
        total_ms = (t_end - t_start) * 1000.0
        self.last_timing_ms = {
            "preprocess_ms": round((t_pre - t_start) * 1000.0, 1),
            "seg_ms": round((t_seg - t_pre) * 1000.0, 1),
            "cls_ms": round((t_cls - t_seg) * 1000.0, 1),
            "post_ms": round((t_end - t_cls) * 1000.0, 1),
            "total_ms": round(total_ms, 1),
            "fps": round(1000.0 / max(1.0, total_ms), 1),
            "resolved_scene_mode": resolved_mode,
        }
        return raw_img, detections

    def _cluster_dish_fragments(self, img, fragments, coco_containers, conf_threshold, strict_tray=False):
        """
        Gom cụm không gian thông minh hỗ trợ cả 2 trường hợp:
          - `strict_tray=False` (Đơn món): Gom toàn bộ thành phần trên đĩa thành 1 Dish Instance.
          - `strict_tray=True`  (Mâm cơm nhiều món): Neo theo từng tô/đĩa riêng biệt và giữ lại
            tất cả các món ăn trên mâm cơm, không gộp xuyên qua 2 bát tách rời.
        """
        h, w = img.shape[:2]
        img_area = float(h * w)
        n = len(fragments)

        # Gán mỗi fragment vào chiếc tô/chén COCO khớp nhất (nếu có) để ngăn gộp xuyên qua 2 tô khác nhau
        vessels = [c for c in coco_containers if c.get("is_vessel")]
        frag_vessel = [None] * n
        for i, f in enumerate(fragments):
            best_v, best_ratio = None, 0.0
            for v_idx, v in enumerate(vessels):
                inter = float(np.logical_and(v["mask"] > 0, f["mask"] > 0).sum())
                ratio = inter / max(1.0, float(f["area"]))
                if ratio >= 0.35 and ratio > best_ratio:
                    best_ratio = ratio
                    best_v = v_idx
            frag_vessel[i] = best_v

        parent = list(range(n))

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a, b):
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra

        gap_px = int(round(min(h, w) * 0.055 if strict_tray else max(h, w) * 0.14))

        # 1) Gộp các mảnh cùng nằm trong một chiếc tô/chén độc lập
        for v_idx in range(len(vessels)):
            members = [i for i, fv in enumerate(frag_vessel) if fv == v_idx]
            for m_idx in members[1:]:
                union(members[0], m_idx)

        # 2) Gộp không gian có kiểm tra rào cản biên tô/chén
        for i in range(n):
            for j in range(i + 1, n):
                vi, vj = frag_vessel[i], frag_vessel[j]
                # Nếu 2 mảnh đã thuộc 2 tô/chén rời nhau trên mâm cơm -> TUYỆT ĐỐI không gộp!
                if vi is not None and vj is not None and vi != vj:
                    if _mask_iou(vessels[vi]["mask"], vessels[vj]["mask"]) < 0.20:
                        continue
                if _boxes_should_merge(
                    fragments[i]["box"], fragments[j]["box"],
                    fragments[i]["mask"], fragments[j]["mask"],
                    gap_px,
                    strict_tray=strict_tray,
                ):
                    union(i, j)

        clusters_map = {}
        for i, f in enumerate(fragments):
            r = find(i)
            clusters_map.setdefault(r, []).append(f)

        clusters = []
        for group in clusters_map.values():
            u_mask = np.zeros((h, w), dtype=np.uint8)
            max_sc = 0.0
            for f in group:
                u_mask = np.maximum(u_mask, f["mask"])
                max_sc = max(max_sc, f["seg_conf"])
            box = _box_from_mask(u_mask)
            clusters.append({
                "mask": u_mask,
                "box": box,
                "seg_conf": max_sc,
                "area": int(u_mask.sum()),
            })

        clusters.sort(key=lambda c: -c["area"])
        if not clusters:
            return []

        if strict_tray:
            # Trên mâm cơm nhiều món: giữ các cụm món ăn chính (>= 2.5% diện tích ảnh), loại bỏ đốm vụn nhỏ
            main_clusters = [
                c for idx, c in enumerate(clusters)
                if idx == 0 or ((c["area"] / img_area) >= 0.025 and c["seg_conf"] >= conf_threshold * 0.75)
            ]
        else:
            main_area = clusters[0]["area"]
            main_clusters = []
            side_clusters = []
            for idx, c in enumerate(clusters):
                area_ratio = c["area"] / img_area
                rel_ratio = c["area"] / float(max(1, main_area))
                if idx > 0 and (area_ratio < 0.085 or rel_ratio < 0.25):
                    side_clusters.append(c)
                elif c["seg_conf"] >= conf_threshold * 0.75 or idx == 0:
                    main_clusters.append(c)

            if not main_clusters:
                main_clusters = [clusters[0]]

            near_dish_gap = int(round(max(h, w) * 0.05))
            for sc in side_clusters:
                best_main = min(
                    main_clusters,
                    key=lambda mc: np.hypot(
                        0.5 * (mc["box"][0] + mc["box"][2]) - 0.5 * (sc["box"][0] + sc["box"][2]),
                        0.5 * (mc["box"][1] + mc["box"][3]) - 0.5 * (sc["box"][1] + sc["box"][3]),
                    ),
                )
                if _boxes_should_merge(best_main["box"], sc["box"], best_main["mask"], sc["mask"], near_dish_gap):
                    best_main["mask"] = np.maximum(best_main["mask"], sc["mask"])
                    best_main["box"] = _box_from_mask(best_main["mask"])
                    best_main["area"] = int(best_main["mask"].sum())

        final_dishes = []
        for mc in main_clusters:
            matched_cont = None
            best_iou = 0.0
            for cont in coco_containers:
                inter = int(np.logical_and(mc["mask"] > 0, cont["mask"] > 0).sum())
                if inter > best_iou and inter >= 0.25 * mc["area"]:
                    best_iou = inter
                    matched_cont = cont["mask"]

            final_dishes.append((mc["mask"], mc["box"], mc["seg_conf"], matched_cont))

        return final_dishes
