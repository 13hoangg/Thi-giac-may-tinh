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
    evaluate_steep_tilt,
    estimate_monocular_depth_map,
    detect_reference_card,
)
from capture_quality import (
    diagnose_capture_quality,
    restore_capture_image,
    analyze_mask_boundary_crop,
    analyze_broth_chroma,
    rotate_image_cw,
)


# Các lớp dụng cụ chứa cá nhân / đồ ăn trong COCO (tách riêng dining table id=60 và vật thể nền/nội thất)
COCO_CONTAINER_IDS = {41, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55}
COCO_BOWL_CUP_IDS = {41, 45}  # cup nông / bowl dùng để neo từng bát trên mâm cơm
COCO_UTENSIL_IDS = {42, 43, 44}  # fork, knife, spoon -> loại bỏ đũa/muỗng/nĩa khỏi mặt nạ thực phẩm
COCO_DRINK_NONFOOD_IDS = {39, 40}  # bottle, wine glass -> loại bỏ chai tương/ly nước khỏi mặt nạ thức ăn
COCO_DINING_TABLE_ID = 60  # dining table -> phát hiện mặt bàn ăn rộng để chặn mask nuốt trùm bàn
COCO_POTTED_PLANT_ID = 58  # potted plant -> chậu cây cảnh nền phòng (xét theo độ tin cậy / vị trí ngoài bàn)
COCO_SCENE_NONFOOD_IDS = {
    0, 13, 24, 26, 28, 56, 57, 59, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79,
}  # người, ghế, ghế băng, túi xách, đồ điện tử, bình hoa, sách, hộp... -> TUYỆT ĐỐI không phải thực phẩm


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
        "keep_main_bowl": True,
    },
    "bun_bo_hue": {
        "class_id": 4,
        "group": 2,
        "group_label": "Nhóm 2: Rời rạc / Món nước",
        "use_morph": True,
        "kernel_size": (7, 7),
        "recover_components": False,
        "keep_main_bowl": True,
    },
    "bun_rieu": {
        "class_id": 5,
        "group": 2,
        "group_label": "Nhóm 2: Rời rạc / Món nước",
        "use_morph": True,
        "kernel_size": (7, 7),
        "recover_components": False,
        "keep_main_bowl": True,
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


def _is_background_slab(
    mask_u8,
    img_bgr=None,
    coco_containers=None,
    nonfood_mask=None,
    table_mask=None,
    has_scene_furniture=False,
):
    """
    Phát hiện và loại bỏ tổng quát các mặt nạ nuốt trùm mặt bàn / nền phòng (bất kể chất liệu gỗ, đá,
    nhựa xanh, khăn trải bàn trắng/đen hay chậu cây ghế ngồi), đồng thời bảo vệ tuyệt đối món ăn
    đơn lẻ chụp cận cảnh mất góc / tràn 4 mép (kể cả khi COCO gắn nhãn nhiều topping trên 1 đĩa).
    """
    h, w = mask_u8.shape[:2]
    img_area = float(h * w)
    m_sum = int(mask_u8.sum())
    if m_sum == 0:
        return True
    area_ratio = m_sum / img_area
    if area_ratio > 0.96:
        return True

    # ── QUY TẮC CẤU TRÚC 1 (tổng quát mọi màu bàn): Mask lớn nuốt trùm nhiều tô/chén vật lý rời nhau ──
    # Chỉ xét tô/chén thực (`is_vessel` = bowl/cup), TUYỆT ĐỐI không tính topping thức ăn trên 1 đĩa!
    union_ves_in_m = 0
    best_single_ves_cover = 0.0
    inside_vessels = []
    if coco_containers:
        union_v = np.zeros((h, w), dtype=np.uint8)
        for c in coco_containers:
            if not c.get("is_vessel"):
                continue
            cm = c["mask"]
            inter = int(np.logical_and(mask_u8 > 0, cm > 0).sum())
            if inter <= 0:
                continue
            cover_of_m = inter / float(m_sum)
            best_single_ves_cover = max(best_single_ves_cover, cover_of_m)
            if inter >= 0.55 * max(1, c["area"]) and c["area"] >= 0.008 * img_area:
                union_v = np.maximum(union_v, cm)
                if all(_mask_iou(cm, prev["mask"]) < 0.14 for prev in inside_vessels):
                    inside_vessels.append(c)
        union_ves_in_m = int(np.logical_and(mask_u8 > 0, union_v > 0).sum())
        has_room_clutter = bool(
            has_scene_furniture
            or (nonfood_mask is not None and nonfood_mask.shape == (h, w) and nonfood_mask.sum() >= 0.015 * img_area)
        )
        if area_ratio >= 0.35 and has_room_clutter and (
            (len(inside_vessels) >= 3 and (union_ves_in_m / float(m_sum)) < 0.58)
            or (has_scene_furniture and len(inside_vessels) >= 2 and (union_ves_in_m / float(m_sum)) < 0.50)
        ):
            return True

    # ── QUY TẮC CẤU TRÚC 2: Cảnh bàn ăn phòng rộng (có bàn + ghế/chậu cây/ly nước) bị nuốt thành 1 khối ──
    nf_ov = 0.0
    if nonfood_mask is not None and nonfood_mask.shape == (h, w) and nonfood_mask.sum() > 0:
        nf_ov = float(np.logical_and(mask_u8 > 0, nonfood_mask > 0).sum()) / float(m_sum)

    if (
        has_scene_furniture
        and table_mask is not None
        and table_mask.shape == (h, w)
        and table_mask.sum() >= 0.20 * img_area
    ):
        tb_ov = float(np.logical_and(mask_u8 > 0, table_mask > 0).sum()) / float(m_sum)
        tb_iou = _mask_iou(mask_u8, table_mask)
        # Mặt nạ trùng khớp hình dạng mặt bàn ăn COCO trên cảnh phòng rộng có ghế/cây -> chính là mặt bàn!
        if tb_iou >= 0.42 and best_single_ves_cover < 0.45:
            return True
        if area_ratio >= 0.26 and tb_ov >= 0.55 and best_single_ves_cover < 0.45:
            if nf_ov >= 0.03 or tb_iou >= 0.32 or (len(inside_vessels) >= 1 and (union_ves_in_m / float(m_sum)) < 0.48):
                return True

    # ── QUY TẮC CẤU TRÚC 3: Mask quá lớn tràn sang vật thể nền phòng (ghế, chậu cây, người, ly nước) ──
    if area_ratio >= 0.45 and nf_ov >= 0.12 and best_single_ves_cover < 0.50:
        return True

    food_rich = False
    if img_bgr is not None and area_ratio <= 0.95:
        m_bool = mask_u8 > 0
        if m_bool.any():
            hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
            H = hsv[:, :, 0][m_bool]
            S = hsv[:, :, 1][m_bool]
            # Chặn mặt bàn nhựa xanh dương / lục lam (H trong 82..140, không thuộc màu 10 món ăn)
            non_food_blue = float(np.mean((H >= 82) & (H <= 140) & (S >= 42)))
            if area_ratio > 0.58 and non_food_blue >= 0.16:
                return True

            # Chỉ tính pixel thực phẩm nằm NGOÀI dải xanh dương/lục lam
            valid_food_sat = ((H < 82) | (H > 140)) & (S >= 52)
            warm_food_sat = ((H <= 42) | (H >= 155)) & (S >= 42)
            sat_ratio = float(np.mean(valid_food_sat))
            warm_ratio = float(np.mean(warm_food_sat))
            if area_ratio > 0.84:
                # Tràn khung > 84% (như Phở cận cảnh): bắt buộc có tỷ lệ sắc ấm/nâu/đỏ/vàng món ăn >= 20%
                # để loại bỏ tàu lá chuối xanh thuần tràn khung (Xôi xéo).
                food_rich = warm_ratio >= 0.20
            else:
                food_rich = (sat_ratio >= 0.25) and (warm_ratio >= 0.10 or sat_ratio >= 0.38)

    if area_ratio > 0.80 and not food_rich:
        return True
    c = max(4, min(h, w) // 24)
    corners = sum([
        mask_u8[:c, :c].mean() > 0.4,
        mask_u8[:c, -c:].mean() > 0.4,
        mask_u8[-c:, :c].mean() > 0.4,
        mask_u8[-c:, -c:].mean() > 0.4,
    ])
    if corners >= 3 and area_ratio > 0.45 and not food_rich:
        return True
    edges = sum([
        mask_u8[:3, :].mean() > 0.35,
        mask_u8[-3:, :].mean() > 0.35,
        mask_u8[:, :3].mean() > 0.35,
        mask_u8[:, -3:].mean() > 0.35,
    ])
    return edges >= 3 and area_ratio > 0.55 and not food_rich


def _boxes_should_merge(box_a, box_b, mask_a, mask_b, gap_px, strict_tray=False):
    """
    Kiểm tra 2 mảnh thức ăn có thuộc cùng 1 đĩa hay không.
    Khi `strict_tray=True` (chế độ mâm cơm nhiều món), kiểm tra khoảng cách biên mặt nạ thực
    thay vì chỉ dùng hộp chữ nhật bao ngoài để tránh gộp nhầm 2 tô/đĩa đặt gần nhau.
    """
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    min_a = min(_box_area(box_a), _box_area(box_b))

    if strict_tray:
        # Phải gần nhau theo hộp giới hạn trước rồi mới kiểm tra biên mặt nạ thực
        if ax2 + gap_px < bx1 or bx2 + gap_px < ax1 or ay2 + gap_px < by1 or by2 + gap_px < ay1:
            return False
        if min_a > 0 and (inter / float(min_a)) >= 0.42:
            return True
        if mask_a is not None and mask_b is not None:
            ma = (mask_a > 0).astype(np.uint8)
            mb = (mask_b > 0).astype(np.uint8)
            # Kiểm tra chồng lấn thực khi giãn nhẹ bán kính gap_px (dọc theo ranh giới tròn/elip thật)
            rk = max(3, int(round(gap_px)) | 1)
            rk = min(rk, 21)
            ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (rk, rk))
            if np.any(cv2.dilate(ma, ker, iterations=1) & mb):
                return True
            return False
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
    return dist <= max(gap_px * 1.45, diag * 0.78)


def _recover_missing_plate_components(img_bgr, seed_mask, container_mask=None, nonfood_mask=None):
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
    seed_ratio = seed.sum() / float(max(1, h * w))
    # Khi mảnh seed ban đầu bị nhỏ (chỉ bắt dưa leo / 1 góc đĩa cơm tấm), mở rộng cửa sổ tìm kiếm trên đĩa
    expand = 0.45 if seed_ratio < 0.22 else 0.22
    pad_x = int(max(16, bw * expand, w * (0.14 if seed_ratio < 0.22 else 0.0)))
    pad_y = int(max(16, bh * expand, h * (0.14 if seed_ratio < 0.22 else 0.0)))
    rx1, ry1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
    rx2, ry2 = min(w, x2 + pad_x), min(h, y2 + pad_y)

    roi_bgr = img_bgr[ry1:ry2, rx1:rx2]
    rh, rw = roi_bgr.shape[:2]
    if rh < 20 or rw < 20:
        return seed

    roi_seed = seed[ry1:ry2, rx1:rx2].copy()
    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    H = hsv[:, :, 0]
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
    not_blue_table = ~((H >= 82) & (H <= 140) & (S >= 42))
    food_pixels = (
        not_blue_table
        & (
            ((S >= 52) & (V >= 38) & (V <= 242))
            | ((chroma >= 16.0) & (dist_bg >= 28.0) & (V >= 38) & (V <= 240))
        )
    ).astype(np.uint8)

    if container_mask is not None and container_mask.sum() > 0:
        # Chỉ giới hạn trong container_mask khi container thực sự lớn hơn vùng seed (tránh ca COCO nhận nhầm
        # lát dưa leo / thành phần nhỏ làm bowl khiến cắt cụt toàn bộ phần cơm, sườn, bì còn lại trên đĩa)
        if int(container_mask.sum()) >= max(int(seed.sum() * 1.35), int(0.16 * h * w)):
            roi_cont = (container_mask[ry1:ry2, rx1:rx2] > 0).astype(np.uint8)
            k_er = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
            inner_cont = cv2.erode(roi_cont, k_er, iterations=1)
            if inner_cont.sum() > 0:
                food_pixels &= inner_cont

    # Loại bỏ bề mặt đĩa sứ trắng trơn và vật thể nền/đồ uống để không loang ra mặt bàn hoặc ghế/cây
    white_plate = (S < 26) & (V > 155)
    food_pixels = (food_pixels & (~white_plate)).astype(np.uint8)
    if border_ring.sum() >= 40:
        # Không bù các điểm ảnh trùng màu nền ngoài (như mặt bàn gỗ nâu/vàng bao quanh đĩa)
        food_pixels = (food_pixels & (dist_bg >= 22.0)).astype(np.uint8)
    if nonfood_mask is not None and nonfood_mask.shape == (h, w) and nonfood_mask.sum() > 0:
        roi_nf = nonfood_mask[ry1:ry2, rx1:rx2] > 0
        food_pixels = (food_pixels & (~roi_nf)).astype(np.uint8)

    near_frac = 0.09 if seed_ratio < 0.22 else 0.04
    k_near = int(np.clip(round(near_frac * max(bw, bh)), 9, 35)) | 1
    near_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_near, k_near))
    near_zone = cv2.dilate(roi_seed, near_k, iterations=1)

    if seed_ratio < 0.22:
        # Khi seed ban đầu chỉ bắt 1 góc đĩa (như dưa leo trên đĩa cơm tấm):
        # nối nhẹ các mảng thức ăn liền kề (sườn, bì, chả, trứng) bên trong lòng đĩa rồi lấy toàn bộ cụm
        # chạm near_zone nhưng KHÔNG chạm viền ngoài ảnh (ngăn chảy lan ra mặt bàn gỗ)
        k_bridge = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        food_bridged = cv2.morphologyEx(food_pixels, cv2.MORPH_CLOSE, k_bridge, iterations=1)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(food_bridged, connectivity=8)
        min_comp_area = max(80, int(roi_seed.sum() * 0.03))
        valid_add = np.zeros_like(roi_seed)
        for lbl in range(1, num_labels):
            area_l = int(stats[lbl, cv2.CC_STAT_AREA])
            if area_l < min_comp_area:
                continue
            comp_m = (labels == lbl)
            if not np.any(comp_m & (near_zone > 0)):
                continue
            # Tránh loang ra mặt bàn nếu cụm bù khuyết chạm sát biên ngoài khung ảnh toàn cục
            cx_l = int(stats[lbl, cv2.CC_STAT_LEFT])
            cy_l = int(stats[lbl, cv2.CC_STAT_TOP])
            cw_l = int(stats[lbl, cv2.CC_STAT_WIDTH])
            ch_l = int(stats[lbl, cv2.CC_STAT_HEIGHT])
            touches_global_edge = (
                (rx1 + cx_l <= 2)
                or (ry1 + cy_l <= 2)
                or (rx1 + cx_l + cw_l >= w - 2)
                or (ry1 + cy_l + ch_l >= h - 2)
            )
            if touches_global_edge:
                continue
            # Không bù mảng nền bàn tối gần đen (V trung vị < 58)
            if float(np.median(V[comp_m])) < 58.0:
                continue
            valid_add[comp_m & (food_pixels > 0)] = 1
    else:
        candidate_add = food_pixels & near_zone
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(candidate_add, connectivity=8)
        min_comp_area = max(60, int(roi_seed.sum() * 0.025))
        valid_add = np.zeros_like(roi_seed)
        for lbl in range(1, num_labels):
            if stats[lbl, cv2.CC_STAT_AREA] >= min_comp_area:
                valid_add[labels == lbl] = 1

    merged_roi = np.maximum(roi_seed, valid_add)
    # Chặn an toàn: không để nhánh bù khuyết phình quá 3x seed và > 32% toàn ảnh (tránh loang mặt bàn gỗ)
    if int(valid_add.sum()) > max(int(roi_seed.sum() * 3.0), int(0.32 * h * w)):
        return seed
    out = seed.copy()
    out[ry1:ry2, rx1:rx2] = merged_roi
    return out


def _remove_utensil_slivers(mask_u8, utensil_mask=None):
    """
    Loại bỏ các dải đũa / muỗng / thìa mảnh (từ COCO fork/knife/spoon hoặc thành phần tách rời
    dạng thanh mảnh tỷ lệ cạnh >= 3.8) bám ngoài mặt món ăn để không kéo giãn Bounding Box.
    """
    m = (np.asarray(mask_u8) > 0).astype(np.uint8)
    if m.sum() == 0:
        return m
    h, w = m.shape[:2]

    if utensil_mask is not None and utensil_mask.shape == m.shape and utensil_mask.sum() > 0:
        cleaned = (m & (utensil_mask == 0)).astype(np.uint8)
        if cleaned.sum() >= int(m.sum() * 0.65):
            m = cleaned

    num_l, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if num_l <= 2:
        return m

    areas = stats[1:, cv2.CC_STAT_AREA]
    max_a = int(np.max(areas))
    out = np.zeros_like(m)
    for lbl in range(1, num_l):
        a_i = int(stats[lbl, cv2.CC_STAT_AREA])
        if a_i == max_a:
            out[labels == lbl] = 1
            continue
        if a_i < int(max_a * 0.25):
            comp = (labels == lbl).astype(np.uint8)
            cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if cnts:
                rect = cv2.minAreaRect(max(cnts, key=cv2.contourArea))
                rw, rh = rect[1]
                long_s, short_s = max(rw, rh), min(rw, rh)
                aspect = long_s / max(1.0, short_s)
                if aspect >= 3.6 and short_s <= min(h, w) * 0.09:
                    continue
        out[labels == lbl] = 1
    return out if out.sum() > 0 else m


def postprocess_mask_by_class(
    raw_mask,
    class_name=None,
    class_id=None,
    img_bgr=None,
    container_mask=None,
    utensil_mask=None,
    nonfood_mask=None,
    allow_plate_recovery=True,
    use_tiny_kernel_for_solid=False,
):
    """
    Hàm xử lý hậu kỳ Mask linh hoạt theo Class (Class-specific Post-processing):
      - Loại bỏ dải dụng cụ (đũa/muỗng/nĩa) tách rời khỏi mặt nạ thực phẩm.
      - Nhóm 1 (Khối rắn, rõ viền): giữ nguyên biên sắc nét gốc của YOLOv8-seg.
      - Nhóm 2 (Rời rạc, lỏng): đóng hình thái học với kernel vừa phải (7x7 hoặc 9x9);
        riêng nhóm món nước (Phở, Bún bò Huế, Bún riêu) chỉ giữ thành phần tô chính liên thông.
    """
    mask_u8 = (np.asarray(raw_mask) > 0).astype(np.uint8)
    if mask_u8.sum() == 0:
        return mask_u8

    mask_u8 = _remove_utensil_slivers(mask_u8, utensil_mask=utensil_mask)

    cfg = get_class_postprocess_config(class_name=class_name, class_id=class_id)
    group = cfg["group"]

    if group == 1 or not cfg.get("use_morph", False):
        if use_tiny_kernel_for_solid:
            k_tiny = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            return cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, k_tiny, iterations=1)
        return mask_u8.copy()

    working_mask = mask_u8.copy()
    if cfg.get("keep_main_bowl", False):
        # Cứu hộ lòng tô khi YOLOv8-Seg bị phân vùng thiếu nặng (< 40% diện tích tô COCO chứa nó,
        # ví dụ ca Bún bò Huế trên bàn xanh chỉ bắt mỗi đôi đũa + 1 lát thịt):
        if container_mask is not None and container_mask.sum() > 0:
            cont_u8 = (np.asarray(container_mask) > 0).astype(np.uint8)
            cont_area = int(cont_u8.sum())
            if cont_area >= int(max(1, working_mask.sum()) * 2.2):
                cx1, cy1, cx2, cy2 = _box_from_mask(cont_u8)
                er_k = int(np.clip(round(min(cx2 - cx1, cy2 - cy1) * 0.08), 7, 29)) | 1
                inner_bowl = cv2.erode(
                    cont_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (er_k, er_k)), iterations=1
                )
                if utensil_mask is not None and utensil_mask.shape == inner_bowl.shape and utensil_mask.sum() > 0:
                    inner_bowl = (inner_bowl & (utensil_mask == 0)).astype(np.uint8)
                if inner_bowl.sum() > working_mask.sum():
                    working_mask = np.maximum(working_mask, inner_bowl)

        # Nhóm món nước (Phở, Bún bò Huế, Bún riêu): chỉ giữ thành phần tô chính lớn nhất
        # (hoặc nửa tô lớn >= 35% khi đũa vắt ngang), loại bỏ hoàn toàn đĩa chanh ớt, chén chấm và muỗng.
        num_l, labels, stats, _ = cv2.connectedComponentsWithStats(working_mask, connectivity=8)
        if num_l > 2:
            areas = stats[1:, cv2.CC_STAT_AREA]
            max_a = int(np.max(areas))
            filtered = np.zeros_like(working_mask)
            for lbl in range(1, num_l):
                a_i = int(stats[lbl, cv2.CC_STAT_AREA])
                if a_i == max_a or a_i >= int(max_a * 0.35):
                    filtered[labels == lbl] = 1
            if filtered.sum() > 0:
                working_mask = filtered

    if allow_plate_recovery and cfg.get("recover_components", False) and img_bgr is not None:
        working_mask = _recover_missing_plate_components(
            img_bgr, working_mask, container_mask=container_mask, nonfood_mask=nonfood_mask
        )

    kx, ky = cfg.get("kernel_size", (7, 7))
    kx = min(9, max(3, int(kx) | 1))
    ky = min(9, max(3, int(ky) | 1))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kx, ky))
    closed_mask = cv2.morphologyEx(working_mask, cv2.MORPH_CLOSE, kernel, iterations=1)

    final_mask = np.maximum(closed_mask, working_mask)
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
                 crop_pad=0.15, min_area_ratio=0.0025):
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
        self.last_capture_diag = {}
        self.last_restore_actions = []
        self.last_restored_bgr = None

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
        """
        Dùng `yolov8n-seg.pt` trích xuất ngữ nghĩa toàn cảnh bàn ăn:
          - `containers`: các tô/đĩa/món ăn thực (`bowl`, `cup` nông, food classes)
          - `utensil_mask`: đũa/muỗng/nĩa (`fork`, `knife`, `spoon`)
          - `nonfood_mask`: vật thể không phải đồ ăn (`bottle`, `wine glass`, ly nước đứng, `chair`,
            `potted plant` nền, `person`, `couch`, `bench`, `vase`, túi xách, hộp/đồ điện tử...)
          - `table_mask`: mặt bàn ăn (`dining table` id=60) dùng để nhận diện cảnh bàn rộng & chặn nuốt bàn
        """
        empty_m = np.zeros((h, w), dtype=np.uint8)
        if self.coco_seg is None:
            return [], empty_m, empty_m.copy(), empty_m.copy(), False
        try:
            res = self.coco_seg(img, conf=0.20, retina_masks=True, verbose=False)[0]
        except Exception:
            return [], empty_m, empty_m.copy(), empty_m.copy(), False
        if res.masks is None or res.boxes is None or len(res.boxes) == 0:
            return [], empty_m, empty_m.copy(), empty_m.copy(), False

        masks = res.masks.data.cpu().numpy()
        boxes = res.boxes.xyxy.cpu().numpy()
        cls_ids = res.boxes.cls.cpu().numpy().astype(int)
        confs = res.boxes.conf.cpu().numpy()

        containers = []
        utensil_mask = np.zeros((h, w), dtype=np.uint8)
        nonfood_mask = np.zeros((h, w), dtype=np.uint8)
        furniture_mask = np.zeros((h, w), dtype=np.uint8)
        table_mask = np.zeros((h, w), dtype=np.uint8)
        plant_cands = []
        img_area = float(h * w)

        # Lượt 1: lấy mặt bàn ăn COCO (`dining table`) trước để định vị ngữ cảnh bàn rộng
        for m, cid, cf in zip(masks, cls_ids, confs):
            if int(cid) == COCO_DINING_TABLE_ID and float(cf) >= 0.25:
                if m.shape != (h, w):
                    m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
                table_mask = np.maximum(table_mask, (m > 0.5).astype(np.uint8))

        has_wide_table = (table_mask.sum() / img_area) >= 0.22
        min_cont_ratio = 0.008 if has_wide_table else 0.015

        for m, b, cid, cf in zip(masks, boxes, cls_ids, confs):
            cid_int = int(cid)
            cf_f = float(cf)
            if cid_int == COCO_DINING_TABLE_ID:
                continue
            if cid_int in COCO_UTENSIL_IDS:
                if m.shape != (h, w):
                    m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
                utensil_mask = np.maximum(utensil_mask, (m > 0.5).astype(np.uint8))
                continue
            if cid_int in COCO_DRINK_NONFOOD_IDS:
                if m.shape != (h, w):
                    m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
                nonfood_mask = np.maximum(nonfood_mask, (m > 0.5).astype(np.uint8))
                continue
            if cid_int in COCO_SCENE_NONFOOD_IDS:
                if cf_f >= 0.25:
                    if m.shape != (h, w):
                        m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
                    f_u8 = (m > 0.5).astype(np.uint8)
                    nonfood_mask = np.maximum(nonfood_mask, f_u8)
                    furniture_mask = np.maximum(furniture_mask, f_u8)
                continue
            if cid_int == COCO_POTTED_PLANT_ID:
                if m.shape != (h, w):
                    m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
                plant_cands.append(((m > 0.5).astype(np.uint8), cf_f))
                continue
            if cid_int not in COCO_CONTAINER_IDS:
                continue
            if m.shape != (h, w):
                m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
            m_u8 = (m > 0.5).astype(np.uint8)
            bx1, by1, bx2, by2 = [float(v) for v in b]
            bw_b, bh_b = max(1.0, bx2 - bx1), max(1.0, by2 - by1)
            cy_b = 0.5 * (by1 + by2)
            # Ly nước / cốc trà đá đứng (COCO cup=41 dáng cao hoặc nằm ở vùng nền trên) -> loại khỏi đồ ăn
            cup_ar_thr = 0.88 if has_wide_table else 1.05
            cup_cy_thr = 0.48 if has_wide_table else 0.42
            if cid_int == 41 and (bh_b / bw_b >= cup_ar_thr or cy_b < cup_cy_thr * h):
                nonfood_mask = np.maximum(nonfood_mask, m_u8)
                continue
            if _is_background_slab(m_u8, img_bgr=img):
                continue
            area_ratio = m_u8.sum() / img_area
            if area_ratio < min_cont_ratio or area_ratio > 0.85:
                continue
            containers.append({
                "mask": m_u8,
                "box": tuple(int(round(v)) for v in b),
                "cid": cid_int,
                "is_vessel": cid_int in COCO_BOWL_CUP_IDS,
                "conf": cf_f,
                "area": int(m_u8.sum()),
            })

        # Chậu cây cảnh (`potted plant`): đưa vào nonfood_mask nếu độ tin cậy >= 0.32 HOẶC nằm ngoài mặt bàn ăn
        for pm, pcf in plant_cands:
            tb_ov = (
                float(np.logical_and(pm > 0, table_mask > 0).sum()) / max(1.0, float(pm.sum()))
                if has_wide_table
                else 0.0
            )
            if pcf >= 0.32 or (has_wide_table and tb_ov < 0.35):
                nonfood_mask = np.maximum(nonfood_mask, pm)
                furniture_mask = np.maximum(furniture_mask, pm)

        # Bảo vệ tô/chén thức ăn thật (bowl=45) khỏi bị xóa nhầm bởi bàn tay người cầm tô hoặc ghế sau lưng
        if nonfood_mask.sum() > 0 and containers:
            vessel_protect = np.zeros((h, w), dtype=np.uint8)
            for c in containers:
                if c.get("cid") == 45 and c["conf"] >= 0.30:
                    vessel_protect = np.maximum(vessel_protect, c["mask"])
            if vessel_protect.sum() > 0:
                nonfood_mask = (nonfood_mask & (vessel_protect == 0)).astype(np.uint8)

        if utensil_mask.sum() > 0:
            k_u = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            utensil_mask = cv2.dilate(utensil_mask, k_u, iterations=1)
        if nonfood_mask.sum() > 0:
            k_nf = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            nonfood_mask = cv2.dilate(nonfood_mask, k_nf, iterations=1)
        has_scene_furniture = (furniture_mask.sum() / img_area) >= 0.015
        return containers, utensil_mask, nonfood_mask, table_mask, has_scene_furniture

    def _infer_is_multi_dish_tray(
        self,
        fragments,
        coco_containers,
        img_area,
        h,
        w,
        whole_conf=0.0,
        table_mask=None,
        is_wide_room_table=False,
    ):
        """
        Tự động nhận biết ảnh chụp là 1 Đĩa món ăn đơn lẻ hay 1 Mâm cơm / Bàn ăn nhiều món:
          - Cảnh bàn ăn rộng toàn phòng (`is_wide_room_table`: có bàn + ghế/cây và không có tô lớn cận cảnh)
            có >= 2 tô/đĩa rời nhau hoặc >= 3 cụm tách biệt -> `tray`.
          - >= 3 tô/chén độc lập (`bowl`/`cup >= 1%` ảnh) -> `tray` (mâm Bánh bèo / mẹt nhiều chén).
          - >= 2 tô/đĩa chính cỡ lớn (`>= 8%` ảnh) hoặc mâm ngang rộng (`w/h >= 1.65`) -> `tray`.
          - Bảo vệ tuyệt đối ảnh đơn món cận cảnh (1 đĩa Cơm tấm nhiều topping, 1 tô Phở + chén chấm nhỏ).
        """
        wide_tray_frame = (w / float(max(1, h))) >= 1.65
        strong_single_prior = (float(whole_conf) >= 0.90) and (not wide_tray_frame) and (not is_wide_room_table)

        # 1) >= 4 tô/chén độc lập HOẶC >= 3 tô/chén ngang cỡ (khi KHÔNG có bằng chứng đơn món rõ nét,
        #    và KHÔNG phải 1 tô chính cỡ lớn >= 25% kèm vài chén nước chấm/ớt nhỏ < 30% tô chính)
        small_vessels = [c for c in coco_containers if c.get("is_vessel") and c["area"] >= 0.010 * img_area]
        small_vessels.sort(key=lambda x: -x["area"])
        distinct_small_v = []
        for v in small_vessels:
            if all(_mask_iou(v["mask"], dv["mask"]) < 0.12 for dv in distinct_small_v):
                distinct_small_v.append(v)
        dominant_single_bowl = bool(
            len(distinct_small_v) >= 2
            and distinct_small_v[0]["area"] >= 0.25 * img_area
            and distinct_small_v[1]["area"] < 0.30 * distinct_small_v[0]["area"]
        )
        if (not strong_single_prior) and (not dominant_single_bowl) and (
            len(distinct_small_v) >= 4
            or (
                len(distinct_small_v) >= 3
                and distinct_small_v[0]["area"] < 0.18 * img_area
                and distinct_small_v[2]["area"] >= 0.28 * distinct_small_v[0]["area"]
            )
        ):
            return True

        # 2) Cảnh bàn ăn phòng rộng (có bàn + ghế/cây nền, không có tô đơn cận cảnh >= 18%)
        if is_wide_room_table:
            tbl_c = [c for c in coco_containers if c["area"] >= 0.012 * img_area]
            tbl_c.sort(key=lambda x: -x["area"])
            distinct_tbl = []
            for c in tbl_c:
                if all(_mask_iou(c["mask"], dc["mask"]) < 0.12 for dc in distinct_tbl):
                    distinct_tbl.append(c)
            if len(distinct_tbl) >= 3 or (
                len(distinct_tbl) >= 2 and distinct_tbl[1]["area"] >= 0.22 * distinct_tbl[0]["area"]
            ):
                return True

        min_vessel_area = (0.12 if strong_single_prior else 0.08) * img_area
        min_vessel_rel = 0.55 if strong_single_prior else 0.34

        main_vessels = [c for c in coco_containers if c.get("is_vessel") and c["area"] >= min_vessel_area]
        main_vessels.sort(key=lambda x: -x["area"])
        distinct_vessels = []
        for v in main_vessels:
            if all(_mask_iou(v["mask"], dv["mask"]) < 0.12 for dv in distinct_vessels):
                distinct_vessels.append(v)
        if len(distinct_vessels) >= 2 and distinct_vessels[1]["area"] >= min_vessel_rel * distinct_vessels[0]["area"]:
            return True

        # Trên khung ảnh mâm ngang rộng (w/h >= 1.65): kiểm tra cả mọi vật thể đồ ăn/đĩa COCO tách rời nhau
        if wide_tray_frame:
            all_c = [c for c in coco_containers if c["area"] >= 0.065 * img_area]
            all_c.sort(key=lambda x: -x["area"])
            distinct_all = []
            for c in all_c:
                if all(_mask_iou(c["mask"], dc["mask"]) < 0.12 for dc in distinct_all):
                    distinct_all.append(c)
            if len(distinct_all) >= 3 or (
                len(distinct_all) >= 2 and distinct_all[1]["area"] >= 0.28 * distinct_all[0]["area"]
            ):
                return True

        # Gom thử cấp độ nội đĩa với bán kính chặt (2.6% cạnh ngắn) + tôn trọng rào cản tô COCO
        probe_gap = int(round(min(h, w) * 0.026))
        n = len(fragments)
        parent = list(range(n))

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        vessels_all = [c for c in coco_containers if c.get("is_vessel") or (is_wide_room_table and c["area"] >= 0.012 * img_area)]
        f_ves = [None] * n
        for i, f in enumerate(fragments):
            for vi, v in enumerate(vessels_all):
                if float(np.logical_and(v["mask"] > 0, f["mask"] > 0).sum()) / max(1.0, float(f["area"])) >= 0.35:
                    f_ves[i] = vi
                    break

        for i in range(n):
            for j in range(i + 1, n):
                if f_ves[i] is not None and f_ves[j] is not None and f_ves[i] != f_ves[j]:
                    if _mask_iou(vessels_all[f_ves[i]]["mask"], vessels_all[f_ves[j]]["mask"]) < 0.18:
                        continue
                ba, bb = fragments[i]["box"], fragments[j]["box"]
                if not (ba[2] + probe_gap < bb[0] or bb[2] + probe_gap < ba[0] or
                        ba[3] + probe_gap < bb[1] or bb[3] + probe_gap < ba[1]):
                    ra, rb = find(i), find(j)
                    if ra != rb:
                        parent[rb] = ra

        probe_groups = {}
        for i, f in enumerate(fragments):
            probe_groups.setdefault(find(i), []).append(f)

        # Trên bàn ăn phòng rộng có >= 3 cụm tách rời rõ rệt (mâm cỗ / nhiều chén)
        if is_wide_room_table:
            tbl_grps = [sum(f["area"] for f in g) for g in probe_groups.values() if sum(f["area"] for f in g) >= 0.015 * img_area]
            if len(tbl_grps) >= 3:
                return True

        min_cluster_area = (0.10 if strong_single_prior else (0.055 if wide_tray_frame else 0.075)) * img_area
        major_clusters = []
        for grp in probe_groups.values():
            area_sum = sum(f["area"] for f in grp)
            if area_sum >= min_cluster_area:
                xs = [0.5 * (f["box"][0] + f["box"][2]) for f in grp]
                ys = [0.5 * (f["box"][1] + f["box"][3]) for f in grp]
                major_clusters.append((area_sum, float(np.mean(xs)), float(np.mean(ys))))

        major_clusters.sort(key=lambda x: -x[0])
        if len(major_clusters) >= 3 and major_clusters[1][0] >= 0.22 * major_clusters[0][0]:
            return True
        min_rel_c = 0.48 if strong_single_prior else (0.22 if wide_tray_frame else 0.26)
        min_dist_c = (0.44 if strong_single_prior else (0.30 if wide_tray_frame else 0.36)) * max(h, w)
        if len(major_clusters) >= 2 and major_clusters[1][0] >= min_rel_c * major_clusters[0][0]:
            dist_centers = np.hypot(
                major_clusters[0][1] - major_clusters[1][1],
                major_clusters[0][2] - major_clusters[1][2],
            )
            if dist_centers >= min_dist_c:
                return True
        return False

    def _resolve_best_orientation(self, raw_img, auto_rotate=False):
        """
        Tự động phát hiện ảnh bị xoay sai hướng 90° / 180° / 270° khi bị mất thẻ EXIF:
          1) Tín hiệu vật lý ưu tiên: nếu COCO phát hiện chai/ly đứng (bottle/wine glass) đang nằm ngang
             (width/height >= 1.35), thử 90° và 270° để dựng thẳng theo trọng lực thực.
          2) Tín hiệu độ tin cậy phân loại: khi độ tin cậy góc 0° thấp (< 0.78) và góc ứng viên
             vượt trội rõ (+0.16 và >= 0.72), xoay về hướng tối ưu (0% lật nhầm ảnh đứng rõ nét).
        """
        if not auto_rotate:
            return raw_img, 0

        # Tín hiệu 1: chai/ly đồ uống bị xoay nằm ngang 90°/270°
        if self.coco_seg is not None:
            try:
                rc = self.coco_seg(raw_img, conf=0.35, verbose=False)[0]
                if rc.boxes is not None and len(rc.boxes) > 0:
                    cids = rc.boxes.cls.cpu().numpy().astype(int)
                    xyxy = rc.boxes.xyxy.cpu().numpy()
                    has_sideways_bottle = any(
                        int(ci) in COCO_DRINK_NONFOOD_IDS
                        and (b[2] - b[0]) / max(1.0, b[3] - b[1]) >= 1.35
                        for ci, b in zip(cids, xyxy)
                    )
                    if has_sideways_bottle:
                        c90 = rotate_image_cw(raw_img, 90)
                        c270 = rotate_image_cw(raw_img, 270)
                        p_pair = self._probs_batch([c90, c270])
                        s90 = float(np.max(p_pair[0])) if p_pair[0].size else 0.0
                        s270 = float(np.max(p_pair[1])) if p_pair[1].size else 0.0
                        return (c90, 90) if s90 >= s270 else (c270, 270)
            except Exception:
                pass

        p0 = self._probs_batch([raw_img])[0]
        c0 = float(np.max(p0)) if p0.size else 0.0
        if c0 >= 0.78:
            return raw_img, 0

        angles = [90, 180, 270]
        cands = [rotate_image_cw(raw_img, a) for a in angles]
        probs = self._probs_batch(cands)
        confs = [float(np.max(p)) if p.size else 0.0 for p in probs]
        best_i = int(np.argmax(confs))
        if confs[best_i] >= c0 + 0.16 and confs[best_i] >= 0.72:
            return cands[best_i], angles[best_i]
        return raw_img, 0

    def _refine_small_distant_region(self, seg_img, cls_img, raw_m_u8, box, conf_threshold):
        """
        Phóng đại 2 bước (Two-Stage ROI Zoom-In) cho ảnh chụp quá xa / món ăn quá nhỏ (< 14% khung):
          - Mở rộng khung bao +50% biên, nội suy bicubic lên cạnh 480 px và chạy lại YOLOv8-Seg
            để lấy mặt nạ sắc nét, đồng thời trả về vùng crop sắc nét cho bộ phân loại.
        """
        h, w = seg_img.shape[:2]
        x1, y1, x2, y2 = [int(v) for v in box]
        bw, bh = max(1, x2 - x1), max(1, y2 - y1)
        if min(bw, bh) < 16:
            return raw_m_u8, box, None, False

        pad_x = max(24, int(round(bw * 0.50)))
        pad_y = max(24, int(round(bh * 0.50)))
        rx1, ry1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
        rx2, ry2 = min(w, x2 + pad_x), min(h, y2 + pad_y)
        rw, rh = rx2 - rx1, ry2 - ry1
        if rw < 24 or rh < 24:
            return raw_m_u8, box, None, False

        roi_seg = seg_img[ry1:ry2, rx1:rx2]
        roi_cls = cls_img[ry1:ry2, rx1:rx2]
        scale = max(1.0, 480.0 / float(max(rw, rh)))
        up_w, up_h = int(round(rw * scale)), int(round(rh * scale))
        roi_up = cv2.resize(roi_seg, (up_w, up_h), interpolation=cv2.INTER_CUBIC)

        res_z = self.seg(roi_up, conf=min(float(conf_threshold), 0.16), retina_masks=True, verbose=False)[0]
        if res_z.masks is None or res_z.boxes is None or len(res_z.boxes) == 0:
            # Ít nhất vẫn trả về crop phóng đại bicubic sắc nét cho nhánh phân loại
            crop_up = cv2.resize(roi_cls, (up_w, up_h), interpolation=cv2.INTER_CUBIC)
            return raw_m_u8, box, crop_up, True

        z_masks = res_z.masks.data.cpu().numpy()
        merged_z = np.zeros((rh, rw), dtype=np.uint8)
        orig_in_roi = raw_m_u8[ry1:ry2, rx1:rx2] > 0
        for zm in z_masks:
            zm_r = cv2.resize((zm > 0.5).astype(np.uint8), (rw, rh), interpolation=cv2.INTER_NEAREST)
            if zm_r.sum() == 0:
                continue
            # Chỉ gộp các mảnh chồng lấn với món gốc (hoặc nằm ở lõi ROI phóng đại)
            inter = float(np.logical_and(zm_r > 0, orig_in_roi).sum())
            if inter / max(1.0, float(min(zm_r.sum(), max(1, int(orig_in_roi.sum()))))) >= 0.15:
                merged_z = np.maximum(merged_z, zm_r)

        if merged_z.sum() < max(40, int(raw_m_u8.sum() * 0.65)):
            crop_up = cv2.resize(roi_cls, (up_w, up_h), interpolation=cv2.INTER_CUBIC)
            return raw_m_u8, box, crop_up, True

        full_refined = raw_m_u8.copy()
        full_refined[ry1:ry2, rx1:rx2] = np.maximum(raw_m_u8[ry1:ry2, rx1:rx2], merged_z)
        new_box = _box_from_mask(full_refined)
        nx1, ny1, nx2, ny2 = new_box
        p_x = int(round((nx2 - nx1) * 0.14))
        p_y = int(round((ny2 - ny1) * 0.14))
        cx1, cy1 = max(0, nx1 - p_x), max(0, ny1 - p_y)
        cx2, cy2 = min(w, nx2 + p_x), min(h, ny2 + p_y)
        tight_crop = cls_img[cy1:cy2, cx1:cx2]
        if tight_crop.size > 0 and max(tight_crop.shape[:2]) < 260:
            sc_c = 320.0 / float(max(1, max(tight_crop.shape[:2])))
            tight_crop = cv2.resize(
                tight_crop,
                (max(32, int(round(tight_crop.shape[1] * sc_c))), max(32, int(round(tight_crop.shape[0] * sc_c)))),
                interpolation=cv2.INTER_CUBIC,
            )
        return full_refined, new_box, tight_crop if tight_crop.size > 0 else None, True

    def predict(
        self,
        image,
        conf_threshold=0.20,
        context_weight=0.35,
        group_dishes=True,
        scene_mode="auto",
        apply_clahe="auto",
        use_dual_stream=True,
        auto_rotate=False,
        enable_small_zoom=True,
    ):
        """
        Chạy toàn bộ chu trình Tự xoay ảnh mất EXIF + Chẩn đoán bối cảnh + Khôi phục thích nghi (Dual-Stream)
        + Phân vùng Thực thể + Phóng đại 2 bước món nhỏ + Gom cụm theo Cảnh chụp + Phân loại + Hậu kỳ Mask.
        """
        t_start = time.perf_counter()
        raw_img = image if isinstance(image, np.ndarray) else read_image_bgr(image)
        raw_img, applied_rot = self._resolve_best_orientation(raw_img, auto_rotate=auto_rotate)
        h, w = raw_img.shape[:2]
        img_area = float(h * w)

        if use_dual_stream:
            seg_img, cls_img, restore_actions, capture_diag = restore_capture_image(raw_img, mode=apply_clahe)
        else:
            capture_diag = diagnose_capture_quality(raw_img)
            if apply_clahe is True or str(apply_clahe).lower() == "on":
                seg_img = preprocess_illumination_clahe(raw_img)
                cls_img = seg_img
                restore_actions = ["CLAHE kênh L* gộp chung (Baseline cũ)"]
            else:
                seg_img = raw_img
                cls_img = raw_img
                restore_actions = []

        self.last_capture_diag = capture_diag
        self.last_restore_actions = restore_actions
        self.last_restored_bgr = cls_img
        t_pre = time.perf_counter()

        raw_seg_conf = min(float(conf_threshold), 0.18)
        res = self.seg(seg_img, conf=raw_seg_conf, retina_masks=True, verbose=False)[0]
        coco_containers, utensil_mask, nonfood_mask, table_mask, has_scene_furniture = (
            self._detect_coco_containers(seg_img, h, w)
        )
        t_seg = time.perf_counter()

        def _extract_fragments(yolo_res, ref_bgr):
            frags = []
            slab_rejected = False
            if yolo_res.masks is None or yolo_res.boxes is None or len(yolo_res.boxes) == 0:
                return frags, slab_rejected
            masks = yolo_res.masks.data.cpu().numpy()
            boxes = yolo_res.boxes.xyxy.cpu().numpy()
            seg_confs = yolo_res.boxes.conf.cpu().numpy()
            for m, b, sc in zip(masks, boxes, seg_confs):
                if m.shape != (h, w):
                    m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
                m_u8 = (m > 0.5).astype(np.uint8)
                # Kiểm tra slab nuốt mặt bàn / nền phòng TRƯỚC khi đục lỗ đồ uống/ghế
                if _is_background_slab(
                    m_u8,
                    img_bgr=ref_bgr,
                    coco_containers=coco_containers,
                    nonfood_mask=nonfood_mask,
                    table_mask=table_mask,
                    has_scene_furniture=has_scene_furniture,
                ):
                    if m_u8.sum() / img_area >= 0.35:
                        slab_rejected = True
                    # Trường hợp gói lá chuối đơn lẻ (như Xôi xéo gói lá chuối + báo, không phải bàn phòng rộng):
                    if (
                        m_u8.sum() / img_area >= 0.70
                        and ref_bgr is not None
                        and not has_scene_furniture
                        and len([c for c in coco_containers if c.get("is_vessel")]) <= 1
                    ):
                        hsv_r = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2HSV)
                        H_r, S_r, V_r = hsv_r[:, :, 0], hsv_r[:, :, 1], hsv_r[:, :, 2]
                        m_b = m_u8 > 0
                        green_leaf = float(np.mean((H_r[m_b] >= 40) & (H_r[m_b] <= 95) & (S_r[m_b] >= 28)))
                        warm_core = float(np.mean(((H_r[m_b] <= 38) | (H_r[m_b] >= 155)) & (S_r[m_b] >= 35) & (V_r[m_b] >= 55)))
                        if green_leaf >= 0.25 and warm_core >= 0.15:
                            is_leaf = ((H_r >= 40) & (H_r <= 96) & (S_r >= 24)) | (V_r < 50)
                            is_paper = ((S_r < 24) & (V_r > 135)) | ((H_r >= 90) & (H_r <= 148) & (S_r >= 10))
                            trimmed = (m_b & (~is_leaf) & (~is_paper)).astype(np.uint8)
                            k_tr = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
                            trimmed = cv2.morphologyEx(trimmed, cv2.MORPH_OPEN, k_tr, iterations=1)
                            trimmed = cv2.morphologyEx(trimmed, cv2.MORPH_CLOSE, k_tr, iterations=2)
                            nl_t, lbl_t, st_t, _ = cv2.connectedComponentsWithStats(trimmed, connectivity=8)
                            if nl_t > 1:
                                big_t = 1 + int(np.argmax(st_t[1:, cv2.CC_STAT_AREA]))
                                main_t = (lbl_t == big_t).astype(np.uint8)
                                tr_ratio = main_t.sum() / img_area
                                if 0.10 <= tr_ratio <= 0.68:
                                    m_u8 = main_t
                                else:
                                    continue
                            else:
                                continue
                        else:
                            continue
                    else:
                        continue
                # Loại bỏ phần chồng lấn với vật thể nền phòng (ghế, chậu cây, người, chai tương, ly nước)
                if nonfood_mask.sum() > 0:
                    nf_ov = float(np.logical_and(m_u8 > 0, nonfood_mask > 0).sum()) / max(1.0, float(m_u8.sum()))
                    if nf_ov >= 0.40:
                        continue
                    if nf_ov > 0.02:
                        m_u8 = (m_u8 & (nonfood_mask == 0)).astype(np.uint8)
                area = int(m_u8.sum())
                if area / img_area < self.min_area_ratio:
                    continue
                x1, y1, x2, y2 = _box_from_mask(m_u8)
                if x2 <= x1 or y2 <= y1:
                    continue
                frags.append({
                    "mask": m_u8,
                    "box": (x1, y1, x2, y2),
                    "seg_conf": float(sc),
                    "area": area,
                })

            # ── QUY TẮC 4 (Bao trùm nội đĩa trên cảnh phòng rộng): loại bỏ mặt nạ vỏ bàn lớn (>= 22% ảnh)
            # ôm trọn >= 2 mặt nạ món nhỏ hơn nằm bên trong nó (hoặc ôm >= 1 món nhỏ + trùng >= 50% mặt bàn),
            # trong khi các món bên trong chỉ chiếm < 55% diện tích vỏ (phần dư là mặt bàn trống)
            has_room_ctx = bool(
                has_scene_furniture
                or (table_mask.sum() >= 0.20 * img_area and nonfood_mask.sum() >= 0.015 * img_area)
            )
            if has_room_ctx and len(frags) >= 2:
                keep_frags = []
                for idx_a, fa in enumerate(frags):
                    fa_ratio = fa["area"] / img_area
                    if fa_ratio < 0.22:
                        keep_frags.append(fa)
                        continue
                    inner_union = np.zeros((h, w), dtype=np.uint8)
                    inner_cnt = 0
                    inner_list = []
                    for idx_b, fb in enumerate(frags):
                        if idx_b == idx_a or fb["area"] >= int(fa["area"] * 0.65):
                            continue
                        ov_ab = float(np.logical_and(fa["mask"] > 0, fb["mask"] > 0).sum()) / max(1.0, float(fb["area"]))
                        if ov_ab >= 0.65:
                            inner_union = np.maximum(inner_union, fb["mask"])
                            if all(_mask_iou(fb["mask"], prev["mask"]) < 0.20 for prev in inner_list):
                                inner_list.append(fb)
                                inner_cnt += 1
                    inner_fill = float(np.logical_and(fa["mask"] > 0, inner_union > 0).sum()) / max(1.0, float(fa["area"]))
                    tb_ov_a = (
                        float(np.logical_and(fa["mask"] > 0, table_mask > 0).sum()) / max(1.0, float(fa["area"]))
                        if table_mask.sum() > 0
                        else 0.0
                    )
                    if (inner_cnt >= 2 and inner_fill < 0.55) or (inner_cnt >= 1 and tb_ov_a >= 0.50 and inner_fill < 0.48):
                        slab_rejected = True
                        continue
                    keep_frags.append(fa)
                frags = keep_frags

            # ── QUY TẮC 5 (Bề mặt đỡ / trọng lực trên bàn ăn phòng rộng): khi đã phát hiện mặt bàn ăn COCO
            # kèm đồ nội thất phòng (ghế, chậu cây...) và có món ăn nằm trên bàn, loại bỏ các mảng ảo giác
            # trôi lơ lửng hoàn toàn NGOÀI vùng mặt bàn (bụi cây, hàng rào tre, tường nền phía trên ghế)
            if has_scene_furniture and table_mask.sum() >= 0.20 * img_area and frags:
                k_sup = int(np.clip(round(min(h, w) * 0.035), 7, 29)) | 1
                support_zone = cv2.dilate(
                    table_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_sup, k_sup)), iterations=1
                )
                # Mở rộng vùng đỡ lên trên ~5% chiều cao khung để bao gồm tô/đĩa cao đặt ở mép sau mặt bàn
                shift_up = max(6, int(round(h * 0.05)))
                shifted = np.zeros_like(support_zone)
                shifted[:-shift_up, :] = support_zone[shift_up:, :]
                support_zone = np.maximum(support_zone, shifted)

                on_table_frags = []
                for f in frags:
                    ov_sup = float(np.logical_and(f["mask"] > 0, support_zone > 0).sum()) / max(1.0, float(f["area"]))
                    if ov_sup >= 0.32:
                        on_table_frags.append(f)
                if on_table_frags:
                    frags = on_table_frags

            return frags, slab_rejected

        fragments, slab_rejected = _extract_fragments(res, seg_img)
        # Dự phòng an toàn: nếu khôi phục ánh sáng/bóng đổ làm YOLOv8-Seg mất đối tượng (n=0 hoặc mảnh quá nhỏ <1.2%),
        # tự động chạy lại 1 lượt trên ảnh gốc để không bao giờ để rỗng đối tượng oan.
        tot_frag_ratio = sum(f["area"] for f in fragments) / img_area if fragments else 0.0
        if (not fragments or tot_frag_ratio < 0.012) and (seg_img is not raw_img):
            res_fb = self.seg(raw_img, conf=raw_seg_conf, retina_masks=True, verbose=False)[0]
            fb_frags, fb_slab = _extract_fragments(res_fb, raw_img)
            slab_rejected = slab_rejected or fb_slab
            if fb_frags and sum(f["area"] for f in fb_frags) > sum(f["area"] for f in fragments):
                fragments = fb_frags

        # Dự phòng cho ảnh chụp quá xa (món ăn rất nhỏ nên điểm tin cậy ban đầu thấp 0.08-0.17)
        if not fragments and not slab_rejected:
            res_low = self.seg(seg_img, conf=0.08, retina_masks=True, verbose=False)[0]
            low_frags, low_slab = _extract_fragments(res_low, seg_img)
            slab_rejected = slab_rejected or low_slab
            if low_frags:
                fragments = low_frags

        # Chỉ coi là "cảnh bàn ăn toàn phòng rộng" khi:
        #   - KHÔNG có một tô/đĩa đơn tiền cảnh cỡ lớn (>= 18% ảnh, gồm cả đĩa bánh/cơm phẳng), VÀ
        #   - Có đồ nội thất/nền phòng (ghế, chậu cây, người...) kèm bàn ăn hoặc đã loại bỏ mask nuốt mặt bàn
        max_cont_ratio = max((c["area"] / img_area for c in coco_containers), default=0.0)
        seen_v = []
        for c in sorted([x for x in coco_containers if x.get("is_vessel")], key=lambda z: -z["area"]):
            if c["area"] >= 0.008 * img_area and all(_mask_iou(c["mask"], sv["mask"]) < 0.14 for sv in seen_v):
                seen_v.append(c)
        distinct_v_cnt = len(seen_v)

        is_wide_table_scene = bool(
            max_cont_ratio < 0.18
            and (
                (slab_rejected and (has_scene_furniture or distinct_v_cnt >= 3))
                or (has_scene_furniture and (table_mask.sum() / img_area) >= 0.20 and len(coco_containers) >= 2)
                or (distinct_v_cnt >= 4 and (table_mask.sum() / img_area) >= 0.20)
            )
        )
        # Trên cảnh bàn ăn phòng rộng: cứu hộ các tô/chén thật COCO nằm TRÊN vùng đỡ mặt bàn
        # chưa được `food_seg` phủ tới để không bỏ sót món trên bàn (không lấy nhầm vật thể trên tường/rào)
        if is_wide_table_scene and coco_containers:
            sup_rescue = None
            if table_mask.sum() >= 0.20 * img_area:
                k_sr = int(np.clip(round(min(h, w) * 0.035), 7, 29)) | 1
                sup_rescue = cv2.dilate(
                    table_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_sr, k_sr)), iterations=1
                )
                su = max(6, int(round(h * 0.05)))
                sh_sr = np.zeros_like(sup_rescue)
                sh_sr[:-su, :] = sup_rescue[su:, :]
                sup_rescue = np.maximum(sup_rescue, sh_sr)
            for c in coco_containers:
                c_ratio = c["area"] / img_area
                min_cf = 0.26 if c.get("is_vessel") else 0.35
                if c["conf"] < min_cf or not (0.008 <= c_ratio <= 0.25):
                    continue
                if sup_rescue is not None:
                    c_sup = float(np.logical_and(c["mask"] > 0, sup_rescue > 0).sum()) / max(1.0, float(c["area"]))
                    if c_sup < 0.32:
                        continue
                if nonfood_mask.sum() > 0:
                    c_nf = float(np.logical_and(c["mask"] > 0, nonfood_mask > 0).sum()) / max(1.0, float(c["area"]))
                    if c_nf >= 0.30:
                        continue
                covered = any(
                    float(np.logical_and(f["mask"] > 0, c["mask"] > 0).sum()) / max(1.0, float(c["area"])) >= 0.35
                    for f in fragments
                )
                if not covered:
                    fragments.append({
                        "mask": c["mask"],
                        "box": c["box"],
                        "seg_conf": c["conf"],
                        "area": c["area"],
                    })

        # Cứu hộ tô chính tiền cảnh (>= 22% khung hình) khi `food_seg` chỉ bắt được vài mảnh nhỏ bên trong lòng tô
        # (ngăn lỗi đĩa chanh/ớt nhỏ ở góc 9% vượt mặt tô Bún bò/Phở chính 48% trong bước xếp hạng cụm!)
        if (not is_wide_table_scene) and fragments and coco_containers:
            frag_union = np.zeros((h, w), dtype=np.uint8)
            for f in fragments:
                frag_union = np.maximum(frag_union, f["mask"])
            for c in sorted(
                [x for x in coco_containers if x.get("is_vessel") and x["area"] >= 0.22 * img_area and x["conf"] >= 0.35],
                key=lambda z: -z["area"],
            ):
                c_mask = c["mask"]
                c_area = max(1, int(c["area"]))
                ov_in_bowl = float(np.logical_and(frag_union > 0, c_mask > 0).sum()) / float(c_area)
                if 0.02 <= ov_in_bowl < 0.42:
                    bx1, by1, bx2, by2 = c["box"]
                    er_k = int(np.clip(round(min(bx2 - bx1, by2 - by1) * 0.08), 7, 29)) | 1
                    inner_b = cv2.erode(
                        c_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (er_k, er_k)), iterations=1
                    )
                    if utensil_mask.sum() > 0:
                        inner_b = (inner_b & (utensil_mask == 0)).astype(np.uint8)
                    if nonfood_mask.sum() > 0:
                        inner_b = (inner_b & (nonfood_mask == 0)).astype(np.uint8)
                    ib_area = int(inner_b.sum())
                    if ib_area >= int(0.14 * img_area):
                        fragments.append({
                            "mask": inner_b,
                            "box": _box_from_mask(inner_b),
                            "seg_conf": max(float(c["conf"]), float(conf_threshold)),
                            "area": ib_area,
                        })
                        frag_union = np.maximum(frag_union, inner_b)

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
                "applied_rotation_deg": int(applied_rot),
            }
            return raw_img, []

        whole_prob = self._probs_batch([cls_img])[0]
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
                    fragments,
                    coco_containers,
                    img_area,
                    h,
                    w,
                    whole_conf=whole_conf,
                    table_mask=table_mask,
                    is_wide_room_table=is_wide_table_scene,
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
                seg_img,
                fragments,
                coco_containers,
                conf_threshold,
                strict_tray=(resolved_mode == "tray"),
                allow_tiny_cups=is_multi_small_cups,
                is_wide_table=is_wide_table_scene,
            )

        if not dish_regions:
            return raw_img, []

        # ── Phóng đại 2 bước cho món nhỏ chụp xa + Phân loại từng thực thể trên luồng `cls_img` ──
        refined_regions = []
        crops = []
        zoom_flags = []
        pad_ratio = 0.10 if resolved_mode == "tray" else self.crop_pad
        for raw_m_u8, box, sc, matched_cont in dish_regions:
            b_ratio = _box_area(box) / img_area
            if enable_small_zoom and b_ratio < 0.14:
                ref_m, ref_b, z_crop, was_z = self._refine_small_distant_region(
                    seg_img, cls_img, raw_m_u8, box, conf_threshold
                )
                refined_regions.append((ref_m, ref_b, sc, matched_cont))
                zoom_flags.append(was_z)
                if z_crop is not None and z_crop.size > 0:
                    crops.append(z_crop)
                    continue
                box = ref_b
            else:
                refined_regions.append((raw_m_u8, box, sc, matched_cont))
                zoom_flags.append(False)

            x1, y1, x2, y2 = box
            pw = (x2 - x1) * pad_ratio
            ph = (y2 - y1) * pad_ratio
            cx1 = int(max(0, x1 - pw))
            cy1 = int(max(0, y1 - ph))
            cx2 = int(min(w, x2 + pw))
            cy2 = int(min(h, y2 + ph))
            crop = cls_img[cy1:cy2, cx1:cx2]
            crops.append(crop if crop.size > 0 else cls_img)

        dish_regions = refined_regions
        crop_probs = self._probs_batch(crops)
        t_cls = time.perf_counter()

        class_ids = {name: i for i, name in self.cls.names.items()}
        single_main_dish = (len(dish_regions) == 1 and resolved_mode == "single")
        # Tổng tỷ lệ diện tích toàn bữa ăn trên khung hình (phân biệt ảnh chụp xa món nhỏ với mâm cận cảnh nhiều chén Bánh bèo)
        union_food_mask = np.zeros((h, w), dtype=np.uint8)
        for rm_u8, _, _, _ in dish_regions:
            union_food_mask = np.maximum(union_food_mask, (rm_u8 > 0).astype(np.uint8))
        total_food_mask_ratio = float(union_food_mask.sum()) / img_area

        # ── Hậu kỳ Mask linh hoạt theo Class & Trích xuất Hình học ──
        detections = []
        for (raw_m_u8, raw_box, sc, matched_cont), p_crop, was_zoomed in zip(dish_regions, crop_probs, zoom_flags):
            box_ratio = _box_area(raw_box) / img_area
            is_small_distant = bool(
                box_ratio < 0.14
                and total_food_mask_ratio < 0.14
                and len(dish_regions) <= 2
            )
            if is_small_distant:
                # Món ăn nhỏ chụp từ xa trên nền bàn rộng: phân loại thuần từ ảnh crop phóng đại, không trộn nền bàn
                eff_ctx = 0.0
            elif resolved_mode == "tray" and is_wide_table_scene:
                # Bàn ăn phòng rộng có ghế/cây/nhiều món: không trộn toàn cảnh nền phòng vào từng món
                eff_ctx = 0.0
            elif (single_main_dish and box_ratio >= 0.22) or box_ratio >= 0.42:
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
                img_bgr=seg_img,
                container_mask=matched_cont,
                utensil_mask=utensil_mask,
                nonfood_mask=nonfood_mask,
                allow_plate_recovery=(resolved_mode == "single"),
            )
            final_box = _box_from_mask(processed_mask)
            if _box_area(final_box) == 0:
                processed_mask = raw_m_u8
                final_box = raw_box

            pp_iou, pp_dice = compute_mask_iou_and_dice(raw_m_u8, processed_mask)
            pp_cfg = get_class_postprocess_config(class_name=name, class_id=cid)
            crop_info = analyze_mask_boundary_crop(processed_mask)
            geom = extract_mask_geometry(processed_mask, box=final_box)
            broth_chroma = analyze_broth_chroma(cls_img, processed_mask)
            area_pct = round(float((processed_mask > 0).sum()) / img_area * 100.0, 2)
            is_steep_tilt, eff_tilt_deg = evaluate_steep_tilt(
                geom,
                is_elongated=(_normalize_cls_key(name) in {"banh_mi", "goi_cuon"}),
                container_mask=matched_cont,
            )
            # Trên mâm nhiều chén nhỏ (>= 4 chén như Bánh bèo), bỏ qua sai số elip ở 1 chén lẻ ngoài rìa
            if len(dish_regions) >= 4 and eff_tilt_deg < 66.5:
                is_steep_tilt = False

            detections.append({
                "class_id": cid,
                "class_name": name,
                "confidence": conf,
                "seg_confidence": float(sc),
                "alt_name": alt,
                "alt_confidence": alt_conf,
                "mask": processed_mask,
                "raw_mask": raw_m_u8,
                "container_mask": matched_cont,
                "utensil_mask": utensil_mask,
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
                "tilt_angle_deg": eff_tilt_deg,
                "is_steep_tilt": is_steep_tilt,
                "is_cropped": bool(geom.get("is_cropped", crop_info["is_cropped"])),
                "touched_edges_vi": geom.get("touched_edges_vi", crop_info["touched_edges_vi"]),
                "border_contact_ratio": float(geom.get("border_contact_ratio", crop_info.get("border_contact_ratio", 0.0))),
                "visibility_ratio": float(geom.get("visibility_ratio", 1.0)),
                "missing_pct": float(geom.get("missing_pct", 0.0)),
                "is_small_distant": is_small_distant,
                "area_pct": area_pct,
                "zoom_refined": bool(was_zoomed),
                "applied_rotation_deg": int(applied_rot),
                "broth_chroma": broth_chroma,
                "capture_diag": capture_diag,
                "restore_actions": restore_actions,
                "blur_warning": bool(capture_diag.get("is_severe_blur", False)),
            })

        # Lọc bỏ đĩa rau sống ăn kèm thuần xanh hoặc cụm trùng lặp ở chế độ đơn món
        if len(detections) >= 2:
            hsv_cls = cv2.cvtColor(cls_img, cv2.COLOR_BGR2HSV)
            soup_keys = {"pho", "bun_bo_hue", "bun_rieu"}
            red_soup_keys = {"bun_bo_hue", "bun_rieu"}
            soup_dets = [d for d in detections if _normalize_cls_key(d["class_name"]) in soup_keys]
            has_bowl_soup = any(d.get("container_mask") is not None for d in soup_dets)
            max_soup_area = max((int((d["mask"] > 0).sum()) for d in soup_dets), default=0)

            def _dish_color_stats(det):
                m_b = det["mask"] > 0
                if not m_b.any():
                    return 0.0, 0.0, 0.0
                H_d = hsv_cls[:, :, 0][m_b]
                S_d = hsv_cls[:, :, 1][m_b]
                V_d = hsv_cls[:, :, 2][m_b]
                tot_green = float(np.mean((H_d >= 32) & (H_d <= 90) & (S_d >= 42) & (V_d >= 35)))
                sat_m = S_d >= 38
                if int(sat_m.sum()) < 50:
                    return 0.0, 0.0, tot_green
                H_sat = H_d[sat_m]
                return (
                    float(np.mean((H_sat >= 34) & (H_sat <= 88))),
                    float(np.mean((H_sat <= 28) | (H_sat >= 158))),
                    tot_green,
                )

            all_stats = {id(d): _dish_color_stats(d) for d in detections}
            has_other_warm_soup = len(soup_dets) >= 2 and any(all_stats[id(sd)][1] >= 0.22 for sd in soup_dets)

            def _is_raw_herb_garnish_plate(det):
                """
                Nhận diện đĩa rau sống / xà lách ăn kèm bị bộ phân loại tập đóng 10 lớp ép nhầm thành món chính
                (ví dụ đĩa rau xanh 1.6% cạnh mẹt Bánh bèo bị ép thành Bún bò Huế 56% với a*=-13.9, đỏ-cam 2%):
                  - Vật lý màu sắc: lá rau thuần xanh (mean a* <= -6.0/-8.0, đỏ-cam <= 6-8%, tỷ lệ xanh lá cao,
                    hầu như không có sắc ấm của nước dùng đỏ/thịt/tôm/bánh).
                  - Bảo vệ tuyệt đối tô Phở nhiều hành lá (diện tích lớn >= 8% khung, nhãn Phở) và Gỏi cuốn/Bánh cuốn
                    (có sắc ấm/tôm thịt đỏ-cam >= 19%).
                """
                k_d = _normalize_cls_key(det["class_name"])
                gs, ws, tot_g = all_stats.get(id(det), (0.0, 0.0, 0.0))
                bc = det.get("broth_chroma") or {}
                mean_a = float(bc.get("mean_a", 0.0))
                red_org = float(bc.get("red_orange_pct", 100.0))
                a_pct = float(det.get("area_pct", 100.0))
                cf = float(det.get("confidence", 1.0))

                # 1) Mâu thuẫn vật lý trực tiếp với nhóm món nước đỏ (Bún bò Huế / Bún riêu):
                #    nước dùng đỏ-cam thật luôn có a* > 0 và red_orange >> 8%; vùng nhỏ thuần xanh lá chắc chắn là rau sống
                if k_d in red_soup_keys and a_pct < 12.0 and cf < 0.85 and mean_a <= -6.0 and red_org <= 8.0 and (gs >= 0.50 or tot_g >= 0.40):
                    return True
                # 2) Đĩa rau sống ăn kèm cỡ nhỏ (< 6% khung) thuần lá xanh khi trong ảnh đã có món chính khác rõ ràng
                #    (bảo vệ tô Phở lớn >= 8% trên Tray2/Tray3 và Gỏi cuốn/Bánh cuốn có sắc ấm đỏ-cam >= 19%)
                if a_pct < 6.0 and mean_a <= -8.0 and red_org <= 6.0 and ws < 0.12 and (tot_g >= 0.45 or gs >= 0.65):
                    if cf < 0.78 or (mean_a <= -12.0 and tot_g >= 0.50):
                        return True
                return False

            non_herb_exists = any(not _is_raw_herb_garnish_plate(d) for d in detections)

            cleaned_dets = []
            for d in detections:
                k_d = _normalize_cls_key(d["class_name"])
                d_area = int((d["mask"] > 0).sum())
                if non_herb_exists and _is_raw_herb_garnish_plate(d):
                    continue
                if k_d in soup_keys:
                    gs, ws, _ = all_stats.get(id(d), (0.0, 0.0, 0.0))
                    # Chỉ loại đĩa rau sống thuần xanh khi ĐÃ có ít nhất 1 tô món nước có nước dùng/thịt khác trong ảnh
                    # (tránh cắt nhầm tô Phở nhiều hành lá trên mâm nhiều món như Phở + Cơm tấm)
                    if has_other_warm_soup and gs >= 0.58 and ws < 0.15:
                        continue
                    # Ở chế độ đơn món: nếu có nhiều cụm cùng gán nhãn món nước, chỉ giữ tô chính lớn nhất
                    # (loại đĩa rau muống chẻ / chén gia vị bên cạnh tô Bún riêu / Phở)
                    if resolved_mode == "single" and len(soup_dets) >= 2:
                        if has_bowl_soup and d.get("container_mask") is None:
                            continue
                        if max_soup_area > 0 and d_area < int(max_soup_area * 0.68):
                            continue
                cleaned_dets.append(d)
            if cleaned_dets:
                detections = cleaned_dets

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
            "applied_rotation_deg": int(applied_rot),
        }
        return raw_img, detections

    def _cluster_dish_fragments(
        self,
        img,
        fragments,
        coco_containers,
        conf_threshold,
        strict_tray=False,
        allow_tiny_cups=False,
        is_wide_table=False,
    ):
        """
        Gom cụm không gian thông minh hỗ trợ cả 2 trường hợp:
          - `strict_tray=False` (Đơn món): Gom toàn bộ thành phần trên đĩa thành 1 Dish Instance.
          - `strict_tray=True`  (Mâm cơm nhiều món): Neo theo từng tô/đĩa riêng biệt và giữ lại
            tất cả các món ăn trên mâm cơm, không gộp xuyên qua 2 bát tách rời.
        """
        h, w = img.shape[:2]
        img_area = float(h * w)
        n = len(fragments)

        # Gán mỗi fragment vào chiếc tô/đĩa COCO khớp nhất để ngăn gộp xuyên qua 2 món tách rời
        # Ở chế độ mâm cơm (`strict_tray`), dùng cả các đĩa/món phẳng COCO rời nhau để không gộp nhầm món kế nhau
        if strict_tray:
            min_v_area = 0.010 if is_wide_table else 0.06
            vessels = [
                c for c in coco_containers
                if c.get("is_vessel") or (c["area"] >= min_v_area * img_area)
            ]
        else:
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

        if strict_tray:
            gap_px = int(round(min(h, w) * (0.012 if is_wide_table else 0.022)))
        else:
            gap_px = int(round(max(h, w) * 0.12))

        # 1) Gộp các mảnh cùng nằm trong một chiếc tô/chén độc lập
        for v_idx in range(len(vessels)):
            members = [i for i, fv in enumerate(frag_vessel) if fv == v_idx]
            for m_idx in members[1:]:
                union(members[0], m_idx)

        # 2) Gộp không gian có kiểm tra rào cản biên tô/chén (cả đối xứng lẫn bất đối xứng tô vs đĩa!)
        for i in range(n):
            for j in range(i + 1, n):
                vi, vj = frag_vessel[i], frag_vessel[j]
                inter_ij = float(np.logical_and(fragments[i]["mask"] > 0, fragments[j]["mask"] > 0).sum())
                overlap_min = inter_ij / max(1.0, float(min(fragments[i]["area"], fragments[j]["area"])))
                # Nếu 2 mảnh đã thuộc 2 tô/chén rời nhau trên mâm cơm -> TUYỆT ĐỐI không gộp!
                if vi is not None and vj is not None and vi != vj:
                    if _mask_iou(vessels[vi]["mask"], vessels[vj]["mask"]) < 0.20:
                        continue
                # Rào cản bất đối xứng: 1 mảnh nằm trong tô (bowl/cup) và mảnh kia nằm NGOÀI tô đó -> không gộp dính
                # (bật ở chế độ mâm cơm và cả ở chế độ đơn món khi tô chính >= 12% khung ảnh để không hút đĩa chanh ớt / chén nước chấm bên cạnh!)
                if (vi is not None) != (vj is not None) and overlap_min < 0.22:
                    v_id = vi if vi is not None else vj
                    other_idx = j if vi is not None else i
                    is_major_bowl = vessels[v_id]["area"] >= 0.12 * img_area
                    if strict_tray or is_major_bowl:
                        v_mask = vessels[v_id]["mask"]
                        o_mask = fragments[other_idx]["mask"]
                        inter_vo = float(np.logical_and(v_mask > 0, o_mask > 0).sum())
                        denom_vo = max(1.0, float(min(vessels[v_id]["area"], fragments[other_idx]["area"])))
                        if inter_vo / denom_vo < 0.18:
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
            # Trên mâm cơm nhiều món / bàn ăn rộng: giữ từng tô/đĩa độc lập (hạ xuống 1.2% trên bàn ăn rộng
            # chụp xa; 4.2% trên mâm ngang ghép 2-3 món; 2.5% mặc định), loại bỏ đốm vụn nhỏ.
            wide_frame = (w / float(max(1, h))) >= 1.65
            if is_wide_table:
                min_tray_area = 0.012
            elif wide_frame and not allow_tiny_cups:
                min_tray_area = 0.042
            else:
                min_tray_area = 0.025
            raw_main = [
                c for idx, c in enumerate(clusters)
                if idx == 0 or ((c["area"] / img_area) >= min_tray_area and c["seg_conf"] >= conf_threshold * 0.75)
            ]
            main_clusters = []
            for c in raw_main:
                absorbed = False
                for big in main_clusters:
                    inter_cb = float(np.logical_and(big["mask"] > 0, c["mask"] > 0).sum())
                    if inter_cb / max(1.0, float(c["area"])) >= 0.25:
                        big["mask"] = np.maximum(big["mask"], c["mask"])
                        big["box"] = _box_from_mask(big["mask"])
                        big["area"] = int(big["mask"].sum())
                        big["seg_conf"] = max(big["seg_conf"], c["seg_conf"])
                        absorbed = True
                        break
                if not absorbed:
                    main_clusters.append(c)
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

            def _match_cluster_vessel(cl):
                best_vi, best_r = None, 0.0
                for v_idx, v in enumerate(vessels):
                    inter = float(np.logical_and(v["mask"] > 0, cl["mask"] > 0).sum())
                    r = inter / max(1.0, float(cl["area"]))
                    if r >= 0.30 and r > best_r:
                        best_r = r
                        best_vi = v_idx
                return best_vi

            near_dish_gap = int(round(max(h, w) * 0.05))
            for sc in side_clusters:
                best_main = min(
                    main_clusters,
                    key=lambda mc: np.hypot(
                        0.5 * (mc["box"][0] + mc["box"][2]) - 0.5 * (sc["box"][0] + sc["box"][2]),
                        0.5 * (mc["box"][1] + mc["box"][3]) - 0.5 * (sc["box"][1] + sc["box"][3]),
                    ),
                )
                mv_idx = _match_cluster_vessel(best_main)
                sv_idx = _match_cluster_vessel(sc)
                # Không hút chén gia vị / đĩa chanh ớt nằm ngoài vành tô chính hoặc thuộc chén riêng biệt
                if mv_idx is not None and sv_idx is not None and mv_idx != sv_idx:
                    if _mask_iou(vessels[mv_idx]["mask"], vessels[sv_idx]["mask"]) < 0.20:
                        continue
                if mv_idx is not None and vessels[mv_idx]["area"] >= 0.12 * img_area:
                    inter_sc_v = float(np.logical_and(vessels[mv_idx]["mask"] > 0, sc["mask"] > 0).sum())
                    if inter_sc_v / max(1.0, float(sc["area"])) < 0.20:
                        continue
                if mv_idx is None and sv_idx is not None:
                    inter_sc_m = float(np.logical_and(best_main["mask"] > 0, sc["mask"] > 0).sum())
                    if inter_sc_m / max(1.0, float(sc["area"])) < 0.15:
                        continue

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

            # Trên bàn ăn phòng rộng: loại cụm nhiễu thưa rời rạc (tạo thành hộp bao lớn rỗng trên ấm trà/hộp giấy)
            if strict_tray and is_wide_table and matched_cont is None:
                b_area = max(1, _box_area(mc["box"]))
                fill_r = float(mc["area"]) / float(b_area)
                if (b_area / img_area) >= 0.08 and fill_r < 0.34:
                    continue

            final_dishes.append((mc["mask"], mc["box"], mc["seg_conf"], matched_cont))

        if not final_dishes and main_clusters:
            mc0 = main_clusters[0]
            final_dishes.append((mc0["mask"], mc0["box"], mc0["seg_conf"], None))

        return final_dishes
