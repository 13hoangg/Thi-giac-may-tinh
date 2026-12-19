# src/volume.py
"""
Mô-đun Xử lý ảnh Hình học, Phát hiện Vật chuẩn Tham chiếu & Ước lượng Độ sâu / Thể tích:
Bám sát Đề cương môn Thị Giác Máy Tính & bài báo MDPI Applied Sciences 2022, 12(21), 10938:

  1) Trích xuất đặc trưng hình học 2D & Khớp Elip phối cảnh (OpenCV Contour & Ellipse Fitting):
       - Hộp giới hạn: bbox_x, bbox_y, bbox_area (px²)
       - Chu vi (perimeter_px), Độ tròn (circularity = 4π·A / P²)
       - Diện tích mặt nạ thực: cnt_area = sum(cv2.contourArea(c))
       - Tỷ lệ lấp đầy: area_ratio = cnt_area / bbox_area
       - Hệ số hình dạng (Shape Factor g_b):
           Nếu bbox_x >= bbox_y: g_b = (bbox_x / bbox_y) / area_ratio
           Nếu bbox_y >  bbox_x: g_b = (bbox_y / bbox_x) / area_ratio
       - Khớp Elip (cv2.fitEllipse): trục lớn 2a, trục nhỏ 2b -> Góc nghiêng camera θ = arccos(b/a).

  2) Phát hiện Vật chuẩn Tham chiếu tự động trên ảnh (Reference Object Detection):
       - Dò biên Canny (cv2.Canny) + Hình thái học + Xấp xỉ đa giác lồi 4 đỉnh (cv2.approxPolyDP)
         để tự động tìm Thẻ chuẩn ISO/IEC 7810 ID-1 (thẻ ATM / CCCD / Thẻ SV: 8.56 × 5.398 cm,
         tỉ lệ cạnh chuẩn 1.5858) nằm ngoài vùng thức ăn -> suy ra trực tiếp cm_per_px thực tế.

  3) Ước lượng Bản đồ Độ sâu / Độ nổi Bề mặt Đơn mục (Monocular Depth / Surface Relief Map):
       - Kết hợp 3 tín hiệu thị giác máy tính trên ảnh đơn mục (Multi-Cue Monocular Relief):
           (a) Biến đổi khoảng cách Euclid chuẩn hóa từ biên thực thể (cv2.distanceTransform)
           (b) Độ chói khuếch tán Lambertian trên kênh L* (CIE-LAB Shading Cue)
           (c) Năng lượng biến thiên biên cục bộ Sobel (Local Gradient / Texture Focus Cue)
       - Tích phân thể tích theo cột điểm ảnh (Pixel-wise Voxel Integration):
           V = ∑_{(x,y) ∈ Mask} Z_cm(x, y) · L_ppx · L_ppy
"""
import cv2
import numpy as np

from capture_quality import analyze_mask_boundary_crop, fit_interior_ellipse

ATM_CARD_WIDTH_CM = 8.56        # Chuẩn ISO/IEC 7810 ID-1: dài 85.60 mm
ATM_CARD_HEIGHT_CM = 5.398      # Chuẩn ISO/IEC 7810 ID-1: rộng 53.98 mm
ATM_ASPECT_RATIO = ATM_CARD_WIDTH_CM / ATM_CARD_HEIGHT_CM  # ~1.5858
IDEAL_CIRCLE_GB = 4.0 / np.pi   # g_b chuẩn của hình tròn nội tiếp khung vuông (~1.2732)
ELONGATED_DISH_KEYS = {"banh_mi", "goi_cuon"}


def extract_mask_geometry(mask, box=None):
    """
    Trích xuất đặc trưng hình học từ ma trận mặt nạ nhị phân (binary mask > 0):
      - bbox_x, bbox_y, bbox_area (px²)
      - cnt_area (px²), perimeter_px (px), circularity
      - area_ratio = cnt_area / bbox_area
      - g_b = (max(bbox_x, bbox_y) / min(bbox_x, bbox_y)) / area_ratio
      - Khớp Elip (cv2.fitEllipse): major_axis_px, minor_axis_px, tilt_angle_deg (góc nghiêng phối cảnh)
    """
    mask_u8 = (np.asarray(mask) > 0.5).astype(np.uint8)
    pixel_count = int(np.sum(mask_u8))

    if box is not None and len(box) == 4:
        x_min, y_min, x_max, y_max = [float(v) for v in box]
    else:
        ys, xs = np.where(mask_u8 > 0)
        if len(xs) > 0:
            x_min, y_min = float(xs.min()), float(ys.min())
            x_max, y_max = float(xs.max() + 1), float(ys.max() + 1)
        else:
            x_min = y_min = 0.0
            x_max = y_max = 1.0

    bbox_x = max(1.0, float(x_max - x_min))
    bbox_y = max(1.0, float(y_max - y_min))
    bbox_area = float(bbox_x * bbox_y)

    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cnt_area = float(sum(cv2.contourArea(c) for c in contours)) if contours else 0.0
    perimeter_px = float(sum(cv2.arcLength(c, True) for c in contours)) if contours else 0.0
    if cnt_area <= 1.0 and pixel_count > 0:
        cnt_area = float(pixel_count)

    circularity = (4.0 * np.pi * cnt_area / (perimeter_px * perimeter_px)) if perimeter_px > 1e-3 else 0.0
    circularity = float(np.clip(circularity, 0.0, 1.0))

    area_ratio = float(cnt_area / bbox_area) if bbox_area > 0 else 0.0
    safe_ratio = max(1e-4, area_ratio)

    if bbox_x >= bbox_y:
        aspect_ratio = bbox_x / bbox_y
        g_b = aspect_ratio / safe_ratio
    else:
        aspect_ratio = bbox_y / bbox_x
        g_b = aspect_ratio / safe_ratio

    # Khớp hình Elip trên đường viền chính (dùng Interior-Arc Fitting khi món bị mất góc chạm mép ảnh)
    crop_info = analyze_mask_boundary_crop(mask_u8)
    major_axis_px = max(bbox_x, bbox_y)
    minor_axis_px = min(bbox_x, bbox_y)
    ellipse_Tuple = None
    ellipse_angle_deg = 90.0 if bbox_x >= bbox_y else 0.0
    tilt_angle_deg = 0.0
    visibility_ratio = 1.0
    missing_pct = 0.0
    used_interior_ellipse = False

    if crop_info["is_cropped"]:
        inter_ell = fit_interior_ellipse(mask_u8, crop_info=crop_info)
        if inter_ell.get("fitted"):
            major_axis_px = float(inter_ell["major_axis_px"])
            minor_axis_px = float(inter_ell["minor_axis_px"])
            ellipse_Tuple = inter_ell["ellipse"]
            if ellipse_Tuple is not None:
                ellipse_angle_deg = float(ellipse_Tuple[2])
            tilt_angle_deg = float(inter_ell["tilt_angle_deg"])
            visibility_ratio = float(inter_ell["visibility_ratio"])
            missing_pct = float(inter_ell["missing_pct"])
            used_interior_ellipse = True

    if not used_interior_ellipse and contours:
        main_cnt = max(contours, key=cv2.contourArea)
        if len(main_cnt) >= 5:
            try:
                (ecx, ecy), (ma1, ma2), angle = cv2.fitEllipse(main_cnt)
                maj = float(max(ma1, ma2))
                min_a = float(min(ma1, ma2))
                # Chỉ nhận elip khớp hợp lý (không suy biến quá mức so với bbox)
                if 0.45 * max(bbox_x, bbox_y) <= maj <= 1.45 * max(bbox_x, bbox_y) and min_a > 4.0:
                    major_axis_px = maj
                    minor_axis_px = min_a
                    ellipse_Tuple = ((float(ecx), float(ecy)), (float(ma1), float(ma2)), float(angle))
                    ellipse_angle_deg = float(angle)
                    cos_theta = float(np.clip(minor_axis_px / max(1.0, major_axis_px), 0.15, 1.0))
                    tilt_angle_deg = float(np.degrees(np.arccos(cos_theta)))
            except cv2.error:
                pass

    return {
        "bbox_x": round(bbox_x, 1),
        "bbox_y": round(bbox_y, 1),
        "bbox_area": round(bbox_area, 1),
        "cnt_area": round(cnt_area, 1),
        "perimeter_px": round(perimeter_px, 1),
        "circularity": round(circularity, 4),
        "pixel_count": pixel_count,
        "area_ratio": round(area_ratio, 4),
        "aspect_ratio": round(aspect_ratio, 4),
        "g_b": round(float(g_b), 4),
        "major_axis_px": round(major_axis_px, 1),
        "minor_axis_px": round(minor_axis_px, 1),
        "tilt_angle_deg": round(tilt_angle_deg, 1),
        "ellipse": ellipse_Tuple,
        "ellipse_angle_deg": round(ellipse_angle_deg, 1),
        "is_cropped": bool(crop_info["is_cropped"]),
        "touched_edges": crop_info["touched_edges"],
        "touched_edges_vi": crop_info["touched_edges_vi"],
        "border_contact_ratio": crop_info["border_contact_ratio"],
        "visibility_ratio": round(visibility_ratio, 3),
        "missing_pct": round(missing_pct, 1),
        "used_interior_ellipse": used_interior_ellipse,
    }


def evaluate_steep_tilt(geom, is_elongated=False, container_mask=None):
    """
    Đánh giá góc chụp quá nghiêng / quá thấp (phối cảnh nén ngang mạnh):
      - Yêu cầu trục lớn elip nằm gần phương ngang (55° <= angle <= 125°, w/h > 1) để tránh báo nhầm
        vật thể đứng dọc hoặc chén bị cắt mép.
      - Kết hợp thêm vành tô/đĩa COCO (`container_mask`) khi có, vì thành tô 3D nhìn nghiêng có thể làm
        mặt nạ tổng trông cao hơn thực tế mặt thoáng nước dùng.
      - Với món thuôn dài (Bánh mì, Gỏi cuốn), chỉ cảnh báo khi bị nén ngang cực độ (θ >= 71°, w/h >= 2.85).
    """
    mask_tilt = float(geom.get("tilt_angle_deg", 0.0))
    ell_ang = float(geom.get("ellipse_angle_deg", 90.0))
    bx = float(geom.get("bbox_x", 1.0))
    by = float(geom.get("bbox_y", 1.0))
    wh = bx / max(1.0, by)
    is_cropped = bool(geom.get("is_cropped", False))
    is_horiz = (55.0 <= ell_ang <= 125.0) and (wh >= 1.15)

    cont_tilt = 0.0
    cont_horiz = False
    cont_wh = 1.0
    if container_mask is not None:
        cm = (np.asarray(container_mask) > 0).astype(np.uint8)
        if cm.sum() > 20:
            cnts, _ = cv2.findContours(cm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            if cnts:
                mc = max(cnts, key=cv2.contourArea)
                if len(mc) >= 5:
                    try:
                        _, (ca1, ca2), c_ang = cv2.fitEllipse(mc)
                        c_maj, c_min = float(max(ca1, ca2)), float(min(ca1, ca2))
                        cx, cy, cw, ch = cv2.boundingRect(mc)
                        cont_wh = float(cw) / max(1.0, float(ch))
                        if c_maj > 8.0 and c_min > 4.0:
                            cont_tilt = float(np.degrees(np.arccos(np.clip(c_min / c_maj, 0.15, 1.0))))
                            cont_horiz = (55.0 <= float(c_ang) <= 125.0) and (cont_wh >= 1.15)
                    except cv2.error:
                        pass

    eff_tilt = max(mask_tilt, cont_tilt) if (cont_horiz and cont_tilt > mask_tilt) else mask_tilt

    if not is_elongated:
        is_steep = bool(
            (not is_cropped and eff_tilt >= 57.5 and is_horiz and wh >= 1.52)
            or (not is_cropped and eff_tilt >= 62.0 and wh >= 1.20)
            or (not is_cropped and cont_horiz and cont_tilt >= 60.0 and cont_wh >= 1.55)
            or (is_cropped and eff_tilt >= 62.0 and is_horiz and wh >= 1.75)
        )
    else:
        is_steep = bool(
            (eff_tilt >= 71.0 and is_horiz and wh >= 2.85)
            or (cont_horiz and cont_tilt >= 70.0 and cont_wh >= 2.40)
        )

    return is_steep, round(float(eff_tilt), 1)


def _scan_reference_card_on_gray(gray, h, w, food_mask):
    img_area = float(h * w)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    med_val = float(np.median(blurred))
    lower = int(max(20, 0.66 * med_val))
    upper = int(min(220, 1.33 * med_val))
    edges = cv2.Canny(blurred, lower, upper)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    edges_closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=1)

    contours, _ = cv2.findContours(edges_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, -1.0

    best_candidate = None
    best_score = -1.0
    for cnt in contours:
        area = cv2.contourArea(cnt)
        area_ratio = area / img_area
        if area_ratio < 0.008 or area_ratio > 0.22:
            continue

        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.025 * peri, True)
        if len(approx) != 4 or not cv2.isContourConvex(approx):
            continue

        pts = approx.reshape(4, 2).astype(np.float32)
        if food_mask is not None:
            poly_m = np.zeros((h, w), dtype=np.uint8)
            cv2.fillConvexPoly(poly_m, pts.astype(np.int32), 1)
            overlap = float(np.logical_and(poly_m > 0, food_mask).sum()) / max(1.0, float(poly_m.sum()))
            if overlap > 0.20:
                continue

        rect = cv2.minAreaRect(cnt)
        rw, rh = rect[1]
        if min(rw, rh) < 18:
            continue

        long_r, short_r = max(rw, rh), min(rw, rh)
        aspect = long_r / max(1.0, short_r)
        rect_fill = area / max(1.0, rw * rh)

        # Nới nhẹ dung sai hình thang phối cảnh (1.30..1.88, fill >= 0.78) cho góc chụp nghiêng
        if not (1.30 <= aspect <= 1.88) or rect_fill < 0.78:
            continue

        aspect_err = abs(aspect - ATM_ASPECT_RATIO) / ATM_ASPECT_RATIO
        score = rect_fill * (1.0 - aspect_err)
        if score > best_score:
            best_score = score
            x, y, bw, bh = cv2.boundingRect(approx)
            cm_px = ATM_CARD_WIDTH_CM / float(long_r)
            best_candidate = {
                "found": True,
                "cm_per_px": round(float(cm_px), 6),
                "card_width_px": round(float(long_r), 1),
                "card_height_px": round(float(short_r), 1),
                "aspect_ratio": round(float(aspect), 3),
                "confidence": round(float(min(0.99, score)), 3),
                "box": (int(x), int(y), int(x + bw), int(y + bh)),
                "quad": pts.astype(int).tolist(),
            }
    return best_candidate, best_score


def detect_reference_card(img_bgr, exclude_mask=None):
    """
    Tự động phát hiện Thẻ chuẩn ISO/IEC 7810 ID-1 (thẻ ATM / CCCD / thẻ sinh viên: 8.56 × 5.398 cm)
    đặt cạnh bát/đĩa bằng Auto-Median Canny + Đóng hình thái 5×5 + approxPolyDP (có lượt dự phòng
    CLAHE trên kênh L* cho ảnh thiếu sáng / ngược sáng).
    """
    if img_bgr is None or img_bgr.size == 0:
        return {"found": False, "cm_per_px": 0.0}

    h, w = img_bgr.shape[:2]
    food_mask = (np.asarray(exclude_mask) > 0) if exclude_mask is not None else None
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    cand, _ = _scan_reference_card_on_gray(gray, h, w, food_mask)
    if cand is not None:
        return cand

    # Lượt dự phòng trên kênh L* đã tăng tương phản cục bộ CLAHE (hỗ trợ ảnh tối / ngược sáng)
    l_chan = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)[:, :, 0]
    l_eq = cv2.createCLAHE(clipLimit=2.6, tileGridSize=(8, 8)).apply(l_chan)
    cand_eq, _ = _scan_reference_card_on_gray(l_eq, h, w, food_mask)
    return cand_eq if cand_eq is not None else {"found": False, "cm_per_px": 0.0}


def estimate_monocular_depth_map(img_bgr, masks=None):
    """
    Ước lượng Bản đồ Độ sâu / Độ nổi Bề mặt Đơn mục (Monocular Surface Relief & Depth Map)
    dành cho bài toán định lượng thể tích thực phẩm từ một ảnh RGB 2D:
      - Tín hiệu 1 (Geometric Dome Prior – 55%): Biến đổi khoảng cách Euclid chuẩn hóa
        `cv2.distanceTransform(mask, cv2.DIST_L2, 5)` phản ánh phân bố độ dày tự nhiên của thực phẩm
        từ rìa khẩu phần vào vùng tâm.
      - Tín hiệu 2 (Lambertian Shading Cue – 25%): Độ chói tương đối trên kênh L* (CIE-LAB) đã làm mượt
        bảo toàn cấu trúc để nắm bắt các vùng lồi đón sáng trên bề mặt thức ăn (cơm, thịt, bánh).
      - Tín hiệu 3 (Local Sobel Texture / Focus Cue – 20%): Biên độ đạo hàm bậc nhất `cv2.Sobel`
        phản ánh mật độ chi tiết bề mặt nhô cao gần ống kính.

    Trả về:
      - depth_norm: ma trận float32 [0.0 .. 1.0] cùng kích thước (H, W) với ảnh đầu vào.
      - depth_heatmap_rgb: ảnh màu trực quan hóa bản đồ nhiệt độ nổi (COLORMAP_INFERNO).
    """
    h, w = img_bgr.shape[:2]
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    L_chan = lab[:, :, 0] / 255.0

    # Làm mượt kênh độ chói để lấy thành phần phản xạ khuếch tán (Shading)
    L_smooth = cv2.GaussianBlur(L_chan, (9, 9), 0)

    # Tín hiệu biên / độ sắc nét cục bộ bằng toán tử đạo hàm Sobel (Gx, Gy)
    gray_f = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    gx = cv2.Sobel(gray_f, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_f, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = cv2.magnitude(gx, gy)
    grad_smooth = cv2.GaussianBlur(grad_mag, (15, 15), 0)
    g_max = float(np.percentile(grad_smooth, 98)) if grad_smooth.size > 0 else 1.0
    tex_cue = np.clip(grad_smooth / max(1e-4, g_max), 0.0, 1.0)

    # Nền toàn cảnh (cho các pixel ngoài mask)
    base_scene = 0.20 * L_smooth + 0.15 * tex_cue
    depth_norm = base_scene.copy()

    if masks:
        fg_relief = np.zeros((h, w), dtype=np.float32)
        for m in masks:
            m_u8 = (np.asarray(m) > 0).astype(np.uint8)
            if m_u8.sum() == 0:
                continue
            crop_info = analyze_mask_boundary_crop(m_u8)
            if crop_info["is_cropped"]:
                # Đệm lặp biên dọc các cạnh bị cắt để distanceTransform không sụp giả về 0 tại mép cắt ảnh
                pad = max(24, min(h, w) // 5)
                touched = set(crop_info["touched_edges"])
                pt = pad if "top" in touched else 0
                pb = pad if "bottom" in touched else 0
                pl = pad if "left" in touched else 0
                pr = pad if "right" in touched else 0
                m_pad = cv2.copyMakeBorder(m_u8, pt, pb, pl, pr, cv2.BORDER_REPLICATE)
                dist_pad = cv2.distanceTransform(m_pad, cv2.DIST_L2, 5)
                dist = dist_pad[pt:pt + h, pl:pl + w]
            else:
                dist = cv2.distanceTransform(m_u8, cv2.DIST_L2, 5)
            d_max = float(dist.max())
            if d_max <= 1e-4:
                continue
            # Hàm mũ 0.62 mô tả mặt cắt vòm phẳng ở tâm đĩa/tô và thoải dần ở rìa
            dome = np.power(dist / d_max, 0.62)

            region = m_u8 > 0
            l_vals = L_smooth[region]
            l_lo, l_hi = float(np.percentile(l_vals, 5)), float(np.percentile(l_vals, 95))
            shading = np.clip((L_smooth - l_lo) / max(1e-3, l_hi - l_lo), 0.0, 1.0)

            item_relief = (0.35 + 0.65 * (0.55 * dome + 0.25 * shading + 0.20 * tex_cue)) * m_u8
            fg_relief = np.maximum(fg_relief, item_relief)

        fg_mask = fg_relief > 0
        depth_norm[fg_mask] = np.clip(fg_relief[fg_mask], 0.0, 1.0)
        depth_norm[~fg_mask] = np.clip(base_scene[~fg_mask] * 0.45, 0.0, 0.30)
    else:
        depth_norm = np.clip(0.60 * L_smooth + 0.40 * tex_cue, 0.0, 1.0)

    depth_u8 = np.clip(depth_norm * 255.0, 0, 255).astype(np.uint8)
    heatmap_bgr = cv2.applyColorMap(depth_u8, cv2.COLORMAP_INFERNO)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)
    return depth_norm, heatmap_rgb


class VolumeEstimator:
    def __init__(self, min_ratio=0.35, max_ratio=2.5):
        # Giới hạn an toàn khối lượng ước lượng trong khoảng [min_ratio, max_ratio] × khẩu phần chuẩn
        self.min_ratio = min_ratio
        self.max_ratio = max_ratio

    def estimate(self, mask, info, cm_per_px=0.0, size_factor=1.0, units=1.0,
                 dish_diameter_cm=0.0, depth_factor=1.0, box=None, depth_map=None,
                 compensate_crop=False, container_mask=None):
        """
        Tính toán diện tích bề mặt thực tế (surface_area_cm2), tích phân thể tích 3D (volume_cm3)
        và khối lượng (weight_g / mass_g) dựa trên:
          - Diện tích mặt nạ `cnt_area`, hệ số hình dạng `g_b`, góc nghiêng elip `tilt_angle_deg`
          - Kích thước pixel vật lý `L_ppx`, `L_ppy` (từ Thẻ chuẩn ATM, Đường kính bát/đĩa hoặc Khẩu phần chuẩn)
          - Bản đồ độ nổi `depth_map` (Voxel Column Integration) cho TẤT CẢ 10 món ăn (cả `area` lẫn `count`).
          - Khi `compensate_crop=True` và món bị mất góc, bù diện tích phần ngoài khung theo `visibility_ratio`.
        """
        geom = extract_mask_geometry(mask, box=box)
        bbox_x = geom["bbox_x"]
        bbox_y = geom["bbox_y"]
        bbox_area = geom["bbox_area"]
        cnt_area = geom["cnt_area"]
        area_ratio = geom["area_ratio"]
        g_b = geom["g_b"]
        tilt_deg = geom["tilt_angle_deg"]
        is_cropped = bool(geom.get("is_cropped", False))
        visibility_ratio = float(geom.get("visibility_ratio", 1.0))
        missing_pct = float(geom.get("missing_pct", 0.0))

        unit_mass = float(info["unit_mass_g"])
        density = float(info["density_g_cm3"]) or 1.0
        base_height = float(info["height_cm"]) * max(0.2, float(depth_factor))
        mode = info["mode"]
        dish_key = str(info.get("key", "")).lower().strip()
        is_elongated = dish_key in ELONGATED_DISH_KEYS
        units = max(0.0, float(units))

        # Hệ số điều chỉnh hình học từ g_b (so với hình tròn chuẩn IDEAL_CIRCLE_GB = 4/π)
        shape_mod = float(np.clip(np.sqrt(IDEAL_CIRCLE_GB / max(0.25, g_b)), 0.78, 1.22))

        # Tính trung bình độ nổi chuẩn hóa Z_bar từ bản đồ độ sâu đơn mục trên vùng mặt nạ
        mask_bool = np.asarray(mask) > 0.5
        if depth_map is not None and depth_map.shape == mask_bool.shape and mask_bool.any():
            mean_relief = float(np.mean(depth_map[mask_bool]))
            # Chuẩn hóa quanh mức trung bình 0.72 để tích phân cột điểm ảnh khớp chiều cao thực nghiệm
            relief_mod = float(np.clip(mean_relief / 0.72, 0.80, 1.25))
        else:
            mean_relief = 0.72
            relief_mod = 1.0

        effective_height_cm = base_height * shape_mod * relief_mod

        # Thiết lập hệ số kích thước vật lý trên mỗi pixel L_ppx và L_ppy (cm/pixel)
        L_ppx = float(cm_per_px or 0.0)
        L_ppy = float(cm_per_px or 0.0)
        calib_note = "Thẻ chuẩn / cm/px"
        is_steep_tilt, tilt_deg = evaluate_steep_tilt(
            geom, is_elongated=is_elongated, container_mask=container_mask
        )
        tilt_clamped = False

        if L_ppx > 0:
            # Bù biến dạng chiếu phối cảnh theo góc nghiêng camera θ (trục ngắn bị co cos(θ))
            if not is_elongated:
                raw_cos = float(np.cos(np.radians(tilt_deg)))
                cos_t = float(np.clip(raw_cos, 0.55, 1.0))
                tilt_clamped = raw_cos < 0.55
                if bbox_x >= bbox_y:
                    L_ppy = L_ppx / cos_t
                else:
                    L_ppx = L_ppy / cos_t
        elif dish_diameter_cm and dish_diameter_cm > 0 and cnt_area > 0:
            if is_elongated:
                # Món thuôn dài (Bánh mì, Gỏi cuốn): dùng tỷ lệ đẳng hướng theo trục dài nhất để không kéo thành hình vuông
                equiv_l = float(dish_diameter_cm) / max(1.0, max(bbox_x, bbox_y))
                L_ppx = L_ppy = equiv_l
                calib_note = f"L {dish_diameter_cm:g}cm"
            elif is_cropped and geom.get("used_interior_ellipse"):
                # Món tròn bị cắt mất góc: dùng trục elip khôi phục từ cung bên trong thay vì bbox bị cắt ngắn
                maj_px = max(1.0, float(geom["major_axis_px"]))
                min_px = max(1.0, float(geom["minor_axis_px"]))
                L_ppx = float(dish_diameter_cm) / maj_px
                raw_lppy = float(dish_diameter_cm) / min_px
                max_lppy = L_ppx / 0.55
                tilt_clamped = raw_lppy > max_lppy
                L_ppy = min(raw_lppy, max_lppy)
                calib_note = f"Ø {dish_diameter_cm:g}cm (elip bù góc)"
            else:
                # Quy đổi từ đường kính chuẩn theo từng trục hộp giới hạn (tự động bù góc nghiêng, kẹp an toàn θ > 56.6°)
                if bbox_x >= bbox_y:
                    L_ppx = float(dish_diameter_cm) / bbox_x
                    raw_lppy = float(dish_diameter_cm) / bbox_y
                    max_lppy = L_ppx / 0.55
                    tilt_clamped = raw_lppy > max_lppy
                    L_ppy = min(raw_lppy, max_lppy)
                else:
                    L_ppy = float(dish_diameter_cm) / bbox_y
                    raw_lppx = float(dish_diameter_cm) / bbox_x
                    max_lppx = L_ppy / 0.55
                    tilt_clamped = raw_lppx > max_lppx
                    L_ppx = min(raw_lppx, max_lppx)
                calib_note = f"Ø {dish_diameter_cm:g}cm" + (" (kẹp góc nghiêng)" if tilt_clamped else "")
        elif cnt_area > 0:
            std_vol = (unit_mass * size_factor) / density
            std_area_cm2 = std_vol / max(0.3, effective_height_cm)
            equiv_l = float(np.sqrt(std_area_cm2 / max(1.0, cnt_area)))
            L_ppx = L_ppy = equiv_l
            calib_note = "Chuẩn tự động"

        # Diện tích bề mặt thực tế (cm²): surface_area_cm2 = cnt_area * L_ppx * L_ppy
        surface_area_cm2 = float(cnt_area * L_ppx * L_ppy)
        crop_compensated = False
        if compensate_crop and is_cropped and visibility_ratio < 0.96:
            surface_area_cm2 = surface_area_cm2 / max(0.50, visibility_ratio)
            crop_compensated = True

        clamped = False
        has_physical_scale = (cm_per_px and cm_per_px > 0) or (dish_diameter_cm and dish_diameter_cm > 0)

        if mode == "area" and has_physical_scale and surface_area_cm2 > 0:
            # Tích phân thể tích Voxel: S_real * h_eff (đã tích hợp mean_relief từ bản đồ độ sâu)
            sf = max(0.5, float(size_factor))
            raw_volume = surface_area_cm2 * effective_height_cm * sf
            raw_weight = raw_volume * density
            lo = unit_mass * self.min_ratio * min(1.0, sf)
            hi = unit_mass * self.max_ratio * max(1.0, sf)
            weight_g = float(min(max(raw_weight, lo), hi))
            clamped = not (lo <= raw_weight <= hi)
            volume_cm3 = weight_g / density
            method = f"Tích phân Mask+Depth × L_ppx·L_ppy ({calib_note})"
            if crop_compensated:
                method += f" (bù mất góc ~{missing_pct:.0f}%)"
            if clamped:
                method += " – giới hạn an toàn"
        elif mode == "count" and surface_area_cm2 > 0:
            # Sửa triệt để cho nhóm món rời (Bánh mì, Gỏi cuốn, Bánh xèo, Bánh bèo):
            # Kết hợp diện tích mặt nạ phân vùng thực tế & độ nổi bề mặt thay vì gán hằng số tĩnh!
            expected_vol_1 = unit_mass / density
            expected_area_1 = max(8.0, expected_vol_1 / max(0.5, float(info["height_cm"])))
            if cm_per_px and cm_per_px > 0:
                area_scale = surface_area_cm2 / expected_area_1
            else:
                # Khi hiệu chuẩn theo kích thước tham chiếu, phản ánh độ đầy đặn mặt nạ (area_ratio & relief)
                fill_ref = 0.62
                area_scale = (area_ratio / fill_ref) * relief_mod * max(0.5, float(depth_factor))
            area_scale = float(np.clip(area_scale, 0.55, 1.85))
            raw_weight = unit_mass * area_scale * size_factor
            lo, hi = unit_mass * self.min_ratio, unit_mass * self.max_ratio
            weight_g = float(min(max(raw_weight, lo), hi))
            clamped = not (lo <= raw_weight <= hi)
            volume_cm3 = weight_g / density
            method = f"Phân vùng Thực thể + Độ nổi ({calib_note})"
        else:
            weight_g = unit_mass * size_factor * max(0.2, float(depth_factor))
            volume_cm3 = weight_g / density
            method = "Khẩu phần chuẩn × cỡ khẩu phần"

        weight_g *= units
        volume_cm3 *= units
        total_surface_cm2 = surface_area_cm2 * units

        return {
            "pixel_count": geom["pixel_count"],
            "bbox_x": bbox_x,
            "bbox_y": bbox_y,
            "bbox_area": bbox_area,
            "cnt_area": cnt_area,
            "perimeter_px": geom["perimeter_px"],
            "circularity": geom["circularity"],
            "area_ratio": area_ratio,
            "g_b": g_b,
            "tilt_angle_deg": tilt_deg,
            "is_steep_tilt": is_steep_tilt,
            "tilt_clamped": tilt_clamped,
            "major_axis_px": geom["major_axis_px"],
            "minor_axis_px": geom["minor_axis_px"],
            "ellipse": geom["ellipse"],
            "mean_relief": round(float(mean_relief), 3),
            "shape_mod": round(shape_mod, 4),
            "L_ppx": round(float(L_ppx), 5),
            "L_ppy": round(float(L_ppy), 5),
            "effective_height_cm": round(float(effective_height_cm), 2),
            "surface_area_cm2": round(float(total_surface_cm2), 2),
            "area_cm2": round(float(total_surface_cm2), 2),
            "volume_cm3": round(float(volume_cm3), 1),
            "weight_g": round(float(weight_g), 1),
            "mass_g": round(float(weight_g), 1),
            "method": method,
            "clamped": clamped,
            "is_cropped": is_cropped,
            "touched_edges_vi": geom.get("touched_edges_vi", []),
            "border_contact_ratio": float(geom.get("border_contact_ratio", 0.0)),
            "visibility_ratio": round(visibility_ratio, 3),
            "missing_pct": round(missing_pct, 1),
            "crop_compensated": crop_compensated,
        }


def cm_per_pixel_from_card(card_width_px):
    """Tỉ lệ cm/pixel khi đo chiều rộng thẻ ATM trong ảnh (đơn vị pixel)."""
    return ATM_CARD_WIDTH_CM / float(card_width_px)
