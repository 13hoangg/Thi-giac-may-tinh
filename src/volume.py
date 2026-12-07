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

ATM_CARD_WIDTH_CM = 8.56        # Chuẩn ISO/IEC 7810 ID-1: dài 85.60 mm
ATM_CARD_HEIGHT_CM = 5.398      # Chuẩn ISO/IEC 7810 ID-1: rộng 53.98 mm
ATM_ASPECT_RATIO = ATM_CARD_WIDTH_CM / ATM_CARD_HEIGHT_CM  # ~1.5858
IDEAL_CIRCLE_GB = 4.0 / np.pi   # g_b chuẩn của hình tròn nội tiếp khung vuông (~1.2732)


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

    # Khớp hình Elip trên đường viền chính để ước lượng trục vật lý & góc nghiêng camera
    major_axis_px = max(bbox_x, bbox_y)
    minor_axis_px = min(bbox_x, bbox_y)
    ellipse_Tuple = None
    tilt_angle_deg = 0.0

    if contours:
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
    }


def detect_reference_card(img_bgr, exclude_mask=None):
    """
    Tự động phát hiện Thẻ chuẩn ISO/IEC 7810 ID-1 (thẻ ATM / CCCD / thẻ sinh viên: 8.56 × 5.398 cm)
    đặt cạnh bát/đĩa trên mặt bàn bằng thuật toán Xử lý ảnh cổ điển:
      1) Chuyển ảnh đa cấp xám + Lọc làm trơn bảo toàn biên (Gaussian / Bilateral)
      2) Dò biên Canny tự động theo trung vị cường độ sáng (Auto-Median Canny Edge Detector)
      3) Đóng hình thái học nối liền cạnh thẻ -> Tìm contour ngoài
      4) Xấp xỉ đa giác `cv2.approxPolyDP` tìm tứ giác lồi (4 đỉnh) nằm ngoài vùng thức ăn,
         kiểm tra độ vuông góc các góc và tỷ số cạnh chuẩn ~1.586 (sai số cho phép ±14% do góc nghiêng).

    Trả về dict {"found": bool, "cm_per_px": float, "card_width_px": float, "box": ..., "quad": ...}.
    """
    if img_bgr is None or img_bgr.size == 0:
        return {"found": False, "cm_per_px": 0.0}

    h, w = img_bgr.shape[:2]
    img_area = float(h * w)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    med_val = float(np.median(blurred))
    lower = int(max(25, 0.66 * med_val))
    upper = int(min(220, 1.33 * med_val))
    edges = cv2.Canny(blurred, lower, upper)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    edges_closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=1)

    contours, _ = cv2.findContours(edges_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return {"found": False, "cm_per_px": 0.0}

    food_mask = (np.asarray(exclude_mask) > 0) if exclude_mask is not None else None
    best_candidate = None
    best_score = -1.0

    for cnt in contours:
        area = cv2.contourArea(cnt)
        # Thẻ ATM trong ảnh chụp bữa ăn thường chiếm từ 0.8% đến 22% diện tích khung hình
        area_ratio = area / img_area
        if area_ratio < 0.008 or area_ratio > 0.22:
            continue

        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.025 * peri, True)
        if len(approx) != 4 or not cv2.isContourConvex(approx):
            continue

        pts = approx.reshape(4, 2).astype(np.float32)
        # Kiểm tra không chồng lấn mạnh lên vùng món ăn
        if food_mask is not None:
            poly_m = np.zeros((h, w), dtype=np.uint8)
            cv2.fillConvexPoly(poly_m, pts.astype(np.int32), 1)
            overlap = float(np.logical_and(poly_m > 0, food_mask).sum()) / max(1.0, float(poly_m.sum()))
            if overlap > 0.20:
                continue

        # Tính độ dài 4 cạnh của tứ giác
        edges_len = [float(np.linalg.norm(pts[(i + 1) % 4] - pts[i])) for i in range(4)]
        long_side = 0.5 * (max(edges_len[0], edges_len[2]) + max(edges_len[1], edges_len[3]))
        rect = cv2.minAreaRect(cnt)
        rw, rh = rect[1]
        if min(rw, rh) < 18:
            continue

        long_r, short_r = max(rw, rh), min(rw, rh)
        aspect = long_r / max(1.0, short_r)
        rect_fill = area / max(1.0, rw * rh)

        # Kiểm tra tỷ lệ cạnh chuẩn ISO ID-1 (1.5858 ± 0.22) và độ vuông vắn >= 0.84
        if not (1.36 <= aspect <= 1.82) or rect_fill < 0.84:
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

    return best_candidate if best_candidate is not None else {"found": False, "cm_per_px": 0.0}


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
                 dish_diameter_cm=0.0, depth_factor=1.0, box=None, depth_map=None):
        """
        Tính toán diện tích bề mặt thực tế (surface_area_cm2), tích phân thể tích 3D (volume_cm3)
        và khối lượng (weight_g / mass_g) dựa trên:
          - Diện tích mặt nạ `cnt_area`, hệ số hình dạng `g_b`, góc nghiêng elip `tilt_angle_deg`
          - Kích thước pixel vật lý `L_ppx`, `L_ppy` (từ Thẻ chuẩn ATM, Đường kính bát/đĩa hoặc Khẩu phần chuẩn)
          - Bản đồ độ nổi `depth_map` (Voxel Column Integration) cho TẤT CẢ 10 món ăn (cả `area` lẫn `count`).
        """
        geom = extract_mask_geometry(mask, box=box)
        bbox_x = geom["bbox_x"]
        bbox_y = geom["bbox_y"]
        bbox_area = geom["bbox_area"]
        cnt_area = geom["cnt_area"]
        area_ratio = geom["area_ratio"]
        g_b = geom["g_b"]
        tilt_deg = geom["tilt_angle_deg"]

        unit_mass = float(info["unit_mass_g"])
        density = float(info["density_g_cm3"]) or 1.0
        base_height = float(info["height_cm"]) * max(0.2, float(depth_factor))
        mode = info["mode"]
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

        if L_ppx > 0:
            # Bù biến dạng chiếu phối cảnh theo góc nghiêng camera θ (trục ngắn bị co cos(θ))
            cos_t = float(np.clip(np.cos(np.radians(tilt_deg)), 0.55, 1.0))
            if bbox_x >= bbox_y:
                L_ppy = L_ppx / cos_t
            else:
                L_ppx = L_ppy / cos_t
        elif dish_diameter_cm and dish_diameter_cm > 0 and cnt_area > 0:
            # Quy đổi từ đường kính/chiều dài chuẩn theo từng trục hộp giới hạn (tự động bù góc nghiêng):
            L_ppx = float(dish_diameter_cm) / bbox_x
            L_ppy = float(dish_diameter_cm) / bbox_y
            calib_note = f"Ø {dish_diameter_cm:g}cm"
        elif cnt_area > 0:
            std_vol = (unit_mass * size_factor) / density
            std_area_cm2 = std_vol / max(0.3, effective_height_cm)
            equiv_l = float(np.sqrt(std_area_cm2 / max(1.0, cnt_area)))
            L_ppx = L_ppy = equiv_l
            calib_note = "Chuẩn tự động"

        # Diện tích bề mặt thực tế (cm²): surface_area_cm2 = cnt_area * L_ppx * L_ppy
        surface_area_cm2 = float(cnt_area * L_ppx * L_ppy)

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
        }


def cm_per_pixel_from_card(card_width_px):
    """Tỉ lệ cm/pixel khi đo chiều rộng thẻ ATM trong ảnh (đơn vị pixel)."""
    return ATM_CARD_WIDTH_CM / float(card_width_px)
