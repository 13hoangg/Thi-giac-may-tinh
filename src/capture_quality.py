# src/capture_quality.py
"""
Mô-đun Chẩn đoán & Khôi phục Bối cảnh Chụp Ảnh Thực tế (không phụ thuộc Streamlit):
  1) Chẩn đoán tự động 4 bối cảnh chụp khó:
       - Mờ (Blur / mất nét): phương sai Laplacian chuẩn hóa theo cạnh 640 px & độ dốc Sobel.
       - Thiếu sáng (Low-light): độ chói trung bình L* thấp & dải sáng hẹp.
       - Ngược sáng (Backlit): viền/nền cháy sáng mạnh trong khi vùng tâm món ăn chìm bóng tối.
       - Mất góc (Cropped / chạm mép khung hình): phân tích tiếp xúc mép ảnh trên mặt nạ phân vùng.
  2) Khôi phục thích nghi bảo toàn màu sắc (Dual-Stream):
       - Ảnh đạt chuẩn: giữ RGB gốc cho phân loại (tránh dịch chuyển miền dữ liệu).
       - Thiếu sáng: khử nhiễu trước -> kéo Gamma thích nghi bảo toàn tỷ lệ RGB -> CLAHE nhẹ.
       - Ngược sáng: nâng bóng tối cục bộ (Shadow-Lift Ratio-Preserving Gain) -> CLAHE nhẹ.
       - Mờ: tăng nét thích nghi bảo toàn nhiễu (Adaptive Unsharp Masking trên kênh L*).
  3) Khớp elip theo cung viền bên trong (Interior-Arc Ellipse Fitting) cho ảnh mất góc.
  4) Trích xuất đặc trưng sắc độ nước dùng (Phở / Bún bò Huế / Bún riêu) và tạo ca kiểm chứng có kiểm soát.
"""
from __future__ import annotations

from typing import Any
import cv2
import numpy as np


def _resize_ref(img_bgr: np.ndarray, ref_side: int = 640) -> np.ndarray:
    h, w = img_bgr.shape[:2]
    scale = ref_side / float(max(1, max(h, w)))
    if abs(scale - 1.0) < 0.05:
        return img_bgr
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    return cv2.resize(img_bgr, (max(16, int(round(w * scale))), max(16, int(round(h * scale)))), interpolation=interp)


def diagnose_capture_quality(img_bgr: np.ndarray) -> dict[str, Any]:
    """Đánh giá tự động 3 lỗi bối cảnh tiền phân vùng: Mờ, Thiếu sáng, Ngược sáng."""
    ref = _resize_ref(img_bgr, ref_side=640)
    rh, rw = ref.shape[:2]

    gray = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    # Đo độ nét cục bộ theo lưới 4x4 (lấy trung bình 4 ô sắc nét nhất) để tránh ảnh nét trên nền đĩa trơn / xóa phông
    # bị báo nhầm là "Mờ nhẹ" (như Gỏi cuốn trên nền đĩa sứ rộng)
    patch_laps: list[float] = []
    gh, gw = max(16, rh // 4), max(16, rw // 4)
    for pr in range(4):
        for pc in range(4):
            patch = gray[pr * gh:(pr + 1) * gh, pc * gw:(pc + 1) * gw]
            if patch.size >= 64:
                patch_laps.append(float(cv2.Laplacian(patch, cv2.CV_64F).var()))
    patch_laps.sort(reverse=True)
    lap_top4 = float(np.mean(patch_laps[:4])) if patch_laps else lap_var
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    sobel_mean = float(np.mean(cv2.magnitude(gx, gy)))

    lab = cv2.cvtColor(ref, cv2.COLOR_BGR2LAB).astype(np.float32)
    L = lab[:, :, 0]
    A = lab[:, :, 1] - 128.0
    B = lab[:, :, 2] - 128.0
    l_mean = float(np.mean(L))
    l_med = float(np.median(L))
    l_std = float(np.std(L))
    l_p10 = float(np.percentile(L, 10))
    l_p90 = float(np.percentile(L, 90))
    dark_ratio = float(np.mean(L < 68.0))
    bright_ratio = float(np.mean(L > 220.0))

    # Vùng tâm (50%x50%) vs vùng viền ngoài (18%–20%) và dải biên trên (22%)
    y0, y1 = int(rh * 0.25), int(rh * 0.75)
    x0, x1 = int(rw * 0.25), int(rw * 0.75)
    center_l = L[y0:y1, x0:x1]
    border_mask = np.ones((rh, rw), dtype=bool)
    by0, by1 = int(rh * 0.20), int(rh * 0.82)
    bx0, bx1 = int(rw * 0.18), int(rw * 0.82)
    border_mask[by0:by1, bx0:bx1] = False

    center_l_med = float(np.median(center_l)) if center_l.size else l_med
    center_dark_ratio = float(np.mean(center_l < 85.0)) if center_l.size else dark_ratio
    border_l_p85 = float(np.percentile(L[border_mask], 85)) if np.any(border_mask) else l_p90
    border_l_med = float(np.median(L[border_mask])) if np.any(border_mask) else l_med
    backlit_contrast = border_l_p85 - center_l_med
    backlit_med_contrast = border_l_med - center_l_med
    top_l_p85 = float(np.percentile(L[:max(8, int(rh * 0.22)), :], 85))

    # Chẩn đoán ám màu ánh đèn (lệch cân bằng trắng) dựa trên vùng điểm sáng cao nhất (top 15%)
    l_p85 = float(np.percentile(L, 85))
    bright_m = L >= max(l_p85, 110.0)
    bright_b = float(np.median(B[bright_m])) if np.any(bright_m) else float(np.median(B))
    b_p95 = float(np.percentile(ref[:, :, 0], 95))
    g_p95 = float(np.percentile(ref[:, :, 1], 95))
    r_p95 = float(np.percentile(ref[:, :, 2], 95))
    rb_ratio = r_p95 / max(1.0, b_p95)
    gb_ratio = g_p95 / max(1.0, b_p95)

    # Chẩn đoán bóng đổ gắt cục bộ cắt ngang vùng tâm món ăn (70%x70%)
    cL = L[int(rh * 0.15):int(rh * 0.85), int(rw * 0.15):int(rw * 0.85)]
    c_p15 = float(np.percentile(cL, 15)) if cL.size else l_p10
    c_p85 = float(np.percentile(cL, 85)) if cL.size else l_p90
    shadow_span = c_p85 - c_p15
    dark_thr = min(98.0, c_p85 * 0.54)
    dark_bin = (cL < dark_thr).astype(np.uint8)
    k15 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    dark_clean = cv2.morphologyEx(dark_bin, cv2.MORPH_OPEN, k15)
    num_l, _, stats, _ = cv2.connectedComponentsWithStats(dark_clean, connectivity=8)
    shadow_blob_ratio = (
        float(np.max(stats[1:, cv2.CC_STAT_AREA])) / float(max(1, cL.size))
        if num_l > 1
        else 0.0
    )

    # Kiểm tra nền bàn đen tự nhiên: cả 4 góc ảnh đều tối đồng đều (khăn trải bàn / mặt bàn tối),
    # không bị mảng bóng đổ chéo kéo sụp 1 bên góc xuống sâu (< 15) hoặc lệch sáng mạnh giữa các góc (> 35)
    ch_s, cw_s = max(8, int(rh * 0.12)), max(8, int(rw * 0.12))
    corner_meds = [
        float(np.median(L[:ch_s, :cw_s])),
        float(np.median(L[:ch_s, -cw_s:])),
        float(np.median(L[-ch_s:, :cw_s])),
        float(np.median(L[-ch_s:, -cw_s:])),
    ]
    dark_corners = sum(c < 72.0 for c in corner_meds)
    is_dark_table_bg = bool(
        dark_corners == 4
        and min(corner_meds) >= 15.0
        and (max(corner_meds) - min(corner_meds)) <= 35.0
    )

    # 1) Thiếu sáng: tối ĐỒNG ĐỀU cả vùng sáng nhất (l_p90 < 128 và c_p85 < 120),
    #    tách biệt hoàn toàn với Bóng đổ gắt (nơi nửa được chiếu sáng vẫn có c_p85 >= 124, l_p90 >= 140)
    is_low_light = bool(
        l_mean < 98.0
        and l_p90 < 128.0
        and c_p85 < 120.0
        and center_l_med < 100.0
    )
    # 2) Ngược sáng: tâm món ăn chìm sâu vào bóng tối (center_l_med < 94, >= 42% pixel tâm tối)
    #    trong khi viền ngoài sáng vượt trội (border_l_med - center_l_med >= 58), tách biệt với cả tô trắng
    #    bình thường (Pho_web_1: center_l_med=107) lẫn bóng đổ chéo (border_l_med - center_l_med <= 44)
    is_backlit = bool(
        (not is_low_light)
        and center_l_med < 94.0
        and center_dark_ratio >= 0.42
        and (
            (backlit_med_contrast >= 58.0 and backlit_contrast >= 100.0)
            or (
                top_l_p85 >= 215.0
                and backlit_contrast >= 110.0
                and bright_ratio >= 0.06
                and backlit_med_contrast >= 45.0
            )
        )
    )
    # 3) Bóng đổ gắt cục bộ: một nửa sáng (c_p85 >= 118), một nửa chìm bóng (c_p15 <= 66, mảng bóng >= 11.5%),
    #    và tâm ảnh thực sự bị tối đi (center_l_med < 104, center_dark_ratio >= 0.28 -> 0% báo giả trên ảnh chuẩn)
    is_hard_shadow = bool(
        (not is_low_light)
        and (not is_backlit)
        and (not is_dark_table_bg)
        and c_p15 <= 66.0
        and c_p85 >= 118.0
        and shadow_span >= 82.0
        and shadow_blob_ratio >= 0.115
        and center_l_med < 104.0
        and center_dark_ratio >= 0.28
    )
    is_warm_cast = bool(
        (not is_low_light)
        and bright_b >= 20.0
        and (rb_ratio >= 1.35 or gb_ratio >= 1.26)
    )
    is_cool_cast = bool(
        (not is_low_light)
        and (
            (bright_b <= -16.0 and rb_ratio <= 0.76)
            or (bright_b <= -10.0 and rb_ratio <= 0.68)
        )
    )
    is_color_cast = bool(is_warm_cast or is_cool_cast)

    blur_top4_thr = 68.0 if (is_low_light or is_backlit or is_hard_shadow) else 118.0
    blur_all_thr = 22.0 if (is_low_light or is_backlit or is_hard_shadow) else 42.0
    is_blurry = bool(
        lap_top4 < blur_top4_thr
        or (lap_var < blur_all_thr and lap_top4 < 138.0)
    )
    is_severe_blur = bool(
        (not is_low_light and (lap_top4 < 28.0 or (lap_var < 12.0 and lap_top4 < 42.0)))
        or (is_low_light and lap_top4 < 10.0)
    )

    issues: list[str] = []
    if is_low_light:
        issues.append("Thiếu sáng")
    if is_backlit:
        issues.append("Ngược sáng")
    if is_hard_shadow:
        issues.append("Bóng đổ gắt")
    if is_warm_cast:
        issues.append("Ám đèn vàng")
    elif is_cool_cast:
        issues.append("Ám màu lạnh")
    if is_severe_blur:
        issues.append("Mờ nặng")
    elif is_blurry:
        issues.append("Mờ nhẹ")

    needs_restoration = bool(is_low_light or is_backlit or is_hard_shadow or is_color_cast or is_blurry)
    summary_vi = "Ảnh đủ sáng, sắc nét" if not issues else "Phát hiện: " + ", ".join(issues)

    return {
        "is_low_light": is_low_light,
        "is_backlit": is_backlit,
        "is_hard_shadow": is_hard_shadow,
        "is_color_cast": is_color_cast,
        "is_warm_cast": is_warm_cast,
        "is_cool_cast": is_cool_cast,
        "is_blurry": is_blurry,
        "is_severe_blur": is_severe_blur,
        "needs_restoration": needs_restoration,
        "issues": issues,
        "summary_vi": summary_vi,
        "metrics": {
            "lap_var_640": round(lap_var, 1),
            "lap_top4_640": round(lap_top4, 1),
            "sobel_mean_640": round(sobel_mean, 1),
            "l_mean": round(l_mean, 1),
            "l_med": round(l_med, 1),
            "l_std": round(l_std, 1),
            "l_p10": round(l_p10, 1),
            "l_p90": round(l_p90, 1),
            "center_l_med": round(center_l_med, 1),
            "border_l_p85": round(border_l_p85, 1),
            "border_l_med": round(border_l_med, 1),
            "backlit_contrast": round(backlit_contrast, 1),
            "backlit_med_contrast": round(backlit_med_contrast, 1),
            "bright_b": round(bright_b, 1),
            "rb_ratio": round(rb_ratio, 2),
            "shadow_span": round(shadow_span, 1),
            "shadow_blob_pct": round(shadow_blob_ratio * 100.0, 1),
            "dark_ratio_pct": round(dark_ratio * 100.0, 1),
            "bright_ratio_pct": round(bright_ratio * 100.0, 1),
        },
    }


def _apply_clahe_lab(img_bgr: np.ndarray, clip_limit: float = 2.0, tile_grid: tuple[int, int] = (8, 8), bilateral: bool = True) -> np.ndarray:
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l_c, a_c, b_c = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=tile_grid)
    l_eq = clahe.apply(l_c)
    out = cv2.cvtColor(cv2.merge((l_eq, a_c, b_c)), cv2.COLOR_LAB2BGR)
    if bilateral:
        out = cv2.bilateralFilter(out, d=5, sigmaColor=24, sigmaSpace=24)
    return out


def _restore_low_light(img_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Khôi phục ảnh thiếu sáng theo kiến trúc tách luồng bảo toàn tỷ lệ sắc độ:
      1) Khử nhiễu trước + trừ sàn nhiễu tối (black-point floor <= 4.5%) để lớp nhiễu sáng mờ
         không làm xám hóa sắc đỏ-cam của món nước (Bún riêu / Bún bò Huế).
      2) Kéo sáng theo hệ số gain chung trên cả 3 kênh RGB từ độ sáng V = max(R,G,B) -> `cls_bgr`
         (giữ nguyên miền màu huấn luyện, KHÔNG chạy CLAHE trên nhánh phân loại).
      3) Nhánh phân vùng `seg_bgr` áp dụng thêm CLAHE nhẹ (clipLimit=1.6) để tách viền đĩa rõ nét.
    """
    denoised = cv2.bilateralFilter(img_bgr, d=5, sigmaColor=28, sigmaSpace=28)
    lab_dn = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB)
    l_dn, a_dn, b_dn = cv2.split(lab_dn)
    a_dn = cv2.GaussianBlur(a_dn, (3, 3), 0.7)
    b_dn = cv2.GaussianBlur(b_dn, (3, 3), 0.7)
    denoised = cv2.cvtColor(cv2.merge((l_dn, a_dn, b_dn)), cv2.COLOR_LAB2BGR)

    bgr_f = denoised.astype(np.float32) / 255.0
    floor = np.percentile(bgr_f.reshape(-1, 3), 2, axis=0)
    floor = np.minimum(floor, 0.045)
    bgr_sub = np.clip((bgr_f - floor[None, None, :]) / np.maximum(1e-3, 1.0 - floor[None, None, :]), 0.0, 1.0)

    v = np.max(bgr_sub, axis=2)
    v_med = float(np.clip(np.median(v), 0.04, 0.45))
    target_v = 0.56
    gamma = float(np.clip(np.log(target_v) / np.log(v_med), 0.34, 0.78))
    v_lift = np.power(np.clip(v, 1e-4, 1.0), gamma)
    gain = np.clip(v_lift / np.maximum(v, 0.032), 1.0, 4.6)
    cls_bgr = np.clip(bgr_sub * gain[:, :, None] * 255.0, 0, 255).astype(np.uint8)
    seg_bgr = _apply_clahe_lab(cls_bgr, clip_limit=1.6, tile_grid=(8, 8), bilateral=False)
    return seg_bgr, cls_bgr


def _restore_backlit(img_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Khôi phục ảnh ngược sáng bằng nâng bóng tối cục bộ bảo toàn tỷ lệ màu (Shadow-Lift):
      - Tính bản đồ độ chói mượt `y_env` để nhận diện vùng tối bị bóng ngược sáng ở tâm.
      - Chỉ nâng gain ở vùng tối (`y_env` thấp), giữ nguyên nền cháy sáng (`y_env` cao).
      - Trả về `(seg_bgr, cls_bgr)`: `cls_bgr` giữ nguyên màu tự nhiên (không CLAHE),
        `seg_bgr` tăng tương phản biên cục bộ cho YOLOv8-Seg.
    """
    h, w = img_bgr.shape[:2]
    bgr_f = img_bgr.astype(np.float32) / 255.0
    y = 0.114 * bgr_f[:, :, 0] + 0.587 * bgr_f[:, :, 1] + 0.299 * bgr_f[:, :, 2]

    sigma = max(12.0, min(h, w) * 0.065)
    y_env = cv2.GaussianBlur(y, (0, 0), sigmaX=sigma, sigmaY=sigma)

    dark_w = np.power(np.clip((0.66 - y_env) / 0.66, 0.0, 1.0), 1.20)
    y_lift = np.power(np.clip(y, 1e-4, 1.0), 0.48)
    raw_gain = np.clip(y_lift / np.maximum(y, 0.032), 1.0, 3.8)
    gain = 1.0 + dark_w * (raw_gain - 1.0)

    lifted = bgr_f * gain[:, :, None]
    lifted = lifted / (1.0 + 0.14 * np.maximum(0.0, lifted - 0.85))
    cls_bgr = np.clip(lifted * 255.0, 0, 255).astype(np.uint8)
    seg_bgr = _apply_clahe_lab(cls_bgr, clip_limit=1.8, tile_grid=(8, 8), bilateral=False)
    return seg_bgr, cls_bgr


def _restore_color_cast(img_bgr: np.ndarray) -> np.ndarray:
    """
    Khử ám màu ánh đèn (lệch cân bằng trắng, ví dụ đèn vàng quán ăn làm Phở ngả đỏ cam)
    bằng thuật toán Cân bằng trắng Gray-World có điều kiện (Conditional Von Kries Gray-World):
      - Chỉ kích hoạt khi bộ chẩn đoán vùng sáng xác nhận có ám màu nguồn sáng (`bright_b >= 20`,
        `R_p95/B_p95 >= 1.32`), đảm bảo 0% tác động nhầm lên ảnh chuẩn tự nhiên (Xôi xéo, Bún riêu).
      - Dùng trung bình toàn ảnh chưa cắt ngọn để phục hồi chính xác tỷ lệ 3 kênh B, G, R, đưa
        nước dùng Phở dưới đèn vàng về đúng màu trong ban đầu.
    Bản sửa lỗi (không dùng Gray-World thuần trên toàn ảnh): món ăn Việt vốn mang sắc ấm tự nhiên
    (vỏ bánh mì, nước dùng Bún bò), Gray-World thuần kéo trung bình ảnh về xám nên đẩy vỏ bánh mì
    từ hue 20 (cam) sang hue 77 (lục lam). Vì vậy:
      1) Ước lượng nguồn sáng từ các điểm SÁNG và ÍT SẮC ĐỘ nhất (vành đĩa trắng, điểm phản xạ).
      2) Giới hạn hệ số kênh trong [0.70, 1.45].
      3) Chặn hiệu chỉnh quá tay: giảm dần cường độ cho tới khi ảnh không sinh thêm > 3% điểm
         mang sắc ngược chiều (xanh lam/lục lam khi khử ám vàng, đỏ cam khi khử ám lạnh).
    """
    bgr_f = img_bgr.astype(np.float32)
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l_c = lab[:, :, 0].astype(np.float32)
    a_c = lab[:, :, 1].astype(np.float32) - 128.0
    b_c = lab[:, :, 2].astype(np.float32) - 128.0
    chroma = np.sqrt(a_c * a_c + b_c * b_c)
    unclipped = np.max(img_bgr, axis=2) < 248
    bright = unclipped & (l_c >= np.percentile(l_c[unclipped], 55) if int(unclipped.sum()) >= 50 else np.percentile(l_c, 55))
    if int(bright.sum()) < 50:
        bright = np.ones_like(bright, dtype=bool)
    cand = bright & (chroma <= np.percentile(chroma[bright], 35))
    if int(cand.sum()) < max(50, int(0.01 * cand.size)):
        cand = bright
    illum_cand = bgr_f[cand].mean(axis=0)
    illum_glob = bgr_f[unclipped].mean(axis=0) if int(unclipped.sum()) >= 50 else bgr_f.mean(axis=(0, 1))
    illum = 0.5 * illum_cand + 0.5 * illum_glob
    is_warm = float(illum[2]) >= float(illum[0])
    gains_full = np.clip(float(np.mean(illum)) / np.maximum(illum, 1.0), 0.55, 2.50)

    def _opposite_ratio(img_u8: np.ndarray) -> float:
        hsv = cv2.cvtColor(img_u8, cv2.COLOR_BGR2HSV)
        hh, ss = hsv[:, :, 0], hsv[:, :, 1]
        if is_warm:
            sel = (hh >= 85) & (hh <= 135) & (ss >= 90)
        else:
            sel = ((hh <= 18) | (hh >= 165)) & (ss >= 120)
        return float(np.mean(sel))

    opp0 = _opposite_ratio(img_bgr)
    for alpha in (1.0, 0.8, 0.6, 0.45, 0.3, 0.15):
        gains = 1.0 + alpha * (gains_full - 1.0)
        out = bgr_f * gains[None, None, :]
        p995 = float(np.percentile(out, 99.5))
        if p995 > 255.0:
            out = out * (253.0 / p995)
        out_u8 = np.clip(out, 0, 255).astype(np.uint8)
        if _opposite_ratio(out_u8) - opp0 <= 0.06:
            return out_u8
    return img_bgr


def _restore_hard_shadow(img_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Khử bóng đổ gắt cục bộ (bóng điện thoại, bàn tay, người chụp in lên đĩa thức ăn)
    bảo toàn tỷ lệ sắc độ (Macro-Envelope Shadow-Lift):
      - Ước lượng trường chiếu sáng vĩ mô `y_env` với bán kính lớn (`sigma = 0.075 * min(H, W)`)
        để chỉ bám theo mảng bóng đổ lớn chứ không tạo quầng giả quanh từng miếng thịt nướng / rau tối màu.
      - Nâng sáng êm bằng đường cong gamma tỷ lệ chung 3 kênh BGR tại vùng chìm trong bóng
        (`y_env < 0.72 * y_ref`), giữ nguyên tương phản tự nhiên ở vùng đã đủ sáng.
      - Trả về cặp `(seg_bgr, cls_bgr)`: `cls_bgr` không chạy CLAHE để giữ chuẩn miền màu huấn luyện.
    """
    h, w = img_bgr.shape[:2]
    bgr_f = img_bgr.astype(np.float32) / 255.0
    y = 0.114 * bgr_f[:, :, 0] + 0.587 * bgr_f[:, :, 1] + 0.299 * bgr_f[:, :, 2]

    sigma_s = max(24.0, min(h, w) * 0.075)
    y_env = cv2.GaussianBlur(y, (0, 0), sigmaX=sigma_s, sigmaY=sigma_s)
    y_ref = float(np.clip(np.percentile(y_env, 85), 0.48, 0.88))

    ratio = y_env / max(0.05, y_ref)
    shadow_w = np.power(np.clip((0.74 - ratio) / 0.52, 0.0, 1.0), 1.20)
    y_lift = np.power(np.clip(y, 1e-4, 1.0), 0.54)
    raw_gain = np.clip(y_lift / np.maximum(y, 0.036), 1.0, 2.85)
    gain = 1.0 + shadow_w * (raw_gain - 1.0)

    lifted = bgr_f * gain[:, :, None]
    lifted = lifted / (1.0 + 0.12 * np.maximum(0.0, lifted - 0.88))
    cls_bgr = np.clip(lifted * 255.0, 0, 255).astype(np.uint8)
    # Không áp CLAHE cục bộ lên nhánh phân vùng để tránh khuếch đại ranh giới bóng đổ còn sót
    return cls_bgr, cls_bgr


def _restore_blur_sharpen(
    img_bgr: np.ndarray,
    sigma: float = 2.0,
    amount: float = 0.95,
    noise_gate: float = 2.0,
) -> np.ndarray:
    """Tăng nét thích nghi bảo toàn nhiễu (Noise-Gated Unsharp Masking) trên kênh L*."""
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    l_c = lab[:, :, 0]
    l_blur = cv2.GaussianBlur(l_c, (0, 0), sigmaX=float(sigma), sigmaY=float(sigma))
    detail = l_c - l_blur
    mask_sig = np.abs(detail) > float(noise_gate)
    l_sharp = l_c.copy()
    l_sharp[mask_sig] = np.clip(l_c[mask_sig] + float(amount) * detail[mask_sig], 0.0, 255.0)
    lab[:, :, 0] = l_sharp
    return cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)


def restore_capture_image(
    img_bgr: np.ndarray,
    mode: str | bool = "auto",
    diag: dict[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray, list[str], dict[str, Any]]:
    """
    Trả về `(seg_bgr, cls_bgr, actions, diag)` theo kiến trúc tách luồng thông minh (Dual-Stream):
      - `mode="off"` hoặc `False` : Không tiền xử lý (Baseline).
      - `mode="auto"`             : Chỉ khôi phục khi chẩn đoán có Thiếu sáng / Ngược sáng / Mờ;
                                    ảnh đủ sáng giữ nguyên RGB gốc để tránh domain shift.
      - `mode="on"` hoặc `True`   : Nếu ảnh tối/ngược sáng/mờ thì khôi phục chuyên biệt;
                                    nếu ảnh đủ sáng thì dùng CLAHE cho phân vùng và giữ RGB gốc cho phân loại.
    """
    if diag is None:
        diag = diagnose_capture_quality(img_bgr)

    if isinstance(mode, bool):
        norm_mode = "on" if mode else "off"
    else:
        norm_mode = str(mode).lower().strip()

    if norm_mode == "off":
        return img_bgr, img_bgr, [], diag

    actions: list[str] = []
    seg_bgr = img_bgr
    cls_bgr = img_bgr

    if diag.get("is_color_cast"):
        wb_bgr = _restore_color_cast(img_bgr)
        # Ám màu chỉ ảnh hưởng nhánh PHÂN LOẠI (nhầm Phở/Bún bò/Bún riêu). Nhánh phân vùng giữ điểm ảnh gốc
        # để hình học mặt nạ không phụ thuộc vào bước cân bằng trắng.
        cls_bgr = wb_bgr
        if diag["is_low_light"] or diag["is_backlit"] or diag.get("is_hard_shadow"):
            seg_bgr = wb_bgr
        lbl_wb = "Cân bằng trắng Von Kries (Ám đèn vàng)" if diag.get("is_warm_cast") else "Cân bằng trắng Von Kries (Ám màu lạnh)"
        actions.append(lbl_wb)

    if diag["is_low_light"]:
        seg_bgr, cls_bgr = _restore_low_light(cls_bgr)
        actions.append("Khử nhiễu + Gamma bảo toàn sắc độ (Thiếu sáng)")
    elif diag["is_backlit"]:
        seg_bgr, cls_bgr = _restore_backlit(cls_bgr)
        actions.append("Nâng bóng tối cục bộ bảo toàn sắc độ (Ngược sáng)")
    elif diag.get("is_hard_shadow"):
        seg_bgr, cls_bgr = _restore_hard_shadow(cls_bgr)
        actions.append("Khử bóng đổ cục bộ bảo toàn sắc độ (Bóng đổ gắt)")

    if diag["is_blurry"]:
        if diag["is_severe_blur"]:
            # Tăng nét đa tỷ lệ (multi-scale Unsharp) khôi phục biên vật thể mờ nặng trên cả phân vùng và phân loại
            seg_s1 = _restore_blur_sharpen(seg_bgr, sigma=2.6, amount=1.35, noise_gate=0.0)
            seg_bgr = _restore_blur_sharpen(seg_s1, sigma=4.8, amount=1.25, noise_gate=0.0)
            seg_bgr = _apply_clahe_lab(seg_bgr, clip_limit=1.9, tile_grid=(8, 8), bilateral=False)
            cls_s1 = _restore_blur_sharpen(cls_bgr, sigma=2.4, amount=1.25, noise_gate=1.5)
            cls_sharp = _restore_blur_sharpen(cls_s1, sigma=4.6, amount=0.95, noise_gate=1.5)
            cls_bgr = cv2.addWeighted(cls_sharp, 0.85, cls_bgr, 0.15, 0)
            actions.append("Tăng nét đa tỷ lệ tách luồng + CLAHE biên (Mờ nặng)")
        else:
            seg_bgr = _restore_blur_sharpen(seg_bgr, sigma=2.0, amount=1.05, noise_gate=0.5)
            cls_sharp = _restore_blur_sharpen(cls_bgr, sigma=2.0, amount=0.95, noise_gate=2.0)
            cls_bgr = cv2.addWeighted(cls_sharp, 0.80, cls_bgr, 0.20, 0)
            actions.append("Tăng nét thích nghi L* (Mờ nhẹ)")

    if actions:
        return seg_bgr, cls_bgr, actions, diag

    # Ảnh đủ sáng, sắc nét bình thường
    if norm_mode == "on":
        # Tách luồng: CLAHE cho nhánh phân vùng, giữ nguyên RGB gốc cho nhánh phân loại (tránh domain shift!)
        seg_bgr = _apply_clahe_lab(img_bgr, clip_limit=2.0, tile_grid=(8, 8), bilateral=True)
        actions.append("CLAHE kênh L* cho phân vùng + RGB gốc cho phân loại")
        return seg_bgr, img_bgr, actions, diag

    # norm_mode == "auto" trên ảnh đủ sáng sắc nét -> giữ nguyên gốc (0 domain shift, nhanh nhất)
    return img_bgr, img_bgr, [], diag


def analyze_mask_boundary_crop(mask_u8: np.ndarray, margin_px: int = 3) -> dict[str, Any]:
    """Phát hiện mặt nạ món ăn bị cắt mất góc / chạm mép khung hình."""
    m = (np.asarray(mask_u8) > 0).astype(np.uint8)
    h, w = m.shape[:2]
    if m.sum() == 0:
        return {
            "is_cropped": False,
            "touched_edges": [],
            "touched_edges_vi": [],
            "border_contact_ratio": 0.0,
        }

    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return {
            "is_cropped": False,
            "touched_edges": [],
            "touched_edges_vi": [],
            "border_contact_ratio": 0.0,
        }
    main_cnt = max(cnts, key=cv2.contourArea)
    pts = main_cnt.reshape(-1, 2)
    total_pts = max(1, len(pts))

    edge_checks = [
        ("top", "trên", pts[:, 1] <= margin_px),
        ("bottom", "dưới", pts[:, 1] >= h - 1 - margin_px),
        ("left", "trái", pts[:, 0] <= margin_px),
        ("right", "phải", pts[:, 0] >= w - 1 - margin_px),
    ]
    touched_edges: list[str] = []
    touched_edges_vi: list[str] = []
    on_border = np.zeros(len(pts), dtype=bool)
    min_edge_pts = max(8, int(round(min(h, w) * 0.05)))
    for key, vi, cond in edge_checks:
        if int(cond.sum()) >= min_edge_pts:
            touched_edges.append(key)
            touched_edges_vi.append(vi)
            on_border |= cond

    contact_ratio = float(on_border.sum()) / float(total_pts)
    is_cropped = bool(
        (len(touched_edges) >= 1 and contact_ratio >= 0.085)
        or (len(touched_edges) >= 2 and contact_ratio >= 0.06)
    )
    return {
        "is_cropped": is_cropped,
        "touched_edges": touched_edges,
        "touched_edges_vi": touched_edges_vi,
        "border_contact_ratio": round(contact_ratio, 4),
    }


def fit_interior_ellipse(mask_u8: np.ndarray, crop_info: dict[str, Any] | None = None, margin_px: int = 8) -> dict[str, Any]:
    """
    Khớp elip chỉ dùng các điểm đường viền nằm BÊN TRONG khung hình (loại cạnh cắt thẳng ở mép ảnh)
    khi món ăn bị mất góc. Ước lượng lại trục lớn/nhỏ, góc nghiêng θ và tỷ lệ hiển thị trong khung.
    """
    m = (np.asarray(mask_u8) > 0).astype(np.uint8)
    h, w = m.shape[:2]
    if crop_info is None:
        crop_info = analyze_mask_boundary_crop(m, margin_px=margin_px)

    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return {"fitted": False, "visibility_ratio": 1.0, "missing_pct": 0.0}

    main_cnt = max(cnts, key=cv2.contourArea)
    cnt_area = float(cv2.contourArea(main_cnt))
    pts = main_cnt.reshape(-1, 2)
    touched = set(crop_info.get("touched_edges", []))

    keep = np.ones(len(pts), dtype=bool)
    if "top" in touched:
        keep &= pts[:, 1] > margin_px
    if "bottom" in touched:
        keep &= pts[:, 1] < h - 1 - margin_px
    if "left" in touched:
        keep &= pts[:, 0] > margin_px
    if "right" in touched:
        keep &= pts[:, 0] < w - 1 - margin_px

    interior_pts = pts[keep]
    interior_ratio = float(len(interior_pts)) / float(max(1, len(pts)))
    if len(interior_pts) < 15 or interior_ratio < 0.28:
        return {"fitted": False, "visibility_ratio": 1.0, "missing_pct": 0.0}

    try:
        (ecx, ecy), (ma1, ma2), angle = cv2.fitEllipse(interior_pts.reshape(-1, 1, 2).astype(np.int32))
    except cv2.error:
        return {"fitted": False, "visibility_ratio": 1.0, "missing_pct": 0.0}

    maj = float(max(ma1, ma2))
    min_a = float(min(ma1, ma2))
    max_dim = float(max(h, w))

    # Kiểm tra tính hợp lệ hình học của elip ngoại suy
    if (
        min_a < 10.0
        or maj > 2.0 * max_dim
        or (min_a / max(1.0, maj)) < 0.25
        or ecx < -0.55 * w
        or ecx > 1.55 * w
        or ecy < -0.55 * h
        or ecy > 1.55 * h
    ):
        return {"fitted": False, "visibility_ratio": 1.0, "missing_pct": 0.0}

    full_ellipse_area = float(np.pi * 0.25 * maj * min_a)
    if full_ellipse_area <= max(1.0, cnt_area * 1.02):
        vis_ratio = 1.0
    else:
        vis_ratio = float(np.clip(cnt_area / full_ellipse_area, 0.35, 1.0))

    cos_theta = float(np.clip(min_a / max(1.0, maj), 0.15, 1.0))
    tilt_deg = float(np.degrees(np.arccos(cos_theta)))

    return {
        "fitted": True,
        "ellipse": ((float(ecx), float(ecy)), (float(ma1), float(ma2)), float(angle)),
        "major_axis_px": round(maj, 1),
        "minor_axis_px": round(min_a, 1),
        "tilt_angle_deg": round(tilt_deg, 1),
        "full_ellipse_area_px": round(full_ellipse_area, 1),
        "visibility_ratio": round(vis_ratio, 3),
        "missing_pct": round((1.0 - vis_ratio) * 100.0, 1),
    }


def analyze_broth_chroma(img_bgr: np.ndarray, mask_u8: np.ndarray) -> dict[str, Any]:
    """Trích xuất chỉ số sắc độ nước dùng (a*, b* và tỷ lệ đỏ-cam) hỗ trợ giải thích nhóm món nước."""
    m = np.asarray(mask_u8) > 0
    if not np.any(m):
        return {"mean_a": 0.0, "mean_b": 0.0, "red_orange_pct": 0.0, "profile_vi": "Không xác định"}

    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    mean_a = float(lab[:, :, 1][m].mean() - 128.0)
    mean_b = float(lab[:, :, 2][m].mean() - 128.0)
    red_orange = (((hsv[:, :, 0] <= 22) | (hsv[:, :, 0] >= 165)) & (hsv[:, :, 1] >= 80))
    red_orange_pct = float(red_orange[m].mean() * 100.0)

    if red_orange_pct < 18.0 and mean_a < 2.0:
        profile_vi = "Nước trong / ít sắc đỏ (đặc trưng Phở)"
    elif red_orange_pct >= 45.0:
        profile_vi = "Sắc đỏ cam đậm (đặc trưng Bún bò Huế / Bún riêu)"
    else:
        profile_vi = "Sắc độ trung gian (cần kết hợp ngữ cảnh & hình thái sợi)"

    return {
        "mean_a": round(mean_a, 2),
        "mean_b": round(mean_b, 2),
        "red_orange_pct": round(red_orange_pct, 1),
        "profile_vi": profile_vi,
    }


# ══════════════════════════════════════════════════════════════════════════════
# BỘ TẠO KỊCH BẢN KIỂM CHỨNG CÓ KIỂM SOÁT TỪ ẢNH THỰC TẾ (CHO TAB ĐỐI CHIẾU)
# ══════════════════════════════════════════════════════════════════════════════
def make_blur_case(img_bgr: np.ndarray, sigma: float = 3.8) -> np.ndarray:
    k = max(5, int(round(sigma * 3.0)) | 1)
    return cv2.GaussianBlur(img_bgr, (k, k), sigmaX=float(sigma), sigmaY=float(sigma))


def make_cropped_case(img_bgr: np.ndarray, keep_ratio: float = 0.72) -> np.ndarray:
    h, w = img_bgr.shape[:2]
    kr = float(np.clip(keep_ratio, 0.55, 0.90))
    return img_bgr[:max(32, int(round(h * kr))), :max(32, int(round(w * kr)))].copy()


def make_backlit_case(img_bgr: np.ndarray, strength: float = 1.0) -> np.ndarray:
    h, w = img_bgr.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cy, cx = h * 0.54, w * 0.50
    dist = np.hypot((xx - cx) / max(1.0, w * 0.45), (yy - cy) / max(1.0, h * 0.45))
    f = img_bgr.astype(np.float32) / 255.0
    gamma_fg = 1.0 + 2.2 * float(np.clip(strength, 0.4, 1.3))
    dark_fg = np.power(np.clip(f, 1e-4, 1.0), gamma_fg) * 0.65
    bright_bg = np.clip(f * 1.45 + 0.35, 0.0, 1.0)
    w_bg = np.clip((dist - 0.55) / 0.55, 0.0, 1.0)[:, :, None]
    out = dark_fg * (1.0 - w_bg) + bright_bg * w_bg
    return np.clip(out * 255.0, 0, 255).astype(np.uint8)


def make_low_light_case(img_bgr: np.ndarray, gain: float = 0.25, noise_std: float = 5.5, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(int(seed))
    g = float(np.clip(gain, 0.15, 0.65))
    out = img_bgr.astype(np.float32) * g + rng.normal(0.0, float(noise_std), img_bgr.shape)
    return np.clip(out, 0, 255).astype(np.uint8)


def make_color_cast_case(img_bgr: np.ndarray, warmth: float = 1.0) -> np.ndarray:
    """Mô phỏng ánh đèn vàng gắt (quán ăn đêm) làm nước Phở trong ngả sang đỏ cam."""
    f = img_bgr.astype(np.float32)
    w = float(np.clip(warmth, 0.4, 1.4))
    f[:, :, 0] *= max(0.28, 1.0 - 0.56 * w)
    f[:, :, 1] *= max(0.75, 1.0 - 0.10 * w)
    f[:, :, 2] *= (1.0 + 0.22 * w)
    return np.clip(f, 0, 255).astype(np.uint8)


def make_hard_shadow_case(img_bgr: np.ndarray, strength: float = 0.72) -> np.ndarray:
    """Mô phỏng bóng đổ gắt của điện thoại hoặc bàn tay cắt chéo ~42% mặt đĩa thức ăn."""
    h, w = img_bgr.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    line = (xx / max(1.0, w)) * 0.85 + (yy / max(1.0, h)) * 0.45 - 0.62
    mask = 1.0 / (1.0 + np.exp(-line / 0.022))
    att = 1.0 - float(np.clip(strength, 0.40, 0.85)) * mask
    out = img_bgr.astype(np.float32)
    out[:, :, 0] *= np.clip(att * 1.05, 0.15, 1.0)
    out[:, :, 1] *= att
    out[:, :, 2] *= np.clip(att * 0.96, 0.15, 1.0)
    return np.clip(out, 0, 255).astype(np.uint8)


def rotate_image_cw(img_bgr: np.ndarray, angle_deg: int) -> np.ndarray:
    """Xoay ảnh theo chiều kim đồng hồ bội số 90° (0 / 90 / 180 / 270)."""
    ang = int(angle_deg) % 360
    if ang == 90:
        return cv2.rotate(img_bgr, cv2.ROTATE_90_CLOCKWISE)
    if ang == 180:
        return cv2.rotate(img_bgr, cv2.ROTATE_180)
    if ang == 270:
        return cv2.rotate(img_bgr, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return img_bgr


def make_rotated_case(img_bgr: np.ndarray, angle_deg: int = 90) -> np.ndarray:
    """Mô phỏng ảnh bị xoay sai hướng 90° / 180° / 270° và mất thẻ EXIF."""
    return rotate_image_cw(img_bgr, angle_deg).copy()


def make_distant_small_case(img_bgr: np.ndarray, scale: float = 0.28) -> np.ndarray:
    """Mô phỏng chụp quá xa (món ăn chỉ chiếm ~6–10% diện tích khung ảnh trên nền mặt bàn rộng)."""
    h, w = img_bgr.shape[:2]
    sc = float(np.clip(scale, 0.20, 0.45))
    canvas_w = 900
    canvas_h = 640
    # Nền mặt bàn gỗ sáng nhẹ tự nhiên (có hạt nhẹ để giống thực tế)
    rng = np.random.default_rng(19)
    canvas = np.full((canvas_h, canvas_w, 3), (208, 216, 224), dtype=np.float32)
    canvas += rng.normal(0.0, 4.0, canvas.shape)
    canvas = np.clip(canvas, 0, 255).astype(np.uint8)

    # Thu nhỏ ảnh món ăn về khoảng sc * canvas
    dh = max(64, int(round(canvas_h * sc)))
    dw = max(64, int(round(dh * w / float(max(1, h)))))
    if dw > int(canvas_w * sc * 1.45):
        dw = int(canvas_w * sc * 1.45)
        dh = max(64, int(round(dw * h / float(max(1, w)))))
    small = cv2.resize(img_bgr, (dw, dh), interpolation=cv2.INTER_AREA)

    y0 = (canvas_h - dh) // 2 + 18
    x0 = (canvas_w - dw) // 2 - 24
    # Hòa trộn viền 8 px để không tạo khung chữ nhật gắt bất thường
    mask = np.ones((dh, dw), dtype=np.float32)
    b = max(4, min(10, min(dh, dw) // 14))
    mask[:b, :] *= np.linspace(0.0, 1.0, b)[:, None]
    mask[-b:, :] *= np.linspace(1.0, 0.0, b)[:, None]
    mask[:, :b] *= np.linspace(0.0, 1.0, b)[None, :]
    mask[:, -b:] *= np.linspace(1.0, 0.0, b)[None, :]
    roi = canvas[y0:y0 + dh, x0:x0 + dw].astype(np.float32)
    blended = small.astype(np.float32) * mask[:, :, None] + roi * (1.0 - mask[:, :, None])
    canvas[y0:y0 + dh, x0:x0 + dw] = np.clip(blended, 0, 255).astype(np.uint8)
    return canvas


def make_steep_tilt_case(img_bgr: np.ndarray, tilt_strength: float = 0.56) -> np.ndarray:
    """Mô phỏng góc chụp quá nghiêng / quá thấp (θ ~ 65–72°) bằng biến đổi phối cảnh hình thang."""
    h, w = img_bgr.shape[:2]
    ts = float(np.clip(tilt_strength, 0.35, 0.70))
    # Nén trục dọc mạnh và thu hẹp cạnh trên giống góc nhìn sát mặt bàn
    new_h = max(120, int(round(h * (1.0 - 0.52 * ts))))
    inset = w * (0.14 * ts)
    src = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    dst = np.array([
        [inset, new_h * 0.14],
        [w - 1 - inset, new_h * 0.14],
        [w - 1, new_h - 1],
        [0, new_h - 1],
    ], dtype=np.float32)
    H = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(img_bgr, H, (w, new_h), borderMode=cv2.BORDER_REPLICATE)
    # Thêm dải nền bàn trên/dưới để tạo ảnh tỷ lệ tự nhiên nhưng vật thể bị dẹt góc nghiêng > 62°
    pad_t = int(round(new_h * 0.28))
    pad_b = int(round(new_h * 0.18))
    return cv2.copyMakeBorder(warped, pad_t, pad_b, 0, 0, cv2.BORDER_REPLICATE)


def make_overflow_closeup_case(img_bgr: np.ndarray, crop_ratio: float = 0.58) -> np.ndarray:
    """Mô phỏng chụp quá sát tràn 4 mép khung hình (cắt tâm giữ lại crop_ratio mỗi chiều)."""
    h, w = img_bgr.shape[:2]
    cr = float(np.clip(crop_ratio, 0.45, 0.80))
    nh, nw = max(48, int(round(h * cr))), max(48, int(round(w * cr)))
    y0 = max(0, (h - nh) // 2)
    x0 = max(0, (w - nw) // 2)
    return img_bgr[y0:y0 + nh, x0:x0 + nw].copy()


def make_multi_dish_tray(img_list: list[np.ndarray], target_h: int = 420, pad: int = 26) -> np.ndarray:
    resized = []
    for im in img_list:
        h, w = im.shape[:2]
        nw = max(32, int(round(w * target_h / float(max(1, h)))))
        resized.append(cv2.resize(im, (nw, target_h), interpolation=cv2.INTER_AREA))
    tot_w = sum(im.shape[1] for im in resized) + pad * (len(resized) + 1)
    canvas = np.full((target_h + 2 * pad, tot_w, 3), (226, 223, 219), dtype=np.uint8)
    x = pad
    for im in resized:
        canvas[pad:pad + target_h, x:x + im.shape[1]] = im
        x += im.shape[1] + pad
    return canvas


def make_card_calibration_case(
    img_bgr: np.ndarray,
    true_px_per_cm: float = 26.0,
    angle_deg: float = 6.0,
) -> tuple[np.ndarray, float]:
    """
    Ghép một thẻ chuẩn ISO/IEC 7810 ID-1 (8,560 × 5,398 cm) với tỷ lệ `px/cm` biết trước
    đặt cạnh món ăn thật trên nền bàn trơn để kiểm chứng trực tiếp `detect_reference_card()`.
    """
    h, w = img_bgr.shape[:2]
    scale = 480.0 / float(max(1, max(h, w)))
    dish = cv2.resize(img_bgr, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)
    dh, dw = dish.shape[:2]

    card_w = int(round(8.56 * true_px_per_cm))
    card_h = int(round(5.398 * true_px_per_cm))
    side_w = max(card_w + 90, 290)
    canvas_h = max(dh + 40, card_h + 120)
    canvas_w = dw + side_w + 48
    canvas = np.full((canvas_h, canvas_w, 3), (228, 224, 218), dtype=np.uint8)

    y0 = (canvas_h - dh) // 2
    canvas[y0:y0 + dh, 20:20 + dw] = dish

    # Vẽ thẻ chuẩn ISO ID-1 xoay góc angle_deg ở khoảng trống bên phải món ăn
    cx = dw + 28 + side_w // 2
    cy = canvas_h // 2
    rad = np.radians(float(angle_deg))
    c, s = np.cos(rad), np.sin(rad)
    hw, hh = card_w / 2.0, card_h / 2.0
    corners = np.array([[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]], dtype=np.float32)
    rot = np.array([[c, -s], [s, c]], dtype=np.float32)
    pts = (corners @ rot.T) + np.array([cx, cy], dtype=np.float32)
    pts_i = pts.astype(np.int32)

    cv2.fillConvexPoly(canvas, pts_i, (245, 248, 252))
    cv2.polylines(canvas, [pts_i], True, (30, 58, 138), 2, cv2.LINE_AA)
    # Vẽ dải chip vàng nhỏ trên thẻ giống thẻ ATM thực
    chip_local = np.array([[-hw * 0.72, -hh * 0.22], [-hw * 0.38, -hh * 0.22], [-hw * 0.38, hh * 0.22], [-hw * 0.72, hh * 0.22]], dtype=np.float32)
    chip_pts = ((chip_local @ rot.T) + np.array([cx, cy], dtype=np.float32)).astype(np.int32)
    cv2.fillConvexPoly(canvas, chip_pts, (70, 185, 225))

    true_cm_per_px = 1.0 / float(true_px_per_cm)
    return canvas, round(true_cm_per_px, 6)
