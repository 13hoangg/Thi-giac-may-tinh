"""
Stage 6: Đối chiếu Định lượng Xử lý ảnh Cổ điển vs Deep Learning (YOLOv8) & Ước lượng Thể tích / Dinh dưỡng.
Tái sử dụng trực tiếp FoodSegmenter & CalorieCalculator đang chạy trong bộ nhớ của ứng dụng chính.
"""
from __future__ import annotations

from typing import Any
import cv2
import numpy as np

IDEAL_CIRCLE_GB = 4.0 / np.pi


def estimate_volume_and_nutrition(
    mask: np.ndarray,
    dish_info: dict[str, Any],
    cm_per_px: float = 0.0,
    dish_diameter_cm: float = 19.0,
    depth_factor: float = 1.0,
) -> dict[str, Any]:
    m_u8 = (mask > 0).astype(np.uint8)
    cnts, _ = cv2.findContours(m_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnt_area = float(sum(cv2.contourArea(c) for c in cnts)) if cnts else 0.0

    ys, xs = np.where(m_u8 > 0)
    if len(xs) > 0:
        bbox_x = float(max(1, int(xs.max()) - int(xs.min()) + 1))
        bbox_y = float(max(1, int(ys.max()) - int(ys.min()) + 1))
    else:
        bbox_x = bbox_y = 1.0
    bbox_area = bbox_x * bbox_y
    area_ratio = cnt_area / max(1.0, bbox_area)
    aspect = max(bbox_x, bbox_y) / max(1.0, min(bbox_x, bbox_y))
    g_b = aspect / max(1e-4, area_ratio)

    unit_mass = float(dish_info["unit_mass_g"])
    density = float(dish_info["density_g_cm3"]) or 1.0
    base_h = float(dish_info["height_cm"]) * max(0.3, float(depth_factor))
    shape_mod = float(np.clip(np.sqrt(IDEAL_CIRCLE_GB / max(0.25, g_b)), 0.78, 1.22))
    h_eff = base_h * shape_mod

    if cm_per_px and cm_per_px > 0:
        L_ppx = L_ppy = float(cm_per_px)
        calib_mode = "Hiệu chuẩn cm/px"
    elif dish_diameter_cm and dish_diameter_cm > 0 and cnt_area > 0:
        L_ppx = float(dish_diameter_cm) / bbox_x
        L_ppy = float(dish_diameter_cm) / bbox_y
        calib_mode = f"Ø đĩa {dish_diameter_cm:g} cm"
    else:
        std_area = (unit_mass / density) / max(0.3, h_eff)
        eq_l = float(np.sqrt(std_area / max(1.0, cnt_area))) if cnt_area > 0 else 0.0
        L_ppx = L_ppy = eq_l
        calib_mode = "Khẩu phần chuẩn"

    surface_area_cm2 = cnt_area * L_ppx * L_ppy
    raw_volume = surface_area_cm2 * h_eff
    raw_weight = raw_volume * density

    lo, hi = unit_mass * 0.25, unit_mass * 2.8
    if cnt_area > 0:
        weight_g = float(np.clip(raw_weight, lo, hi))
        clamped = not (lo <= raw_weight <= hi)
    else:
        weight_g = 0.0
        clamped = False
    volume_cm3 = weight_g / density

    factor = weight_g / 100.0
    return {
        "dish_key": dish_info["key"],
        "dish_name_vi": dish_info["name_vi"],
        "cnt_area_px": round(cnt_area, 1),
        "bbox_area_px": round(bbox_area, 1),
        "area_ratio": round(area_ratio, 4),
        "g_b": round(float(g_b), 4),
        "shape_mod": round(shape_mod, 4),
        "L_ppx": round(float(L_ppx), 5),
        "L_ppy": round(float(L_ppy), 5),
        "effective_height_cm": round(float(h_eff), 2),
        "surface_area_cm2": round(float(surface_area_cm2), 2),
        "volume_cm3": round(float(volume_cm3), 1),
        "weight_g": round(float(weight_g), 1),
        "calories_kcal": round(float(dish_info["kcal_100g"]) * factor, 1),
        "protein_g": round(float(dish_info["protein_100g"]) * factor, 1),
        "carbs_g": round(float(dish_info["carbs_100g"]) * factor, 1),
        "fat_g": round(float(dish_info["fat_100g"]) * factor, 1),
        "clamped": clamped,
        "calib_mode": calib_mode,
    }


def compute_mask_comparison(cv_mask: np.ndarray, dl_mask: np.ndarray, img_bgr: np.ndarray) -> dict[str, Any]:
    m_cv = (cv_mask > 0)
    m_dl = (dl_mask > 0)

    tp = int(np.logical_and(m_cv, m_dl).sum())
    fp = int(np.logical_and(m_cv, ~m_dl).sum())
    fn = int(np.logical_and(~m_cv, m_dl).sum())
    union = tp + fp + fn

    iou = float(tp / union) if union > 0 else 0.0
    dice = float(2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0
    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0

    cv_area = int(m_cv.sum())
    dl_area = int(m_dl.sum())
    area_diff_pct = ((cv_area - dl_area) / float(max(1, dl_area))) * 100.0

    diff_vis = (img_bgr.astype(np.float32) * 0.42).astype(np.uint8)
    tp_mask = np.logical_and(m_cv, m_dl)
    fp_mask = np.logical_and(m_cv, ~m_dl)
    fn_mask = np.logical_and(~m_cv, m_dl)

    diff_vis[tp_mask] = (diff_vis[tp_mask] * 0.35 + np.array([70, 210, 85]) * 0.65).astype(np.uint8)
    diff_vis[fp_mask] = (diff_vis[fp_mask] * 0.35 + np.array([65, 65, 240]) * 0.65).astype(np.uint8)
    diff_vis[fn_mask] = (diff_vis[fn_mask] * 0.35 + np.array([245, 145, 50]) * 0.65).astype(np.uint8)

    cv2.rectangle(diff_vis, (10, 10), (355, 72), (15, 23, 42), -1)
    cv2.putText(diff_vis, "Green: Overlap (TP) | Red: CV Extra (FP)", (18, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (240, 245, 255), 1, cv2.LINE_AA)
    cv2.putText(diff_vis, f"Blue: DL Only (FN)  | IoU={iou*100:.1f}% Dice={dice*100:.1f}%", (18, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (125, 235, 195), 1, cv2.LINE_AA)

    return {
        "iou": round(iou * 100.0, 2),
        "dice": round(dice * 100.0, 2),
        "precision": round(precision * 100.0, 2),
        "recall": round(recall * 100.0, 2),
        "cv_pixels": cv_area,
        "dl_pixels": dl_area,
        "area_diff_pct": round(area_diff_pct, 1),
        "diff_vis_bgr": diff_vis,
    }


def build_dl_benchmark_from_segmenter(
    img_bgr: np.ndarray,
    segmenter: Any,
    calorie_calc: Any,
    conf: float = 0.22,
) -> dict[str, Any]:
    h, w = img_bgr.shape[:2]
    _, detections = segmenter.predict(
        img_bgr,
        conf_threshold=conf,
        context_weight=0.35,
        group_dishes=True,
        scene_mode="auto",
        apply_clahe=True,
    )
    elapsed_ms = float(segmenter.last_timing_ms.get("total_ms", 0.0))

    union_mask = np.zeros((h, w), dtype=np.uint8)
    for d in detections:
        m = np.asarray(d["mask"])
        if m.shape[:2] != (h, w):
            m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
        union_mask = np.maximum(union_mask, (m > 0).astype(np.uint8))

    top3: list[dict[str, Any]] = []
    if detections:
        sorted_dets = sorted(detections, key=lambda x: -float(x.get("confidence", 0.0)))
        for d in sorted_dets[:3]:
            info = calorie_calc.get_info(d["class_name"])
            top3.append({
                "class_name": info["name_vi"],
                "key": info["key"],
                "confidence": round(float(d["confidence"]) * 100.0, 1),
            })

    overlay = img_bgr.copy()
    fg = union_mask > 0
    if np.any(fg):
        overlay[fg] = (overlay[fg] * 0.55 + np.array([129, 185, 16]) * 0.45).astype(np.uint8)
        cnts, _ = cv2.findContours(union_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, cnts, -1, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.drawContours(overlay, cnts, -1, (129, 185, 16), 2, cv2.LINE_AA)

    return {
        "available": True,
        "mask": union_mask,
        "overlay_bgr": overlay,
        "region_count": len(detections),
        "coverage_pct": round(float(union_mask.sum()) / float(max(1, h * w)) * 100.0, 2),
        "top3": top3,
        "elapsed_ms": round(elapsed_ms, 1),
    }

