"""
Stage 6: Đối chiếu Định lượng Xử lý ảnh Cổ điển vs Deep Learning (YOLOv8) & Ước lượng Thể tích / Dinh dưỡng.
Tái sử dụng trực tiếp FoodSegmenter & CalorieCalculator đang chạy trong bộ nhớ của ứng dụng chính.
"""
from __future__ import annotations

from typing import Any
import cv2
import numpy as np

from volume import VolumeEstimator, estimate_monocular_depth_map

IDEAL_CIRCLE_GB = 4.0 / np.pi
_SHARED_VOLUME_ESTIMATOR = VolumeEstimator()


def estimate_volume_and_nutrition(
    mask: np.ndarray,
    dish_info: dict[str, Any],
    cm_per_px: float = 0.0,
    dish_diameter_cm: float = 20.0,
    depth_factor: float = 1.0,
    depth_map: np.ndarray | None = None,
    box: tuple[float, float, float, float] | None = None,
    img_bgr: np.ndarray | None = None,
) -> dict[str, Any]:
    """
    Dùng chung VolumeEstimator của luồng AI chính (Báo cáo Mục 2.7.2–2.7.3:
    bản đồ độ nổi 3 tín hiệu Z(x,y), bù góc nghiêng Elip θ, mode area/count và chặn an toàn [0.35W₀, 2.50W₀])
    để số liệu Tab Xử lý ảnh đồng bộ 100% với Tab Nhận diện & Tính Calo.
    """
    m_u8 = (np.asarray(mask) > 0).astype(np.uint8)
    if m_u8.sum() == 0:
        return {
            "dish_key": dish_info["key"],
            "dish_name_vi": dish_info["name_vi"],
            "cnt_area_px": 0.0,
            "bbox_area_px": 0.0,
            "area_ratio": 0.0,
            "g_b": round(IDEAL_CIRCLE_GB, 4),
            "shape_mod": 1.0,
            "tilt_angle_deg": 0.0,
            "mean_relief": 0.72,
            "L_ppx": 0.0,
            "L_ppy": 0.0,
            "effective_height_cm": 0.0,
            "surface_area_cm2": 0.0,
            "volume_cm3": 0.0,
            "weight_g": 0.0,
            "calories_kcal": 0.0,
            "protein_g": 0.0,
            "carbs_g": 0.0,
            "fat_g": 0.0,
            "clamped": False,
            "calib_mode": "Không có mặt nạ",
        }

    if depth_map is None and img_bgr is not None:
        depth_map, _ = estimate_monocular_depth_map(img_bgr, masks=[m_u8])

    vol = _SHARED_VOLUME_ESTIMATOR.estimate(
        m_u8,
        dish_info,
        cm_per_px=cm_per_px,
        size_factor=1.0,
        units=1.0,
        dish_diameter_cm=dish_diameter_cm,
        depth_factor=depth_factor,
        box=box,
        depth_map=depth_map,
    )
    weight_g = float(vol["weight_g"])
    factor = weight_g / 100.0
    return {
        "dish_key": dish_info["key"],
        "dish_name_vi": dish_info["name_vi"],
        "cnt_area_px": round(float(vol["cnt_area"]), 1),
        "bbox_area_px": round(float(vol["bbox_area"]), 1),
        "area_ratio": round(float(vol["area_ratio"]), 4),
        "g_b": round(float(vol["g_b"]), 4),
        "shape_mod": round(float(vol["shape_mod"]), 4),
        "tilt_angle_deg": round(float(vol["tilt_angle_deg"]), 1),
        "mean_relief": round(float(vol["mean_relief"]), 3),
        "L_ppx": round(float(vol["L_ppx"]), 5),
        "L_ppy": round(float(vol["L_ppy"]), 5),
        "effective_height_cm": round(float(vol["effective_height_cm"]), 2),
        "surface_area_cm2": round(float(vol["surface_area_cm2"]), 2),
        "volume_cm3": round(float(vol["volume_cm3"]), 1),
        "weight_g": round(weight_g, 1),
        "calories_kcal": round(float(dish_info["kcal_100g"]) * factor, 1),
        "protein_g": round(float(dish_info["protein_100g"]) * factor, 1),
        "carbs_g": round(float(dish_info["carbs_100g"]) * factor, 1),
        "fat_g": round(float(dish_info["fat_100g"]) * factor, 1),
        "clamped": bool(vol["clamped"]),
        "calib_mode": str(vol["method"]),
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
    conf: float = 0.20,
    precomputed: tuple[list[dict[str, Any]], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    h, w = img_bgr.shape[:2]
    if precomputed is not None:
        detections, timing_info = precomputed
        elapsed_ms = float(timing_info.get("total_ms", 0.0))
    else:
        _, detections = segmenter.predict(
            img_bgr,
            conf_threshold=conf,
            context_weight=0.35,
            group_dishes=True,
            scene_mode="auto",
            apply_clahe="auto",
        )
        elapsed_ms = float(segmenter.last_timing_ms.get("total_ms", 0.0))

    union_mask = np.zeros((h, w), dtype=np.uint8)
    primary_box = None
    for d in detections:
        m = np.asarray(d["mask"])
        if m.shape[:2] != (h, w):
            m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
        union_mask = np.maximum(union_mask, (m > 0).astype(np.uint8))

    top3: list[dict[str, Any]] = []
    if detections:
        sorted_dets = sorted(detections, key=lambda x: -float(x.get("confidence", 0.0)))
        primary_box = sorted_dets[0].get("box")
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
        cnts, _ = cv2.findContours(union_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(overlay, cnts, -1, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.drawContours(overlay, cnts, -1, (129, 185, 16), 2, cv2.LINE_AA)

    return {
        "available": True,
        "mask": union_mask,
        "primary_box": primary_box,
        "overlay_bgr": overlay,
        "region_count": len(detections),
        "coverage_pct": round(float(union_mask.sum()) / float(max(1, h * w)) * 100.0, 2),
        "top3": top3,
        "elapsed_ms": round(elapsed_ms, 1),
    }

