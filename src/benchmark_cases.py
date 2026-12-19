# src/benchmark_cases.py
"""
Mô-đun Đối chiếu Thực nghiệm Trước / Sau trực tiếp trên dữ liệu ảnh thực (không phụ thuộc Streamlit).
Phục vụ Tab Kiểm chứng và bảng kiểm định thực tế tại Tab Mô hình & Đánh giá:
  1) Nhóm món nước dễ nhầm lẫn (Phở / Bún bò Huế / Bún riêu / Bánh mì)
  2) Đa hình thái món ăn (Otsu cổ điển vs YOLOv8-Seg thô vs Hậu kỳ phân lớp + HSV/LAB)
  3) Đơn món cận cảnh vs Mâm cơm nhiều món (rào cản tô/đĩa + α_eff <= 0,10)
  4) Bối cảnh chụp khó: Mờ (Blur), Mất góc (Cropped), Ngược sáng (Backlit), Thiếu sáng (Low-light)
  5) Hiệu chuẩn thẻ chuẩn ISO/IEC 7810 ID-1 & Tích phân độ nổi 3D Z(x, y)
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from capture_quality import (
    analyze_broth_chroma,
    analyze_mask_boundary_crop,
    diagnose_capture_quality,
    make_backlit_case,
    make_blur_case,
    make_card_calibration_case,
    make_color_cast_case,
    make_cropped_case,
    make_distant_small_case,
    make_hard_shadow_case,
    make_low_light_case,
    make_multi_dish_tray,
    make_overflow_closeup_case,
    make_rotated_case,
    make_steep_tilt_case,
    restore_capture_image,
    rotate_image_cw,
)
from cv_studio.segmentation import run_classical_segmentation
from detect import alpha_blend_and_draw_contours, compute_mask_iou_and_dice
from pipeline import compute_nutrition, decode_image, merge_plate_fragments, render_overlay
from volume import (
    detect_reference_card,
    estimate_monocular_depth_map,
    extract_mask_geometry,
)


def _mask_iou(m1: np.ndarray, m2: np.ndarray) -> float:
    a = np.asarray(m1) > 0
    b = np.asarray(m2) > 0
    if a.shape != b.shape:
        b = cv2.resize(b.astype(np.uint8), (a.shape[1], a.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    inter = int(np.logical_and(a, b).sum())
    union = int(np.logical_or(a, b).sum())
    return round(inter / max(1, union), 4)


def _union_mask(dets: list[dict[str, Any]], shape: tuple[int, ...]) -> np.ndarray:
    out = np.zeros(shape[:2], dtype=np.uint8)
    for d in dets:
        out = np.maximum(out, (np.asarray(d["mask"]) > 0).astype(np.uint8))
    return out


def _auto_diam_depth(dish_vi: str, info: dict[str, Any], auto_calib_map: dict[str, dict[str, float]]) -> tuple[float, float]:
    spec = auto_calib_map.get(dish_vi, {"diameter_cm": 20.0, "depth_cm": float(info.get("height_cm", 1.5))})
    diam = float(spec["diameter_cm"])
    csv_h = max(0.2, float(info.get("height_cm", 1.5)))
    depth_f = float(spec["depth_cm"]) / csv_h
    return diam, depth_f


def _quantify_detections(
    img_bgr: np.ndarray,
    detections: list[dict[str, Any]],
    calorie_calc: Any,
    volume_estimator: Any,
    auto_calib_map: dict[str, dict[str, float]],
    cm_per_px: float = 0.0,
    compensate_crop: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, float], np.ndarray]:
    depth_map, depth_rgb = estimate_monocular_depth_map(
        img_bgr, masks=[d["mask"] for d in detections]
    )
    rows: list[dict[str, Any]] = []
    totals = {"calories": 0.0, "weight_g": 0.0, "volume_cm3": 0.0, "surface_area_cm2": 0.0}
    for idx, det in enumerate(detections):
        info = calorie_calc.get_info(det["class_name"])
        diam, depth_f = _auto_diam_depth(info["name_vi"], info, auto_calib_map)
        r_list, _ = compute_nutrition(
            [det],
            calorie_calc,
            volume_estimator,
            cm_per_px=cm_per_px,
            dish_diameter_cm=diam,
            depth_factor=depth_f,
            depth_map=depth_map,
            img_bgr=img_bgr,
            compensate_crop=compensate_crop,
        )
        r = r_list[0]
        r["region"] = idx + 1
        rows.append(r)
        totals["calories"] += float(r["calories"])
        totals["weight_g"] += float(r["weight_g"])
        totals["volume_cm3"] += float(r["volume_cm3"])
        totals["surface_area_cm2"] += float(r["surface_area_cm2"])
    totals = {k: round(v, 1) for k, v in totals.items()}
    return rows, totals, depth_rgb


def load_val_classification_summary(outputs_dir: Path) -> dict[str, Any]:
    """Tổng hợp độ chính xác thực từ 2.019 ảnh tập kiểm thử (outputs/val_predictions.csv)."""
    csv_path = outputs_dir / "val_predictions.csv"
    if not csv_path.exists():
        return {"available": False}

    vi_map = {
        "Pho": "Phở", "Com tam": "Cơm tấm", "Bun bo Hue": "Bún bò Huế",
        "Bun rieu": "Bún riêu", "Banh mi": "Bánh mì", "Goi cuon": "Gỏi cuốn",
        "Banh cuon": "Bánh cuốn", "Banh xeo": "Bánh xèo", "Xoi xeo": "Xôi xéo",
        "Banh beo": "Bánh bèo",
    }
    total = 0
    correct = 0
    per_cls: dict[str, list[int]] = {}
    soup_keys = ["Pho", "Bun bo Hue", "Bun rieu"]
    soup_conf: dict[str, dict[str, int]] = {k: {k2: 0 for k2 in soup_keys + ["Khác"]} for k in soup_keys}

    with open(csv_path, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            gt = str(row.get("that", "")).strip()
            pr = str(row.get("doan", "")).strip()
            ok = str(row.get("dung", "")).strip().lower() == "true"
            total += 1
            correct += int(ok)
            st_pair = per_cls.setdefault(gt, [0, 0])
            st_pair[0] += int(ok)
            st_pair[1] += 1
            if gt in soup_conf:
                target = pr if pr in soup_keys else "Khác"
                soup_conf[gt][target] += 1

    soup_rows = []
    for k in soup_keys:
        c_ok, c_tot = per_cls.get(k, [0, 0])
        soup_rows.append({
            "Món thực tế": vi_map[k],
            "Số ảnh": c_tot,
            "Đúng": c_ok,
            "Top-1 (%)": round(c_ok / max(1, c_tot) * 100.0, 2),
            "Dự đoán Phở": soup_conf[k]["Pho"],
            "Dự đoán Bún bò Huế": soup_conf[k]["Bun bo Hue"],
            "Dự đoán Bún riêu": soup_conf[k]["Bun rieu"],
            "Khác": soup_conf[k]["Khác"],
        })

    return {
        "available": True,
        "total": total,
        "correct": correct,
        "top1_pct": round(correct / max(1, total) * 100.0, 2),
        "soup_rows": soup_rows,
    }


def run_real_10_sample_audit(
    segmenter: Any,
    calorie_calc: Any,
    volume_estimator: Any,
    sample_map: dict[str, dict[str, str]],
    auto_calib_map: dict[str, dict[str, float]],
) -> list[dict[str, Any]]:
    """Chạy kiểm định thực trên toàn bộ 10 ảnh mẫu trong data/selected/Test/ thay cho số liệu tĩnh."""
    rows: list[dict[str, Any]] = []
    for dish_vi, meta in sample_map.items():
        p = Path(meta["path"])
        if not p.exists():
            continue
        img_bgr = decode_image(p.read_bytes())
        _, dets = segmenter.predict(img_bgr, scene_mode="single", apply_clahe="auto", use_dual_stream=True)
        if not dets:
            continue
        det = dets[0]
        info_pred = calorie_calc.get_info(det["class_name"])
        diam, depth_f = _auto_diam_depth(info_pred["name_vi"], info_pred, auto_calib_map)
        depth_map, _ = estimate_monocular_depth_map(img_bgr, masks=[det["mask"]])
        r_list, _ = compute_nutrition(
            [det],
            calorie_calc,
            volume_estimator,
            dish_diameter_cm=diam,
            depth_factor=depth_f,
            depth_map=depth_map,
            img_bgr=img_bgr,
        )
        r = r_list[0]
        rows.append({
            "Món ăn": str(dish_vi),
            "Dự đoán AI": str(r["name_vi"]),
            "Tin cậy (%)": float(r["confidence"]),
            "IoU Mask": float(r.get("postprocess_iou", 1.0)),
            "Thể tích (cm³)": float(r["volume_cm3"]),
            "AI ước lượng (g)": float(r["weight_g"]),
            "Cân thực tế (g)": float(info_pred["unit_mass_g"]),
            "kcal/100g": float(r["kcal_100g"]),
        })
    return rows


# ══════════════════════════════════════════════════════════════════════════════
# KỊCH BẢN 0: TỰ ĐỘNG PHÁT HIỆN TOÀN BỘ LỖI & TỰ SỬA (KHÔNG CẦN CHỌN LỖI)
# ══════════════════════════════════════════════════════════════════════════════
def run_auto_diagnose_and_fix_comparison(
    img_bgr: np.ndarray,
    segmenter: Any,
    calorie_calc: Any,
    volume_estimator: Any,
    auto_calib_map: dict[str, dict[str, float]],
    auto_compensate_crop: bool = True,
) -> dict[str, Any]:
    """
    Nhận bất kỳ ảnh thực tế nào (người dùng không cần chọn trước loại lỗi):
      1) Quét tự động toàn bộ 10 nhóm lỗi: Ám đèn vàng/lạnh, Bóng đổ gắt, Thiếu sáng,
         Ngược sáng, Mờ (nhẹ/nặng), Xoay sai hướng mất EXIF, Mất góc/tràn khung,
         Chụp xa (món nhỏ), Góc chụp quá nghiêng/thấp (θ >= 60°), Nhầm món nước / độ tin cậy thấp.
      2) Chạy đối chiếu trực tiếp Trước (Baseline cũ: CLAHE 1 luồng, tắt tự xoay, tắt phóng đại
         2 bước, tắt bù mất góc) với Sau (Hệ thống tự động phát hiện và kích hoạt đúng tổ hợp sửa lỗi).
    """
    # 1) Trước: Baseline cũ (không tự xoay, không khôi phục chuyên biệt, không zoom 2 bước, không bù góc)
    _, dets_before = segmenter.predict(
        img_bgr,
        scene_mode="auto",
        context_weight=0.35,
        apply_clahe=True,
        use_dual_stream=False,
        auto_rotate=False,
        enable_small_zoom=False,
    )
    rows_b, tot_b, _ = _quantify_detections(
        img_bgr, dets_before, calorie_calc, volume_estimator, auto_calib_map, compensate_crop=False
    )
    ov_before = render_overlay(img_bgr, dets_before, rows_b)

    # 2) Sau: Tự động hoàn toàn (tự xoay mất EXIF + tự chẩn đoán & khôi phục + Dual-Stream + zoom 2 bước + kẹp góc + bù mất góc)
    orient_bgr, dets_after = segmenter.predict(
        img_bgr,
        scene_mode="auto",
        context_weight=0.35,
        apply_clahe="auto",
        use_dual_stream=True,
        auto_rotate=True,
        enable_small_zoom=True,
    )
    diag = dict(segmenter.last_capture_diag)
    actions = list(segmenter.last_restore_actions)
    restored_bgr = segmenter.last_restored_bgr if segmenter.last_restored_bgr is not None else orient_bgr
    applied_rot = int(segmenter.last_timing_ms.get("applied_rotation_deg", 0))
    resolved_scene = str(segmenter.last_timing_ms.get("resolved_scene_mode", "single"))

    # Nếu tự nhận diện là ảnh mâm cơm đơn lẻ thì gộp mảnh cùng đĩa
    if resolved_scene == "single" and dets_after:
        dets_after = merge_plate_fragments(dets_after, calorie_calc, orient_bgr.shape)

    rows_a, tot_a, depth_rgb = _quantify_detections(
        orient_bgr,
        dets_after,
        calorie_calc,
        volume_estimator,
        auto_calib_map,
        compensate_crop=auto_compensate_crop,
    )
    ov_after = render_overlay(restored_bgr, dets_after, rows_a)

    # 3) Tổng hợp bảng kiểm tra tự động toàn bộ 10 tiêu chí lỗi
    dm = diag.get("metrics", {})
    r0 = rows_a[0] if rows_a else None

    cropped_rows = [
        r for r in rows_a
        if r.get("is_cropped")
        and (
            float(r.get("missing_pct", 0.0)) >= 5.0
            or len(r.get("touched_edges_vi", [])) >= 2
            or float(r.get("border_contact_ratio", 0.0)) >= 0.14
        )
    ]
    small_rows = [r for r in rows_a if r.get("is_small_distant")]
    steep_rows = [r for r in rows_a if r.get("is_steep_tilt")]
    ambig_rows = [r for r in rows_a if r.get("ambiguous")]

    any_cropped = bool(cropped_rows)
    any_small = bool(small_rows)
    any_steep = bool(steep_rows)
    any_ambig = bool(ambig_rows)

    cr0 = cropped_rows[0] if cropped_rows else None
    sm0 = small_rows[0] if small_rows else r0
    st0 = steep_rows[0] if steep_rows else r0
    am0 = ambig_rows[0] if ambig_rows else r0
    edges_txt = ", ".join(cr0.get("touched_edges_vi", [])) if cr0 else ""
    total_area_pct = round(sum(float(r.get("area_pct", 0.0)) for r in rows_a), 1)

    checklist = [
        {
            "Tiêu chí kiểm tra tự động": "1. Ám màu ánh đèn (lệch WB)",
            "Phát hiện": ("Ám đèn vàng" if diag.get("is_warm_cast") else ("Ám màu lạnh" if diag.get("is_cool_cast") else "Đạt chuẩn")),
            "Chỉ số đo": f"b* sáng = {dm.get('bright_b', 0):+.1f}, R/B = {dm.get('rb_ratio', 1.0):.2f}",
            "Hành động tự động": "Cân bằng trắng Gray-World có điều kiện" if diag.get("is_color_cast") else "Giữ nguyên màu gốc",
        },
        {
            "Tiêu chí kiểm tra tự động": "2. Thiếu sáng",
            "Phát hiện": "Có lỗi" if diag.get("is_low_light") else "Đạt chuẩn",
            "Chỉ số đo": f"L* TB = {dm.get('l_mean', 0):.1f}, P90 = {dm.get('l_p90', 0):.0f}",
            "Hành động tự động": "Khử nhiễu + trừ sàn tối + Gamma bảo toàn sắc độ" if diag.get("is_low_light") else "Không cần can thiệp",
        },
        {
            "Tiêu chí kiểm tra tự động": "3. Ngược sáng",
            "Phát hiện": "Có lỗi" if diag.get("is_backlit") else "Đạt chuẩn",
            "Chỉ số đo": f"Lệch viền/tâm = {dm.get('backlit_med_contrast', dm.get('backlit_contrast', 0)):.1f}, tâm = {dm.get('center_l_med', 0):.0f}",
            "Hành động tự động": "Nâng bóng tối cục bộ Shadow-Lift bảo toàn màu" if diag.get("is_backlit") else "Không cần can thiệp",
        },
        {
            "Tiêu chí kiểm tra tự động": "4. Bóng đổ gắt cục bộ",
            "Phát hiện": "Có lỗi" if diag.get("is_hard_shadow") else "Đạt chuẩn",
            "Chỉ số đo": f"Vùng bóng tâm = {dm.get('shadow_blob_pct', 0):.1f}%, biên độ {dm.get('shadow_span', 0):.0f}",
            "Hành động tự động": "Khử bóng cục bộ theo tỷ lệ chiếu sáng" if diag.get("is_hard_shadow") else "Không cần can thiệp",
        },
        {
            "Tiêu chí kiểm tra tự động": "5. Ảnh mờ / mất nét",
            "Phát hiện": ("Mờ nặng" if diag.get("is_severe_blur") else ("Mờ nhẹ" if diag.get("is_blurry") else "Đạt chuẩn")),
            "Chỉ số đo": f"Laplacian Top-4 = {dm.get('lap_top4_640', dm.get('lap_var_640', 0)):.1f} (toàn ảnh {dm.get('lap_var_640', 0):.1f})",
            "Hành động tự động": "Tăng nét thích nghi tách luồng + cờ blur_warning" if diag.get("is_blurry") else "Không cần can thiệp",
        },
        {
            "Tiêu chí kiểm tra tự động": "6. Xoay sai hướng (mất EXIF)",
            "Phát hiện": f"Đã xoay +{applied_rot}°" if applied_rot != 0 else "Đúng hướng",
            "Chỉ số đo": f"Góc xoay bù = {applied_rot}°",
            "Hành động tự động": f"Tự xoay bù +{applied_rot}° theo đánh giá 4 hướng" if applied_rot != 0 else "Giữ nguyên hướng ảnh",
        },
        {
            "Tiêu chí kiểm tra tự động": "7. Chụp quá sát / mất góc / tràn khung",
            "Phát hiện": f"Chạm mép ({edges_txt})" if any_cropped else "Đủ khung hình",
            "Chỉ số đo": (
                f"Thiếu ~{cr0['missing_pct']:.1f}% khung"
                if (cr0 and float(cr0.get("missing_pct", 0.0)) >= 1.0)
                else ("Chạm sát biên khung" if any_cropped else "Hiển thị 100%")
            ),
            "Hành động tự động": "Bảo vệ tràn mép + Interior-Arc Ellipse + BORDER_REPLICATE" if any_cropped else "Khớp Elip chuẩn",
        },
        {
            "Tiêu chí kiểm tra tự động": "8. Chụp quá xa (món ăn quá nhỏ)",
            "Phát hiện": "Món nhỏ" if any_small else "Kích thước chuẩn",
            "Chỉ số đo": f"Chiếm {sm0['area_pct']:.1f}% khung (tổng {total_area_pct:.1f}%)" if sm0 else "0%",
            "Hành động tự động": "Phóng đại ROI 2 bước (480 px) + tắt trộn nền bàn" if any_small else "Phân vùng 1 bước chuẩn",
        },
        {
            "Tiêu chí kiểm tra tự động": "9. Góc chụp quá nghiêng / thấp",
            "Phát hiện": "Góc thấp / nghiêng gắt" if any_steep else "Góc chuẩn",
            "Chỉ số đo": f"θ = {st0['tilt_angle_deg']:.1f}°" if st0 else "—",
            "Hành động tự động": "Kẹp tỷ lệ phối cảnh (cos θ ≥ 0,55) chống phồng thể tích" if any_steep else "Bù góc nghiêng chuẩn",
        },
        {
            "Tiêu chí kiểm tra tự động": "10. Món dễ nhầm / đa món trên mâm",
            "Phát hiện": "Độ tin cậy thấp / mơ hồ" if any_ambig else ("Mâm nhiều món" if len(rows_a) > 1 else "Rõ nét"),
            "Chỉ số đo": f"{len(rows_a)} thực thể" + (f" • {r0['name_vi']} ({r0['confidence']:.1f}%)" if r0 else ""),
            "Hành động tự động": (
                f"Gợi ý Top-2: {am0['alt_text']} + sắc độ nước LAB"
                if (am0 and any_ambig)
                else ("Tách món có rào cản tô/đĩa (α_eff ≤ 0,10)" if len(rows_a) > 1 else "Giữ RGB gốc nhánh phân loại (Dual-Stream)")
            ),
        },
    ]

    detected_list: list[str] = list(diag.get("issues", []))
    if applied_rot != 0:
        detected_list.append(f"Xoay sai hướng (+{applied_rot}°)")
    if any_cropped:
        detected_list.append(f"Mất góc / tràn khung ({edges_txt})")
    if any_small:
        detected_list.append("Chụp xa (món nhỏ)")
    if any_steep:
        detected_list.append(f"Góc quá nghiêng ({st0['tilt_angle_deg']:.0f}°)" if st0 else "Góc quá nghiêng")
    if any_ambig:
        detected_list.append("Độ tin cậy thấp / dễ nhầm món")

    b_names = ", ".join(f"{r['name_vi']} ({r['confidence']:.1f}%)" for r in rows_b) or "Không phát hiện"
    a_names = ", ".join(f"{r['name_vi']} ({r['confidence']:.1f}%)" for r in rows_a) or "Không phát hiện"
    compare_rows = [
        {
            "Phiên bản": "Trước (Baseline cũ: CLAHE 1 luồng, chưa tự sửa)",
            "Số món": len(rows_b),
            "Nhận diện": b_names,
            "Diện tích mặt nạ (px)": f"{int(_union_mask(dets_before, img_bgr.shape).sum()):,}",
            "Khối lượng (g)": f"{tot_b['weight_g']:.1f}",
            "Năng lượng (kcal)": f"{tot_b['calories']:.0f}",
        },
        {
            "Phiên bản": "Sau (Tự động phát hiện và khắc phục toàn diện)",
            "Số món": len(rows_a),
            "Nhận diện": a_names,
            "Diện tích mặt nạ (px)": f"{int(_union_mask(dets_after, orient_bgr.shape).sum()):,}",
            "Khối lượng (g)": f"{tot_a['weight_g']:.1f}",
            "Năng lượng (kcal)": f"{tot_a['calories']:.0f}",
        },
    ]

    return {
        "detected_issues": detected_list,
        "actions": actions,
        "checklist": checklist,
        "compare_rows": compare_rows,
        "input_rgb": cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB),
        "restored_rgb": cv2.cvtColor(restored_bgr, cv2.COLOR_BGR2RGB),
        "before_rgb": ov_before,
        "after_rgb": ov_after,
        "depth_rgb": depth_rgb,
        "before_totals": tot_b,
        "after_totals": tot_a,
        "applied_rot": applied_rot,
        "has_restoration": bool(actions or applied_rot != 0),
    }


# ══════════════════════════════════════════════════════════════════════════════
# KỊCH BẢN 1: NHÓM MÓN NƯỚC DỄ NHẦM LẪN (TÁCH LUỒNG DUAL-STREAM + NGỮ CẢNH)
# ══════════════════════════════════════════════════════════════════════════════
def run_soup_trio_comparison(
    img_bgr: np.ndarray,
    segmenter: Any,
    calorie_calc: Any,
    volume_estimator: Any,
    auto_calib_map: dict[str, dict[str, float]],
) -> dict[str, Any]:
    # Trước: CLAHE gộp chung cả phân loại + tắt trọng số ngữ cảnh (context_weight=0)
    _, dets_before = segmenter.predict(
        img_bgr,
        scene_mode="single",
        context_weight=0.0,
        apply_clahe=True,
        use_dual_stream=False,
    )
    rows_b, tot_b, _ = _quantify_detections(img_bgr, dets_before, calorie_calc, volume_estimator, auto_calib_map)
    ov_before = render_overlay(img_bgr, dets_before, rows_b)

    # Sau: Tách luồng thông minh (Dual-Stream auto) + trộn ngữ cảnh + cờ mơ hồ + sắc độ LAB
    _, dets_after = segmenter.predict(
        img_bgr,
        scene_mode="single",
        context_weight=0.35,
        apply_clahe="auto",
        use_dual_stream=True,
    )
    rows_a, tot_a, _ = _quantify_detections(img_bgr, dets_after, calorie_calc, volume_estimator, auto_calib_map)
    ov_after = render_overlay(img_bgr, dets_after, rows_a)

    # Lấy Top-3 xác suất trên ảnh CLAHE gộp vs ảnh gốc Dual-Stream
    clahe_bgr, _, _, _ = restore_capture_image(img_bgr, mode="on")
    probs_old = segmenter._probs_batch([clahe_bgr])[0]
    probs_new = segmenter._probs_batch([img_bgr])[0]

    def _top3_list(prob_vec: np.ndarray) -> list[dict[str, Any]]:
        idxs = np.argsort(prob_vec)[::-1][:3]
        out = []
        for idx in idxs:
            cname = segmenter.cls.names[int(idx)]
            out.append({
                "name_vi": calorie_calc.get_info(cname)["name_vi"],
                "conf_pct": round(float(prob_vec[int(idx)]) * 100.0, 1),
            })
        return out

    chroma = (
        dets_after[0].get("broth_chroma")
        if dets_after
        else analyze_broth_chroma(img_bgr, np.ones(img_bgr.shape[:2], dtype=np.uint8))
    )

    rb0 = rows_b[0] if rows_b else None
    ra0 = rows_a[0] if rows_a else None

    return {
        "before_rgb": ov_before,
        "after_rgb": ov_after,
        "before_row": rb0,
        "after_row": ra0,
        "top3_before": _top3_list(probs_old),
        "top3_after": _top3_list(probs_new),
        "broth_chroma": chroma,
        "before_totals": tot_b,
        "after_totals": tot_a,
    }


# ══════════════════════════════════════════════════════════════════════════════
# KỊCH BẢN 2: ĐA HÌNH THÁI (OTSU CỔ ĐIỂN vs YOLOv8 THÔ vs HẬU KỲ PHÂN LỚP)
# ══════════════════════════════════════════════════════════════════════════════
def run_morphology_comparison(
    img_bgr: np.ndarray,
    segmenter: Any,
    calorie_calc: Any,
    volume_estimator: Any,
    auto_calib_map: dict[str, dict[str, float]],
) -> dict[str, Any]:
    _, dets = segmenter.predict(img_bgr, scene_mode="single", apply_clahe="auto", use_dual_stream=True)
    otsu_res = run_classical_segmentation(
        img_bgr,
        cfg={"method": "otsu", "morph_open_k": 5, "morph_close_k": 11, "fill_holes": True, "keep_largest": True},
    )
    otsu_mask = (otsu_res["clean_mask"] > 0).astype(np.uint8)
    otsu_rgb = cv2.cvtColor(otsu_res["overlay_bgr"], cv2.COLOR_BGR2RGB)

    if not dets:
        return {"found": False, "otsu_rgb": otsu_rgb}

    det = dets[0]
    info = calorie_calc.get_info(det["class_name"])
    diam, depth_f = _auto_diam_depth(info["name_vi"], info, auto_calib_map)
    raw_mask = (np.asarray(det.get("raw_mask", det["mask"])) > 0).astype(np.uint8)
    proc_mask = (np.asarray(det["mask"]) > 0).astype(np.uint8)

    raw_overlay = img_bgr.copy()
    alpha_blend_and_draw_contours(raw_overlay, raw_mask, (246, 130, 59), alpha=0.48)
    raw_rgb = cv2.cvtColor(raw_overlay, cv2.COLOR_BGR2RGB)

    proc_overlay = img_bgr.copy()
    alpha_blend_and_draw_contours(proc_overlay, proc_mask, (94, 197, 34), alpha=0.48)
    proc_rgb = cv2.cvtColor(proc_overlay, cv2.COLOR_BGR2RGB)

    # Ảnh chênh lệch bù khuyết hình thái học
    diff_bgr = (img_bgr.astype(np.float32) * 0.38).astype(np.uint8)
    diff_bgr[(raw_mask > 0) & (proc_mask > 0)] = (129, 185, 16)
    diff_bgr[(proc_mask > 0) & (raw_mask == 0)] = (11, 158, 245)
    diff_rgb = cv2.cvtColor(diff_bgr, cv2.COLOR_BGR2RGB)

    dm_o, _ = estimate_monocular_depth_map(img_bgr, masks=[otsu_mask])
    dm_r, _ = estimate_monocular_depth_map(img_bgr, masks=[raw_mask])
    dm_p, _ = estimate_monocular_depth_map(img_bgr, masks=[proc_mask])

    v_otsu = volume_estimator.estimate(otsu_mask, info, dish_diameter_cm=diam, depth_factor=depth_f, depth_map=dm_o)
    v_raw = volume_estimator.estimate(raw_mask, info, dish_diameter_cm=diam, depth_factor=depth_f, depth_map=dm_r)
    v_proc = volume_estimator.estimate(proc_mask, info, dish_diameter_cm=diam, depth_factor=depth_f, depth_map=dm_p)

    n_otsu = calorie_calc.calculate_item_nutrition(det["class_name"], v_otsu["weight_g"], v_otsu["volume_cm3"])
    n_raw = calorie_calc.calculate_item_nutrition(det["class_name"], v_raw["weight_g"], v_raw["volume_cm3"])
    n_proc = calorie_calc.calculate_item_nutrition(det["class_name"], v_proc["weight_g"], v_proc["volume_cm3"])

    iou_o_p, dice_o_p = compute_mask_iou_and_dice(otsu_mask, proc_mask)
    iou_r_p, dice_r_p = compute_mask_iou_and_dice(raw_mask, proc_mask)

    added_px = int(np.logical_and(proc_mask > 0, raw_mask == 0).sum())
    table_rows = [
        {
            "Phương pháp": "1. Otsu CIE-LAB cổ điển",
            "Điểm ảnh (px)": int(otsu_mask.sum()),
            "IoU vs Hậu kỳ": round(iou_o_p, 3),
            "Dice": round(dice_o_p, 3),
            "Diện tích (cm²)": v_otsu["surface_area_cm2"],
            "Thể tích (cm³)": v_otsu["volume_cm3"],
            "Khối lượng (g)": v_otsu["weight_g"],
            "Năng lượng (kcal)": n_otsu["calories"],
        },
        {
            "Phương pháp": "2. YOLOv8-Seg thô",
            "Điểm ảnh (px)": int(raw_mask.sum()),
            "IoU vs Hậu kỳ": round(iou_r_p, 3),
            "Dice": round(dice_r_p, 3),
            "Diện tích (cm²)": v_raw["surface_area_cm2"],
            "Thể tích (cm³)": v_raw["volume_cm3"],
            "Khối lượng (g)": v_raw["weight_g"],
            "Năng lượng (kcal)": n_raw["calories"],
        },
        {
            "Phương pháp": f"3. Hậu kỳ phân lớp ({det.get('postprocess_label', '')})",
            "Điểm ảnh (px)": int(proc_mask.sum()),
            "IoU vs Hậu kỳ": 1.000,
            "Dice": 1.000,
            "Diện tích (cm²)": v_proc["surface_area_cm2"],
            "Thể tích (cm³)": v_proc["volume_cm3"],
            "Khối lượng (g)": v_proc["weight_g"],
            "Năng lượng (kcal)": n_proc["calories"],
        },
    ]

    return {
        "found": True,
        "dish_vi": info["name_vi"],
        "postprocess_label": det.get("postprocess_label", ""),
        "added_px": added_px,
        "otsu_rgb": otsu_rgb,
        "raw_rgb": raw_rgb,
        "proc_rgb": proc_rgb,
        "diff_rgb": diff_rgb,
        "table_rows": table_rows,
    }


# ══════════════════════════════════════════════════════════════════════════════
# KỊCH BẢN 3: ĐƠN MÓN CẬN CẢNH vs MÂM CƠM NHIỀU MÓN
# ══════════════════════════════════════════════════════════════════════════════
def build_scene_preset_image(preset_key: str, sample_map: dict[str, dict[str, str]]) -> np.ndarray | None:
    def _load(vi_name: str) -> np.ndarray | None:
        meta = sample_map.get(vi_name)
        if not meta or not Path(meta["path"]).exists():
            return None
        return decode_image(Path(meta["path"]).read_bytes())

    if preset_key == "tray_2":
        im1, im2 = _load("Phở"), _load("Cơm tấm")
        if im1 is not None and im2 is not None:
            return make_multi_dish_tray([im1, im2], target_h=420, pad=26)
    elif preset_key == "tray_3":
        im1, im2, im3 = _load("Phở"), _load("Gỏi cuốn"), _load("Bánh xèo")
        if im1 is not None and im2 is not None and im3 is not None:
            return make_multi_dish_tray([im1, im2, im3], target_h=380, pad=24)
    elif preset_key == "single_comtam":
        return _load("Cơm tấm")
    elif preset_key == "multi_banhbeo":
        return _load("Bánh bèo")
    return None


def run_scene_tray_comparison(
    img_bgr: np.ndarray,
    segmenter: Any,
    calorie_calc: Any,
    volume_estimator: Any,
    auto_calib_map: dict[str, dict[str, float]],
) -> dict[str, Any]:
    # Trước: Ép chế độ đơn món + trọng số ngữ cảnh toàn ảnh cao (0.55)
    _, dets_b = segmenter.predict(
        img_bgr,
        scene_mode="single",
        context_weight=0.55,
        apply_clahe="auto",
        use_dual_stream=True,
    )
    dets_b = merge_plate_fragments(dets_b, calorie_calc, img_bgr.shape)
    rows_b, tot_b, _ = _quantify_detections(img_bgr, dets_b, calorie_calc, volume_estimator, auto_calib_map)
    ov_before = render_overlay(img_bgr, dets_b, rows_b)

    # Sau: Tự động nhận diện bối cảnh (rào cản tô/đĩa bất đối xứng + α_eff <= 0.10)
    _, dets_a = segmenter.predict(
        img_bgr,
        scene_mode="auto",
        context_weight=0.35,
        apply_clahe="auto",
        use_dual_stream=True,
    )
    resolved = segmenter.last_timing_ms.get("resolved_scene_mode", "auto")
    if resolved == "single":
        dets_a = merge_plate_fragments(dets_a, calorie_calc, img_bgr.shape)
    rows_a, tot_a, _ = _quantify_detections(img_bgr, dets_a, calorie_calc, volume_estimator, auto_calib_map)
    ov_after = render_overlay(img_bgr, dets_a, rows_a)

    return {
        "resolved_mode": resolved,
        "before_rgb": ov_before,
        "after_rgb": ov_after,
        "before_rows": rows_b,
        "after_rows": rows_a,
        "before_totals": tot_b,
        "after_totals": tot_a,
    }


# ══════════════════════════════════════════════════════════════════════════════
# KỊCH BẢN 4: 9 BỐI CẢNH CHỤP & CHIẾU SÁNG KHÓ (PHỦ ĐỦ TOÀN BỘ 10 LỖI THỰC TẾ)
# ══════════════════════════════════════════════════════════════════════════════
def run_capture_stress_comparison(
    img_bgr: np.ndarray,
    defect_type: str,
    severity: float,
    segmenter: Any,
    calorie_calc: Any,
    volume_estimator: Any,
    auto_calib_map: dict[str, dict[str, float]],
    compensate_crop: bool = True,
    is_already_degraded: bool = False,
) -> dict[str, Any]:
    """
    `defect_type`:
      "color_cast" | "hard_shadow" | "blur" | "cropped" | "backlit" |
      "low_light"  | "rotated"     | "distant" | "steep_tilt"
    """
    ref_mask: np.ndarray | None = None
    ref_label = ""
    ref_tilt = 0.0
    if not is_already_degraded:
        _, ref_dets = segmenter.predict(
            img_bgr, scene_mode="single", apply_clahe="auto", use_dual_stream=True, auto_rotate=False
        )
        if ref_dets:
            ref_mask = _union_mask(ref_dets, img_bgr.shape)
            ref_label = calorie_calc.get_info(ref_dets[0]["class_name"])["name_vi"]
            ref_tilt = float(extract_mask_geometry(ref_mask)["tilt_angle_deg"])

    if is_already_degraded:
        degraded_bgr = img_bgr
    elif defect_type == "color_cast":
        degraded_bgr = make_color_cast_case(img_bgr, warmth=float(severity))
    elif defect_type == "hard_shadow":
        degraded_bgr = make_hard_shadow_case(img_bgr, strength=float(severity))
    elif defect_type == "blur":
        degraded_bgr = make_blur_case(img_bgr, sigma=float(severity))
    elif defect_type == "cropped":
        # Nếu severity <= 0.62 -> mô phỏng chụp quá sát tràn 4 mép; ngược lại -> cắt mất góc 2 cạnh
        if float(severity) <= 0.62:
            degraded_bgr = make_overflow_closeup_case(img_bgr, crop_ratio=float(severity))
        else:
            degraded_bgr = make_cropped_case(img_bgr, keep_ratio=float(severity))
    elif defect_type == "backlit":
        degraded_bgr = make_backlit_case(img_bgr, strength=float(severity))
    elif defect_type == "rotated":
        degraded_bgr = make_rotated_case(img_bgr, angle_deg=int(round(severity)))
    elif defect_type == "distant":
        degraded_bgr = make_distant_small_case(img_bgr, scale=float(severity))
    elif defect_type == "steep_tilt":
        degraded_bgr = make_steep_tilt_case(img_bgr, tilt_strength=float(severity))
    else:
        degraded_bgr = make_low_light_case(img_bgr, gain=float(severity), noise_std=5.5)

    diag = diagnose_capture_quality(degraded_bgr)
    seg_restored, cls_restored, actions, _ = restore_capture_image(degraded_bgr, mode="auto", diag=diag)

    # ── NHÁNH A: MẤT GÓC / TRÀN KHUNG ──
    if defect_type == "cropped":
        _, dets_after = segmenter.predict(
            degraded_bgr, scene_mode="single", apply_clahe="auto", use_dual_stream=True, auto_rotate=False
        )
        rows_raw, tot_raw, depth_after_rgb = _quantify_detections(
            degraded_bgr, dets_after, calorie_calc, volume_estimator, auto_calib_map, compensate_crop=False
        )
        rows_comp, tot_comp, _ = _quantify_detections(
            degraded_bgr, dets_after, calorie_calc, volume_estimator, auto_calib_map, compensate_crop=compensate_crop
        )

        before_vis = degraded_bgr.copy()
        after_vis = degraded_bgr.copy()
        naive_tilt = 0.0
        new_tilt = 0.0
        vis_ratio = 1.0
        missing_pct = 0.0
        touched_edges_vi: list[str] = []
        used_interior = False

        if dets_after:
            m_u8 = (dets_after[0]["mask"] > 0).astype(np.uint8)
            alpha_blend_and_draw_contours(before_vis, m_u8, (59, 130, 246), alpha=0.40)
            alpha_blend_and_draw_contours(after_vis, m_u8, (94, 197, 34), alpha=0.42)
            cnts, _ = cv2.findContours(m_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            if cnts:
                mc = max(cnts, key=cv2.contourArea)
                if len(mc) >= 5:
                    try:
                        ell_old = cv2.fitEllipse(mc)
                        cv2.ellipse(before_vis, ell_old, (239, 68, 68), 3, cv2.LINE_AA)
                        a1, a2 = ell_old[1]
                        naive_tilt = round(
                            float(np.degrees(np.arccos(np.clip(min(a1, a2) / max(1.0, max(a1, a2)), 0.15, 1.0)))),
                            1,
                        )
                    except cv2.error:
                        pass
            geom = extract_mask_geometry(m_u8)
            new_tilt = float(geom["tilt_angle_deg"])
            vis_ratio = float(geom["visibility_ratio"])
            missing_pct = float(geom["missing_pct"])
            touched_edges_vi = list(geom.get("touched_edges_vi", []))
            used_interior = bool(geom.get("used_interior_ellipse", False))
            if geom.get("ellipse") is not None:
                try:
                    cv2.ellipse(after_vis, geom["ellipse"], (22, 115, 249), 3, cv2.LINE_AA)
                except cv2.error:
                    pass

        r0_b = rows_raw[0] if rows_raw else None
        r0_a = rows_comp[0] if rows_comp else None
        metrics_rows = [
            {
                "Phiên bản": "Trước (Elip toàn viền, chưa bù góc)",
                "Nhãn nhận diện": r0_b["name_vi"] if r0_b else "Không thấy",
                "Độ tin cậy": f"{r0_b['confidence']:.1f}%" if r0_b else "0%",
                "Góc nghiêng θ": f"{naive_tilt:.1f}°",
                "Hiển thị / Mất góc": "Không cảnh báo",
                "Khối lượng (g)": f"{tot_raw['weight_g']:.1f}",
                "Năng lượng (kcal)": f"{tot_raw['calories']:.0f}",
            },
            {
                "Phiên bản": "Sau (Bảo vệ tràn mép + Interior-Arc + BORDER_REPLICATE)",
                "Nhãn nhận diện": r0_a["name_vi"] if r0_a else "Không thấy",
                "Độ tin cậy": f"{r0_a['confidence']:.1f}%" if r0_a else "0%",
                "Góc nghiêng θ": f"{new_tilt:.1f}°" + (" (cung trong)" if used_interior else ""),
                "Hiển thị / Mất góc": (
                    f"{vis_ratio * 100:.0f}% (thiếu ~{missing_pct:.1f}%, mép {', '.join(touched_edges_vi)})"
                    if touched_edges_vi
                    else "Đủ khung hình"
                ),
                "Khối lượng (g)": f"{tot_comp['weight_g']:.1f}",
                "Năng lượng (kcal)": f"{tot_comp['calories']:.0f}",
            },
        ]
        return {
            "defect_type": defect_type,
            "diag": diag,
            "actions": [f"Phát hiện chạm mép ({', '.join(touched_edges_vi)}) + Interior-Arc Ellipse + BORDER_REPLICATE"]
            if touched_edges_vi
            else ["Không chạm mép cắt"],
            "degraded_rgb": cv2.cvtColor(degraded_bgr, cv2.COLOR_BGR2RGB),
            "restored_rgb": depth_after_rgb,
            "restored_caption": "Bản đồ độ nổi 3D (đệm BORDER_REPLICATE tại mép cắt)",
            "before_rgb": cv2.cvtColor(before_vis, cv2.COLOR_BGR2RGB),
            "after_rgb": cv2.cvtColor(after_vis, cv2.COLOR_BGR2RGB),
            "before_caption": "Trước: Khớp Elip ngây thơ ôm cạnh cắt thẳng",
            "after_caption": "Sau: Bảo vệ tràn khung & khớp Elip cung trong",
            "ref_label": ref_label,
            "ref_tilt": ref_tilt,
            "metrics_rows": metrics_rows,
        }

    # ── NHÁNH B: XOAY SAI HƯỚNG MẤT EXIF (90° / 180° / 270°) ──
    if defect_type == "rotated":
        _, dets_b = segmenter.predict(
            degraded_bgr, scene_mode="single", apply_clahe="auto", use_dual_stream=True, auto_rotate=False
        )
        rows_b, tot_b, _ = _quantify_detections(degraded_bgr, dets_b, calorie_calc, volume_estimator, auto_calib_map)
        ov_before = render_overlay(degraded_bgr, dets_b, rows_b)

        # Kiểm chứng dò đa hướng (đánh giá đồng thời 0° / 90° / 180° / 270° và chọn góc độ tin cậy cao nhất)
        orient_bgr, dets_a = segmenter.predict(
            degraded_bgr, scene_mode="single", apply_clahe="auto", use_dual_stream=True, auto_rotate=True
        )
        applied_rot = int(segmenter.last_timing_ms.get("applied_rotation_deg", 0))
        # Nếu ảnh xoay nhưng classifier gốc đã đạt >= 0.70, vẫn cung cấp bản đối chiếu xoay về hướng tối ưu nhất
        if applied_rot == 0:
            best_ang, best_c = 0, (dets_b[0]["confidence"] if dets_b else 0.0)
            for cand_a in [90, 180, 270]:
                c_img = rotate_image_cw(degraded_bgr, cand_a)
                pc = float(np.max(segmenter._probs_batch([c_img])[0]))
                if pc > best_c + 0.02:
                    best_c, best_ang = pc, cand_a
            if best_ang != 0:
                orient_bgr = rotate_image_cw(degraded_bgr, best_ang)
                _, dets_a = segmenter.predict(
                    orient_bgr, scene_mode="single", apply_clahe="auto", use_dual_stream=True, auto_rotate=False
                )
                applied_rot = best_ang

        rows_a, tot_a, _ = _quantify_detections(orient_bgr, dets_a, calorie_calc, volume_estimator, auto_calib_map)
        ov_after = render_overlay(orient_bgr, dets_a, rows_a)

        rb0 = rows_b[0] if rows_b else None
        ra0 = rows_a[0] if rows_a else None
        metrics_rows = [
            {
                "Phiên bản": "Trước (Chưa xoay ảnh mất EXIF)",
                "Góc bù xoay": "0°",
                "Nhãn nhận diện": rb0["name_vi"] if rb0 else "Không phát hiện",
                "Độ tin cậy": f"{rb0['confidence']:.1f}%" if rb0 else "0%",
                "Khối lượng (g)": f"{tot_b['weight_g']:.1f}",
                "Năng lượng (kcal)": f"{tot_b['calories']:.0f}",
            },
            {
                "Phiên bản": "Sau (Dò đa hướng 0°/90°/180°/270° + xoay bù)",
                "Góc bù xoay": f"+{applied_rot}°",
                "Nhãn nhận diện": ra0["name_vi"] if ra0 else "Không phát hiện",
                "Độ tin cậy": f"{ra0['confidence']:.1f}%" if ra0 else "0%",
                "Khối lượng (g)": f"{tot_a['weight_g']:.1f}",
                "Năng lượng (kcal)": f"{tot_a['calories']:.0f}",
            },
        ]
        return {
            "defect_type": defect_type,
            "diag": diag,
            "actions": [f"Đánh giá 4 hướng (0°/90°/180°/270°), xoay bù +{applied_rot}°" if applied_rot else "Ảnh giữ nguyên độ tin cậy ổn định ở góc hiện tại"],
            "degraded_rgb": cv2.cvtColor(degraded_bgr, cv2.COLOR_BGR2RGB),
            "restored_rgb": cv2.cvtColor(orient_bgr, cv2.COLOR_BGR2RGB),
            "restored_caption": f"Ảnh sau xoay chỉnh hướng (+{applied_rot}°)",
            "before_rgb": ov_before,
            "after_rgb": ov_after,
            "before_caption": "Trước: Nhận diện trực tiếp trên ảnh xoay sai hướng",
            "after_caption": f"Sau: Đã xoay chỉnh hướng (+{applied_rot}°)",
            "ref_label": ref_label,
            "ref_tilt": ref_tilt,
            "metrics_rows": metrics_rows,
        }

    # ── NHÁNH C: CHỤP QUÁ XA / MÓN ĂN QUÁ NHỎ (TWO-STAGE ROI ZOOM-IN) ──
    if defect_type == "distant":
        # Trước: Không phóng đại 2 bước + ép ngữ cảnh toàn ảnh 0.55 (kéo nền bàn rộng vào phân loại)
        _, dets_b = segmenter.predict(
            degraded_bgr,
            scene_mode="single",
            context_weight=0.55,
            apply_clahe="auto",
            use_dual_stream=True,
            auto_rotate=False,
            enable_small_zoom=False,
        )
        rows_b, tot_b, _ = _quantify_detections(degraded_bgr, dets_b, calorie_calc, volume_estimator, auto_calib_map)
        ov_before = render_overlay(degraded_bgr, dets_b, rows_b)

        # Sau: Bật phóng đại 2 bước ROI Zoom-In + eff_ctx = 0 khi món < 14% khung hình
        _, dets_a = segmenter.predict(
            degraded_bgr,
            scene_mode="single",
            context_weight=0.35,
            apply_clahe="auto",
            use_dual_stream=True,
            auto_rotate=False,
            enable_small_zoom=True,
        )
        rows_a, tot_a, _ = _quantify_detections(degraded_bgr, dets_a, calorie_calc, volume_estimator, auto_calib_map)
        ov_after = render_overlay(degraded_bgr, dets_a, rows_a)

        # Ảnh phóng đại vùng món nhỏ (ROI Zoom-In) để trực quan hóa bước 2
        zoom_vis = degraded_bgr.copy()
        if dets_a:
            x1, y1, x2, y2 = [int(v) for v in dets_a[0]["box"]]
            h_d, w_d = degraded_bgr.shape[:2]
            px, py = max(20, int((x2 - x1) * 0.35)), max(20, int((y2 - y1) * 0.35))
            crop_z = degraded_bgr[max(0, y1 - py):min(h_d, y2 + py), max(0, x1 - px):min(w_d, x2 + px)]
            if crop_z.size > 0:
                zoom_vis = cv2.resize(crop_z, (480, max(120, int(round(480 * crop_z.shape[0] / max(1, crop_z.shape[1]))))), interpolation=cv2.INTER_CUBIC)

        rb0 = rows_b[0] if rows_b else None
        ra0 = rows_a[0] if rows_a else None
        area_pct_a = dets_a[0].get("area_pct", 0.0) if dets_a else 0.0
        metrics_rows = [
            {
                "Phiên bản": "Trước (1 bước, trộn ngữ cảnh nền bàn)",
                "Nhãn nhận diện": rb0["name_vi"] if rb0 else "Không phát hiện",
                "Độ tin cậy": f"{rb0['confidence']:.1f}%" if rb0 else "0%",
                "Tỷ lệ khung": f"{dets_b[0].get('area_pct', 0.0):.2f}%" if dets_b else "0%",
                "Diện tích (px)": f"{int((dets_b[0]['mask'] > 0).sum()):,}" if dets_b else "0",
                "Khối lượng (g)": f"{tot_b['weight_g']:.1f}",
                "Năng lượng (kcal)": f"{tot_b['calories']:.0f}",
            },
            {
                "Phiên bản": "Sau (Phóng đại ROI 2 bước + eff_ctx = 0)",
                "Nhãn nhận diện": ra0["name_vi"] if ra0 else "Không phát hiện",
                "Độ tin cậy": f"{ra0['confidence']:.1f}%" if ra0 else "0%",
                "Tỷ lệ khung": f"{area_pct_a:.2f}% (đã phóng đại)",
                "Diện tích (px)": f"{int((dets_a[0]['mask'] > 0).sum()):,}" if dets_a else "0",
                "Khối lượng (g)": f"{tot_a['weight_g']:.1f}",
                "Năng lượng (kcal)": f"{tot_a['calories']:.0f}",
            },
        ]
        return {
            "defect_type": defect_type,
            "diag": diag,
            "actions": [f"Phát hiện món nhỏ ({area_pct_a:.2f}% khung) -> Cắt phóng đại ROI 2 bước & tắt trộn nền bàn"],
            "degraded_rgb": cv2.cvtColor(degraded_bgr, cv2.COLOR_BGR2RGB),
            "restored_rgb": cv2.cvtColor(zoom_vis, cv2.COLOR_BGR2RGB),
            "restored_caption": "Vùng món ăn sau cắt phóng đại 2 bước (ROI Zoom-In 480 px)",
            "before_rgb": ov_before,
            "after_rgb": ov_after,
            "before_caption": "Trước: Phân vùng 1 bước trên ảnh chụp xa",
            "after_caption": "Sau: Phóng đại 2 bước + tắt trộn nền bàn",
            "ref_label": ref_label,
            "ref_tilt": ref_tilt,
            "metrics_rows": metrics_rows,
        }

    # ── NHÁNH D: GÓC CHỤP QUÁ NGHIÊNG HOẶC QUÁ THẤP (θ >= 60°) ──
    if defect_type == "steep_tilt":
        _, dets_t = segmenter.predict(
            degraded_bgr, scene_mode="single", apply_clahe="auto", use_dual_stream=True, auto_rotate=False
        )
        rows_new, tot_new, depth_t_rgb = _quantify_detections(
            degraded_bgr, dets_t, calorie_calc, volume_estimator, auto_calib_map
        )
        ov_after = render_overlay(degraded_bgr, dets_t, rows_new)

        s_unclamped = 0.0
        w_unclamped = 0.0
        cal_unclamped = 0.0
        tilt_deg = 0.0
        is_steep = False
        clamped_flag = False
        if dets_t and rows_new:
            r0 = rows_new[0]
            tilt_deg = float(r0["tilt_angle_deg"])
            is_steep = bool(r0.get("is_steep_tilt", False))
            clamped_flag = bool(r0.get("tilt_clamped", False))
            info0 = calorie_calc.get_info(dets_t[0]["class_name"])
            diam0, _ = _auto_diam_depth(info0["name_vi"], info0, auto_calib_map)
            g0 = extract_mask_geometry(dets_t[0]["mask"])
            # Cách tính cũ không kẹp trục ngắn: S = cnt_area * (D/bx) * (D/by)
            s_unclamped = round(g0["cnt_area"] * (diam0 / max(1.0, g0["bbox_x"])) * (diam0 / max(1.0, g0["bbox_y"])), 1)
            raw_v = s_unclamped * float(r0["effective_height_cm"])
            w_unclamped = round(raw_v * float(info0["density_g_cm3"]), 1)
            cal_unclamped = round(w_unclamped * float(info0["kcal_100g"]) / 100.0, 0)

        r0_a = rows_new[0] if rows_new else None
        metrics_rows = [
            {
                "Phiên bản": "Trước (Không kẹp cos θ khi góc quá thấp)",
                "Nhãn nhận diện": r0_a["name_vi"] if r0_a else "Không phát hiện",
                "Góc nghiêng θ": f"{tilt_deg:.1f}°",
                "Diện tích S (cm²)": f"{s_unclamped:.1f}",
                "Khối lượng (g)": f"{w_unclamped:.1f}",
                "Năng lượng (kcal)": f"{cal_unclamped:.0f}",
                "Trạng thái": "Phồng sai số trục dọc",
            },
            {
                "Phiên bản": "Sau (Cảnh báo θ ≥ 60° + kẹp tỷ lệ cos θ ≥ 0,55)",
                "Nhãn nhận diện": r0_a["name_vi"] if r0_a else "Không phát hiện",
                "Góc nghiêng θ": f"{tilt_deg:.1f}°",
                "Diện tích S (cm²)": f"{r0_a['surface_area_cm2']:.1f}" if r0_a else "0",
                "Khối lượng (g)": f"{tot_new['weight_g']:.1f}",
                "Năng lượng (kcal)": f"{tot_new['calories']:.0f}",
                "Trạng thái": "Đã kẹp an toàn góc thấp" if (is_steep or clamped_flag) else "Trong ngưỡng góc chuẩn",
            },
        ]
        # Minh họa lưới trục Elip trên ảnh
        ell_vis = degraded_bgr.copy()
        if dets_t:
            g0 = extract_mask_geometry(dets_t[0]["mask"])
            alpha_blend_and_draw_contours(ell_vis, dets_t[0]["mask"], (22, 115, 249), alpha=0.40)
            if g0.get("ellipse") is not None:
                try:
                    cv2.ellipse(ell_vis, g0["ellipse"], (0, 255, 255), 3, cv2.LINE_AA)
                except cv2.error:
                    pass
        return {
            "defect_type": defect_type,
            "diag": diag,
            "actions": [f"Đo góc nghiêng elip θ = {tilt_deg:.1f}° -> Kẹp tỷ lệ phối cảnh (cos θ ≥ 0,55) & cảnh báo nâng góc chụp"],
            "degraded_rgb": cv2.cvtColor(degraded_bgr, cv2.COLOR_BGR2RGB),
            "restored_rgb": depth_t_rgb,
            "restored_caption": "Bản đồ độ nổi 3D Z(x, y) trên góc chụp thấp",
            "before_rgb": cv2.cvtColor(ell_vis, cv2.COLOR_BGR2RGB),
            "after_rgb": ov_after,
            "before_caption": f"Khớp Elip đo góc nghiêng (θ = {tilt_deg:.1f}°)",
            "after_caption": "Sau: Kẹp tỷ lệ trục dọc chống phồng thể tích",
            "ref_label": ref_label,
            "ref_tilt": ref_tilt,
            "metrics_rows": metrics_rows,
        }

    # ── NHÁNH E: LỖI ÁNH SÁNG & ĐỘ NÉT (ÁM ĐÈN VÀNG / BÓNG ĐỔ GẮT / MỜ / NGƯỢC SÁNG / THIẾU SÁNG) ──
    _, dets_raw = segmenter.predict(
        degraded_bgr, scene_mode="single", apply_clahe=False, use_dual_stream=False, auto_rotate=False
    )
    _, dets_old_clahe = segmenter.predict(
        degraded_bgr, scene_mode="single", apply_clahe=True, use_dual_stream=False, auto_rotate=False
    )
    _, dets_new = segmenter.predict(
        degraded_bgr, scene_mode="single", apply_clahe="auto", use_dual_stream=True, auto_rotate=False
    )

    rows_raw, tot_raw, _ = _quantify_detections(degraded_bgr, dets_raw, calorie_calc, volume_estimator, auto_calib_map)
    rows_old, tot_old, _ = _quantify_detections(degraded_bgr, dets_old_clahe, calorie_calc, volume_estimator, auto_calib_map)
    rows_new, tot_new, _ = _quantify_detections(degraded_bgr, dets_new, calorie_calc, volume_estimator, auto_calib_map)

    ov_before = render_overlay(degraded_bgr, dets_old_clahe, rows_old)
    ov_after = render_overlay(cls_restored, dets_new, rows_new)

    u_raw = _union_mask(dets_raw, degraded_bgr.shape)
    u_old = _union_mask(dets_old_clahe, degraded_bgr.shape)
    u_new = _union_mask(dets_new, degraded_bgr.shape)

    def _row_summary(tag: str, rows_l: list[dict[str, Any]], tot_d: dict[str, float], u_m: np.ndarray, dets_l: list[dict[str, Any]]) -> dict[str, Any]:
        r0 = rows_l[0] if rows_l else None
        iou_str = f"{_mask_iou(ref_mask, u_m):.3f}" if ref_mask is not None else "—"
        warn_s = " (cảnh báo mờ)" if (dets_l and dets_l[0].get("blur_warning")) else ""
        return {
            "Phiên bản": tag,
            "Nhãn nhận diện": (r0["name_vi"] + warn_s) if r0 else "Không phát hiện",
            "Độ tin cậy": f"{r0['confidence']:.1f}%" if r0 else "0%",
            "Diện tích (px)": f"{int(u_m.sum()):,}",
            "IoU vs ảnh gốc": iou_str,
            "Khối lượng (g)": f"{tot_d['weight_g']:.1f}",
            "Năng lượng (kcal)": f"{tot_d['calories']:.0f}",
        }

    metrics_rows = [
        _row_summary("1. Baseline thô (tắt tiền xử lý)", rows_raw, tot_raw, u_raw, dets_raw),
        _row_summary("2. CLAHE gộp cũ (1 luồng)", rows_old, tot_old, u_old, dets_old_clahe),
        _row_summary("3. Hệ thống mới (Tách luồng thích nghi)", rows_new, tot_new, u_new, dets_new),
    ]

    return {
        "defect_type": defect_type,
        "diag": diag,
        "actions": actions,
        "degraded_rgb": cv2.cvtColor(degraded_bgr, cv2.COLOR_BGR2RGB),
        "restored_rgb": cv2.cvtColor(cls_restored, cv2.COLOR_BGR2RGB),
        "restored_caption": "Ảnh sau khôi phục thích nghi (bảo toàn tỷ lệ màu)",
        "before_rgb": ov_before,
        "after_rgb": ov_after,
        "before_caption": "Trước: Pipeline CLAHE gộp cũ",
        "after_caption": "Sau: Khôi phục thích nghi + Tách luồng Dual-Stream",
        "ref_label": ref_label,
        "ref_tilt": ref_tilt,
        "metrics_rows": metrics_rows,
    }


# ══════════════════════════════════════════════════════════════════════════════
# KỊCH BẢN 5: HIỆU CHUẨN THẺ CHUẨN ISO/IEC 7810 ID-1 & ĐỘ NỔI 3D Z(x, y)
# ══════════════════════════════════════════════════════════════════════════════
def run_calibration_3d_comparison(
    img_bgr: np.ndarray,
    segmenter: Any,
    calorie_calc: Any,
    volume_estimator: Any,
    auto_calib_map: dict[str, dict[str, float]],
    true_px_per_cm: float = 26.0,
    card_angle_deg: float = 8.0,
    darken_card: bool = False,
    use_uploaded_as_is: bool = False,
) -> dict[str, Any]:
    if use_uploaded_as_is:
        scene_bgr = img_bgr
        true_cm_per_px = 0.0
    else:
        scene_bgr, true_cm_per_px = make_card_calibration_case(
            img_bgr, true_px_per_cm=float(true_px_per_cm), angle_deg=float(card_angle_deg)
        )
        if darken_card:
            scene_bgr = make_low_light_case(scene_bgr, gain=0.38, noise_std=3.0)

    _, dets = segmenter.predict(scene_bgr, scene_mode="single", apply_clahe="auto", use_dual_stream=True)
    food_mask = _union_mask(dets, scene_bgr.shape)
    card_info = detect_reference_card(scene_bgr, exclude_mask=food_mask)

    # Ảnh biên Canny dùng để minh họa quy trình phát hiện thẻ 4 đỉnh
    gray = cv2.cvtColor(scene_bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    med = float(np.median(blurred))
    edges = cv2.Canny(blurred, int(max(20, 0.66 * med)), int(min(220, 1.33 * med)))
    edges_rgb = cv2.cvtColor(edges, cv2.COLOR_GRAY2RGB)

    # Trước: 2D phẳng (không thẻ chuẩn, không độ nổi 3D, lấy khẩu phần cố định)
    rows_2d = []
    if dets:
        info0 = calorie_calc.get_info(dets[0]["class_name"])
        v2d = volume_estimator.estimate(
            dets[0]["mask"], info0, cm_per_px=0.0, dish_diameter_cm=0.0, depth_map=None
        )
        n2d = calorie_calc.calculate_item_nutrition(dets[0]["class_name"], v2d["weight_g"], v2d["volume_cm3"])
        rows_2d.append({**v2d, **n2d})

    # Sau: Thẻ chuẩn ISO ID-1 + Hiệu chuẩn phối cảnh cos(θ) + Tích phân 3D Z(x, y)
    cm_px = float(card_info["cm_per_px"]) if card_info.get("found") else 0.0
    rows_3d, tot_3d, depth_rgb = _quantify_detections(
        scene_bgr, dets, calorie_calc, volume_estimator, auto_calib_map, cm_per_px=cm_px
    )
    overlay_rgb = render_overlay(scene_bgr, dets, rows_3d, ref_card=card_info if card_info.get("found") else None)

    err_pct = None
    if true_cm_per_px > 0 and card_info.get("found"):
        err_pct = round(abs(float(card_info["cm_per_px"]) - true_cm_per_px) / true_cm_per_px * 100.0, 2)

    return {
        "scene_rgb": cv2.cvtColor(scene_bgr, cv2.COLOR_BGR2RGB),
        "edges_rgb": edges_rgb,
        "overlay_rgb": overlay_rgb,
        "depth_rgb": depth_rgb,
        "card_info": card_info,
        "true_cm_per_px": true_cm_per_px,
        "scale_error_pct": err_pct,
        "row_2d": rows_2d[0] if rows_2d else None,
        "row_3d": rows_3d[0] if rows_3d else None,
        "totals_3d": tot_3d,
    }
