"""
CV Studio Service & Interactive 16-Layer HTML5 Canvas Component.
Cho phép chuyển đổi tức thì 16 tầng Xử lý ảnh, Soi giá trị Pixel (RGB / HSV / CIE-LAB) thời gian thực
và Kéo thanh trượt So sánh Trước/Sau ngay trên trình duyệt không trễ mạng.
"""
from __future__ import annotations

import base64
import json
from typing import Any
import cv2
import numpy as np

from .preprocessing import run_preprocessing
from .color_spaces import (
    analyze_food_chromatic_components,
    build_color_space_views,
    compute_histograms,
    extract_dominant_colors,
)
from .geometry_calib import (
    compute_calibration_scale,
    compute_edges,
    detect_plate_and_card,
    warp_perspective_4pt,
)
from .segmentation import run_classical_segmentation
from .features import extract_shape_features, extract_texture_features
from .hybrid_compare import (
    build_dl_benchmark_from_segmenter,
    compute_mask_comparison,
    estimate_volume_and_nutrition,
)
from volume import estimate_monocular_depth_map

# Đồng bộ bảng hiệu chuẩn tự động theo Bảng 3.7 Báo cáo (src/app.py AUTO_DISH_CALIBRATION)
AUTO_DISH_CALIB_STUDIO = {
    "pho":        {"diameter_cm": 20.0, "depth_cm": 2.0},
    "bun_bo_hue": {"diameter_cm": 20.0, "depth_cm": 2.2},
    "bun_rieu":   {"diameter_cm": 19.5, "depth_cm": 2.1},
    "com_tam":    {"diameter_cm": 22.0, "depth_cm": 1.2},
    "banh_cuon":  {"diameter_cm": 21.0, "depth_cm": 0.8},
    "xoi_xeo":    {"diameter_cm": 16.0, "depth_cm": 1.1},
    "banh_mi":    {"diameter_cm": 18.0, "depth_cm": 3.0},
    "goi_cuon":   {"diameter_cm": 16.0, "depth_cm": 2.5},
    "banh_xeo":   {"diameter_cm": 22.0, "depth_cm": 1.8},
    "banh_beo":   {"diameter_cm": 12.0, "depth_cm": 1.5},
}


def bgr_to_data_url(img_bgr: np.ndarray, quality: int = 82, max_side: int = 680) -> str:
    h, w = img_bgr.shape[:2]
    scale = max_side / float(max(1, max(h, w)))
    if scale < 1.0:
        img_bgr = cv2.resize(img_bgr, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("JPEG encode error")
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def run_cv_studio_pipeline(
    img_bgr: np.ndarray,
    params: dict[str, Any],
    segmenter: Any,
    calorie_calc: Any,
    precomputed_dl: tuple[list[dict[str, Any]], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    # Giữ nguyên kích thước tối đa 1280 px khớp Báo cáo Mục 2.2.2 & Tab Nhận diện
    h0, w0 = img_bgr.shape[:2]
    scale0 = 1280.0 / float(max(1, max(h0, w0)))
    working_bgr = (
        cv2.resize(img_bgr, (int(round(w0 * scale0)), int(round(h0 * scale0))), interpolation=cv2.INTER_AREA)
        if scale0 < 1.0
        else img_bgr.copy()
    )

    warp_info: dict[str, Any] = {"applied": False}
    warp_pts = params.get("warp_points")
    if warp_pts and len(warp_pts) == 4:
        working_bgr, warp_info = warp_perspective_4pt(working_bgr, warp_pts)
        precomputed_dl = None

    pre = run_preprocessing(working_bgr, params.get("preprocessing", {}))
    proc_bgr = pre["processed_bgr"]

    geom_cfg = params.get("geometry", {})
    edges = compute_edges(
        proc_bgr,
        canny_low=int(geom_cfg.get("canny_low", 55)),
        canny_high=int(geom_cfg.get("canny_high", 150)),
        auto_canny=bool(geom_cfg.get("auto_canny", True)),
    )

    dl_conf = float(params.get("dl_conf", 0.20))
    dl_raw = build_dl_benchmark_from_segmenter(
        working_bgr,
        segmenter,
        calorie_calc,
        conf=dl_conf,
        precomputed=precomputed_dl,
    )

    plate_card = detect_plate_and_card(
        working_bgr,
        canny_mask=edges["canny_mask"],
        exclude_mask=dl_raw["mask"] if dl_raw["mask"].sum() > 0 else None,
    )

    seg_cfg = params.get("segmentation", {})
    roi_norm = params.get("roi_box")
    seg = run_classical_segmentation(
        proc_bgr,
        cfg=seg_cfg,
        hough_circle=plate_card["hough_circle"],
        roi_norm=roi_norm,
    )
    cv_mask = seg["clean_mask"]

    color_views = build_color_space_views(proc_bgr)
    histograms = compute_histograms(proc_bgr, mask=cv_mask, bins=64)
    dominant_colors = extract_dominant_colors(proc_bgr, mask=cv_mask, k=5)
    chromatic = analyze_food_chromatic_components(proc_bgr, mask=cv_mask)

    shape_feats = extract_shape_features(proc_bgr, cv_mask)
    texture_feats = extract_texture_features(proc_bgr, cv_mask)

    comp = compute_mask_comparison(cv_mask, dl_raw["mask"], working_bgr)

    comparison = {
        "iou": comp["iou"],
        "dice": comp["dice"],
        "precision": comp["precision"],
        "recall": comp["recall"],
        "cv_pixels": comp["cv_pixels"],
        "dl_pixels": comp["dl_pixels"],
        "area_diff_pct": comp["area_diff_pct"],
        "speed_ratio": round(dl_raw["elapsed_ms"] / max(0.1, seg["elapsed_ms"]), 2),
    }

    dish_override = params.get("dish_key") or "auto"
    if dish_override != "auto":
        chosen_dish = calorie_calc.get_info(dish_override)
        dish_source = "Chọn thủ công"
    elif dl_raw["top3"]:
        chosen_dish = calorie_calc.get_info(dl_raw["top3"][0]["key"])
        dish_source = f"YOLOv8-Cls ({dl_raw['top3'][0]['confidence']}%)"
    else:
        chosen_dish = calorie_calc.get_info("pho")
        dish_source = "Mặc định"

    # Đồng bộ đường kính & độ sâu tự động theo Bảng 3.7 Báo cáo (khi slider để 0 / 1.0)
    auto_spec = AUTO_DISH_CALIB_STUDIO.get(
        chosen_dish["key"],
        {"diameter_cm": 20.0, "depth_cm": float(chosen_dish.get("height_cm", 1.5))},
    )
    raw_diam = float(geom_cfg.get("dish_diameter_cm", 0.0))
    raw_depth_f = float(geom_cfg.get("depth_factor", 1.0))
    csv_h = max(0.2, float(chosen_dish.get("height_cm", 1.5)))

    dish_diameter_cm = raw_diam if raw_diam > 0.0 else float(auto_spec["diameter_cm"])
    depth_factor = raw_depth_f if abs(raw_depth_f - 1.0) > 1e-4 else (float(auto_spec["depth_cm"]) / csv_h)

    # Tính độ rộng thực thể món ăn để kiểm chứng tính hợp lệ của Hough Circle
    ref_mask_for_span = dl_raw["mask"] if dl_raw["mask"].sum() > 0 else cv_mask
    ys_sp, xs_sp = np.where(ref_mask_for_span > 0)
    mask_span_px = float(max(xs_sp.max() - xs_sp.min() + 1, ys_sp.max() - ys_sp.min() + 1)) if len(xs_sp) > 0 else 0.0

    calib = compute_calibration_scale(
        working_bgr.shape[:2],
        ruler_points_norm=params.get("ruler_points"),
        ruler_known_cm=float(geom_cfg.get("ruler_known_cm", 8.56)),
        dish_diameter_cm=dish_diameter_cm,
        hough_circle=plate_card["hough_circle"],
        ref_card=plate_card["ref_card"],
        manual_cm_per_px=float(geom_cfg.get("manual_cm_per_px", 0.0)),
        mask_span_px=mask_span_px,
    )

    # Tính bản đồ độ nổi 3 tín hiệu Z(x,y) giống hệt Tab Nhận diện (Báo cáo Mục 2.7.2)
    depth_cv, depth_cv_rgb = estimate_monocular_depth_map(
        working_bgr, masks=[cv_mask] if cv_mask.sum() > 0 else None
    )
    depth_dl, depth_dl_rgb = estimate_monocular_depth_map(
        working_bgr, masks=[dl_raw["mask"]] if dl_raw["mask"].sum() > 0 else None
    )
    depth_vis_bgr = cv2.cvtColor(depth_dl_rgb if dl_raw["mask"].sum() > 0 else depth_cv_rgb, cv2.COLOR_RGB2BGR)

    quant_cv = estimate_volume_and_nutrition(
        cv_mask,
        chosen_dish,
        cm_per_px=calib["cm_per_px"],
        dish_diameter_cm=dish_diameter_cm,
        depth_factor=depth_factor,
        depth_map=depth_cv,
    )
    quant_dl = estimate_volume_and_nutrition(
        dl_raw["mask"],
        chosen_dish,
        cm_per_px=calib["cm_per_px"],
        dish_diameter_cm=dish_diameter_cm,
        depth_factor=depth_factor,
        depth_map=depth_dl,
        box=dl_raw.get("primary_box"),
    )

    views = {
        "seg_overlay": bgr_to_data_url(seg["overlay_bgr"]),
        "working": bgr_to_data_url(working_bgr),
        "preprocessed": bgr_to_data_url(proc_bgr),
        "hsv_grid": bgr_to_data_url(color_views["hsv_grid_bgr"], max_side=720),
        "lab_grid": bgr_to_data_url(color_views["lab_grid_bgr"], max_side=720),
        "chromatic_map": bgr_to_data_url(chromatic["overlay_bgr"]),
        "sobel": bgr_to_data_url(edges["sobel_bgr"]),
        "canny": bgr_to_data_url(edges["canny_bgr"]),
        "geometry_calib": bgr_to_data_url(plate_card["geometry_vis_bgr"]),
        "seg_aux": bgr_to_data_url(seg["aux_vis_bgr"]),
        "seg_binary_morph": bgr_to_data_url(seg["binary_morph_bgr"]),
        "shape_descriptors": bgr_to_data_url(shape_feats["shape_vis_bgr"]),
        "depth_relief": bgr_to_data_url(depth_vis_bgr),
        "texture_lbp": bgr_to_data_url(texture_feats["lbp_vis_bgr"], max_side=560),
        "texture_hog": bgr_to_data_url(texture_feats["hog_vis_bgr"], max_side=560),
        "dl_overlay": bgr_to_data_url(dl_raw["overlay_bgr"]),
        "diff_map": bgr_to_data_url(comp["diff_vis_bgr"]),
    }

    export_report = {
        "image_size": {"width": int(working_bgr.shape[1]), "height": int(working_bgr.shape[0])},
        "warp": warp_info,
        "stage1_preprocessing": {
            "steps_applied": pre["steps_applied"],
            "quality_before": pre["quality_before"],
            "quality_after": pre["quality_after"],
        },
        "stage2_color": {
            "dominant_colors": dominant_colors,
            "chromatic_components": chromatic["components"],
            "histograms": histograms,
        },
        "stage3_geometry": {
            "edge_density_pct": edges["edge_density_pct"],
            "canny_low": edges["canny_low"],
            "canny_high": edges["canny_high"],
            "hough_circle": plate_card["hough_circle"],
            "ref_card": plate_card["ref_card"],
            "calibration": calib,
        },
        "stage4_segmentation": {
            "method": seg["method"],
            "method_label": seg["method_label"],
            "component_count": seg["component_count"],
            "coverage_pct": seg["coverage_pct"],
            "elapsed_ms": seg["elapsed_ms"],
        },
        "stage5_features": {
            "shape": {k: v for k, v in shape_feats.items() if k != "shape_vis_bgr"},
            "texture": {
                "glcm": texture_feats["glcm"],
                "lbp_hist": texture_feats["lbp_hist"],
                "hog_mean_magnitude": texture_feats["hog_mean_magnitude"],
                "hog_std_magnitude": texture_feats["hog_std_magnitude"],
                "texture_profile": texture_feats["texture_profile"],
            },
        },
        "stage6_hybrid": {
            "dl_top3": dl_raw["top3"],
            "dl_elapsed_ms": dl_raw["elapsed_ms"],
            "dl_coverage_pct": dl_raw["coverage_pct"],
            "comparison": comparison,
            "dish_source": dish_source,
            "quant_cv": quant_cv,
            "quant_dl": quant_dl,
        },
    }

    return {
        "report": export_report,
        "views": views,
    }


LAYER_SPECS = [
    ("seg_overlay", "Phân đoạn cổ điển"),
    ("working", "Ảnh gốc"),
    ("preprocessed", "Sau tiền xử lý"),
    ("hsv_grid", "Kênh HSV"),
    ("lab_grid", "Kênh CIE-LAB"),
    ("chromatic_map", "Sắc độ món ăn"),
    ("sobel", "Sobel Gradient"),
    ("canny", "Canny Edge"),
    ("geometry_calib", "Hough & Thẻ chuẩn"),
    ("seg_aux", "Bản đồ thuật toán"),
    ("seg_binary_morph", "Binary + Morph"),
    ("shape_descriptors", "Hull & Ellipse"),
    ("depth_relief", "Độ nổi 3D Z(x,y)"),
    ("texture_lbp", "Kết cấu LBP"),
    ("texture_hog", "Hướng HOG"),
    ("dl_overlay", "Mask YOLOv8"),
    ("diff_map", "Sai khác TP/FP/FN"),
]


def build_cv_studio_canvas_html(views: dict[str, str], img_w: int, img_h: int, ruler_cm: float = 8.56) -> str:
    layers_json = json.dumps(views)
    pills_html = "".join(
        f'<button type="button" class="lp{" active" if i == 0 else ""}" data-k="{k}">{lbl}</button>'
        for i, (k, lbl) in enumerate(LAYER_SPECS)
        if k in views
    )
    aspect_w = max(1, int(img_w))
    aspect_h = max(1, int(img_h))

    return f"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8">
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
* {{ box-sizing: border-box; margin: 0; padding: 0; font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; }}
body {{ background: transparent; color: #0F172A; overflow: hidden; }}
.wrap {{
  background: #FFFFFF;
  border: 1px solid #E2E8F0;
  border-radius: 14px;
  padding: 12px;
}}
.bar {{
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  flex-wrap: wrap;
  margin-bottom: 8px;
}}
.modes {{
  display: inline-flex;
  background: #F1F5F9;
  border: 1px solid #E2E8F0;
  padding: 3px;
  border-radius: 8px;
  gap: 3px;
}}
.mb {{
  border: none;
  background: transparent;
  color: #475569;
  font-size: 12px;
  font-weight: 600;
  padding: 5px 10px;
  border-radius: 6px;
  cursor: pointer;
}}
.mb.active {{
  background: #FFFFFF;
  color: #0F172A;
  box-shadow: 0 1px 2px rgba(15,23,42,0.08);
}}
.hud {{
  display: flex;
  align-items: center;
  gap: 8px;
  font-size: 12px;
  color: #334155;
  font-variant-numeric: tabular-nums;
  background: #F8FAFC;
  border: 1px solid #E2E8F0;
  border-radius: 8px;
  padding: 5px 10px;
  min-height: 30px;
}}
.sw {{
  width: 14px;
  height: 14px;
  border-radius: 4px;
  border: 1px solid rgba(15,23,42,0.18);
  background: #CBD5E1;
  flex-shrink: 0;
}}
.pills {{
  display: flex;
  flex-wrap: wrap;
  gap: 5px;
  margin-bottom: 10px;
}}
.lp {{
  border: 1px solid #E2E8F0;
  background: #F8FAFC;
  color: #475569;
  font-size: 12px;
  font-weight: 500;
  padding: 4px 9px;
  border-radius: 7px;
  cursor: pointer;
  transition: all 120ms ease;
}}
.lp:hover {{
  border-color: #CBD5E1;
  color: #0F172A;
}}
.lp.active {{
  background: #0F172A;
  border-color: #0F172A;
  color: #FFFFFF;
  font-weight: 600;
}}
.stage {{
  position: relative;
  width: 100%;
  max-height: 440px;
  aspect-ratio: {aspect_w} / {aspect_h};
  margin: 0 auto;
  border-radius: 10px;
  overflow: hidden;
  background: #0F172A;
  border: 1px solid #E2E8F0;
  user-select: none;
  touch-action: pan-y;
}}
canvas {{
  width: 100%;
  height: 100%;
  display: block;
  cursor: crosshair;
}}
</style>
</head>
<body>
<div class="wrap">
  <div class="bar">
    <div class="modes">
      <button type="button" class="mb active" id="btnInspect">Soi Pixel</button>
      <button type="button" class="mb" id="btnCompare">So sánh Trước / Sau</button>
      <button type="button" class="mb" id="btnRuler">Thước đo cm/px</button>
    </div>
    <div class="hud">
      <span class="sw" id="sw"></span>
      <span id="pxText">Di chuột lên ảnh để xem RGB / HSV / CIE-LAB</span>
    </div>
  </div>
  <div class="pills" id="pills">{pills_html}</div>
  <div class="stage" id="stage">
    <canvas id="cv"></canvas>
  </div>
</div>
<script>
(function() {{
  const VIEWS = {layers_json};
  const KNOWN_CM = {float(ruler_cm):.3f};
  const cv = document.getElementById('cv');
  const ctx = cv.getContext('2d', {{ willReadFrequently: true }});
  const offOrig = document.createElement('canvas');
  const ctxOrig = offOrig.getContext('2d', {{ willReadFrequently: true }});
  const sw = document.getElementById('sw');
  const pxText = document.getElementById('pxText');
  const btnInspect = document.getElementById('btnInspect');
  const btnCompare = document.getElementById('btnCompare');
  const btnRuler = document.getElementById('btnRuler');

  let curLayer = 'seg_overlay';
  let mode = 'inspect';
  let splitX = 0.5;
  let dragging = false;
  let rulerPts = [];
  const cache = {{}};

  function rgbToHsv(r, g, b) {{
    r /= 255; g /= 255; b /= 255;
    const mx = Math.max(r, g, b), mn = Math.min(r, g, b), d = mx - mn;
    let h = 0;
    if (d !== 0) {{
      if (mx === r) h = ((g - b) / d) % 6;
      else if (mx === g) h = (b - r) / d + 2;
      else h = (r - g) / d + 4;
      h = Math.round(h * 60);
      if (h < 0) h += 360;
    }}
    const s = mx === 0 ? 0 : +(d / mx * 100).toFixed(1);
    const v = +(mx * 100).toFixed(1);
    return [h, s, v];
  }}

  function rgbToLab(r, g, b) {{
    let [R, G, B] = [r, g, b].map(v => {{
      v /= 255;
      return v > 0.04045 ? Math.pow((v + 0.055) / 1.055, 2.4) : v / 12.92;
    }});
    let X = (R * 0.4124 + G * 0.3576 + B * 0.1805) / 0.95047;
    let Y = (R * 0.2126 + G * 0.7152 + B * 0.0722) / 1.00000;
    let Z = (R * 0.0193 + G * 0.1192 + B * 0.9505) / 1.08883;
    [X, Y, Z] = [X, Y, Z].map(t => t > 0.008856 ? Math.cbrt(t) : (7.787 * t) + 16 / 116);
    return [+(116 * Y - 16).toFixed(1), Math.round(500 * (X - Y)), Math.round(200 * (Y - Z))];
  }}

  function loadImg(key, cb) {{
    if (cache[key]) return cb(cache[key]);
    const im = new Image();
    im.onload = () => {{ cache[key] = im; cb(im); }};
    im.src = VIEWS[key];
  }}

  function draw() {{
    loadImg('working', origIm => {{
      loadImg(curLayer, layerIm => {{
        const w = origIm.naturalWidth || 640;
        const h = origIm.naturalHeight || 480;
        if (cv.width !== w || cv.height !== h) {{
          cv.width = w; cv.height = h;
          offOrig.width = w; offOrig.height = h;
          ctxOrig.drawImage(origIm, 0, 0, w, h);
        }}
        ctx.clearRect(0, 0, w, h);
        if (mode === 'compare') {{
          const sx = Math.round(splitX * w);
          ctx.drawImage(origIm, 0, 0, w, h);
          ctx.save();
          ctx.beginPath();
          ctx.rect(sx, 0, w - sx, h);
          ctx.clip();
          ctx.drawImage(layerIm, 0, 0, w, h);
          ctx.restore();

          ctx.strokeStyle = '#FFFFFF';
          ctx.lineWidth = Math.max(2, w / 320);
          ctx.beginPath();
          ctx.moveTo(sx, 0); ctx.lineTo(sx, h);
          ctx.stroke();

          const r = Math.max(13, w / 42);
          ctx.fillStyle = '#0F172A';
          ctx.beginPath();
          ctx.arc(sx, h * 0.5, r, 0, Math.PI * 2);
          ctx.fill();
          ctx.strokeStyle = '#FFFFFF';
          ctx.stroke();
        }} else {{
          ctx.drawImage(layerIm, 0, 0, w, h);
        }}

        if (rulerPts.length > 0) {{
          ctx.strokeStyle = '#10B981';
          ctx.fillStyle = '#10B981';
          ctx.lineWidth = Math.max(2.5, w / 260);
          if (rulerPts.length === 2) {{
            ctx.beginPath();
            ctx.moveTo(rulerPts[0][0] * w, rulerPts[0][1] * h);
            ctx.lineTo(rulerPts[1][0] * w, rulerPts[1][1] * h);
            ctx.stroke();
          }}
          rulerPts.forEach(p => {{
            ctx.beginPath();
            ctx.arc(p[0] * w, p[1] * h, Math.max(5, w / 120), 0, Math.PI * 2);
            ctx.fill();
          }});
        }}
      }});
    }});
  }}

  function setMode(m) {{
    mode = m;
    [btnInspect, btnCompare, btnRuler].forEach(b => b.classList.remove('active'));
    if (m === 'inspect') {{ btnInspect.classList.add('active'); cv.style.cursor = 'crosshair'; }}
    else if (m === 'compare') {{ btnCompare.classList.add('active'); cv.style.cursor = 'ew-resize'; }}
    else {{
      btnRuler.classList.add('active');
      cv.style.cursor = 'crosshair';
      pxText.textContent = `Chấm 2 điểm trên vật chuẩn (${{KNOWN_CM}} cm) để đo khoảng cách pixel & tỉ lệ cm/px`;
    }}
    draw();
  }}

  document.getElementById('pills').addEventListener('click', e => {{
    const b = e.target.closest('.lp');
    if (!b) return;
    document.querySelectorAll('.lp').forEach(x => x.classList.remove('active'));
    b.classList.add('active');
    curLayer = b.dataset.k;
    draw();
  }});

  btnInspect.addEventListener('click', () => setMode('inspect'));
  btnCompare.addEventListener('click', () => setMode('compare'));
  btnRuler.addEventListener('click', () => {{ rulerPts = []; setMode('ruler'); }});

  function handleMove(clientX, clientY) {{
    const rect = cv.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    const nx = Math.min(1, Math.max(0, (clientX - rect.left) / rect.width));
    const ny = Math.min(1, Math.max(0, (clientY - rect.top) / rect.height));
    if (mode === 'compare' && dragging) {{
      splitX = nx;
      draw();
    }}
    if (mode !== 'ruler' && offOrig.width > 0 && offOrig.height > 0) {{
      const px = Math.min(offOrig.width - 1, Math.round(nx * (offOrig.width - 1)));
      const py = Math.min(offOrig.height - 1, Math.round(ny * (offOrig.height - 1)));
      const d = ctxOrig.getImageData(px, py, 1, 1).data;
      const [r, g, b] = [d[0], d[1], d[2]];
      const hex = '#' + [r, g, b].map(x => x.toString(16).padStart(2, '0')).join('').toUpperCase();
      const [h, s, v] = rgbToHsv(r, g, b);
      const [L, a, bb] = rgbToLab(r, g, b);
      sw.style.background = hex;
      pxText.textContent = `(${{px}}, ${{py}})  ${{hex}}  |  RGB(${{r}},${{g}},${{b}})  |  HSV(${{h}}°,${{s}}%,${{v}}%)  |  LAB(${{L}},${{a}},${{bb}})`;
    }}
  }}

  cv.addEventListener('pointerdown', e => {{
    const rect = cv.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    const nx = Math.min(1, Math.max(0, (e.clientX - rect.left) / rect.width));
    const ny = Math.min(1, Math.max(0, (e.clientY - rect.top) / rect.height));
    if (mode === 'compare') {{
      dragging = true;
      cv.setPointerCapture(e.pointerId);
      handleMove(e.clientX, e.clientY);
    }} else if (mode === 'ruler') {{
      if (rulerPts.length >= 2) rulerPts = [];
      rulerPts.push([nx, ny]);
      if (rulerPts.length === 2 && offOrig.width > 0) {{
        const dx = (rulerPts[1][0] - rulerPts[0][0]) * offOrig.width;
        const dy = (rulerPts[1][1] - rulerPts[0][1]) * offOrig.height;
        const dist = Math.hypot(dx, dy);
        const cmpx = dist > 1 ? (KNOWN_CM / dist) : 0;
        sw.style.background = '#10B981';
        pxText.textContent = `Khoảng cách: ${{dist.toFixed(1)}} px  |  Vật chuẩn: ${{KNOWN_CM}} cm  ->  Tỉ lệ: ${{cmpx.toFixed(5)}} cm/px`;
      }} else {{
        pxText.textContent = 'Đã chọn điểm 1 — chấm tiếp điểm 2 trên ảnh';
      }}
      draw();
    }}
  }});
  cv.addEventListener('pointermove', e => handleMove(e.clientX, e.clientY));
  cv.addEventListener('pointerup', () => {{ dragging = false; }});
  cv.addEventListener('pointercancel', () => {{ dragging = false; }});

  draw();
}})();
</script>
</body>
</html>"""
