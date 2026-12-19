# src/pipeline.py
"""
Logic xử lý giữa mô hình và giao diện (không phụ thuộc Streamlit để dễ kiểm thử):
  decode_image                : bytes ảnh -> BGR (xoay theo EXIF, thu nhỏ)
  merge_plate_fragments       : gộp các mảnh của cùng một đĩa
  compute_nutrition           : detections (+ hiệu chỉnh) -> bảng dinh dưỡng + tổng
  render_overlay              : vẽ mask, viền contour, bounding box và nhãn tiếng Việt
  build_image_comparison_html : tạo thanh trượt so sánh Ảnh gốc <-> Ảnh phân vùng (HTML/CSS/JS)
"""
import base64
import io
import unicodedata

import cv2
import numpy as np
from PIL import Image, ImageOps, ImageDraw, ImageFont

from detect import resize_max_side, alpha_blend_and_draw_contours, postprocess_mask_by_class

MAX_SIDE = 1280            # cạnh dài tối đa của ảnh đưa vào model
AMBIGUOUS_BELOW = 0.60     # độ tin cậy phân loại dưới mức này -> hiển thị 2 món khả dĩ
PLATE_GAP_RATIO = 0.04     # 2 mảnh cùng món cách nhau < 4% cạnh dài ảnh -> coi là cùng một đĩa

# Bảng màu BGR tươi sáng (xanh lá, cam, vàng hổ phách, xanh ngọc, hồng, tím...)
PALETTE = [
    (94, 197, 34),    # Emerald Green
    (22, 115, 249),   # Warm Orange
    (166, 184, 20),   # Teal
    (11, 158, 245),   # Amber
    (246, 130, 59),   # Royal Blue
    (153, 72, 236),   # Pink Rose
    (246, 92, 139),   # Purple
    (68, 68, 239),    # Red Coral
    (18, 204, 132),   # Lime Green
    (233, 165, 14),   # Sky Blue
]


# ──────────────────────────────────────────────────────────────
# Ảnh đầu vào
# ──────────────────────────────────────────────────────────────
def decode_image(image_bytes, max_side=MAX_SIDE):
    """bytes (jpg/png) -> ảnh BGR, đã xoay đúng chiều theo EXIF và thu nhỏ cạnh dài <= max_side."""
    pil = ImageOps.exif_transpose(Image.open(io.BytesIO(image_bytes))).convert("RGB")
    bgr = cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)
    return resize_max_side(bgr, max_side)


# ──────────────────────────────────────────────────────────────
# Gộp mảnh cùng đĩa
# ──────────────────────────────────────────────────────────────
def _boxes_near(a, b, gap):
    """True nếu hai box (x1, y1, x2, y2) chồng lên nhau hoặc cách nhau không quá `gap` pixel."""
    return not (a[2] + gap < b[0] or b[2] + gap < a[0] or
                a[3] + gap < b[1] or b[3] + gap < a[1])


def merge_plate_fragments(detections, calorie_calc, img_shape, gap_ratio=PLATE_GAP_RATIO):
    """
    Với món dạng đĩa/phần (mode = area, đơn vị đĩa/phần), nếu nhiều mảnh CÙNG TÊN MÓN nằm
    chồng lấn / sát nhau thì gộp thành một (hợp mask, hợp box). Hai đĩa cùng món nằm xa nhau
    vẫn được tính là hai phần ăn.
    """
    if not detections:
        return detections
    gap = gap_ratio * max(img_shape[:2])
    merged = []
    for det in sorted(detections, key=lambda d: -int(d["mask"].sum())):
        info = calorie_calc.get_info(det["class_name"])
        mergeable = info["mode"] == "area" and info["unit_vi"] in ("đĩa", "phần")
        target = None
        if mergeable:
            for g in merged:
                if g["class_name"] == det["class_name"] and _boxes_near(g["box"], det["box"], gap):
                    target = g
                    break
        if target is None:
            d = dict(det)
            d["mask"] = det["mask"].copy()
            d["fragments"] = 1
            merged.append(d)
        else:
            target["mask"] = np.maximum(target["mask"], det["mask"])
            b, nb = target["box"], det["box"]
            target["box"] = (min(b[0], nb[0]), min(b[1], nb[1]), max(b[2], nb[2]), max(b[3], nb[3]))
            target["fragments"] += 1
    merged.sort(key=lambda d: (d["box"][1] // 80, d["box"][0]))
    return merged


# ──────────────────────────────────────────────────────────────
# Tính dinh dưỡng
# ──────────────────────────────────────────────────────────────
def compute_nutrition(detections, calorie_calc, volume_estimator,
                      cm_per_px=0.0, size_factor=1.0, overrides=None,
                      dish_diameter_cm=0.0, depth_factor=1.0, depth_map=None,
                      img_bgr=None, compensate_crop=False):
    """
    overrides: danh sách (cùng độ dài detections) các dict {"name_vi": ..., "units": ...}
               do người dùng sửa trên giao diện; None = giữ nguyên kết quả model.
    Trả về (rows, totals). rows[i] tương ứng detections[i].
    """
    rows = []
    totals = {
        "calories": 0.0,
        "Total_Calorie": 0.0,
        "protein_g": 0.0,
        "carbs_g": 0.0,
        "fat_g": 0.0,
        "mass_g": 0.0,
        "weight_g": 0.0,
        "volume_cm3": 0.0,
        "surface_area_cm2": 0.0,
        "cnt_area": 0.0,
        "bbox_area": 0.0,
    }
    for i, det in enumerate(detections):
        ov = overrides[i] if overrides and i < len(overrides) else {}
        detected_vi = calorie_calc.get_info(det["class_name"])["name_vi"]
        name_vi = ov.get("name_vi") or detected_vi
        class_name = (calorie_calc.key_from_name_vi(name_vi)
                      if name_vi != detected_vi else det["class_name"])
        units = float(ov.get("units", 1.0))

        info = calorie_calc.get_info(class_name)
        corrected = name_vi != detected_vi
        eff_mask = det["mask"]
        if corrected and det.get("raw_mask") is not None:
            eff_mask = postprocess_mask_by_class(
                det["raw_mask"],
                class_name=class_name,
                img_bgr=img_bgr,
                container_mask=det.get("container_mask"),
                utensil_mask=det.get("utensil_mask"),
            )

        vol = volume_estimator.estimate(
            eff_mask, info,
            cm_per_px=cm_per_px,
            size_factor=size_factor,
            units=units,
            dish_diameter_cm=dish_diameter_cm,
            depth_factor=depth_factor,
            box=det.get("box") if not corrected else None,
            depth_map=depth_map,
            compensate_crop=compensate_crop,
            container_mask=det.get("container_mask"),
        )
        nutri = calorie_calc.calculate_item_nutrition(class_name, vol["weight_g"], vol["volume_cm3"])

        alt = det.get("alt_name")
        alt_conf = det.get("alt_confidence", 0.0)
        blur_warn = bool(det.get("blur_warning", False))
        ambiguous = bool(alt) and ((det["confidence"] < AMBIGUOUS_BELOW and alt_conf >= 0.20) or blur_warn)
        alt_vi = calorie_calc.get_info(alt)["name_vi"] if alt else ""

        nutri.update({
            "region": i + 1,
            "confidence": round(det["confidence"] * 100, 1),
            "seg_confidence": round(det.get("seg_confidence", 0.0) * 100, 1),
            "alt_vi": alt_vi if ambiguous else "",
            "alt_text": f"{alt_vi} ({round(alt_conf * 100)}%)" if ambiguous else "",
            "ambiguous": ambiguous,
            "units": units,
            "quantity_text": f"{units:g} {info['unit_vi']}",
            "bbox_x": vol["bbox_x"],
            "bbox_y": vol["bbox_y"],
            "bbox_area": vol["bbox_area"],
            "cnt_area": vol["cnt_area"],
            "perimeter_px": vol.get("perimeter_px", 0.0),
            "circularity": vol.get("circularity", 0.0),
            "area_ratio": vol["area_ratio"],
            "g_b": vol["g_b"],
            "tilt_angle_deg": vol.get("tilt_angle_deg", det.get("tilt_angle_deg", 0.0)),
            "is_steep_tilt": (
                bool(vol.get("is_steep_tilt", False))
                if corrected
                else bool(det.get("is_steep_tilt", vol.get("is_steep_tilt", False)))
            ),
            "tilt_clamped": bool(vol.get("tilt_clamped", False)),
            "mean_relief": vol.get("mean_relief", 0.72),
            "shape_mod": vol["shape_mod"],
            "L_ppx": vol["L_ppx"],
            "L_ppy": vol["L_ppy"],
            "effective_height_cm": vol["effective_height_cm"],
            "surface_area_cm2": vol["surface_area_cm2"],
            "area_cm2": vol["area_cm2"],
            "method": vol["method"],
            "clamped": vol["clamped"],
            "postprocess_iou": det.get("postprocess_iou", 1.0),
            "postprocess_dice": det.get("postprocess_dice", 1.0),
            "postprocess_label": det.get("postprocess_label", ""),
            "is_cropped": bool(vol.get("is_cropped", det.get("is_cropped", False))),
            "touched_edges_vi": vol.get("touched_edges_vi", det.get("touched_edges_vi", [])),
            "border_contact_ratio": float(vol.get("border_contact_ratio", det.get("border_contact_ratio", 0.0))),
            "visibility_ratio": float(vol.get("visibility_ratio", det.get("visibility_ratio", 1.0))),
            "missing_pct": float(vol.get("missing_pct", det.get("missing_pct", 0.0))),
            "crop_compensated": bool(vol.get("crop_compensated", False)),
            "is_small_distant": bool(det.get("is_small_distant", False)),
            "area_pct": float(det.get("area_pct", 0.0)),
            "zoom_refined": bool(det.get("zoom_refined", False)),
            "applied_rotation_deg": int(det.get("applied_rotation_deg", 0)),
            "blur_warning": blur_warn,
            "corrected": corrected,
        })
        rows.append(nutri)
        if units > 0:
            for k in totals:
                totals[k] += float(nutri.get(k) or 0.0)
    totals["Total_Calorie"] = calorie_calc.accumulate_total_calories(rows)
    totals["calories"] = totals["Total_Calorie"]
    return rows, totals


# ──────────────────────────────────────────────────────────────
# Vẽ kết quả (Segmentation Mask + Bounding Box + Nhãn tiếng Việt)
# ──────────────────────────────────────────────────────────────
def _load_font(size):
    for name in ["segoeui.ttf", "arial.ttf", "DejaVuSans.ttf",
                 "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]:
        try:
            return ImageFont.truetype(name, size)
        except Exception:
            continue
    return None


def draw_labels_rgb(img_bgr, labels):
    """
    Vẽ nhãn tiếng Việt có dấu dạng badge bo góc bằng PIL.
    labels: danh sách (x_anchor, y_anchor, text, bg_rgb)
    """
    rgb = cv2.cvtColor(img_bgr.astype(np.uint8), cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb)
    font = _load_font(max(13, pil.width // 48))
    draw = ImageDraw.Draw(pil, "RGBA")
    for item in labels:
        cx, cy, text = item[0], item[1], item[2]
        bg_rgb = item[3] if len(item) > 3 else (16, 185, 129)
        if font is None:
            text = unicodedata.normalize("NFD", text).encode("ascii", "ignore").decode()
            l, t, r, b = draw.textbbox((0, 0), text)
        else:
            l, t, r, b = draw.textbbox((0, 0), text, font=font)
        tw, th = r - l, b - t
        x = int(min(max(cx, 6), max(6, pil.width - tw - 14)))
        y = int(min(max(cy, 6), max(6, pil.height - th - 12)))
        box_rect = [x - 6, y - 4, x + tw + 8, y + th + 6]
        draw.rounded_rectangle(box_rect, radius=6, fill=(15, 23, 42, 220),
                               outline=(bg_rgb[0], bg_rgb[1], bg_rgb[2], 255), width=2)
        draw.text((x + 1, y), text, fill=(255, 255, 255, 255), font=font)
    return np.array(pil)


def _draw_corner_box(img, box, color, thickness=2, corner_len=16):
    """Vẽ khung Bounding Box kèm 4 góc đậm mang phong cách Computer Vision hiện đại."""
    x1, y1, x2, y2 = [int(v) for v in box]
    cv2.rectangle(img, (x1, y1), (x2, y2), color, max(1, thickness - 1), cv2.LINE_AA)
    cl = min(corner_len, max(6, (x2 - x1) // 4), max(6, (y2 - y1) // 4))
    t_bold = thickness + 2
    # 4 góc
    for (px, py, dx, dy) in [
        (x1, y1, cl, cl), (x2, y1, -cl, cl),
        (x1, y2, cl, -cl), (x2, y2, -cl, -cl),
    ]:
        cv2.line(img, (px, py), (px + dx, py), color, t_bold, cv2.LINE_AA)
        cv2.line(img, (px, py), (px, py + dy), color, t_bold, cv2.LINE_AA)


def render_overlay(img_bgr, detections, rows, show_boxes=True, show_masks=True, ref_card=None):
    """
    Tô mask (alpha_blending), vẽ viền contour (`cv2.drawContours` với `CHAIN_APPROX_NONE`),
    khung Bounding Box, tứ giác vật chuẩn (nếu có) và đặt nhãn tiếng Việt. Trả về ảnh RGB.
    """
    annotated = img_bgr.copy()
    labels = []
    for idx, (det, row) in enumerate(zip(detections, rows)):
        color_bgr = PALETTE[idx % len(PALETTE)]
        color_rgb = (int(color_bgr[2]), int(color_bgr[1]), int(color_bgr[0]))

        # Nếu người dùng đính chính tên món trên UI khác với tên gốc, áp dụng lại hậu kỳ mask theo class mới
        if row.get("corrected") and det.get("raw_mask") is not None:
            mask_u8 = postprocess_mask_by_class(
                det["raw_mask"],
                class_name=row.get("class_name"),
                img_bgr=img_bgr,
                container_mask=det.get("container_mask"),
                utensil_mask=det.get("utensil_mask"),
            )
        else:
            mask_u8 = (np.asarray(det["mask"]) > 0).astype(np.uint8)

        mask_bool = mask_u8 > 0

        if show_masks and mask_bool.any():
            alpha_blend_and_draw_contours(annotated, mask_u8, color_bgr, alpha=0.50)

        box = det.get("box")
        if show_boxes and box is not None:
            _draw_corner_box(annotated, box, color_bgr, thickness=2)

        # Đặt nhãn ở góc trên-trái của Bounding Box, đẩy tỷ lệ theo chiều cao ảnh để không bị thẻ góc trên che khuất
        h_img, w_img = annotated.shape[:2]
        safe_top_y = max(56, int(round(h_img * 0.14)))
        if box is not None:
            lx, ly = int(box[0]) + 8, max(8, int(box[1]) - max(28, int(round(h_img * 0.05))))
            if ly < safe_top_y and (lx < int(w_img * 0.42) or lx > int(w_img * 0.54)):
                ly = max(safe_top_y, int(box[1]) + 10)
                if lx < 12:
                    lx = 12
        else:
            contours, _ = cv2.findContours(
                mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
            )
            if not contours:
                continue
            M = cv2.moments(max(contours, key=cv2.contourArea))
            if M["m00"] <= 0:
                continue
            lx, ly = int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"])

        if row["units"] <= 0:
            label = f"#{row['region']} (bỏ qua)"
        elif row["corrected"]:
            label = f"#{row['region']} {row['name_vi']} • {row['calories']:.0f} kcal"
        elif row["ambiguous"]:
            label = f"#{row['region']} {row['name_vi']}/{row['alt_vi']}? ({row['confidence']}%)"
        else:
            label = f"#{row['region']} {row['name_vi']} {row['confidence']}%"
        labels.append((lx, ly, label, color_rgb))

    # Nếu tự động phát hiện được Thẻ chuẩn tham chiếu (ATM / ID Card), vẽ viền đa giác 4 đỉnh
    if ref_card and ref_card.get("found") and ref_card.get("quad"):
        q_pts = np.array(ref_card["quad"], dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(annotated, [q_pts], True, (255, 230, 0), 3, cv2.LINE_AA)
        rx1, ry1, _, _ = ref_card.get("box", (10, 30, 60, 60))
        labels.append((
            rx1,
            max(6, ry1 - 26),
            f"Thẻ chuẩn 8.56cm ({ref_card['cm_per_px']:.4f} cm/px)",
            (14, 165, 233),
        ))

    return draw_labels_rgb(annotated, labels)


# ──────────────────────────────────────────────────────────────
# Thanh trượt kéo so sánh ảnh (Before / After Image Comparison Slider)
# ──────────────────────────────────────────────────────────────
def _rgb_to_jpeg_b64(rgb_arr, quality=88):
    pil = Image.fromarray(rgb_arr.astype(np.uint8))
    buf = io.BytesIO()
    pil.save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def build_image_comparison_html(orig_rgb, seg_rgb, max_height_px=500):
    """
    Trả về chuỗi HTML độc lập chứa thanh trượt so sánh Ảnh gốc (trái) và Ảnh đã phân vùng (phải).
    Khung so sánh giữ đúng tỷ lệ khung hình thực (aspect-ratio = w / h) để không sinh viền đen thừa
    và đảm bảo hành trình kéo 0% -> 100% khớp 1:1 với bề ngang bức ảnh trên mọi kích thước màn hình.
    Trả về (html_str, iframe_height).
    """
    h, w = orig_rgb.shape[:2]
    b64_orig = _rgb_to_jpeg_b64(orig_rgb)
    b64_seg = _rgb_to_jpeg_b64(seg_rgb)
    display_h = int(min(max_height_px, max(260, round(600 * h / max(1, w)))))
    max_stage_w = int(max(240, round(max_height_px * w / max(1, h))))

    html = f"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@500;600;700;800&display=swap" rel="stylesheet">
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; user-select: none; }}
  html, body {{
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    font-feature-settings: "cv02", "cv03", "cv04", "cv11";
    -webkit-font-smoothing: antialiased;
    background: transparent;
    padding: 2px 2px 6px 2px;
    overflow: hidden;
  }}
  .cmp-stage {{
    width: 100%;
    display: flex;
    justify-content: center;
  }}
  .cmp-wrap {{
    position: relative;
    width: 100%;
    max-width: {max_stage_w}px;
    aspect-ratio: {w} / {h};
    max-height: {max_height_px}px;
    border-radius: 16px;
    border: 1px solid #E2E8F0;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04), 0 8px 24px -6px rgba(15, 23, 42, 0.10);
    overflow: hidden;
    background: #0F172A;
    transition: box-shadow 180ms cubic-bezier(0.16, 1, 0.3, 1), border-color 180ms ease;
  }}
  .cmp-wrap:focus-within {{
    border-color: #059669;
    box-shadow: 0 0 0 3px rgba(5, 150, 105, 0.24), 0 8px 24px -6px rgba(15, 23, 42, 0.14);
  }}
  .cmp-wrap img {{
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    object-fit: fill;
    display: block;
    pointer-events: none;
  }}
  .img-before {{
    clip-path: inset(0 50% 0 0);
  }}
  .divider {{
    position: absolute;
    top: 0; bottom: 0;
    left: 50%;
    width: 2px;
    background: rgba(255, 255, 255, 0.94);
    box-shadow: 0 0 10px rgba(15, 23, 42, 0.55);
    transform: translateX(-50%);
    pointer-events: none;
  }}
  .handle {{
    position: absolute;
    top: 50%; left: 50%;
    transform: translate(-50%, -50%);
    width: 42px; height: 42px;
    border-radius: 50%;
    background: rgba(15, 23, 42, 0.86);
    backdrop-filter: blur(10px);
    -webkit-backdrop-filter: blur(10px);
    border: 2px solid #FFFFFF;
    box-shadow: 0 4px 16px rgba(15, 23, 42, 0.36);
    display: flex;
    align-items: center;
    justify-content: center;
    color: #FFFFFF;
    pointer-events: none;
    transition: transform 150ms cubic-bezier(0.16, 1, 0.3, 1), background 150ms ease;
  }}
  .cmp-wrap:hover .handle {{
    transform: translate(-50%, -50%) scale(1.06);
    background: rgba(4, 120, 87, 0.92);
  }}
  .tag {{
    position: absolute;
    top: 12px;
    padding: 6px 12px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 600;
    letter-spacing: -0.01em;
    line-height: 1.2;
    white-space: nowrap;
    color: #FFFFFF;
    background-color: #0F172A;
    pointer-events: none;
  }}
  .tag-left {{
    left: 12px;
    background-color: #0F172A;
    border: 1px solid rgba(255, 255, 255, 0.24);
  }}
  .tag-right {{
    right: 12px;
    background-color: #047857;
    border: 1px solid rgba(167, 243, 208, 0.42);
  }}
  .slider {{
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    opacity: 0;
    cursor: ew-resize;
    touch-action: pan-y;
    z-index: 10;
  }}
</style>
</head>
<body>
  <div class="cmp-stage">
    <div class="cmp-wrap" id="cmp">
      <img src="data:image/jpeg;base64,{b64_seg}" alt="Ảnh đã phân vùng thực thể">
      <img src="data:image/jpeg;base64,{b64_orig}" class="img-before" id="beforeImg" alt="Ảnh gốc đầu vào">
      <div class="divider" id="divLine"></div>
      <div class="handle" id="handleBtn">
        <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
          <polyline points="15 18 9 12 15 6" transform="translate(-4, 0)"/><polyline points="9 18 15 12 9 6" transform="translate(4, 0)"/>
        </svg>
      </div>
      <span class="tag tag-left">Ảnh gốc đầu vào</span>
      <span class="tag tag-right">Biên phân vùng AI</span>
      <input type="range" min="0" max="100" value="50" class="slider" id="rangeInput"
             aria-label="Kéo thanh trượt để đối chiếu ảnh gốc và ảnh đã phân vùng thực thể">
    </div>
  </div>
  <script>
    const range = document.getElementById('rangeInput');
    const before = document.getElementById('beforeImg');
    const line = document.getElementById('divLine');
    const handle = document.getElementById('handleBtn');
    function updatePos(val) {{
      const pct = Math.min(100, Math.max(0, Number(val)));
      before.style.clipPath = `inset(0 ${{100 - pct}}% 0 0)`;
      line.style.left = pct + '%';
      handle.style.left = pct + '%';
    }}
    range.addEventListener('input', (e) => updatePos(e.target.value));
    range.addEventListener('change', (e) => updatePos(e.target.value));
  </script>
</body>
</html>"""
    return html, display_h + 12
