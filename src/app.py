import os
import sys
import io
import json
import base64
import importlib
import html as html_lib
import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import streamlit as st
from PIL import Image

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import cv2
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from detect import (
    FoodSegmenter,
    build_cv_pipeline_stages,
)
from volume import (
    VolumeEstimator,
    detect_reference_card,
    estimate_monocular_depth_map,
)
from calorie import (
    CalorieCalculator,
    ACTIVITY_LEVELS,
    MEAL_TARGETS,
    estimate_daily_energy,
    evaluate_level,
)
from pipeline import (
    decode_image,
    merge_plate_fragments,
    compute_nutrition,
    render_overlay,
    build_image_comparison_html,
)
from cv_studio import (
    run_cv_studio_pipeline,
    build_cv_studio_canvas_html,
)
import ui_styles
importlib.reload(ui_styles)
from ui_styles import APP_CSS

st.set_page_config(
    page_title="NutriVision AI – Nhận diện Món ăn Việt Nam & Tính Calo",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def render_html(raw_html: str) -> None:
    cleaned = "\n".join(line.strip() for line in raw_html.splitlines() if line.strip())
    if cleaned:
        st.markdown(cleaned, unsafe_allow_html=True)


st.html(APP_CSS)

FONT_STACK_INTER = "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif"

COLOR_CALO = "#EF4444"
COLOR_PRO = "#3B82F6"
COLOR_CARB = "#F59E0B"
COLOR_FAT = "#8B5CF6"

GOAL_OPTIONS = [
    "Giảm cân (-15% Calo)",
    "Giữ cân (Duy trì)",
    "Tăng cơ (+12% Calo)",
]

SCENE_MODE_OPTIONS = {
    "Tự động": "auto",
    "Mâm cơm nhiều món": "tray",
    "Món ăn đơn lẻ": "single",
}

NAV_VISION = "Nhận diện & Tính Calo"
NAV_STUDIO = "Xử lý ảnh"
NAV_MENU = "Gợi ý Thực đơn"
NAV_EVAL = "Mô hình & Đánh giá"
NAV_OPTIONS = [NAV_VISION, NAV_STUDIO, NAV_MENU, NAV_EVAL]

AUTO_DISH_CALIBRATION = {
    "Phở":        {"diameter_cm": 20.0, "depth_cm": 2.0},
    "Phở bò":     {"diameter_cm": 20.0, "depth_cm": 2.0},
    "Bún bò Huế": {"diameter_cm": 20.0, "depth_cm": 2.2},
    "Bún riêu":   {"diameter_cm": 19.5, "depth_cm": 2.1},
    "Cơm tấm":    {"diameter_cm": 22.0, "depth_cm": 1.2},
    "Bánh cuốn":  {"diameter_cm": 21.0, "depth_cm": 0.8},
    "Xôi xéo":    {"diameter_cm": 16.0, "depth_cm": 1.1},
    "Bánh mì":    {"diameter_cm": 18.0, "depth_cm": 3.0},
    "Gỏi cuốn":   {"diameter_cm": 16.0, "depth_cm": 2.5},
    "Bánh xèo":   {"diameter_cm": 22.0, "depth_cm": 1.8},
    "Bánh bèo":   {"diameter_cm": 12.0, "depth_cm": 1.5},
}

DEFAULT_MANUAL_DIAMETER = 0.0
DEFAULT_MANUAL_DEPTH = 1.0
DEFAULT_SIZE_LABEL = "Vừa (1.0×)"
DEFAULT_CM_PER_PX = 0.0
DEFAULT_CONF_THRESH = 0.20
DEFAULT_CONTEXT_W = 0.35
DEFAULT_MERGE_PLATES = True


def resolve_dish_calibration(
    dish_name_vi: str,
    info: dict[str, Any],
    manual_diameter_cm: float,
    manual_depth_factor: float,
    cm_per_px: float,
    detected_card_cm_px: float = 0.0,
):
    auto_spec = AUTO_DISH_CALIBRATION.get(
        dish_name_vi,
        {"diameter_cm": 20.0, "depth_cm": float(info.get("height_cm", 1.5))},
    )
    auto_diam = float(auto_spec["diameter_cm"])
    auto_depth_cm = float(auto_spec["depth_cm"])
    csv_height = max(0.2, float(info.get("height_cm", 1.5)))

    diameter_overridden = abs(float(manual_diameter_cm) - DEFAULT_MANUAL_DIAMETER) > 1e-4
    depth_overridden = abs(float(manual_depth_factor) - DEFAULT_MANUAL_DEPTH) > 1e-4
    px_overridden = float(cm_per_px) > 0.0
    card_detected = (not px_overridden) and (float(detected_card_cm_px) > 0.0)

    eff_diam = float(manual_diameter_cm) if diameter_overridden else auto_diam
    eff_depth_factor = float(manual_depth_factor) if depth_overridden else (auto_depth_cm / csv_height)
    eff_depth_cm = csv_height * eff_depth_factor

    is_manual = diameter_overridden or depth_overridden or px_overridden
    if px_overridden:
        status_label = f"{cm_per_px:.4f} cm/px"
    elif card_detected:
        status_label = f"Thẻ ATM ({detected_card_cm_px:.4f} cm/px)"
    elif is_manual:
        status_label = f"Ø {eff_diam:g} cm • sâu {eff_depth_cm:.1f} cm"
    else:
        status_label = f"Ø {auto_diam:g} cm • sâu {auto_depth_cm:g} cm"

    return eff_diam, eff_depth_factor, status_label, is_manual


@st.cache_data(show_spinner=False)
def discover_sample_images() -> dict[str, dict[str, str]]:
    here = Path(__file__).resolve().parent
    test_root = here.parent / "data" / "selected" / "Test"
    if not test_root.exists():
        test_root = Path.cwd() / "data" / "selected" / "Test"
    if not test_root.exists():
        return {}

    samples: dict[str, dict[str, str]] = {}
    preferred = [
        ("Pho", "Phở", "~387 kcal"),
        ("Com tam", "Cơm tấm", "~747 kcal"),
        ("Bun bo Hue", "Bún bò Huế", "~485 kcal"),
        ("Banh mi", "Bánh mì", "~427 kcal"),
        ("Goi cuon", "Gỏi cuốn", "~80 kcal"),
        ("Bun rieu", "Bún riêu", "~427 kcal"),
        ("Banh cuon", "Bánh cuốn", "~302 kcal"),
        ("Banh xeo", "Bánh xèo", "~318 kcal"),
        ("Xoi xeo", "Xôi xéo", "~388 kcal"),
        ("Banh beo", "Bánh bèo", "~39 kcal"),
    ]
    for folder_name, dish_vi, est_kcal in preferred:
        folder = test_root / folder_name
        if folder.is_dir():
            files = sorted(folder.glob("*.jpg"))
            if files:
                samples[dish_vi] = {"path": str(files[0]), "kcal_hint": est_kcal}
    return samples


@st.cache_data(show_spinner=False, max_entries=16)
def load_sample_card_b64(path_str: str, target_w: int = 480, target_h: int = 360) -> str:
    raw_bytes = Path(path_str).read_bytes()
    bgr = decode_image(raw_bytes, max_side=720)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    target_ratio = target_w / float(target_h)
    cur_ratio = w / float(max(1, h))
    if cur_ratio > target_ratio:
        new_w = int(round(h * target_ratio))
        x0 = max(0, (w - new_w) // 2)
        crop = rgb[:, x0:x0 + new_w]
    else:
        new_h = int(round(w / target_ratio))
        y0 = max(0, (h - new_h) // 2)
        crop = rgb[y0:y0 + new_h, :]
    resized = cv2.resize(crop, (target_w, target_h), interpolation=cv2.INTER_AREA)
    buf = io.BytesIO()
    Image.fromarray(resized).save(buf, format="JPEG", quality=88)
    return base64.b64encode(buf.getvalue()).decode("ascii")


@st.cache_data(show_spinner=False, max_entries=8)
def load_padded_chart_image(path_str: str, target_w: int = 1200, target_h: int = 860) -> np.ndarray:
    canvas = np.full((target_h, target_w, 3), 255, dtype=np.uint8)
    data = np.fromfile(path_str, dtype=np.uint8)
    bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if bgr is None:
        return canvas
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    scale = min(target_w / float(max(1, w)), target_h / float(max(1, h)))
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)
    y0 = (target_h - nh) // 2
    x0 = (target_w - nw) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = resized
    return canvas


@st.cache_resource(show_spinner="Đang khởi tạo mô hình…")
def load_pipeline():
    here = Path(__file__).resolve().parent

    def find(name: str) -> str:
        for base in [here.parent / "models", Path.cwd() / "models", here / "models", here]:
            p = base / name
            if p.exists():
                return str(p)
        raise FileNotFoundError(name)

    seg_path = find("food_seg.pt")
    cls_path = find("food_cls.pt")
    segmenter = FoodSegmenter(seg_model_path=seg_path, cls_model_path=cls_path)
    segmenter.warmup()
    return segmenter, VolumeEstimator(), CalorieCalculator(), seg_path, cls_path


@st.cache_data(show_spinner=False, max_entries=16)
def load_image(img_hash: str, _image_bytes: bytes):
    return decode_image(_image_bytes)


@st.cache_data(show_spinner=False, max_entries=16)
def run_inference(
    img_hash: str,
    conf: float,
    context_w: float,
    group_dishes: bool,
    scene_mode: str,
    apply_clahe: bool,
    _image_bytes: bytes,
):
    segmenter, _, _, _, _ = load_pipeline()
    img = load_image(img_hash, _image_bytes)
    _, detections = segmenter.predict(
        img,
        conf_threshold=conf,
        context_weight=context_w,
        group_dishes=group_dishes,
        scene_mode=scene_mode,
        apply_clahe=apply_clahe,
    )
    return detections, dict(segmenter.last_timing_ms)


@st.cache_data(show_spinner=False, max_entries=12)
def run_cached_cv_studio(
    img_hash: str,
    params_json: str,
    conf: float,
    context_w: float,
    group_dishes: bool,
    scene_mode: str,
    apply_clahe: bool,
    _image_bytes: bytes,
) -> dict[str, Any]:
    seg_m, _, cal_m, _, _ = load_pipeline()
    bgr = load_image(img_hash, _image_bytes)
    params_dict = json.loads(params_json)
    precomputed_dl = None
    if not params_dict.get("warp_points"):
        raw_dets, timing_dl = run_inference(
            img_hash,
            conf,
            context_w,
            group_dishes,
            scene_mode,
            apply_clahe,
            _image_bytes,
        )
        resolved_sc = timing_dl.get("resolved_scene_mode", "single")
        dets_dl = (
            merge_plate_fragments(raw_dets, cal_m, bgr.shape)
            if (group_dishes and raw_dets and resolved_sc == "single")
            else list(raw_dets)
        )
        precomputed_dl = (dets_dl, timing_dl)
    return run_cv_studio_pipeline(bgr, params_dict, seg_m, cal_m, precomputed_dl=precomputed_dl)


try:
    segmenter, volume_estimator, calorie_calc, seg_model_file, cls_model_file = load_pipeline()
except FileNotFoundError as e:
    st.error(f"Không tìm thấy mô hình: {e}. Vui lòng kiểm tra thư mục models/.")
    st.stop()


# ══════════════════════════════════════════════════════════════
# TRẠNG THÁI HỒ SƠ CÁ NHÂN
# ══════════════════════════════════════════════════════════════
_cur_sex = st.session_state.get("pf_sex", "Nam")
_cur_age = st.session_state.get("pf_age", 22)
_cur_height = st.session_state.get("pf_height", 168.0)
_cur_weight = st.session_state.get("pf_weight", 62.0)
_cur_activity = st.session_state.get("pf_activity", list(ACTIVITY_LEVELS.keys())[1])
_cur_goal = st.session_state.get("pf_goal", GOAL_OPTIONS[1])

daily_stats_pre = estimate_daily_energy(_cur_sex, _cur_age, _cur_weight, _cur_height, _cur_activity, _cur_goal)
bmi_val = daily_stats_pre["bmi"]
target_kcal = daily_stats_pre["target_kcal"]


# ══════════════════════════════════════════════════════════════
# THANH ĐẦU TRANG TỐI GIẢN (TÊN DỰ ÁN + ĐIỀU HƯỚNG + HỒ SƠ & CẤU HÌNH)
# ══════════════════════════════════════════════════════════════
top_brand, top_nav, top_prof, top_cfg = st.columns([0.92, 3.12, 0.98, 0.66], gap="small", vertical_alignment="center")

with top_brand:
    render_html('<div class="nv-brand"><h1 class="nv-brand-title">NutriVision AI</h1></div>')

with top_nav:
    active_nav = st.segmented_control(
        "Điều hướng",
        options=NAV_OPTIONS,
        default=NAV_VISION,
        required=True,
        width="stretch",
        label_visibility="collapsed",
        key="main_nav_bar",
    ) or NAV_VISION

with top_prof:
    with st.popover(f"Hồ sơ • {target_kcal:,} kcal", width="stretch"):
        p_c1, p_c2 = st.columns(2)
        with p_c1:
            sex = st.selectbox("Giới tính", ["Nam", "Nữ"], index=0, key="pf_sex")
            height_cm = st.number_input("Chiều cao (cm)", min_value=120.0, max_value=220.0, value=168.0, step=1.0, format="%.0f", key="pf_height")
        with p_c2:
            age = st.number_input("Tuổi", min_value=10, max_value=90, value=22, step=1, key="pf_age")
            weight_kg = st.number_input("Cân nặng (kg)", min_value=30.0, max_value=200.0, value=62.0, step=0.5, format="%.1f", key="pf_weight")
        activity = st.selectbox("Mức độ vận động", list(ACTIVITY_LEVELS.keys()), index=1, key="pf_activity")
        goal = st.selectbox("Mục tiêu", GOAL_OPTIONS, index=1, key="pf_goal")
        live_stats = estimate_daily_energy(sex, age, weight_kg, height_cm, activity, goal)
        st.caption(
            f"BMI {live_stats['bmi']} ({live_stats['bmi_category']}) • "
            f"TDEE {live_stats['tdee']:,} kcal • Mục tiêu {live_stats['target_kcal']:,} kcal/ngày"
        )

with top_cfg:
    with st.popover("Cấu hình", width="stretch"):
        scene_label = st.selectbox("Bối cảnh ảnh", list(SCENE_MODE_OPTIONS.keys()), index=0, key="cfg_scene")
        selected_scene_mode = SCENE_MODE_OPTIONS[scene_label]

        c_adv1, c_adv2 = st.columns(2)
        with c_adv1:
            use_clahe = st.checkbox("Cân bằng CLAHE", value=True, key="cfg_clahe")
        with c_adv2:
            auto_detect_card = st.checkbox("Dò thẻ ATM", value=True, key="cfg_card")

        size_label = st.select_slider(
            "Cỡ khẩu phần",
            options=["Nhỏ (0.8×)", "Vừa (1.0×)", "Lớn (1.25×)"],
            value=DEFAULT_SIZE_LABEL,
            key="cfg_size",
        )
        size_factor = {"Nhỏ (0.8×)": 0.8, "Vừa (1.0×)": 1.0, "Lớn (1.25×)": 1.25}[size_label]

        manual_diameter_cm = st.slider(
            "Đường kính bát/đĩa (cm, 0 = Tự động)",
            min_value=0.0,
            max_value=32.0,
            value=DEFAULT_MANUAL_DIAMETER,
            step=0.5,
            key="cfg_diam",
        )
        manual_depth_factor = st.slider(
            "Hệ số độ sâu (1.0 = Tự động)",
            min_value=0.4,
            max_value=2.2,
            value=DEFAULT_MANUAL_DEPTH,
            step=0.1,
            key="cfg_depth",
        )
        cm_per_px = st.number_input(
            "Tỉ lệ cm/pixel (0 = Tự động)",
            min_value=0.0,
            max_value=1.0,
            value=DEFAULT_CM_PER_PX,
            step=0.005,
            format="%.4f",
            key="cfg_cmpx",
        )
        conf_thresh = st.slider(
            "Ngưỡng tin cậy",
            min_value=0.05,
            max_value=0.95,
            value=DEFAULT_CONF_THRESH,
            step=0.05,
            key="cfg_conf",
        )
        context_w = st.slider(
            "Trọng số ngữ cảnh",
            min_value=0.0,
            max_value=0.8,
            value=DEFAULT_CONTEXT_W,
            step=0.05,
            key="cfg_ctx",
        )
        merge_plates = st.checkbox("Gom cụm cùng đĩa", value=DEFAULT_MERGE_PLATES, key="cfg_merge")

render_html('<div class="nv-top-divider"></div>')

daily_stats = estimate_daily_energy(sex, age, weight_kg, height_cm, activity, goal)
bmi_val = daily_stats["bmi"]
bmi_cat = daily_stats["bmi_category"]
tdee_val = daily_stats["tdee"]
target_kcal = daily_stats["target_kcal"]

sample_map = discover_sample_images()


def _compute_active_meal(image_bytes: bytes) -> dict[str, Any]:
    img_hash = hashlib.md5(image_bytes).hexdigest()
    img_bgr = load_image(img_hash, image_bytes)
    img_orig_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    raw_detections, timing_info = run_inference(
        img_hash,
        conf_thresh,
        context_w,
        merge_plates,
        selected_scene_mode,
        use_clahe,
        image_bytes,
    )
    resolved_scene = timing_info.get("resolved_scene_mode", "single")
    detections = (
        merge_plate_fragments(raw_detections, calorie_calc, img_bgr.shape)
        if (merge_plates and raw_detections and resolved_scene == "single")
        else list(raw_detections)
    )

    combined_food_mask = np.zeros(img_bgr.shape[:2], dtype=np.uint8)
    for d in detections:
        combined_food_mask = np.maximum(combined_food_mask, (np.asarray(d["mask"]) > 0).astype(np.uint8))

    ref_card_info = (
        detect_reference_card(img_bgr, exclude_mask=combined_food_mask)
        if auto_detect_card
        else {"found": False, "cm_per_px": 0.0}
    )
    detected_card_px_scale = float(ref_card_info["cm_per_px"]) if ref_card_info.get("found") else 0.0
    effective_cm_per_px = float(cm_per_px) if cm_per_px > 0 else detected_card_px_scale

    depth_norm_map, depth_heatmap_rgb = estimate_monocular_depth_map(
        img_bgr, masks=[d["mask"] for d in detections]
    )

    editor_state_key = (
        f"overrides_{img_hash}_{conf_thresh}_{context_w}_{merge_plates}_{selected_scene_mode}_{use_clahe}_{len(detections)}"
    )
    saved_overrides = st.session_state.get(editor_state_key)

    nutrition_results: list[dict[str, Any]] = []
    totals: dict[str, float] = {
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

    for idx, det in enumerate(detections):
        ov = saved_overrides[idx] if saved_overrides and idx < len(saved_overrides) else {}
        detected_vi = calorie_calc.get_info(det["class_name"])["name_vi"]
        dish_vi = ov.get("name_vi") or detected_vi
        cls_key = calorie_calc.key_from_name_vi(dish_vi) if dish_vi != detected_vi else det["class_name"]
        info = calorie_calc.get_info(cls_key)

        eff_diam, eff_depth_factor, calib_status, is_manual_calib = resolve_dish_calibration(
            dish_vi,
            info,
            manual_diameter_cm=manual_diameter_cm,
            manual_depth_factor=manual_depth_factor,
            cm_per_px=cm_per_px,
            detected_card_cm_px=detected_card_px_scale,
        )

        single_rows, _ = compute_nutrition(
            [det],
            calorie_calc,
            volume_estimator,
            cm_per_px=effective_cm_per_px,
            size_factor=size_factor,
            overrides=[ov] if ov else None,
            dish_diameter_cm=eff_diam,
            depth_factor=eff_depth_factor,
            depth_map=depth_norm_map,
        )
        row_item = single_rows[0]
        row_item["region"] = idx + 1
        row_item["ref_diameter_cm"] = eff_diam
        row_item["calib_status"] = calib_status
        row_item["is_manual_calib"] = is_manual_calib

        nutrition_results.append(row_item)
        if row_item["units"] > 0:
            for k in totals:
                totals[k] += float(row_item.get(k) or 0.0)

    totals["Total_Calorie"] = round(totals["calories"], 1)
    totals["calories"] = totals["Total_Calorie"]
    active_results = [r for r in nutrition_results if r["units"] > 0]

    return {
        "img_bgr": img_bgr,
        "img_orig_rgb": img_orig_rgb,
        "detections": detections,
        "timing_info": timing_info,
        "ref_card_info": ref_card_info,
        "depth_heatmap_rgb": depth_heatmap_rgb,
        "editor_state_key": editor_state_key,
        "saved_overrides": saved_overrides,
        "nutrition_results": nutrition_results,
        "active_results": active_results,
        "totals": totals,
    }


# ══════════════════════════════════════════════════════════════
# VIEW 1: NHẬN DIỆN & TÍNH CALO
# ══════════════════════════════════════════════════════════════
if active_nav == NAV_VISION:
    def _activate_upload() -> None:
        st.session_state["img_source"] = "upload"
        st.session_state.pop("selected_sample_dish", None)

    def _activate_camera() -> None:
        st.session_state["img_source"] = "camera"
        st.session_state.pop("selected_sample_dish", None)

    def _pick_sample(dish_name: str) -> None:
        st.session_state["img_source"] = "sample"
        st.session_state["selected_sample_dish"] = dish_name
        if dish_name in sample_map:
            st.session_state["active_image_bytes"] = Path(sample_map[dish_name]["path"]).read_bytes()

    def _clear_sample() -> None:
        st.session_state.pop("selected_sample_dish", None)
        st.session_state.pop("active_image_bytes", None)
        st.session_state["img_source"] = "upload"

    up_col, cam_col = st.columns([4.7, 0.9], gap="small", vertical_alignment="center")
    with up_col:
        uploaded_file = st.file_uploader(
            "Tải ảnh món ăn (JPG, PNG)",
            type=["jpg", "jpeg", "png"],
            key="uploader",
            label_visibility="collapsed",
            on_change=_activate_upload,
        )
    with cam_col:
        with st.popover("Chụp ảnh", width="stretch"):
            camera_photo = st.camera_input(
                "Chụp ảnh bữa ăn",
                key="camera",
                on_change=_activate_camera,
            )

    active_src = st.session_state.get("img_source", "upload")
    chosen_sample = st.session_state.get("selected_sample_dish")

    if active_src == "sample" and isinstance(chosen_sample, str) and chosen_sample in sample_map:
        st.session_state["active_image_bytes"] = Path(sample_map[chosen_sample]["path"]).read_bytes()
    elif active_src == "camera" and camera_photo is not None:
        st.session_state["active_image_bytes"] = camera_photo.getvalue()
    elif uploaded_file is not None:
        st.session_state["active_image_bytes"] = uploaded_file.getvalue()
    elif camera_photo is not None:
        st.session_state["active_image_bytes"] = camera_photo.getvalue()

    image_bytes: bytes | None = st.session_state.get("active_image_bytes")

    if image_bytes is not None and sample_map:
        quick_dishes = list(sample_map.keys())[:6]
        if isinstance(chosen_sample, str) and chosen_sample not in quick_dishes and chosen_sample in sample_map:
            quick_dishes = [chosen_sample] + quick_dishes[:5]
        default_pill = chosen_sample if (active_src == "sample" and isinstance(chosen_sample, str) and chosen_sample in quick_dishes) else None
        q_col1, q_col2 = st.columns([4.7, 0.9], gap="small", vertical_alignment="center")
        with q_col1:
            picked_pill = st.pills(
                "Mẫu thử",
                options=quick_dishes,
                default=default_pill,
                key="quick_sample_pills",
                label_visibility="collapsed",
            )
            if isinstance(picked_pill, str) and picked_pill != chosen_sample:
                _pick_sample(picked_pill)
                st.rerun()
        with q_col2:
            if active_src == "sample" and chosen_sample:
                st.button("Đổi ảnh", width="stretch", on_click=_clear_sample)

    if image_bytes is not None:
        try:
            with st.spinner("Đang phân tích…"):
                meal_state = _compute_active_meal(image_bytes)

            img_bgr = meal_state["img_bgr"]
            img_orig_rgb = meal_state["img_orig_rgb"]
            detections = meal_state["detections"]
            timing_info = meal_state["timing_info"]
            ref_card_info = meal_state["ref_card_info"]
            depth_heatmap_rgb = meal_state["depth_heatmap_rgb"]
            editor_state_key = meal_state["editor_state_key"]
            saved_overrides = meal_state["saved_overrides"]
            nutrition_results = meal_state["nutrition_results"]
            active_results = meal_state["active_results"]
            totals = meal_state["totals"]

            col_left, col_right = st.columns([1.08, 1.0], gap="medium")

            with col_left:
                with st.container(border=True):
                    if detections:
                        ctrl_c1, ctrl_c2, ctrl_c3 = st.columns([3.0, 0.72, 0.78], vertical_alignment="center")
                        with ctrl_c1:
                            view_options = ["So sánh kéo", "Song song", "Độ nổi 3D"]
                            view_mode = st.segmented_control(
                                "Chế độ xem",
                                options=view_options,
                                default=view_options[0],
                                required=True,
                                label_visibility="collapsed",
                                key="view_mode_seg",
                            ) or view_options[0]
                        with ctrl_c2:
                            show_masks = st.checkbox("Mask", value=True)
                        with ctrl_c3:
                            show_boxes = st.checkbox("Khung", value=True)

                        annotated_rgb = render_overlay(
                            img_bgr,
                            detections,
                            nutrition_results,
                            show_boxes=show_boxes,
                            show_masks=show_masks,
                            ref_card=ref_card_info if ref_card_info.get("found") else None,
                        )

                        if view_mode == "So sánh kéo":
                            cmp_html, _ = build_image_comparison_html(img_orig_rgb, annotated_rgb, max_height_px=430)
                            st.iframe(
                                cmp_html,
                                height="content",
                                alt="So sánh ảnh gốc và ảnh phân vùng",
                            )
                        elif view_mode == "Độ nổi 3D":
                            d_c1, d_c2 = st.columns(2)
                            with d_c1:
                                st.image(annotated_rgb, caption="Phân vùng", alt="Ảnh phân vùng thực thể", width="stretch")
                            with d_c2:
                                st.image(depth_heatmap_rgb, caption="Độ nổi bề mặt", alt="Bản đồ độ nổi bề mặt", width="stretch")
                        else:
                            sub_l, sub_r = st.columns(2)
                            with sub_l:
                                st.image(img_orig_rgb, caption="Ảnh gốc", alt="Ảnh gốc đầu vào", width="stretch")
                            with sub_r:
                                st.image(annotated_rgb, caption="Phân vùng", alt="Ảnh đã nhận diện món ăn", width="stretch")
                    else:
                        st.image(img_orig_rgb, alt="Ảnh tải lên chưa phát hiện món ăn", width="stretch")

                if detections:
                    with st.expander("Chỉnh sửa kết quả", expanded=False):
                        default_dishes = [
                            (saved_overrides[i]["name_vi"] if saved_overrides and i < len(saved_overrides)
                             else calorie_calc.get_info(d["class_name"])["name_vi"])
                            for i, d in enumerate(detections)
                        ]
                        default_units = [
                            (float(saved_overrides[i]["units"]) if saved_overrides and i < len(saved_overrides) else 1.0)
                            for i in range(len(detections))
                        ]
                        base_df = pd.DataFrame({
                            "Vùng": [f"#{i + 1}" for i in range(len(detections))],
                            "Món ăn": default_dishes,
                            "Độ tin cậy": [f"{round(d['confidence'] * 100, 1)}%" for d in detections],
                            "Số lượng": default_units,
                        })
                        edited_df = st.data_editor(
                            base_df,
                            key=f"editor_widget_{editor_state_key}",
                            hide_index=True,
                            width="stretch",
                            num_rows="fixed",
                            column_config={
                                "Vùng": st.column_config.TextColumn("Vùng", disabled=True, width="small"),
                                "Món ăn": st.column_config.SelectboxColumn(
                                    "Món ăn", options=calorie_calc.dish_names_vi(), required=True
                                ),
                                "Độ tin cậy": st.column_config.TextColumn("Độ tin cậy", disabled=True, width="small"),
                                "Số lượng": st.column_config.NumberColumn(
                                    "Số lượng", min_value=0.0, max_value=50.0, step=0.5, format="%.1f"
                                ),
                            },
                        )
                        new_overrides = [
                            {"name_vi": str(row_m), "units": float(row_u)}
                            for row_m, row_u in zip(edited_df["Món ăn"].tolist(), edited_df["Số lượng"].tolist())
                        ]
                        if new_overrides != saved_overrides:
                            st.session_state[editor_state_key] = new_overrides
                            st.rerun()

            with col_right:
                total_cal = totals["calories"]
                total_protein = totals["protein_g"]
                total_carbs = totals["carbs_g"]
                total_fat = totals["fat_g"]
                total_mass = totals["weight_g"]
                total_vol = totals["volume_cm3"]
                total_area_cm2 = totals["surface_area_cm2"]

                if active_results:
                    dish_counts: dict[str, float] = {}
                    for r in active_results:
                        dish_counts[r["name_vi"]] = dish_counts.get(r["name_vi"], 0.0) + float(r["units"])

                    if len(dish_counts) == 1 and len(active_results) == 1:
                        only_item = active_results[0]
                        dish_title = html_lib.escape(only_item["name_vi"])
                        conf_badge = f'<span class="conf-chip">{only_item["confidence"]:.0f}%</span>'
                        dish_sub = f"{conf_badge} <span>{html_lib.escape(only_item['quantity_text'])}</span>"
                    else:
                        dish_title = html_lib.escape(", ".join(dish_counts.keys()))
                        avg_conf = sum(float(r["confidence"]) for r in active_results) / len(active_results)
                        conf_badge = f'<span class="conf-chip">{avg_conf:.0f}%</span>'
                        dish_sub = f"{conf_badge} <span>{len(active_results)} món</span>"

                    calib_text = html_lib.escape(active_results[0]["calib_status"])
                    pct_target = (total_cal / target_kcal * 100.0) if target_kcal > 0 else 0.0

                    render_html(f"""
                    <div class="metric-grid-4">
                        <div class="metric-card-v2 c-dish">
                            <div class="mc2-label">Món ăn</div>
                            <div class="mc2-value" title="{dish_title}">{dish_title}</div>
                            <div class="mc2-sub">{dish_sub}</div>
                        </div>
                        <div class="metric-card-v2 c-kcal">
                            <div class="mc2-label">Năng lượng</div>
                            <div class="mc2-value">{total_cal:,.0f} <span style="font-size:0.86rem;font-weight:500;color:#475569;">kcal</span></div>
                            <div class="mc2-sub">{pct_target:.0f}% mục tiêu ngày</div>
                        </div>
                        <div class="metric-card-v2 c-mass">
                            <div class="mc2-label">Khối lượng</div>
                            <div class="mc2-value">{total_mass:,.0f} <span style="font-size:0.86rem;font-weight:500;color:#475569;">g</span></div>
                            <div class="mc2-sub">Diện tích {total_area_cm2:.0f} cm²</div>
                        </div>
                        <div class="metric-card-v2 c-vol">
                            <div class="mc2-label">Thể tích</div>
                            <div class="mc2-value">{total_vol:,.0f} <span style="font-size:0.86rem;font-weight:500;color:#475569;">cm³</span></div>
                            <div class="mc2-sub">{calib_text}</div>
                        </div>
                    </div>
                    """)

                    bar_pct = min(100.0, max(4.0, pct_target))
                    if pct_target <= 40:
                        bar_color = "#10B981"
                    elif pct_target <= 70:
                        bar_color = "#F59E0B"
                    else:
                        bar_color = "#EF4444"

                    render_html(f"""
                    <div class="energy-card">
                        <div class="ec-top">
                            <span class="ec-title">Năng lượng trong ngày</span>
                            <span class="ec-meta">{total_cal:,.0f} / {target_kcal:,} kcal ({pct_target:.0f}%)</span>
                        </div>
                        <div class="ec-track">
                            <div class="ec-fill" style="width:{bar_pct:.1f}%;background:{bar_color};"></div>
                        </div>
                    </div>
                    """)

                    total_macro_g = total_protein + total_carbs + total_fat
                    if total_macro_g > 0:
                        pro_share = total_protein / total_macro_g * 100.0
                        carb_share = total_carbs / total_macro_g * 100.0
                        fat_share = total_fat / total_macro_g * 100.0

                        pro_bar = min(100.0, max(6.0, total_protein / max(1.0, MEAL_TARGETS["protein_g"]["high"]) * 100.0))
                        carb_bar = min(100.0, max(6.0, total_carbs / max(1.0, MEAL_TARGETS["carbs_g"]["high"]) * 100.0))
                        fat_bar = min(100.0, max(6.0, total_fat / max(1.0, MEAL_TARGETS["fat_g"]["high"]) * 100.0))

                        with st.container(border=True):
                            st.markdown("**Thành phần đa lượng**")
                            mc_left, mc_right = st.columns([0.85, 1.25], gap="small", vertical_alignment="center")
                            with mc_left:
                                fig_donut = go.Figure(
                                    data=[
                                        go.Pie(
                                            labels=["Đạm", "Đường bột", "Chất béo"],
                                            values=[round(total_protein, 1), round(total_carbs, 1), round(total_fat, 1)],
                                            hole=0.68,
                                            marker=dict(
                                                colors=[COLOR_PRO, COLOR_CARB, COLOR_FAT],
                                                line=dict(color="#FFFFFF", width=2.5),
                                            ),
                                            textinfo="none",
                                            hovertemplate="<b>%{label}</b>: %{value} g (%{percent})<extra></extra>",
                                        )
                                    ]
                                )
                                fig_donut.update_layout(
                                    annotations=[
                                        dict(
                                            text=f"<b>{total_macro_g:.0f} g</b>",
                                            x=0.5,
                                            y=0.5,
                                            font_size=15,
                                            showarrow=False,
                                            font=dict(family=FONT_STACK_INTER, color="#0F172A"),
                                        )
                                    ],
                                    showlegend=False,
                                    height=168,
                                    margin=dict(t=6, b=6, l=6, r=6),
                                    paper_bgcolor="rgba(0,0,0,0)",
                                    plot_bgcolor="rgba(0,0,0,0)",
                                    font=dict(family=FONT_STACK_INTER, color="#0F172A"),
                                )
                                st.plotly_chart(fig_donut, width="stretch", config={"displayModeBar": False})

                            with mc_right:
                                render_html(f"""
                                <div class="macro-stack">
                                    <div>
                                        <div class="ms-row-top">
                                            <span class="ms-name"><span class="ms-dot" style="background:{COLOR_PRO};"></span>Đạm</span>
                                            <span class="ms-val">{total_protein:.1f} g<span class="ms-pct">({pro_share:.0f}%)</span></span>
                                        </div>
                                        <div class="ms-bar-bg"><div class="ms-bar-fg" style="width:{pro_bar:.0f}%;background:{COLOR_PRO};"></div></div>
                                    </div>
                                    <div>
                                        <div class="ms-row-top">
                                            <span class="ms-name"><span class="ms-dot" style="background:{COLOR_CARB};"></span>Đường bột</span>
                                            <span class="ms-val">{total_carbs:.1f} g<span class="ms-pct">({carb_share:.0f}%)</span></span>
                                        </div>
                                        <div class="ms-bar-bg"><div class="ms-bar-fg" style="width:{carb_bar:.0f}%;background:{COLOR_CARB};"></div></div>
                                    </div>
                                    <div>
                                        <div class="ms-row-top">
                                            <span class="ms-name"><span class="ms-dot" style="background:{COLOR_FAT};"></span>Chất béo</span>
                                            <span class="ms-val">{total_fat:.1f} g<span class="ms-pct">({fat_share:.0f}%)</span></span>
                                        </div>
                                        <div class="ms-bar-bg"><div class="ms-bar-fg" style="width:{fat_bar:.0f}%;background:{COLOR_FAT};"></div></div>
                                    </div>
                                </div>
                                """)

                    if len(active_results) > 1:
                        df_items = pd.DataFrame(active_results)
                        col_map = {
                            "region": "Vùng",
                            "name_vi": "Món ăn",
                            "volume_cm3": "V (cm³)",
                            "weight_g": "Khối lượng (g)",
                            "calories": "Calo (kcal)",
                            "protein_g": "Đạm (g)",
                            "carbs_g": "Bột (g)",
                            "fat_g": "Béo (g)",
                        }
                        show_cols = [c for c in col_map if c in df_items.columns]
                        st.dataframe(
                            df_items[show_cols].rename(columns=col_map),
                            width="stretch",
                            hide_index=True,
                        )
                elif not detections:
                    render_html("""
                    <div class="zero-det-card">
                        <div class="zdc-title">Không phát hiện món ăn trong ảnh</div>
                        <div class="zdc-body">
                            Hỗ trợ 10 món Việt Nam (Phở, Cơm tấm, Bún bò Huế, Bún riêu, Bánh mì, Gỏi cuốn, Bánh cuốn, Bánh xèo, Xôi xéo, Bánh bèo).
                            Hãy thử ảnh chụp rõ mặt món ăn hoặc giảm ngưỡng tin cậy trong mục Cấu hình.
                        </div>
                    </div>
                    """)
                else:
                    st.info("Số lượng khẩu phần đang đặt bằng 0.")

            if detections:
                with st.expander("Quy trình xử lý ảnh & thông số hình học", expanded=False):
                    sub_cv1, sub_cv2 = st.tabs(["6 bước xử lý ảnh", "Thông số hình học & độ trễ"])
                    with sub_cv1:
                        cv_stages = build_cv_pipeline_stages(
                            img_bgr,
                            detections,
                            ref_card=ref_card_info if ref_card_info.get("found") else None,
                        )
                        r1_c1, r1_c2, r1_c3 = st.columns(3, gap="medium")
                        with r1_c1:
                            st.image(cv_stages["clahe_rgb"], caption="1. Cân bằng sáng CLAHE", alt="Ảnh cân bằng sáng CLAHE", width="stretch")
                        with r1_c2:
                            st.image(cv_stages["color_cue_rgb"], caption="2. Bản đồ sắc độ HSV/LAB", alt="Bản đồ sắc độ thực phẩm", width="stretch")
                        with r1_c3:
                            st.image(cv_stages["raw_mask_rgb"], caption="3. Mặt nạ gốc YOLOv8-Seg", alt="Mặt nạ nhị phân thô", width="stretch")

                        r2_c1, r2_c2, r2_c3 = st.columns(3, gap="medium")
                        with r2_c1:
                            st.image(cv_stages["morph_diff_rgb"], caption="4. Đóng hình thái học theo lớp", alt="Hậu kỳ hình thái học", width="stretch")
                        with r2_c2:
                            st.image(cv_stages["geometry_rgb"], caption="5. Đường viền Contour & khớp Elip", alt="Đường viền và khớp Elip", width="stretch")
                        with r2_c3:
                            st.image(cv_stages["depth_rgb"], caption="6. Bản đồ độ nổi bề mặt Z(x,y)", alt="Bản đồ độ nổi đơn mục", width="stretch")

                    with sub_cv2:
                        f0 = active_results[0] if active_results else None
                        t_c1, t_c2, t_c3, t_c4 = st.columns(4)
                        t_c1.metric("Thời gian xử lý", f"{timing_info.get('total_ms', 0):.0f} ms")
                        t_c2.metric("Tốc độ suy luận", f"{timing_info.get('fps', 0):.1f} FPS")
                        if f0:
                            t_c3.metric("Góc nghiêng Elip", f"{f0.get('tilt_angle_deg', 0):.1f}°")
                            t_c4.metric("IoU hậu kỳ Mask", f"{f0.get('postprocess_iou', 1.0):.3f}")

                        st.caption(
                            f"Phân rã độ trễ CPU — Tiền xử lý: {timing_info.get('preprocess_ms', 0):.1f} ms • "
                            f"Phân vùng kép: {timing_info.get('seg_ms', 0):.1f} ms • "
                            f"Phân loại: {timing_info.get('cls_ms', 0):.1f} ms • "
                            f"Hậu kỳ & Elip: {timing_info.get('post_ms', 0):.1f} ms"
                        )

                        if active_results:
                            math_df = pd.DataFrame(active_results)
                            math_col_map = {
                                "region": "Vùng",
                                "name_vi": "Món ăn",
                                "postprocess_label": "Nhóm hậu kỳ",
                                "cnt_area": "cnt_area (px²)",
                                "g_b": "Hệ số g_b",
                                "tilt_angle_deg": "Góc θ (°)",
                                "mean_relief": "Độ nổi TB",
                                "L_ppx": "L_ppx (cm/px)",
                                "L_ppy": "L_ppy (cm/px)",
                                "surface_area_cm2": "S (cm²)",
                                "volume_cm3": "V (cm³)",
                                "weight_g": "W (g)",
                                "calories": "Calo (kcal)",
                            }
                            math_cols = [c for c in math_col_map if c in math_df.columns]
                            st.dataframe(
                                math_df[math_cols].rename(columns=math_col_map),
                                width="stretch",
                                hide_index=True,
                            )
                            st.latex(
                                r"S_{\text{real}} = \text{cnt\_area} \times L_{\text{ppx}} \times L_{\text{ppy}}, \quad "
                                r"V = \iint_{(x,y)\in M} h(g_b)\,\tilde{Z}(x,y)\,dA \ (\text{cm}^3), \quad "
                                r"W = V \times \rho \ (\text{g})"
                            )

        except Exception as e:
            st.error(f"Lỗi khi xử lý ảnh: {e}")

    else:
        if sample_map:
            featured_dishes = list(sample_map.items())[:10]
            render_html(f"""
            <div class="section-bar">
                <span class="sb-heading">Ảnh mẫu</span>
                <span class="sb-note">{len(featured_dishes)} món Việt Nam</span>
            </div>
            """)
            for row_start in range(0, len(featured_dishes), 5):
                row_items = featured_dishes[row_start:row_start + 5]
                g_cols = st.columns(5, gap="medium")
                for offset, (col_obj, (dish_vi, meta)) in enumerate(zip(g_cols, row_items)):
                    idx = row_start + offset
                    with col_obj:
                        b64_thumb = load_sample_card_b64(meta["path"])
                        render_html(f"""
                        <div class="dish-photo-card">
                            <img src="data:image/jpeg;base64,{b64_thumb}" alt="Ảnh mẫu {html_lib.escape(dish_vi)}">
                            <div class="dpc-overlay">
                                <span class="dpc-name">{html_lib.escape(dish_vi)}</span>
                                <span class="dpc-kcal">{html_lib.escape(meta['kcal_hint'])}</span>
                            </div>
                        </div>
                        """)
                        st.button(
                            "Phân tích",
                            key=f"sample_card_{idx}",
                            width="stretch",
                            on_click=_pick_sample,
                            args=(dish_vi,),
                        )
                if row_start + 5 < len(featured_dishes):
                    render_html('<div style="height:0.55rem;"></div>')


# ══════════════════════════════════════════════════════════════
# VIEW 2: PHÒNG THÍ NGHIỆM XỬ LÝ ẢNH (CV STUDIO)
# ══════════════════════════════════════════════════════════════
elif active_nav == NAV_STUDIO:
    def _pick_cv_sample(dish_name: str) -> None:
        st.session_state["img_source"] = "sample"
        st.session_state["selected_sample_dish"] = dish_name
        if dish_name in sample_map:
            st.session_state["active_image_bytes"] = Path(sample_map[dish_name]["path"]).read_bytes()

    def _on_cv_upload() -> None:
        up_obj = st.session_state.get("cv_studio_uploader")
        if up_obj is not None:
            st.session_state["img_source"] = "upload"
            st.session_state.pop("selected_sample_dish", None)
            st.session_state["active_image_bytes"] = up_obj.getvalue()

    cv_bytes: bytes | None = st.session_state.get("active_image_bytes")
    if cv_bytes is None and sample_map:
        first_dish = next(iter(sample_map.keys()))
        st.session_state["img_source"] = "sample"
        st.session_state["selected_sample_dish"] = first_dish
        cv_bytes = Path(sample_map[first_dish]["path"]).read_bytes()
        st.session_state["active_image_bytes"] = cv_bytes

    # Thanh chọn nhanh 10 món mẫu + Tải ảnh + Xuất JSON
    bar_c1, bar_c2, bar_c3 = st.columns([4.45, 0.72, 0.72], gap="small", vertical_alignment="center")
    with bar_c1:
        if sample_map:
            all_sample_dishes = list(sample_map.keys())
            cur_sample = st.session_state.get("selected_sample_dish")
            cur_src = st.session_state.get("img_source", "sample")
            default_cv_pill = cur_sample if (cur_src == "sample" and isinstance(cur_sample, str) and cur_sample in all_sample_dishes) else None
            picked_cv_dish = st.pills(
                "Ảnh mẫu CV",
                options=all_sample_dishes,
                default=default_cv_pill,
                key="cv_sample_pills",
                label_visibility="collapsed",
            )
            if isinstance(picked_cv_dish, str) and picked_cv_dish != cur_sample:
                _pick_cv_sample(picked_cv_dish)
                st.rerun()
    with bar_c2:
        with st.popover("Tải ảnh", width="stretch"):
            st.file_uploader(
                "Chọn ảnh món ăn (JPG, PNG)",
                type=["jpg", "jpeg", "png"],
                key="cv_studio_uploader",
                on_change=_on_cv_upload,
            )

    if cv_bytes is None:
        st.info("Tải lên một ảnh món ăn để bắt đầu phân tích xử lý ảnh.")
    else:
        ctrl_col, stage_col = st.columns([1.0, 2.22], gap="medium")

        with ctrl_col:
            with st.container(border=True):
                st.markdown("**Phân đoạn cổ điển & Hình thái học**")
                seg_method_map = {
                    "Otsu CIE-LAB Chroma": "otsu",
                    "GrabCut (Graph-Cut GMM)": "grabcut",
                    "Marker-Based Watershed": "watershed",
                    "K-Means Clustering (LAB)": "kmeans",
                }
                seg_label = st.selectbox("Thuật toán phân đoạn", list(seg_method_map.keys()), index=0, key="cvs_method")
                seg_method = seg_method_map[seg_label]

                gc_iters = 3
                ws_ratio = 0.32
                km_k = 4
                if seg_method == "grabcut":
                    gc_iters = st.slider("Số vòng lặp GrabCut", 1, 6, 3, 1, key="cvs_gc_iter")
                elif seg_method == "watershed":
                    ws_ratio = st.slider("Ngưỡng Distance Transform", 0.12, 0.65, 0.32, 0.02, key="cvs_ws_dt")
                elif seg_method == "kmeans":
                    km_k = st.slider("Số cụm màu K (CIE-LAB)", 2, 7, 4, 1, key="cvs_km_k")

                m_c1, m_c2 = st.columns(2)
                with m_c1:
                    morph_open = st.slider("Opening (px)", 0, 19, 5, 2, key="cvs_m_open")
                with m_c2:
                    morph_close = st.slider("Closing (px)", 0, 31, 13, 2, key="cvs_m_close")

                f_c1, f_c2 = st.columns(2)
                with f_c1:
                    fill_holes = st.checkbox("Lấp lỗ thủng", value=True, key="cvs_fill")
                with f_c2:
                    keep_largest = st.checkbox("Giữ vùng chính", value=True, key="cvs_largest")

                roi_box: list[float] | None = None
                if seg_method == "grabcut":
                    use_roi = st.checkbox("Khoanh khung ROI thủ công", value=False, key="cvs_use_roi")
                    if use_roi:
                        rx1, rx2 = st.slider("Khung ngang X (%)", 2, 98, (12, 88), 1, key="cvs_rx")
                        ry1, ry2 = st.slider("Khung dọc Y (%)", 2, 98, (12, 88), 1, key="cvs_ry")
                        roi_box = [rx1 / 100.0, ry1 / 100.0, rx2 / 100.0, ry2 / 100.0]

            with st.expander("Tiền xử lý & Cải thiện ảnh", expanded=False):
                p_wb = st.checkbox("Cân bằng trắng (Gray World)", value=False, key="cvs_wb")
                p_cl = st.checkbox("Cân bằng cục bộ CLAHE (LAB L*)", value=True, key="cvs_clahe")
                p_clip = st.slider("CLAHE Clip Limit", 0.5, 6.0, 2.0, 0.5, key="cvs_clip")
                p_gamma = st.slider("Hiệu chỉnh Gamma", 0.50, 1.80, 1.00, 0.05, key="cvs_gamma")
                denoise_map = {
                    "Bilateral (Bảo toàn biên)": "bilateral",
                    "Gaussian (Tuyến tính)": "gaussian",
                    "Median (Trung vị)": "median",
                    "Không khử nhiễu": "none",
                }
                dn_lbl = st.selectbox("Bộ lọc khử nhiễu", list(denoise_map.keys()), index=0, key="cvs_dn")
                p_dn_k = st.slider("Nhân lọc Kernel (px)", 3, 13, 5, 2, key="cvs_dn_k")
                p_sharp = st.slider("Unsharp Mask", 0.0, 1.5, 0.0, 0.05, key="cvs_sharp")

            with st.expander("Biên Canny, Hiệu chuẩn & Homography", expanded=False):
                auto_canny = st.checkbox("Auto-Median Canny (theo trung vị độ sáng)", value=True, key="cvs_acanny")
                cn_c1, cn_c2 = st.columns(2)
                with cn_c1:
                    canny_low = st.slider("Canny Low", 15, 150, 55, 5, disabled=auto_canny, key="cvs_clow")
                with cn_c2:
                    canny_high = st.slider("Canny High", 60, 240, 150, 5, disabled=auto_canny, key="cvs_chigh")

                dish_choices = {"Tự động (YOLOv8-Cls)": "auto"}
                for k_d, r_d in calorie_calc.db.items():
                    dish_choices[r_d["name_vi"]] = k_d
                dish_sel_lbl = st.selectbox("Món chuẩn mật độ", list(dish_choices.keys()), index=0, key="cvs_dish")
                cv_dish_key = dish_choices[dish_sel_lbl]

                cv_diam = st.slider("Đường kính bát/đĩa Ø (cm, 0 = Tự động)", 0.0, 30.0, 0.0, 0.5, key="cvs_diam")
                cv_ruler_cm = st.number_input("Chiều dài vật chuẩn thước đo (cm)", 1.0, 30.0, 8.56, 0.1, format="%.2f", key="cvs_rcm")
                cv_depth_f = st.slider("Hệ số độ sâu (1.0 = Tự động)", 0.5, 1.7, 1.0, 0.1, key="cvs_depth")

                warp_points: list[list[float]] | None = None
                use_warp = st.checkbox("Chỉnh phối cảnh Homography 4 điểm", value=False, key="cvs_warp")
                if use_warp:
                    w_c1, w_c2 = st.columns(2)
                    with w_c1:
                        tl_x = st.slider("Góc trên-trái X", 0.0, 0.45, 0.08, 0.01, key="w_tlx")
                        tl_y = st.slider("Góc trên-trái Y", 0.0, 0.45, 0.10, 0.01, key="w_tly")
                        bl_x = st.slider("Góc dưới-trái X", 0.0, 0.45, 0.04, 0.01, key="w_blx")
                        bl_y = st.slider("Góc dưới-trái Y", 0.55, 1.0, 0.92, 0.01, key="w_bly")
                    with w_c2:
                        tr_x = st.slider("Góc trên-phải X", 0.55, 1.0, 0.92, 0.01, key="w_trx")
                        tr_y = st.slider("Góc trên-phải Y", 0.0, 0.45, 0.10, 0.01, key="w_try")
                        br_x = st.slider("Góc dưới-phải X", 0.55, 1.0, 0.96, 0.01, key="w_brx")
                        br_y = st.slider("Góc dưới-phải Y", 0.55, 1.0, 0.92, 0.01, key="w_bry")
                    warp_points = [[tl_x, tl_y], [tr_x, tr_y], [br_x, br_y], [bl_x, bl_y]]

        cv_params: dict[str, Any] = {
            "warp_points": warp_points,
            "roi_box": roi_box,
            "dish_key": cv_dish_key,
            "dl_conf": conf_thresh,
            "preprocessing": {
                "white_balance": p_wb,
                "clahe": p_cl,
                "clahe_clip": p_clip,
                "gamma": p_gamma,
                "denoise_method": denoise_map[dn_lbl],
                "denoise_strength": p_dn_k,
                "sharpen_amount": p_sharp,
            },
            "segmentation": {
                "method": seg_method,
                "grabcut_iters": gc_iters,
                "watershed_ratio": ws_ratio,
                "kmeans_k": km_k,
                "morph_open_k": morph_open,
                "morph_close_k": morph_close,
                "fill_holes": fill_holes,
                "keep_largest": keep_largest,
            },
            "geometry": {
                "auto_canny": auto_canny,
                "canny_low": canny_low,
                "canny_high": canny_high,
                "dish_diameter_cm": cv_diam,
                "ruler_known_cm": cv_ruler_cm,
                "depth_factor": cv_depth_f,
                "manual_cm_per_px": cm_per_px,
            },
        }

        img_hash_cv = hashlib.md5(cv_bytes).hexdigest()
        params_json_str = json.dumps(cv_params, sort_keys=True)
        with st.spinner("Đang chạy pipeline xử lý ảnh 6 giai đoạn…"):
            studio_out = run_cached_cv_studio(
                img_hash_cv,
                params_json_str,
                conf_thresh,
                context_w,
                merge_plates,
                selected_scene_mode,
                use_clahe,
                cv_bytes,
            )

        rep = studio_out["report"]
        views_b64 = studio_out["views"]

        with bar_c3:
            st.download_button(
                "Xuất JSON",
                data=json.dumps(rep, ensure_ascii=False, indent=2).encode("utf-8"),
                file_name=f"nutrivision_cv_report_{img_hash_cv[:8]}.json",
                mime="application/json",
                width="stretch",
            )

        s4 = rep["stage4_segmentation"]
        s6 = rep["stage6_hybrid"]
        cmp_m = s6["comparison"]
        cal_m = rep["stage3_geometry"]["calibration"]
        q_cv = s6["quant_cv"]

        with stage_col:
            eff_lpx = cal_m["cm_per_px"] if cal_m["cm_per_px"] > 0 else q_cv.get("L_ppx", 0.0)
            cm_px_str = f"{eff_lpx:.4f} cm/px" if eff_lpx > 0 else "Tự động"
            render_html(f"""
            <div class="bento-kpi-grid" style="margin-top:0;margin-bottom:0.7rem;">
                <div class="bento-kpi-card">
                    <div class="bk-label">Phân đoạn cổ điển</div>
                    <div class="bk-value" style="font-size:1.25rem;">{html_lib.escape(s4['method'].upper())}</div>
                    <div class="bk-sub">{s4['elapsed_ms']:.1f} ms &bull; phủ {s4['coverage_pct']:.1f}%</div>
                </div>
                <div class="bento-kpi-card">
                    <div class="bk-label">IoU vs YOLOv8</div>
                    <div class="bk-value" style="font-size:1.25rem;">{cmp_m['iou']:.1f}%</div>
                    <div class="bk-sub">Dice {cmp_m['dice']:.1f}%</div>
                </div>
                <div class="bento-kpi-card">
                    <div class="bk-label">Hiệu chuẩn</div>
                    <div class="bk-value" style="font-size:1.25rem;">{html_lib.escape(cm_px_str)}</div>
                    <div class="bk-sub">{html_lib.escape(cal_m['source'])}</div>
                </div>
                <div class="bento-kpi-card">
                    <div class="bk-label">Định lượng Mask CV</div>
                    <div class="bk-value" style="font-size:1.25rem;color:#B91C1C;">{q_cv['calories_kcal']:.0f} kcal</div>
                    <div class="bk-sub">{q_cv['volume_cm3']:.0f} cm³ &bull; {q_cv['weight_g']:.0f} g</div>
                </div>
            </div>
            """)

            canvas_html = build_cv_studio_canvas_html(
                views_b64,
                rep["image_size"]["width"],
                rep["image_size"]["height"],
                ruler_cm=cv_ruler_cm,
            )
            st.iframe(canvas_html, height="content", alt="Canvas tương tác 16 lớp xử lý ảnh")

        # ── BẢNG PHÂN TÍCH ĐỊNH LƯỢNG 6 GIAI ĐOẠN ──
        stage_tabs = [
            "Chất lượng & Tiền xử lý",
            "Không gian màu & Histogram",
            "Biên, Hình học & Homography",
            "Hình dạng & Kết cấu",
            "Đối chiếu Cổ điển vs YOLOv8",
        ]
        active_stage = st.segmented_control(
            "Giai đoạn phân tích",
            options=stage_tabs,
            default=stage_tabs[0],
            required=True,
            width="stretch",
            label_visibility="collapsed",
            key="cv_stage_nav",
        ) or stage_tabs[0]

        if active_stage == stage_tabs[0]:
            s1 = rep["stage1_preprocessing"]
            qb = s1["quality_before"]
            qa = s1["quality_after"]
            chips = "".join(f'<span class="cv-chip">{html_lib.escape(st_name)}</span>' for st_name in s1["steps_applied"]) or '<span class="cv-chip">Ảnh gốc (chưa bật bộ lọc)</span>'
            render_html(f'<div class="cv-chip-row">{chips}</div>')

            q_rows = [
                ("Độ sắc nét (Laplacian Var)", qb["sharpness_laplacian"], qa["sharpness_laplacian"], ""),
                ("Độ sáng trung bình (0–255)", qb["mean_brightness"], qa["mean_brightness"], ""),
                ("Độ tương phản RMS", qb["rms_contrast"], qa["rms_contrast"], ""),
                ("Độ bão hòa màu (HSV-S)", qb["mean_saturation_pct"], qa["mean_saturation_pct"], "%"),
                ("Nhiễu cao tần ước lượng (σ)", qb["noise_estimate"], qa["noise_estimate"], ""),
            ]
            tr_q = []
            for lbl_q, b_v, a_v, unit_q in q_rows:
                delta = round(float(a_v) - float(b_v), 2)
                sign = "+" if delta > 0 else ""
                tr_q.append(
                    f"<tr><td style='font-weight:600;'>{lbl_q}</td>"
                    f"<td>{b_v}{unit_q}</td><td style='font-weight:600;'>{a_v}{unit_q}</td>"
                    f"<td style='color:#475569;'>{sign}{delta}{unit_q}</td></tr>"
                )
            render_html(f"""
            <div class="nv-table-wrap">
                <table class="nv-table">
                    <thead><tr><th>Chỉ số chất lượng ảnh số</th><th>Trước xử lý</th><th>Sau xử lý</th><th>Biến thiên</th></tr></thead>
                    <tbody>{"".join(tr_q)}</tbody>
                </table>
            </div>
            """)

        elif active_stage == stage_tabs[1]:
            s2 = rep["stage2_color"]
            c_h1, c_h2 = st.columns([1.15, 1.0], gap="medium")
            with c_h1:
                with st.container(border=True):
                    top_hc1, top_hc2 = st.columns([1.3, 1.0], vertical_alignment="center")
                    with top_hc1:
                        st.markdown("**Lược đồ phân bố màu (64-bin vùng món ăn)**")
                    with top_hc2:
                        h_space = st.segmented_control(
                            "Không gian màu",
                            options=["RGB", "HSV", "CIE-LAB"],
                            default="RGB",
                            required=True,
                            label_visibility="collapsed",
                            key="cv_hist_space",
                        ) or "RGB"

                    bins_x = list(range(s2["histograms"]["bins"]))
                    fig_h = go.Figure()
                    if h_space == "RGB":
                        traces = [("R", s2["histograms"]["rgb"]["r"], "#EF4444"), ("G", s2["histograms"]["rgb"]["g"], "#10B981"), ("B", s2["histograms"]["rgb"]["b"], "#3B82F6")]
                    elif h_space == "HSV":
                        traces = [("Hue", s2["histograms"]["hsv"]["h"], "#F59E0B"), ("Sat", s2["histograms"]["hsv"]["s"], "#8B5CF6"), ("Val", s2["histograms"]["hsv"]["v"], "#475569")]
                    else:
                        traces = [("L*", s2["histograms"]["lab"]["l"], "#0F172A"), ("a*", s2["histograms"]["lab"]["a"], "#EF4444"), ("b*", s2["histograms"]["lab"]["b"], "#F59E0B")]

                    for name_t, vals_t, col_t in traces:
                        fig_h.add_trace(go.Scatter(x=bins_x, y=vals_t, name=name_t, mode="lines", line=dict(color=col_t, width=2, shape="spline")))

                    fig_h.update_layout(
                        height=245,
                        margin=dict(t=12, b=32, l=36, r=12),
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)",
                        xaxis=dict(title="Bin (0–63)", gridcolor="#F1F5F9"),
                        yaxis=dict(title="Tỉ lệ (%)", gridcolor="#F1F5F9"),
                        legend=dict(orientation="h", y=1.12, x=1.0, xanchor="right", font=dict(size=11, family=FONT_STACK_INTER)),
                        font=dict(family=FONT_STACK_INTER, color="#0F172A"),
                    )
                    st.plotly_chart(fig_h, width="stretch", config={"displayModeBar": False})

            with c_h2:
                with st.container(border=True):
                    st.markdown("**Bảng màu chủ đạo (K-Means) & Thành phần sắc độ**")
                    swatches = "".join(
                        f'<div class="cv-swatch-card">'
                        f'<div class="cv-swatch-box" style="background:{html_lib.escape(c["hex"])};"></div>'
                        f'<div class="cv-swatch-hex">{html_lib.escape(c["hex"])}</div>'
                        f'<div class="cv-swatch-pct">{c["pct"]}%</div></div>'
                        for c in s2["dominant_colors"]
                    )
                    ch_bars = "".join(
                        f'<div><div class="ms-row-top">'
                        f'<span class="ms-name"><span class="ms-dot" style="background:{c["color"]};"></span>{html_lib.escape(c["label"])}</span>'
                        f'<span class="ms-val">{c["pct"]}%</span></div>'
                        f'<div class="ms-bar-bg"><div class="ms-bar-fg" style="width:{max(3.0, float(c["pct"])):.1f}%;background:{c["color"]};"></div></div></div>'
                        for c in s2["chromatic_components"]
                    )
                    render_html(f'<div class="cv-swatch-row">{swatches}</div><div class="macro-stack" style="gap:0.55rem;">{ch_bars}</div>')

        elif active_stage == stage_tabs[2]:
            s3 = rep["stage3_geometry"]
            hc = s3["hough_circle"]
            rc = s3["ref_card"]
            g_c1, g_c2 = st.columns(2, gap="medium")
            with g_c1:
                hough_txt = f"Ø {hc['diameter_px']} px (tâm {hc['cx']}, {hc['cy']})" if hc else "Không phát hiện đường tròn rõ"
                card_txt = f"{rc['width_px']} × {rc['height_px']} px ({rc['cm_per_px']} cm/px)" if rc else "Không có thẻ chuẩn trong ảnh"
                render_html(f"""
                <div class="nv-table-wrap" style="margin-top:0;">
                    <table class="nv-table">
                        <thead><tr><th>Thông số hình học & biên</th><th>Giá trị đo được</th></tr></thead>
                        <tbody>
                            <tr><td style="font-weight:600;">Mật độ điểm biên Canny ({s3['canny_low']}/{s3['canny_high']})</td><td>{s3['edge_density_pct']}%</td></tr>
                            <tr><td style="font-weight:600;">Dò miệng bát/đĩa Hough Circle</td><td>{html_lib.escape(hough_txt)}</td></tr>
                            <tr><td style="font-weight:600;">Dò thẻ chuẩn ISO ID-1 (8.56 × 5.398 cm)</td><td>{html_lib.escape(card_txt)}</td></tr>
                            <tr><td style="font-weight:600;">Nguồn hiệu chuẩn không gian</td><td>{html_lib.escape(cal_m['source'])}</td></tr>
                        </tbody>
                    </table>
                </div>
                """)
            with g_c2:
                wp = rep["warp"]
                if wp.get("applied") and "homography_matrix" in wp:
                    h_mat = wp["homography_matrix"]
                    rows_h = "".join(
                        f"<tr><td style='font-weight:600;'>H[{i}]</td><td>{r[0]:.5f}</td><td>{r[1]:.5f}</td><td>{r[2]:.5f}</td></tr>"
                        for i, r in enumerate(h_mat)
                    )
                    render_html(f"""
                    <div class="nv-table-wrap" style="margin-top:0;">
                        <table class="nv-table">
                            <thead><tr><th>Ma trận Homography 3×3</th><th>Cột 1</th><th>Cột 2</th><th>Cột 3</th></tr></thead>
                            <tbody>{rows_h}</tbody>
                        </table>
                    </div>
                    """)
                else:
                    render_html("""
                    <div class="callout-card info" style="margin-top:0;">
                        <div class="callout-body">
                            Ảnh đang ở hệ tọa độ phối cảnh gốc. Bật mục <strong>Chỉnh phối cảnh Homography 4 điểm</strong> ở cột trái nếu muốn chiếu phẳng ảnh chụp nghiêng về góc nhìn thẳng đứng (Bird's-Eye View).
                        </div>
                    </div>
                    """)

        elif active_stage == stage_tabs[3]:
            sh_f = rep["stage5_features"]["shape"]
            tx_f = rep["stage5_features"]["texture"]
            gl = tx_f["glcm"]
            f_col1, f_col2 = st.columns([1.05, 1.1], gap="medium")
            with f_col1:
                hu_cells = "".join(
                    f'<div class="cv-hu-cell"><div class="cv-hu-lbl">h{i+1}</div><div class="cv-hu-val">{v:.2f}</div></div>'
                    for i, v in enumerate(sh_f["hu_moments"])
                )
                render_html(f"""
                <div class="nv-table-wrap" style="margin-top:0;">
                    <table class="nv-table">
                        <thead><tr><th>Đặc trưng hình dạng (Shape Descriptors)</th><th>Giá trị</th></tr></thead>
                        <tbody>
                            <tr><td style="font-weight:600;">Diện tích mặt nạ (cnt_area)</td><td>{sh_f['cnt_area']:,.1f} px²</td></tr>
                            <tr><td style="font-weight:600;">Chu vi đường bao (Perimeter)</td><td>{sh_f['perimeter']:,.1f} px</td></tr>
                            <tr><td style="font-weight:600;">Độ tròn (Circularity 4πA/P²)</td><td>{sh_f['circularity']:.4f}</td></tr>
                            <tr><td style="font-weight:600;">Độ đặc Convex Hull (Solidity)</td><td>{sh_f['solidity']:.4f}</td></tr>
                            <tr><td style="font-weight:600;">Độ lệch tâm Elip (Eccentricity)</td><td>{sh_f['eccentricity']:.4f}</td></tr>
                            <tr><td style="font-weight:600;">Hệ số hình dạng thể tích (g_b)</td><td>{sh_f['g_b']:.4f}</td></tr>
                        </tbody>
                    </table>
                </div>
                <div class="section-bar" style="margin-top:0.65rem;margin-bottom:0.2rem;"><span class="sb-heading" style="font-size:0.86rem;">7 bất biến Hu Moments (-sign(h)·log10|h|)</span></div>
                <div class="cv-hu-grid">{hu_cells}</div>
                """)
            with f_col2:
                render_html(f"""
                <div class="nv-table-wrap" style="margin-top:0;">
                    <table class="nv-table">
                        <thead><tr><th>Đặc trưng kết cấu (GLCM & HOG)</th><th>Giá trị</th></tr></thead>
                        <tbody>
                            <tr><td style="font-weight:600;">GLCM Contrast / Dissimilarity</td><td>{gl['contrast']} / {gl['dissimilarity']}</td></tr>
                            <tr><td style="font-weight:600;">GLCM Homogeneity / Energy</td><td>{gl['homogeneity']} / {gl['energy']}</td></tr>
                            <tr><td style="font-weight:600;">GLCM Correlation</td><td>{gl['correlation']}</td></tr>
                            <tr><td style="font-weight:600;">Cường độ HOG (Mean / Std)</td><td>{tx_f['hog_mean_magnitude']} / {tx_f['hog_std_magnitude']}</td></tr>
                            <tr><td style="font-weight:600;">Đặc tính bề mặt</td><td>{html_lib.escape(tx_f['texture_profile'])}</td></tr>
                        </tbody>
                    </table>
                </div>
                """)
                with st.container(border=True):
                    fig_lbp = go.Figure(
                        go.Bar(
                            x=[f"Bin {i}" for i in range(len(tx_f["lbp_hist"]))],
                            y=tx_f["lbp_hist"],
                            marker=dict(color="#334155", cornerradius=3),
                            hovertemplate="<b>%{x}</b>: %{y:.2f}%<extra></extra>",
                        )
                    )
                    fig_lbp.update_layout(
                        title=dict(text="<b>Phân bố kết cấu Uniform LBP (P=8, R=1)</b>", x=0.02, y=0.94, font=dict(size=12.5, family=FONT_STACK_INTER, color="#0F172A")),
                        height=175,
                        margin=dict(t=36, b=26, l=34, r=12),
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)",
                        yaxis=dict(title="%", gridcolor="#F1F5F9"),
                        font=dict(family=FONT_STACK_INTER, color="#0F172A", size=11),
                    )
                    st.plotly_chart(fig_lbp, width="stretch", config={"displayModeBar": False})

        else:
            q_dl = s6["quant_dl"]
            b_c1, b_c2 = st.columns([0.95, 1.2], gap="medium")
            with b_c1:
                top3_rows = "".join(
                    f"<tr><td style='font-weight:600;'>{html_lib.escape(t['class_name'])}</td><td>{t['confidence']:.1f}%</td></tr>"
                    for t in s6["dl_top3"]
                ) or "<tr><td colspan='2'>Không phát hiện thực thể</td></tr>"
                render_html(f"""
                <div class="metric-grid-4" style="margin-bottom:0.6rem;">
                    <div class="metric-card-v2">
                        <div class="mc2-label">IoU (Jaccard)</div>
                        <div class="mc2-value">{cmp_m['iou']:.2f}%</div>
                    </div>
                    <div class="metric-card-v2">
                        <div class="mc2-label">Dice (F1-Score)</div>
                        <div class="mc2-value">{cmp_m['dice']:.2f}%</div>
                    </div>
                    <div class="metric-card-v2">
                        <div class="mc2-label">Pixel Precision</div>
                        <div class="mc2-value">{cmp_m['precision']:.2f}%</div>
                    </div>
                    <div class="metric-card-v2">
                        <div class="mc2-label">Pixel Recall</div>
                        <div class="mc2-value">{cmp_m['recall']:.2f}%</div>
                    </div>
                </div>
                <div class="nv-table-wrap" style="margin-top:0;">
                    <table class="nv-table">
                        <thead><tr><th>Dự đoán YOLOv8-Cls</th><th>Độ tin cậy</th></tr></thead>
                        <tbody>{top3_rows}</tbody>
                    </table>
                </div>
                """)
            with b_c2:
                render_html(f"""
                <div class="nv-table-wrap" style="margin-top:0;">
                    <table class="nv-table">
                        <thead>
                            <tr>
                                <th>Chỉ tiêu định lượng ({html_lib.escape(q_cv['dish_name_vi'])})</th>
                                <th>Xử lý ảnh Cổ điển</th>
                                <th>Deep Learning (YOLOv8)</th>
                            </tr>
                        </thead>
                        <tbody>
                            <tr><td style="font-weight:600;">Thời gian thực thi</td><td>{s4['elapsed_ms']:.1f} ms</td><td>{s6['dl_elapsed_ms']:.1f} ms</td></tr>
                            <tr><td style="font-weight:600;">Số điểm ảnh mặt nạ</td><td>{cmp_m['cv_pixels']:,} px</td><td>{cmp_m['dl_pixels']:,} px</td></tr>
                            <tr><td style="font-weight:600;">Góc nghiêng Elip (θ) / Độ nổi Z̄</td><td>{q_cv['tilt_angle_deg']:.1f}° / {q_cv['mean_relief']:.3f}</td><td>{q_dl['tilt_angle_deg']:.1f}° / {q_dl['mean_relief']:.3f}</td></tr>
                            <tr><td style="font-weight:600;">Diện tích thực tế (S)</td><td>{q_cv['surface_area_cm2']:.1f} cm²</td><td>{q_dl['surface_area_cm2']:.1f} cm²</td></tr>
                            <tr><td style="font-weight:600;">Thể tích 3D ước tính (V)</td><td>{q_cv['volume_cm3']:.1f} cm³</td><td>{q_dl['volume_cm3']:.1f} cm³</td></tr>
                            <tr><td style="font-weight:600;">Khối lượng (W = V × ρ)</td><td>{q_cv['weight_g']:.1f} g</td><td>{q_dl['weight_g']:.1f} g</td></tr>
                            <tr><td style="font-weight:600;">Năng lượng ước tính</td><td style="font-weight:700;color:#B91C1C;">{q_cv['calories_kcal']:.1f} kcal</td><td style="font-weight:700;color:#B91C1C;">{q_dl['calories_kcal']:.1f} kcal</td></tr>
                            <tr><td style="font-weight:600;">Đạm / Đường bột / Chất béo</td><td>{q_cv['protein_g']}g / {q_cv['carbs_g']}g / {q_cv['fat_g']}g</td><td>{q_dl['protein_g']}g / {q_dl['carbs_g']}g / {q_dl['fat_g']}g</td></tr>
                        </tbody>
                    </table>
                </div>
                """)


# ══════════════════════════════════════════════════════════════
# VIEW 3: GỢI Ý THỰC ĐƠN
# ══════════════════════════════════════════════════════════════
elif active_nav == NAV_MENU:
    saved_bytes = st.session_state.get("active_image_bytes")
    if isinstance(saved_bytes, (bytes, bytearray)):
        meal_state = _compute_active_meal(bytes(saved_bytes))
        active_results = meal_state["active_results"]
        totals = meal_state["totals"]
    else:
        active_results = []
        totals = {"calories": 0.0, "protein_g": 0.0, "carbs_g": 0.0, "fat_g": 0.0}

    exp_col1, exp_col2 = st.columns([1.0, 1.18], gap="large")

    with exp_col1:
        render_html('<div class="section-bar"><span class="sb-heading">Đánh giá bữa ăn</span></div>')
        level_meta = {
            "ok": ("Đạt chuẩn", "ok"),
            "high": ("Cao", "high"),
            "low": ("Thấp", "low"),
        }

        if active_results:
            meal_cal = totals["calories"]
            meal_pro = totals["protein_g"]
            meal_carb = totals["carbs_g"]
            meal_fat = totals["fat_g"]

            recs = calorie_calc.generate_recommendation(meal_cal, meal_carb, meal_pro, meal_fat)
            for r in recs:
                if "⚠️" in r:
                    cls = "warning"
                elif "✅" in r:
                    cls = "good"
                elif "💡" in r:
                    cls = "tip"
                else:
                    cls = "info"
                clean_text = r.replace("⚠️", "").replace("✅", "").replace("💡", "").replace("ℹ️", "").strip()
                render_html(f"""
                <div class="callout-card {cls}">
                    <div class="callout-body">{clean_text}</div>
                </div>
                """)

            tr_html: list[str] = []
            for key, t in MEAL_TARGETS.items():
                val = totals[key]
                clean_lbl = t["label"].replace("🔥 ", "").replace("🥩 ", "").replace("🍚 ", "").replace("🧈 ", "")
                lvl_txt, lvl_cls = level_meta[evaluate_level(key, val)]
                tr_html.append(f"""
                <tr>
                    <td style="font-weight:600;">{html_lib.escape(clean_lbl)}</td>
                    <td style="color:#475569;">{t['low']} – {t['high']} {t['unit']}</td>
                    <td style="font-weight:700;">{round(val, 1)} {t['unit']}</td>
                    <td><span class="nv-status-pill {lvl_cls}">{lvl_txt}</span></td>
                </tr>
                """)
            render_html(f"""
            <div class="nv-table-wrap">
                <table class="nv-table">
                    <thead>
                        <tr>
                            <th>Chỉ số</th>
                            <th>Chuẩn 1 bữa</th>
                            <th>Hiện tại</th>
                            <th>Trạng thái</th>
                        </tr>
                    </thead>
                    <tbody>
                        {"".join(tr_html)}
                    </tbody>
                </table>
            </div>
            """)
        else:
            ideal_meal_kcal = round(target_kcal / 3.0)
            render_html(f"""
            <div class="callout-card info">
                <div class="callout-body">
                    Chưa chọn bữa ăn &bull; Mục tiêu <strong>{target_kcal:,} kcal/ngày</strong> (~{ideal_meal_kcal:,} kcal/bữa).
                </div>
            </div>
            """)
            tr_ref: list[str] = []
            for key, t in MEAL_TARGETS.items():
                clean_lbl = t["label"].replace("🔥 ", "").replace("🥩 ", "").replace("🍚 ", "").replace("🧈 ", "")
                tr_ref.append(f"""
                <tr>
                    <td style="font-weight:600;">{html_lib.escape(clean_lbl)}</td>
                    <td style="color:#475569;">{t['low']} – {t['high']} {t['unit']}</td>
                </tr>
                """)
            render_html(f"""
            <div class="nv-table-wrap">
                <table class="nv-table">
                    <thead>
                        <tr>
                            <th>Chỉ số</th>
                            <th>Ngưỡng khuyến nghị 1 bữa</th>
                        </tr>
                    </thead>
                    <tbody>
                        {"".join(tr_ref)}
                    </tbody>
                </table>
            </div>
            """)

    with exp_col2:
        remaining_kcal = max(0.0, target_kcal - totals["calories"])
        next_meal_budget = round(target_kcal / 3.0) if not active_results else round(min(700.0, max(250.0, remaining_kcal * 0.45)))
        note_html = f'<span class="sb-note">Còn lại: {remaining_kcal:,.0f} kcal</span>' if active_results else ""

        render_html(f"""
        <div class="section-bar">
            <span class="sb-heading">Thực đơn gợi ý (~{next_meal_budget:,} kcal/bữa)</span>
            {note_html}
        </div>
        """)

        current_names = {r["name_vi"] for r in active_results}
        menu_candidates = []
        for key, row in calorie_calc.db.items():
            item_nutri = calorie_calc.calculate_item_nutrition(key, row["unit_mass_g"])
            kcal_v = item_nutri["calories"]
            pro_v = item_nutri["protein_g"]
            fat_v = item_nutri["fat_g"]

            if "Giảm cân" in goal:
                score = -abs(kcal_v - min(450.0, next_meal_budget)) + pro_v * 3.5 - fat_v * 4.0
            elif "Tăng cơ" in goal:
                score = pro_v * 8.0 - abs(kcal_v - max(500.0, next_meal_budget)) * 0.3
            else:
                score = -abs(kcal_v - next_meal_budget) + pro_v * 2.5

            if row["name_vi"] in current_names:
                score -= 200.0

            menu_candidates.append((score, row, item_nutri))

        menu_candidates.sort(key=lambda x: -x[0])
        cards_html = ['<div class="food-menu-grid">']
        for _, row, item_nutri in menu_candidates[:6]:
            kcal_v = item_nutri["calories"]
            pro_v = item_nutri["protein_g"]
            carb_v = item_nutri["carbs_g"]
            fat_v = item_nutri["fat_g"]

            pro_w = min(100.0, max(6.0, pro_v / 40.0 * 100.0))
            carb_w = min(100.0, max(6.0, carb_v / 85.0 * 100.0))
            fat_w = min(100.0, max(6.0, fat_v / 30.0 * 100.0))

            cards_html.append(f"""
            <div class="food-menu-card">
                <div class="fmc-top">
                    <div>
                        <div class="fmc-name">{html_lib.escape(row['name_vi'])}</div>
                        <div class="fmc-sub">1 {html_lib.escape(row['unit_vi'])} ({row['unit_mass_g']:.0f} g)</div>
                    </div>
                    <span class="fmc-cal-badge">{kcal_v:.0f} kcal</span>
                </div>
                <div class="fmc-bars">
                    <div class="fmc-bar-row">
                        <span class="fmc-bar-lbl">Đạm</span>
                        <div class="fmc-bar-track"><div class="fmc-bar-fill" style="width:{pro_w:.1f}%;background:{COLOR_PRO};"></div></div>
                        <span class="fmc-bar-val">{pro_v:.1f}g</span>
                    </div>
                    <div class="fmc-bar-row">
                        <span class="fmc-bar-lbl">Đường bột</span>
                        <div class="fmc-bar-track"><div class="fmc-bar-fill" style="width:{carb_w:.1f}%;background:{COLOR_CARB};"></div></div>
                        <span class="fmc-bar-val">{carb_v:.1f}g</span>
                    </div>
                    <div class="fmc-bar-row">
                        <span class="fmc-bar-lbl">Chất béo</span>
                        <div class="fmc-bar-track"><div class="fmc-bar-fill" style="width:{fat_w:.1f}%;background:{COLOR_FAT};"></div></div>
                        <span class="fmc-bar-val">{fat_v:.1f}g</span>
                    </div>
                </div>
            </div>
            """)
        cards_html.append("</div>")
        render_html("\n".join(cards_html))


# ══════════════════════════════════════════════════════════════
# VIEW 4: MÔ HÌNH & ĐÁNH GIÁ
# ══════════════════════════════════════════════════════════════
else:
    saved_bytes = st.session_state.get("active_image_bytes")
    if isinstance(saved_bytes, (bytes, bytearray)):
        meal_state = _compute_active_meal(bytes(saved_bytes))
        active_results = meal_state["active_results"]
    else:
        active_results = []

    here = Path(__file__).resolve().parent
    outputs_dir = here.parent / "outputs"
    if not outputs_dir.exists():
        outputs_dir = Path.cwd() / "outputs"

    core_size_mb = (
        Path(seg_model_file).stat().st_size + Path(cls_model_file).stat().st_size
    ) / (1024 * 1024)
    core_size_str = f"{core_size_mb:.2f}".replace(".", ",")

    render_html(f"""
    <div class="bento-kpi-grid">
        <div class="bento-kpi-card">
            <div class="bk-label">Tập dữ liệu</div>
            <div class="bk-value">9.039 ảnh</div>
            <div class="bk-sub">7.020 Train &bull; 2.019 Test</div>
        </div>
        <div class="bento-kpi-card">
            <div class="bk-label">Độ chính xác Top-1</div>
            <div class="bk-value">93,17%</div>
            <div class="bk-sub">Macro F1: 93,53%</div>
        </div>
        <div class="bento-kpi-card">
            <div class="bk-label">Độ chính xác Top-5</div>
            <div class="bk-value">99,85%</div>
            <div class="bk-sub">Tập kiểm thử (n = 2.019)</div>
        </div>
        <div class="bento-kpi-card">
            <div class="bk-label">Dung lượng mô hình lõi</div>
            <div class="bk-value">{core_size_str} MB</div>
            <div class="bk-sub">YOLOv8s-Seg + YOLOv8s-Cls</div>
        </div>
    </div>
    """)

    results_csv = outputs_dir / "results.csv"
    ds_summary_csv = outputs_dir / "dataset_summary.csv"
    results_png = outputs_dir / "results.png"
    cm_norm_png = outputs_dir / "confusion_matrix_normalized.png"
    cm_raw_png = outputs_dir / "confusion_matrix.png"

    ch_eval1, ch_eval2 = st.columns(2, gap="medium")

    with ch_eval1:
        with st.container(border=True):
            if results_csv.exists():
                df_res = pd.read_csv(results_csv)
                df_res.columns = [str(c).strip() for c in df_res.columns]
                epochs = df_res["epoch"]
                acc_top1 = df_res["metrics/accuracy_top1"] * 100.0
                val_loss = df_res["val/loss"]

                fig_train = make_subplots(specs=[[{"secondary_y": True}]])
                fig_train.add_trace(
                    go.Scatter(
                        x=epochs,
                        y=acc_top1,
                        name="Top-1 Accuracy (%)",
                        mode="lines+markers",
                        line=dict(color="#10B981", width=2.8, shape="spline"),
                        marker=dict(size=5.5, color="#059669"),
                        hovertemplate="Epoch %{x}<br><b>Top-1 Acc</b>: %{y:.2f}%<extra></extra>",
                    ),
                    secondary_y=False,
                )
                fig_train.add_trace(
                    go.Scatter(
                        x=epochs,
                        y=val_loss,
                        name="Val Loss",
                        mode="lines+markers",
                        line=dict(color="#64748B", width=2.2, dash="dot", shape="spline"),
                        marker=dict(size=5, color="#475569"),
                        hovertemplate="Epoch %{x}<br><b>Val Loss</b>: %{y:.3f}<extra></extra>",
                    ),
                    secondary_y=True,
                )
                fig_train.update_layout(
                    title=dict(
                        text="<b>Hội tụ huấn luyện (15 Epochs)</b>",
                        x=0.02,
                        y=0.96,
                        xanchor="left",
                        font=dict(size=13.5, color="#0F172A", family=FONT_STACK_INTER),
                    ),
                    height=330,
                    margin=dict(t=60, b=36, l=40, r=40),
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    hovermode="x unified",
                    legend=dict(
                        orientation="h",
                        yanchor="bottom",
                        y=1.02,
                        xanchor="right",
                        x=1.0,
                        font=dict(size=11, family=FONT_STACK_INTER),
                    ),
                    font=dict(family=FONT_STACK_INTER, color="#0F172A"),
                )
                fig_train.update_xaxes(title_text="Epoch", gridcolor="#F1F5F9", dtick=2)
                fig_train.update_yaxes(title_text="Accuracy (%)", range=[75, 96], dtick=5, gridcolor="#F1F5F9", secondary_y=False)
                fig_train.update_yaxes(title_text="Val Loss", range=[0.20, 0.80], dtick=0.15, tickformat=".2f", showgrid=False, secondary_y=True)
                st.plotly_chart(fig_train, width="stretch", config={"displayModeBar": False})
            elif results_png.exists():
                st.image(str(results_png), alt="Đồ thị hội tụ huấn luyện", width="stretch")

    with ch_eval2:
        with st.container(border=True):
            if ds_summary_csv.exists():
                df_ds = pd.read_csv(ds_summary_csv)
                vi_map = {
                    "Pho": "Phở", "Com tam": "Cơm tấm", "Bun bo Hue": "Bún bò Huế",
                    "Bun rieu": "Bún riêu", "Banh mi": "Bánh mì", "Goi cuon": "Gỏi cuốn",
                    "Banh cuon": "Bánh cuốn", "Banh xeo": "Bánh xèo", "Xoi xeo": "Xôi xéo",
                    "Banh beo": "Bánh bèo",
                }
                df_ds["mon_vi"] = [vi_map.get(str(x).strip(), str(x)) for x in df_ds["mon"].tolist()]
                piv = df_ds.pivot(index="mon_vi", columns="tap", values="tong_anh").fillna(0)
                train_col = piv["Train"] if "Train" in piv.columns else 0
                test_col = piv["Test"] if "Test" in piv.columns else 0
                piv["total"] = train_col + test_col
                piv = piv.sort_values(by="total", ascending=True)

                fig_dist = go.Figure()
                fig_dist.add_trace(
                    go.Bar(
                        y=piv.index.tolist(),
                        x=piv["Train"].tolist() if "Train" in piv.columns else [],
                        name="Train (7.020)",
                        orientation="h",
                        marker=dict(color="#334155", cornerradius=4),
                        hovertemplate="<b>%{y}</b><br>Train: %{x:,} ảnh<extra></extra>",
                    )
                )
                fig_dist.add_trace(
                    go.Bar(
                        y=piv.index.tolist(),
                        x=piv["Test"].tolist() if "Test" in piv.columns else [],
                        name="Test (2.019)",
                        orientation="h",
                        marker=dict(color="#10B981", cornerradius=4),
                        hovertemplate="<b>%{y}</b><br>Test: %{x:,} ảnh<extra></extra>",
                    )
                )
                fig_dist.update_layout(
                    barmode="stack",
                    title=dict(
                        text="<b>Phân bố dữ liệu 10 món</b>",
                        x=0.02,
                        y=0.96,
                        xanchor="left",
                        font=dict(size=13.5, color="#0F172A", family=FONT_STACK_INTER),
                    ),
                    height=330,
                    margin=dict(t=60, b=36, l=88, r=18),
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    xaxis=dict(title="Số ảnh", gridcolor="#F1F5F9"),
                    yaxis=dict(tickfont=dict(size=11.5, color="#334155", family=FONT_STACK_INTER)),
                    legend=dict(
                        orientation="h",
                        yanchor="bottom",
                        y=1.02,
                        xanchor="right",
                        x=1.0,
                        font=dict(size=11, family=FONT_STACK_INTER),
                    ),
                    font=dict(family=FONT_STACK_INTER, color="#0F172A"),
                )
                st.plotly_chart(fig_dist, width="stretch", config={"displayModeBar": False})

    if results_png.exists() or cm_norm_png.exists():
        with st.expander("Ma trận nhầm lẫn & đồ thị gốc (.png)", expanded=False):
            raw_c1, raw_c2 = st.columns(2, gap="medium")
            with raw_c1:
                if cm_norm_png.exists():
                    st.image(load_padded_chart_image(str(cm_norm_png)), caption="Ma trận nhầm lẫn chuẩn hóa", alt="Ma trận nhầm lẫn chuẩn hóa", width="stretch")
                elif cm_raw_png.exists():
                    st.image(load_padded_chart_image(str(cm_raw_png)), caption="Ma trận nhầm lẫn", alt="Ma trận nhầm lẫn", width="stretch")
            with raw_c2:
                if results_png.exists():
                    st.image(load_padded_chart_image(str(results_png)), caption="Đồ thị hội tụ gốc", alt="Đồ thị hội tụ huấn luyện gốc", width="stretch")

    mae_hdr1, mae_hdr2 = st.columns([1.4, 1.0], vertical_alignment="center")
    with mae_hdr1:
        render_html('<div class="section-bar" style="margin-top:0.4rem;"><span class="sb-heading">Kiểm định sai số (MAE / IoU)</span></div>')
    with mae_hdr2:
        mae_mode_opts = ["Ảnh đang phân tích", "10 ảnh mẫu (Bảng 3.12)"] if active_results else ["10 ảnh mẫu (Bảng 3.12)"]
        mae_mode = st.segmented_control(
            "Nguồn kiểm định",
            options=mae_mode_opts,
            default=mae_mode_opts[0],
            required=True,
            width="stretch",
            label_visibility="collapsed",
            key="mae_source_mode",
        ) or mae_mode_opts[0]

    mae_seed_rows: list[dict[str, Any]] = []
    if mae_mode == "Ảnh đang phân tích" and active_results:
        for r in active_results:
            info_r = calorie_calc.get_info(r["class_name"])
            gt_w = round(float(info_r["unit_mass_g"]) * float(r["units"]), 1)
            mae_seed_rows.append({
                "Món ăn": str(r["name_vi"]),
                "IoU Mask": float(r.get("postprocess_iou", 1.0)),
                "Thể tích (cm³)": float(r["volume_cm3"]),
                "AI ước lượng (g)": float(r["weight_g"]),
                "Cân thực tế (g)": gt_w,
                "kcal/100g": float(r["kcal_100g"]),
            })
    else:
        # Số liệu chuẩn 10 ảnh đại diện khớp Bảng 3.12 Báo cáo (IoU TB 0,989; MAE 50,9 g; 77,0 kcal)
        mae_seed_rows = [
            {"Món ăn": "Bánh bèo",   "IoU Mask": 1.0000, "Thể tích (cm³)": 28.2,  "AI ước lượng (g)": 25.3,  "Cân thực tế (g)": 30.0,  "kcal/100g": 131.0},
            {"Món ăn": "Bánh cuốn",  "IoU Mask": 0.9977, "Thể tích (cm³)": 82.7,  "AI ước lượng (g)": 74.4,  "Cân thực tế (g)": 200.0, "kcal/100g": 151.0},
            {"Món ăn": "Bánh mì",    "IoU Mask": 0.9406, "Thể tích (cm³)": 191.0, "AI ước lượng (g)": 171.9, "Cân thực tế (g)": 180.0, "kcal/100g": 237.0},
            {"Món ăn": "Bánh xèo",   "IoU Mask": 1.0000, "Thể tích (cm³)": 216.0, "AI ước lượng (g)": 151.2, "Cân thực tế (g)": 150.0, "kcal/100g": 212.0},
            {"Món ăn": "Bún bò Huế", "IoU Mask": 0.9997, "Thể tích (cm³)": 496.4, "AI ước lượng (g)": 496.4, "Cân thực tế (g)": 500.0, "kcal/100g": 97.0},
            {"Món ăn": "Bún riêu",   "IoU Mask": 0.9983, "Thể tích (cm³)": 340.8, "AI ước lượng (g)": 340.8, "Cân thực tế (g)": 480.0, "kcal/100g": 89.0},
            {"Món ăn": "Cơm tấm",    "IoU Mask": 0.9586, "Thể tích (cm³)": 433.0, "AI ước lượng (g)": 389.7, "Cân thực tế (g)": 450.0, "kcal/100g": 166.0},
            {"Món ăn": "Gỏi cuốn",   "IoU Mask": 1.0000, "Thể tích (cm³)": 42.8,  "AI ước lượng (g)": 38.5,  "Cân thực tế (g)": 70.0,  "kcal/100g": 115.0},
            {"Món ăn": "Phở",        "IoU Mask": 0.9942, "Thể tích (cm³)": 537.2, "AI ước lượng (g)": 537.2, "Cân thực tế (g)": 450.0, "kcal/100g": 86.0},
            {"Món ăn": "Xôi xéo",    "IoU Mask": 1.0000, "Thể tích (cm³)": 179.0, "AI ước lượng (g)": 152.2, "Cân thực tế (g)": 200.0, "kcal/100g": 194.0},
        ]

    edited_mae_df = st.data_editor(
        pd.DataFrame(mae_seed_rows),
        key=f"mae_eval_editor_{mae_mode}",
        hide_index=True,
        width="stretch",
        num_rows="fixed",
        column_config={
            "Món ăn": st.column_config.TextColumn("Món ăn", disabled=True),
            "IoU Mask": st.column_config.NumberColumn("IoU Mask", disabled=True, format="%.3f"),
            "Thể tích (cm³)": st.column_config.NumberColumn("Thể tích (cm³)", disabled=True, format="%.1f"),
            "AI ước lượng (g)": st.column_config.NumberColumn("AI ước lượng (g)", disabled=True, format="%.1f"),
            "Cân thực tế (g)": st.column_config.NumberColumn(
                "Cân thực tế (g)", min_value=1.0, max_value=3000.0, step=5.0, format="%.1f"
            ),
            "kcal/100g": st.column_config.NumberColumn("kcal/100g", disabled=True, format="%.0f"),
        },
    )

    est_w_arr = np.asarray(edited_mae_df["AI ước lượng (g)"], dtype=float)
    true_w_arr = np.asarray(edited_mae_df["Cân thực tế (g)"], dtype=float)
    kcal100_arr = np.asarray(edited_mae_df["kcal/100g"], dtype=float)
    iou_arr = np.asarray(edited_mae_df["IoU Mask"], dtype=float)

    pred_kcal_arr = est_w_arr * kcal100_arr / 100.0
    true_kcal_arr = true_w_arr * kcal100_arr / 100.0
    abs_err_w_arr = np.abs(est_w_arr - true_w_arr)
    abs_err_kcal_arr = np.abs(pred_kcal_arr - true_kcal_arr)

    mean_iou = float(np.mean(iou_arr)) if iou_arr.size else 0.0
    mae_w = float(np.mean(abs_err_w_arr)) if abs_err_w_arr.size else 0.0
    mae_cal = float(np.mean(abs_err_kcal_arr)) if abs_err_kcal_arr.size else 0.0
    mape_pct = float(np.mean(abs_err_kcal_arr / np.maximum(true_kcal_arr, 1.0) * 100.0)) if abs_err_kcal_arr.size else 0.0

    render_html(f"""
    <div class="bento-kpi-grid" style="margin-top:0.6rem;">
        <div class="bento-kpi-card">
            <div class="bk-label">IoU trung bình</div>
            <div class="bk-value">{mean_iou:.3f}</div>
        </div>
        <div class="bento-kpi-card">
            <div class="bk-label">MAE Khối lượng</div>
            <div class="bk-value">{mae_w:.1f} g</div>
        </div>
        <div class="bento-kpi-card">
            <div class="bk-label">MAE Năng lượng</div>
            <div class="bk-value">{mae_cal:.1f} kcal</div>
        </div>
        <div class="bento-kpi-card">
            <div class="bk-label">MAPE</div>
            <div class="bk-value">{mape_pct:.2f}%</div>
        </div>
    </div>
    """)

    render_html('<div class="section-bar"><span class="sb-heading">Dữ liệu dinh dưỡng 10 món</span></div>')
    db_rows: list[dict[str, Any]] = []
    for k, r in calorie_calc.db.items():
        portion = calorie_calc.calculate_item_nutrition(k, r["unit_mass_g"])
        auto_cfg = AUTO_DISH_CALIBRATION.get(r["name_vi"], {"diameter_cm": 20.0, "depth_cm": r["height_cm"]})
        db_rows.append({
            "Món ăn": r["name_vi"],
            "Ø (cm)": auto_cfg["diameter_cm"],
            "Mật độ": r["density_g_cm3"],
            "Khẩu phần (g)": int(round(r["unit_mass_g"])),
            "Calo/100g": int(round(r["kcal_100g"])),
            "Calo/phần": int(round(portion["calories"])),
            "Đạm/100g": r["protein_100g"],
            "Bột/100g": r["carbs_100g"],
            "Béo/100g": r["fat_100g"],
        })
    df_nutri_vn = pd.DataFrame(db_rows)

    rep_c1, rep_c2 = st.columns([1.08, 1.0], gap="medium")
    with rep_c1:
        st.dataframe(
            df_nutri_vn[["Món ăn", "Ø (cm)", "Mật độ", "Khẩu phần (g)", "Calo/100g", "Calo/phần"]],
            width="stretch",
            hide_index=True,
            height=365,
        )
    with rep_c2:
        with st.container(border=True):
            fig_db = go.Figure()
            fig_db.add_trace(go.Bar(name="Đạm", x=df_nutri_vn["Món ăn"].tolist(), y=df_nutri_vn["Đạm/100g"].tolist(), marker=dict(color=COLOR_PRO, cornerradius=3)))
            fig_db.add_trace(go.Bar(name="Đường bột", x=df_nutri_vn["Món ăn"].tolist(), y=df_nutri_vn["Bột/100g"].tolist(), marker=dict(color=COLOR_CARB, cornerradius=3)))
            fig_db.add_trace(go.Bar(name="Chất béo", x=df_nutri_vn["Món ăn"].tolist(), y=df_nutri_vn["Béo/100g"].tolist(), marker=dict(color=COLOR_FAT, cornerradius=3)))
            fig_db.update_layout(
                barmode="group",
                title=dict(
                    text="<b>Đa lượng trên 100g</b>",
                    x=0.02,
                    y=0.96,
                    xanchor="left",
                    font=dict(size=13.5, color="#0F172A", family=FONT_STACK_INTER),
                ),
                xaxis=dict(
                    tickangle=-25,
                    tickfont=dict(size=11, color="#334155", family=FONT_STACK_INTER),
                ),
                yaxis=dict(
                    title=dict(text="g / 100g", font=dict(size=11, color="#475569", family=FONT_STACK_INTER)),
                    gridcolor="#F1F5F9",
                    zerolinecolor="#E2E8F0",
                ),
                height=345,
                margin=dict(t=60, b=62, l=40, r=12),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0, font=dict(size=11, family=FONT_STACK_INTER)),
                font=dict(family=FONT_STACK_INTER, color="#0F172A"),
            )
            st.plotly_chart(fig_db, width="stretch", config={"displayModeBar": False})


render_html("""
<div class="nv-footer">
    <strong>NutriVision AI</strong> &bull; Nguyễn Duy Hoàng (24001671) &bull; Nguyễn Nhật Minh (24001687) &bull; Nguyễn Đăng Tuấn (24001716)
</div>
""")
