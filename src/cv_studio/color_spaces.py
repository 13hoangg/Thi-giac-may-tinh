"""
Stage 2: Không gian màu HSV / CIE-LAB, Histogram 64-bin, K-Means Palette & Sắc độ thực phẩm.
"""
from __future__ import annotations

from typing import Any
import cv2
import numpy as np


def _colorize_channel(ch: np.ndarray, colormap: int) -> np.ndarray:
    return cv2.applyColorMap(ch, colormap)


def build_color_space_views(img_bgr: np.ndarray) -> dict[str, np.ndarray]:
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)

    h_ch, s_ch, v_ch = cv2.split(hsv)
    l_ch, a_ch, b_ch = cv2.split(lab)

    hue_vis_hsv = np.stack([h_ch, np.full_like(h_ch, 235), np.full_like(h_ch, 240)], axis=2)
    hue_bgr = cv2.cvtColor(hue_vis_hsv, cv2.COLOR_HSV2BGR)

    sat_bgr = _colorize_channel(s_ch, cv2.COLORMAP_INFERNO)
    val_bgr = cv2.cvtColor(v_ch, cv2.COLOR_GRAY2BGR)

    l_bgr = cv2.cvtColor(l_ch, cv2.COLOR_GRAY2BGR)
    a_bgr = _colorize_channel(a_ch, cv2.COLORMAP_JET)
    b_bgr = _colorize_channel(b_ch, cv2.COLORMAP_TURBO)

    def make_grid(tiles: list[tuple[str, np.ndarray]]) -> np.ndarray:
        th, tw = 240, 320
        rendered = []
        for title, tile in tiles:
            rz = cv2.resize(tile, (tw, th), interpolation=cv2.INTER_AREA)
            cv2.rectangle(rz, (0, 0), (tw, 28), (15, 23, 42), -1)
            cv2.putText(rz, title, (10, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (241, 245, 249), 1, cv2.LINE_AA)
            rendered.append(rz)
        top = np.hstack([rendered[0], rendered[1]])
        bot = np.hstack([rendered[2], rendered[3]])
        return np.vstack([top, bot])

    hsv_grid = make_grid([
        ("Original (BGR)", img_bgr),
        ("HSV - Hue", hue_bgr),
        ("HSV - Saturation", sat_bgr),
        ("HSV - Value", val_bgr),
    ])

    lab_grid = make_grid([
        ("Original (BGR)", img_bgr),
        ("CIE-LAB - L* (Lightness)", l_bgr),
        ("CIE-LAB - a* (Green-Red)", a_bgr),
        ("CIE-LAB - b* (Blue-Yellow)", b_bgr),
    ])

    return {
        "hsv_grid_bgr": hsv_grid,
        "lab_grid_bgr": lab_grid,
    }


def compute_histograms(img_bgr: np.ndarray, mask: np.ndarray | None = None, bins: int = 64) -> dict[str, Any]:
    m = None
    if mask is not None and np.any(mask > 0):
        m = (mask > 0).astype(np.uint8) * 255

    def hist1d(channel: np.ndarray, max_val: int = 256) -> list[float]:
        h = cv2.calcHist([channel], [0], m, [bins], [0, max_val]).flatten()
        total = float(h.sum())
        if total > 0:
            h = h / total * 100.0
        return [round(float(x), 3) for x in h]

    b, g, r = cv2.split(img_bgr)
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)

    return {
        "bins": bins,
        "rgb": {"r": hist1d(r, 256), "g": hist1d(g, 256), "b": hist1d(b, 256)},
        "hsv": {"h": hist1d(hsv[:, :, 0], 180), "s": hist1d(hsv[:, :, 1], 256), "v": hist1d(hsv[:, :, 2], 256)},
        "lab": {"l": hist1d(lab[:, :, 0], 256), "a": hist1d(lab[:, :, 1], 256), "b": hist1d(lab[:, :, 2], 256)},
    }


def extract_dominant_colors(img_bgr: np.ndarray, mask: np.ndarray | None = None, k: int = 5) -> list[dict[str, Any]]:
    small = cv2.resize(img_bgr, (240, 240), interpolation=cv2.INTER_AREA)
    if mask is not None and np.any(mask > 0):
        m_small = cv2.resize((mask > 0).astype(np.uint8), (240, 240), interpolation=cv2.INTER_NEAREST)
        pixels = small[m_small > 0]
    else:
        pixels = small.reshape(-1, 3)

    if len(pixels) < k * 5:
        pixels = small.reshape(-1, 3)

    data = np.float32(pixels)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    _, labels, centers = cv2.kmeans(data, k, None, criteria, 3, cv2.KMEANS_PP_CENTERS)  # type: ignore[call-overload]
    counts = np.bincount(labels.flatten(), minlength=k)
    order = np.argsort(-counts)
    total = float(counts.sum())

    palette: list[dict[str, Any]] = []
    for idx in order:
        bgr = centers[idx]
        b_v, g_v, r_v = int(round(float(bgr[0]))), int(round(float(bgr[1]))), int(round(float(bgr[2])))
        palette.append({
            "hex": f"#{r_v:02X}{g_v:02X}{b_v:02X}",
            "rgb": [r_v, g_v, b_v],
            "pct": round(float(counts[idx]) / max(1.0, total) * 100.0, 1),
        })
    return palette


def analyze_food_chromatic_components(img_bgr: np.ndarray, mask: np.ndarray | None = None) -> dict[str, Any]:
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    roi = (mask > 0) if (mask is not None and np.any(mask > 0)) else np.ones(H.shape, dtype=bool)
    total_px = int(roi.sum())
    if total_px == 0:
        return {"components": [], "overlay_bgr": img_bgr.copy()}

    green = roi & (H >= 32) & (H <= 92) & (S >= 38) & (V >= 35)
    red_orange = roi & ((H <= 14) | (H >= 164)) & (S >= 65) & (V >= 45)
    golden_brown = roi & (H > 14) & (H < 32) & (S >= 42) & (V >= 40)
    pale_starch = roi & (S < 45) & (V >= 135) & (~green)
    other = roi & (~(green | red_orange | golden_brown | pale_starch))

    comp_map = np.zeros_like(img_bgr)
    comp_map[green] = (80, 200, 60)
    comp_map[red_orange] = (50, 85, 240)
    comp_map[golden_brown] = (45, 165, 235)
    comp_map[pale_starch] = (235, 235, 225)
    comp_map[other] = (140, 115, 100)

    overlay = img_bgr.copy()
    overlay[roi] = (overlay[roi] * 0.45 + comp_map[roi] * 0.55).astype(np.uint8)

    items = [
        {"key": "green", "label": "Rau xanh / Hành / Dưa", "color": "#22C55E", "pct": round(float(green.sum()) / total_px * 100, 1)},
        {"key": "golden_brown", "label": "Thịt nướng / Vỏ vàng / Xôi", "color": "#F59E0B", "pct": round(float(golden_brown.sum()) / total_px * 100, 1)},
        {"key": "red_orange", "label": "Nước dùng đỏ-cam / Tôm / Ớt", "color": "#EF4444", "pct": round(float(red_orange.sum()) / total_px * 100, 1)},
        {"key": "pale_starch", "label": "Tinh bột sáng (Cơm / Bún / Phở)", "color": "#CBD5E1", "pct": round(float(pale_starch.sum()) / total_px * 100, 1)},
        {"key": "other", "label": "Thành phần đậm màu / Khác", "color": "#64748B", "pct": round(float(other.sum()) / total_px * 100, 1)},
    ]

    return {
        "components": items,
        "overlay_bgr": overlay,
    }

