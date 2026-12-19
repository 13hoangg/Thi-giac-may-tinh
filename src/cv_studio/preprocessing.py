"""
Stage 1: Tiền xử lý & Đánh giá chất lượng ảnh số (OpenCV + NumPy).
"""
from __future__ import annotations

from typing import Any
import cv2
import numpy as np


def compute_image_quality(img_bgr: np.ndarray) -> dict[str, Any]:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)

    lap = cv2.Laplacian(gray, cv2.CV_64F)
    sharpness = float(lap.var())
    mean_brightness = float(gray.mean())
    rms_contrast = float(gray.std())
    mean_saturation = float(hsv[:, :, 1].mean()) / 255.0 * 100.0

    med = cv2.medianBlur(gray, 3)
    noise_sigma = float(np.mean(np.abs(gray.astype(np.float32) - med.astype(np.float32))) * 1.4826)

    if sharpness < 60:
        sharp_label = "Mờ nhẹ"
    elif sharpness < 250:
        sharp_label = "Đạt chuẩn"
    else:
        sharp_label = "Sắc nét"

    if mean_brightness < 75:
        bright_label = "Thiếu sáng"
    elif mean_brightness > 205:
        bright_label = "Dư sáng"
    else:
        bright_label = "Cân bằng"

    return {
        "width": int(img_bgr.shape[1]),
        "height": int(img_bgr.shape[0]),
        "sharpness_laplacian": round(sharpness, 2),
        "sharpness_label": sharp_label,
        "mean_brightness": round(mean_brightness, 1),
        "brightness_label": bright_label,
        "rms_contrast": round(rms_contrast, 2),
        "mean_saturation_pct": round(mean_saturation, 1),
        "noise_estimate": round(noise_sigma, 2),
    }


def gray_world_white_balance(img_bgr: np.ndarray) -> np.ndarray:
    img_f = img_bgr.astype(np.float32)
    b_mean, g_mean, r_mean = [max(1.0, float(img_f[:, :, i].mean())) for i in range(3)]
    gray_avg = (b_mean + g_mean + r_mean) / 3.0
    img_f[:, :, 0] *= gray_avg / b_mean
    img_f[:, :, 1] *= gray_avg / g_mean
    img_f[:, :, 2] *= gray_avg / r_mean
    return np.clip(img_f, 0, 255).astype(np.uint8)


def apply_gamma(img_bgr: np.ndarray, gamma: float = 1.0) -> np.ndarray:
    gamma = float(np.clip(gamma, 0.25, 3.0))
    if abs(gamma - 1.0) < 1e-3:
        return img_bgr
    inv_gamma = 1.0 / gamma
    table = np.array([(i / 255.0) ** inv_gamma * 255.0 for i in range(256)], dtype=np.uint8)
    return cv2.LUT(img_bgr, table)


def apply_clahe_lab(img_bgr: np.ndarray, clip_limit: float = 2.0, tile_size: int = 8) -> np.ndarray:
    clip_limit = float(np.clip(clip_limit, 0.5, 10.0))
    tile_size = int(np.clip(tile_size, 2, 16))
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_size, tile_size))
    l_eq = clahe.apply(l_ch)
    merged = cv2.merge([l_eq, a_ch, b_ch])
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def apply_denoise(img_bgr: np.ndarray, method: str = "bilateral", strength: int = 5) -> np.ndarray:
    method = (method or "none").lower()
    k = max(3, int(strength) | 1)
    if method == "bilateral":
        d = min(15, max(5, k))
        # Khớp Báo cáo Mục 2.2.3 & Phụ lục A.1: d=5 -> sigmaColor = sigmaSpace = 28
        sigma = float(max(20.0, round(28.0 * (d / 5.0), 1)))
        return cv2.bilateralFilter(img_bgr, d=d, sigmaColor=sigma, sigmaSpace=sigma)
    if method == "gaussian":
        return cv2.GaussianBlur(img_bgr, (k, k), 0)
    if method == "median":
        return cv2.medianBlur(img_bgr, min(15, k))
    return img_bgr


def apply_unsharp_mask(img_bgr: np.ndarray, amount: float = 0.0, radius: float = 1.5) -> np.ndarray:
    amount = float(np.clip(amount, 0.0, 2.5))
    if amount <= 1e-3:
        return img_bgr
    blurred = cv2.GaussianBlur(img_bgr, (0, 0), sigmaX=max(0.5, float(radius)))
    sharpened = cv2.addWeighted(img_bgr, 1.0 + amount, blurred, -amount, 0)
    return np.clip(sharpened, 0, 255).astype(np.uint8)


def run_preprocessing(img_bgr: np.ndarray, cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg = cfg or {}
    use_wb = bool(cfg.get("white_balance", False))
    gamma = float(cfg.get("gamma", 1.0))
    use_clahe = bool(cfg.get("clahe", True))
    clahe_clip = float(cfg.get("clahe_clip", 2.0))
    denoise_method = str(cfg.get("denoise_method", "bilateral"))
    denoise_strength = int(cfg.get("denoise_strength", 5))
    sharpen_amount = float(cfg.get("sharpen_amount", 0.0))

    quality_before = compute_image_quality(img_bgr)
    out = img_bgr.copy()
    steps_applied: list[str] = []

    if use_wb:
        out = gray_world_white_balance(out)
        steps_applied.append("Gray World WB")

    if abs(gamma - 1.0) >= 0.02:
        out = apply_gamma(out, gamma)
        steps_applied.append(f"Gamma ({gamma:.2f})")

    if use_clahe:
        out = apply_clahe_lab(out, clip_limit=clahe_clip)
        steps_applied.append(f"CLAHE L* ({clahe_clip:.1f})")

    if denoise_method and denoise_method != "none":
        out = apply_denoise(out, method=denoise_method, strength=denoise_strength)
        steps_applied.append(f"{denoise_method.title()} ({denoise_strength | 1}px)")

    if sharpen_amount > 0.02:
        out = apply_unsharp_mask(out, amount=sharpen_amount)
        steps_applied.append(f"Unsharp ({sharpen_amount:.2f})")

    quality_after = compute_image_quality(out)

    return {
        "processed_bgr": out,
        "quality_before": quality_before,
        "quality_after": quality_after,
        "steps_applied": steps_applied,
    }

