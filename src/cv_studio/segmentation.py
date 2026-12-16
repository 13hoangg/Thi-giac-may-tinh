"""
Stage 4: Phân đoạn ảnh cổ điển (GrabCut, Watershed, K-Means CIE-LAB, Otsu Chroma) & Hình thái học.
"""
from __future__ import annotations

import time
from typing import Any
import cv2
import numpy as np


def _border_bg_distance_map(img_bgr: np.ndarray) -> np.ndarray:
    h, w = img_bgr.shape[:2]
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)

    bw = max(6, int(round(min(h, w) * 0.06)))
    border = np.zeros((h, w), dtype=bool)
    border[:bw, :] = True
    border[-bw:, :] = True
    border[:, :bw] = True
    border[:, -bw:] = True

    bg_lab = np.median(lab[border], axis=0)
    dist_lab = np.linalg.norm(lab - bg_lab, axis=2)

    chroma = np.hypot(lab[:, :, 1] - 128.0, lab[:, :, 2] - 128.0)
    sat = hsv[:, :, 1]

    score = 0.60 * dist_lab + 0.25 * chroma + 0.15 * (sat * 0.35)
    yy, xx = np.ogrid[:h, :w]
    cy, cx = h * 0.5, w * 0.5
    center_prior = np.exp(-(((xx - cx) / (0.62 * w)) ** 2 + ((yy - cy) / (0.62 * h)) ** 2))
    score = score * (0.65 + 0.35 * center_prior)

    p99 = max(1e-3, float(np.percentile(score, 99.0)))
    score_u8 = np.clip(score / p99 * 255.0, 0, 255).astype(np.uint8)
    return cv2.GaussianBlur(score_u8, (5, 5), 0)


def _segment_otsu_lab(img_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    dist_map = _border_bg_distance_map(img_bgr)
    _, binary = cv2.threshold(dist_map, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    aux_vis = cv2.applyColorMap(dist_map, cv2.COLORMAP_VIRIDIS)
    return (binary > 0).astype(np.uint8), aux_vis


def _segment_kmeans_lab(img_bgr: np.ndarray, k: int = 4) -> tuple[np.ndarray, np.ndarray]:
    k = int(np.clip(k, 2, 8))
    h, w = img_bgr.shape[:2]
    scale = min(1.0, 320.0 / float(max(h, w)))
    sh, sw = max(32, int(round(h * scale))), max(32, int(round(w * scale)))
    small = cv2.resize(img_bgr, (sw, sh), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)

    yy, xx = np.mgrid[0:sh, 0:sw].astype(np.float32)
    feats = np.stack([
        lab[:, :, 0],
        lab[:, :, 1] * 1.4,
        lab[:, :, 2] * 1.4,
        (xx / sw) * 28.0,
        (yy / sh) * 28.0,
    ], axis=2).reshape(-1, 5)

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 25, 1.0)
    _, labels, _ = cv2.kmeans(feats, k, None, criteria, 3, cv2.KMEANS_PP_CENTERS)  # type: ignore[call-overload]
    lbl_map = labels.reshape(sh, sw)

    bw = max(4, int(round(min(sh, sw) * 0.07)))
    border = np.zeros((sh, sw), dtype=bool)
    border[:bw, :] = True
    border[-bw:, :] = True
    border[:, :bw] = True
    border[:, -bw:] = True

    fg_small = np.zeros((sh, sw), dtype=np.uint8)
    for cid in range(k):
        cmask = (lbl_map == cid)
        c_total = int(cmask.sum())
        if c_total == 0:
            continue
        border_ratio = float((cmask & border).sum()) / float(max(1, border.sum()))
        in_border_frac = float((cmask & border).sum()) / float(c_total)
        if border_ratio < 0.28 and in_border_frac < 0.42:
            fg_small[cmask] = 1

    if fg_small.sum() < 0.04 * sh * sw:
        dist_s = _border_bg_distance_map(small)
        best_c = max(range(k), key=lambda cid: float(dist_s[lbl_map == cid].mean()) if np.any(lbl_map == cid) else -1.0)
        fg_small = (lbl_map == best_c).astype(np.uint8)

    palette_bgr = np.array([
        [45, 195, 90], [235, 140, 40], [60, 90, 235], [215, 195, 55],
        [185, 85, 215], [75, 225, 225], [140, 145, 165], [90, 120, 200],
    ], dtype=np.uint8)
    vis_small = palette_bgr[lbl_map % len(palette_bgr)]
    vis_full = cv2.resize(vis_small, (w, h), interpolation=cv2.INTER_NEAREST)
    mask_full = cv2.resize(fg_small, (w, h), interpolation=cv2.INTER_NEAREST)
    return mask_full, vis_full


def _segment_watershed(img_bgr: np.ndarray, dist_thresh_ratio: float = 0.35) -> tuple[np.ndarray, np.ndarray]:
    dist_map = _border_bg_distance_map(img_bgr)
    _, thresh = cv2.threshold(dist_map, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    opening = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=2)
    sure_bg = cv2.dilate(opening, kernel, iterations=3)

    dist_transform = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
    d_max = float(dist_transform.max())
    ratio = float(np.clip(dist_thresh_ratio, 0.10, 0.75))
    _, sure_fg = cv2.threshold(dist_transform, ratio * d_max, 255, 0)
    sure_fg_u8 = sure_fg.astype(np.uint8)
    unknown = cv2.subtract(sure_bg, sure_fg_u8)

    _, markers = cv2.connectedComponents(sure_fg_u8)
    markers = markers + 1
    markers[unknown == 255] = 0

    ws_img = img_bgr.copy()
    markers = cv2.watershed(ws_img, markers)
    fg_mask = (markers > 1).astype(np.uint8)

    dt_norm = np.clip(dist_transform / max(1e-5, d_max) * 255.0, 0, 255).astype(np.uint8)
    aux_vis = cv2.applyColorMap(dt_norm, cv2.COLORMAP_OCEAN)
    aux_vis[markers == -1] = (40, 70, 255)
    return fg_mask, aux_vis


def _segment_grabcut(
    img_bgr: np.ndarray,
    roi_norm: list[float] | None = None,
    hough_circle: dict[str, Any] | None = None,
    iterations: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    h, w = img_bgr.shape[:2]
    scale = min(1.0, 360.0 / float(max(h, w)))
    sh, sw = max(32, int(round(h * scale))), max(32, int(round(w * scale)))
    small = cv2.resize(img_bgr, (sw, sh), interpolation=cv2.INTER_AREA)

    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    iters = int(np.clip(iterations, 1, 8))

    if roi_norm and len(roi_norm) == 4:
        x1 = int(np.clip(round(min(roi_norm[0], roi_norm[2]) * sw), 1, sw - 4))
        y1 = int(np.clip(round(min(roi_norm[1], roi_norm[3]) * sh), 1, sh - 4))
        x2 = int(np.clip(round(max(roi_norm[0], roi_norm[2]) * sw), x1 + 4, sw - 1))
        y2 = int(np.clip(round(max(roi_norm[1], roi_norm[3]) * sh), y1 + 4, sh - 1))
        gc_mask = np.zeros((sh, sw), dtype=np.uint8)
        rect = (x1, y1, max(4, x2 - x1), max(4, y2 - y1))
        try:
            cv2.grabCut(small, gc_mask, rect, bgd_model, fgd_model, iters, cv2.GC_INIT_WITH_RECT)
        except Exception:
            gc_mask[y1:y2, x1:x2] = cv2.GC_FGD
    else:
        dist_s = _border_bg_distance_map(small)
        _, otsu_s = cv2.threshold(dist_s, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        gc_mask = np.full((sh, sw), cv2.GC_PR_BGD, dtype=np.uint8)

        bw = max(4, int(round(min(sh, sw) * 0.05)))
        gc_mask[:bw, :] = cv2.GC_BGD
        gc_mask[-bw:, :] = cv2.GC_BGD
        gc_mask[:, :bw] = cv2.GC_BGD
        gc_mask[:, -bw:] = cv2.GC_BGD

        gc_mask[otsu_s > 0] = cv2.GC_PR_FGD

        k_core = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        core = cv2.erode(otsu_s, k_core, iterations=1)
        if core.sum() > 20:
            gc_mask[core > 0] = cv2.GC_FGD

        if hough_circle is not None:
            cx_s = int(round(hough_circle["cx"] * scale))
            cy_s = int(round(hough_circle["cy"] * scale))
            r_s = int(round(hough_circle["radius_px"] * scale * 0.92))
            if r_s > 10:
                plate_m = np.zeros((sh, sw), dtype=np.uint8)
                cv2.circle(plate_m, (cx_s, cy_s), r_s, 1, -1)
                gc_mask[(plate_m == 1) & (gc_mask == cv2.GC_PR_BGD)] = cv2.GC_PR_FGD
                gc_mask[plate_m == 0] = cv2.GC_PR_BGD

        if np.any((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD)) and np.any(gc_mask == cv2.GC_BGD):
            try:
                cv2.grabCut(small, gc_mask, (0, 0, 1, 1), bgd_model, fgd_model, iters, cv2.GC_INIT_WITH_MASK)
            except Exception:
                pass

    fg_small = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 1, 0).astype(np.uint8)

    gc_vis_s = np.zeros((sh, sw, 3), dtype=np.uint8)
    gc_vis_s[gc_mask == cv2.GC_BGD] = (30, 25, 25)
    gc_vis_s[gc_mask == cv2.GC_PR_BGD] = (90, 65, 50)
    gc_vis_s[gc_mask == cv2.GC_PR_FGD] = (80, 190, 120)
    gc_vis_s[gc_mask == cv2.GC_FGD] = (60, 245, 180)
    gc_vis = cv2.resize(gc_vis_s, (w, h), interpolation=cv2.INTER_NEAREST)
    fg_full = cv2.resize(fg_small, (w, h), interpolation=cv2.INTER_NEAREST)
    return fg_full, gc_vis


def apply_morphology(
    raw_mask: np.ndarray,
    morph_open_k: int = 5,
    morph_close_k: int = 11,
    fill_holes: bool = True,
    keep_largest_only: bool = False,
    min_area_pct: float = 1.5,
) -> dict[str, Any]:
    h, w = raw_mask.shape[:2]
    m = (raw_mask > 0).astype(np.uint8)

    if morph_open_k >= 3:
        ko = morph_open_k | 1
        se_o = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ko, ko))
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, se_o, iterations=1)

    if morph_close_k >= 3:
        kc = morph_close_k | 1
        se_c = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kc, kc))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, se_c, iterations=1)

    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area_px = (h * w) * (float(min_area_pct) / 100.0)

    cleaned = np.zeros_like(m)
    valid_cnts = [c for c in cnts if cv2.contourArea(c) >= max(80.0, min_area_px)]
    if not valid_cnts and cnts:
        valid_cnts = [max(cnts, key=cv2.contourArea)]

    if keep_largest_only and valid_cnts:
        valid_cnts = [max(valid_cnts, key=cv2.contourArea)]

    if valid_cnts:
        if fill_holes:
            cv2.drawContours(cleaned, valid_cnts, -1, 1, thickness=cv2.FILLED)
        else:
            for c in valid_cnts:
                cm = np.zeros_like(m)
                cv2.drawContours(cm, [c], -1, 1, thickness=cv2.FILLED)
                cleaned |= (m & cm)

    se_grad = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    gradient = cv2.morphologyEx(cleaned * 255, cv2.MORPH_GRADIENT, se_grad)

    return {
        "clean_mask": cleaned,
        "gradient_u8": gradient,
        "component_count": len(valid_cnts),
    }


def run_classical_segmentation(
    img_bgr: np.ndarray,
    cfg: dict[str, Any] | None = None,
    hough_circle: dict[str, Any] | None = None,
    roi_norm: list[float] | None = None,
) -> dict[str, Any]:
    cfg = cfg or {}
    method = str(cfg.get("method", "grabcut")).lower()
    kmeans_k = int(cfg.get("kmeans_k", 4))
    watershed_ratio = float(cfg.get("watershed_ratio", 0.32))
    grabcut_iters = int(cfg.get("grabcut_iters", 3))
    morph_open_k = int(cfg.get("morph_open_k", 5))
    morph_close_k = int(cfg.get("morph_close_k", 13))
    fill_holes = bool(cfg.get("fill_holes", True))
    keep_largest = bool(cfg.get("keep_largest", True))

    t0 = time.perf_counter()

    if method == "watershed":
        raw_mask, aux_vis = _segment_watershed(img_bgr, dist_thresh_ratio=watershed_ratio)
        method_label = f"Watershed (dt={watershed_ratio:.2f})"
    elif method == "kmeans":
        raw_mask, aux_vis = _segment_kmeans_lab(img_bgr, k=kmeans_k)
        method_label = f"K-Means LAB (K={kmeans_k})"
    elif method == "otsu":
        raw_mask, aux_vis = _segment_otsu_lab(img_bgr)
        method_label = "Otsu CIE-LAB Chroma"
    else:
        raw_mask, aux_vis = _segment_grabcut(
            img_bgr, roi_norm=roi_norm, hough_circle=hough_circle, iterations=grabcut_iters
        )
        mode_str = "ROI" if roi_norm else "Auto"
        method_label = f"GrabCut ({mode_str}, iter={grabcut_iters})"

    morph = apply_morphology(
        raw_mask,
        morph_open_k=morph_open_k,
        morph_close_k=morph_close_k,
        fill_holes=fill_holes,
        keep_largest_only=keep_largest,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    clean_mask = morph["clean_mask"]
    h, w = img_bgr.shape[:2]

    overlay = img_bgr.copy()
    fg = clean_mask > 0
    if np.any(fg):
        overlay[fg] = (overlay[fg] * 0.55 + np.array([220, 195, 45]) * 0.45).astype(np.uint8)
        cnts, _ = cv2.findContours(clean_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, cnts, -1, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.drawContours(overlay, cnts, -1, (245, 200, 40), 2, cv2.LINE_AA)

    binary_vis = np.zeros_like(img_bgr)
    binary_vis[clean_mask > 0] = (230, 235, 245)
    binary_vis[morph["gradient_u8"] > 0] = (50, 190, 255)

    coverage_pct = float(clean_mask.sum()) / float(max(1, h * w)) * 100.0

    return {
        "method": method,
        "method_label": method_label,
        "raw_mask": raw_mask,
        "clean_mask": clean_mask,
        "overlay_bgr": overlay,
        "binary_morph_bgr": binary_vis,
        "aux_vis_bgr": aux_vis,
        "component_count": morph["component_count"],
        "coverage_pct": round(coverage_pct, 2),
        "elapsed_ms": round(elapsed_ms, 1),
    }

